#!/usr/bin/env python3
"""135 | Targeted reviewer audit: remaining rank and matched-utility questions.
Place in EDA beside 123 and 127; run with existing Script 73 scaffold and CDC files.
No archived results changed; all analyses exploratory, not external validation.
"""
from pathlib import Path
import argparse, hashlib, importlib.util, itertools, json, sys, tempfile, zipfile, traceback, platform
from importlib.metadata import version
from tqdm.auto import tqdm
import numpy as np
import pandas as pd
from scipy.linalg import subspace_angles
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

EDA=Path(__file__).resolve().parent
R=EDA/'Results'
CYCLES=('0506','0708','2123')
RAW=['LBXHGB','LBXRBCSI','LBXMCVSI','LBXRDW','LBXGH','LBXGLU','LOG_IN']
PAIRS=list(itertools.combinations(range(7),2))
SEED=135

def load(file,name):
    spec=importlib.util.spec_from_file_location(name,EDA/file)
    if spec is None or spec.loader is None: raise FileNotFoundError(file)
    m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def norm(w):
    w=np.asarray(w,float)
    if not np.isfinite(w).all() or (w<0).any() or w.sum()<=0:raise ValueError('Invalid weights')
    return w/w.sum()

def standard(x,w):
    w=norm(w);mu=w@x;sd=np.sqrt(w@((x-mu)**2))
    if (sd<=1e-12).any():raise ValueError('Constant column')
    return mu,sd

def invsqrt(c):
    l,v=np.linalg.eigh((c+c.T)/2)
    if l.min()<=1e-10:raise ValueError('Degenerate covariance')
    return (v*l**-.5)@v.T

def geometry(x,w):
    w=norm(w);mu,sd=standard(x,w);a=(x-mu)/sd;h,g=a[:,:4],a[:,4:]
    ah=invsqrt(h.T@(w[:,None]*h));ag=invsqrt(g.T@(w[:,None]*g))
    p,r,qt=np.linalg.svd(ah@h.T@(w[:,None]*g)@ag,full_matrices=True)
    if np.any(r>=1-1e-10):raise ValueError('Degenerate canonical pair')
    return mu,sd,ah@p,ag@qt.T,r

def scores(x,m,k):
    mu,sd,a,b,r=m;z=(x-mu)/sd;u=z[:,:4]@a;v=z[:,4:]@b
    return {'S':(u[:,:k]+v[:,:k])/np.sqrt(2*(1+r[:k])),
            'D':(u[:,:k]-v[:,:k])/np.sqrt(2*(1-r[:k])),
            'H':u[:,k:],'G':v[:,k:]}

def pca(x,w,k):
    mu,sd=standard(x,w);z=(x-mu)/sd;l,v=np.linalg.eigh(z.T@(norm(w)[:,None]*z))
    return lambda xx:((xx-mu)/sd)@v[:,-k:]

def features(x,w):
    """Frozen maps. CCA contrasts are the same HG7 construction, not a competitor."""
    m=geometry(x,w);p2=pca(x,w,2);h2=pca(x[:,:4],w,2);h1=pca(x[:,:4],w,1);g2=pca(x[:,4:],w,2);g1=pca(x[:,4:],w,1)
    a=np.c_[np.ones(len(x)),x[:,5]];sw=np.sqrt(norm(w));coef=np.linalg.lstsq(a*sw[:,None],x[:,4]*sw,rcond=None)[0]
    def get(xx):
        d={}
        for k in (1,2,3):
            for g,z in scores(xx,m,k).items():
                if z.shape[1]:d[f'HG_{g}_r{k}']=z
        hgi=(xx[:,4]-np.c_[np.ones(len(xx)),xx[:,5]]@coef)[:,None]
        d.update(PCA2=p2(xx),CBC_PCA2=h2(xx[:,:4]),G_PCA2=g2(xx[:,4:]),G_PCA1=g1(xx[:,4:]),HGI_RDW=np.c_[hgi,xx[:,3]],HGI_CBC_PC1=np.c_[hgi,h1(xx[:,:4])],Hb_RDW=xx[:,[0,3]],HGI_FPG=np.c_[hgi,xx[:,5]],HGI_CBC4=np.c_[hgi,xx[:,:4]],FPG=xx[:,5:6],HbA1c=xx[:,4:5],Insulin=xx[:,6:7],Raw7=xx,Covariates=np.empty((len(xx),0)))
        for i,j in PAIRS:d[f'RawPair_{i}_{j}']=xx[:,[i,j]]
        for i in range(7):d[f'RawSingle_{i}']=xx[:,i:i+1]
        return d
    return get,m

def sim(a,b,w):
    if a.shape[1]!=b.shape[1] or a.shape[1]==0:raise ValueError('Unequal/zero group rank')
    w=norm(w);a=(a-w@a)*np.sqrt(w[:,None]);b=(b-w@b)*np.sqrt(w[:,None])
    if np.linalg.matrix_rank(a)!=a.shape[1] or np.linalg.matrix_rank(b)!=b.shape[1]:raise ValueError('Degenerate scores')
    return float(np.mean(np.cos(subspace_angles(a,b))**2))

def fit(c,z,y,w):
    """Script 127 ridge alpha 10; training-only covariance scaling."""
    mu,sd=standard(c,w)
    if z.shape[1]:
        zm=norm(w)@z;zz=z-zm;C=zz.T@(norm(w)[:,None]*zz);l,v=np.linalg.eigh(C)
        if l[-1]<=0 or l[0]<=l[-1]*1e-10:raise ValueError('Degenerate feature set')
        T=(v*l**-.5)@v.T
    else:zm=np.empty(0);T=np.empty((0,0))
    def design(cc,zz):return np.c_[(cc-mu)/sd,(zz-zm)@T]
    model=Ridge(alpha=10).fit(design(c,z),y,sample_weight=w/w.mean())
    return lambda cc,zz:model.predict(design(cc,zz))

def mse(y,p,w):return float(norm(w)@((y-p)**2))

def choose_raw_pair(tr,c,y,w,z):
    """Leave-one-masked-stratum-out selection on development cycle only.
    Raw pair has no estimated map. All scaling and ridge fits are fold-specific.
    """
    st=tr.SDMVSTRA.to_numpy();out={}
    for name in [k for k in z if k.startswith('RawPair_') or k.startswith('RawSingle_')]:
        pred=np.full(len(y),np.nan)
        for s in np.unique(st):
            val=st==s;train=~val
            pred[val]=fit(c[train],z[name][train],y[train],w[train])(c[val],z[name][val])
        if not np.isfinite(pred).all():raise ValueError('Incomplete CV predictions')
        out[name]=mse(y,pred,w)
    return min(out,key=out.get),out

def interval(x):
    x=np.asarray(x,float);v=x[1:];v=v[np.isfinite(v)]
    if len(v)<.95*(len(x)-1):return dict(estimate=float(x[0]),lo=np.nan,hi=np.nan,valid_reps=len(v))
    return dict(estimate=float(x[0]),lo=float(np.quantile(v,.025)),hi=float(np.quantile(v,.975)),valid_reps=len(v))

def run(args,out,status):
    s=load('123_biological_specificity_and_leakage_audit.py','s123_for135')
    h=load('127_reviewer_directed_validation.py','s127_for135')
    src=R/'73_frozen_phenotype_map_input.csv'
    status['inputs']={str(p):sha(p) for p in [src,Path(__file__),Path(s.__file__),Path(h.__file__)]}
    (out/'135_protocol.json').write_text(json.dumps(status,indent=2))
    def save(name,rows):pd.DataFrame(rows).to_csv(out/f'135_{name}.csv',index=False)
    s.OUT=out;d=s.load_scaffold(src);samples,frames,coverage=s.build_samples(d,args.fetch_missing)
    if len(samples)!=11:raise RuntimeError('Expected 11 assay-cycle samples; inspect 123_anchor_coverage.csv')
    refs={};maps={};rank=[];perf=[];contrasts=[];selection=[];errors=[]
    for cy in tqdm(CYCLES,desc="135A | Survey rank robustness"):
        q=d.loc[d.CYCLE.eq(cy)&s.eligible(d)].copy();q=q.drop(columns=['SDMVSTRA','SDMVPSU'],errors='ignore').merge(s.read_xpt(cy,'DEMO',['SEQN','SDMVSTRA','SDMVPSU'],args.fetch_missing),on='SEQN',validate='one_to_one');q['W']=q.SURVEY_WT
        refs[cy]=q; x=q[RAW].to_numpy(float);w=q.W.to_numpy(float);maps[cy]=features(x,w)
        ww=h.design_weights(q,frames[cy],args.reps,np.random.default_rng(SEED+int(cy)))
        models=[]
        for i,wrep in enumerate(ww):
            try:models.append(geometry(x,wrep))
            except Exception as e:models.append(None);errors.append(dict(stage='rank_bootstrap',cycle=cy,rep=i,reason=str(e)))
        rr=np.array([m[-1] if m is not None else np.full(3,np.nan) for m in models])
        for k in range(3):rank.append(dict(cycle=cy,reference_n=len(q),pair=k+1,**interval(rr[:,k]),fraction_bootstrap_rho_ge_010=float(np.mean(rr[1:,k][np.isfinite(rr[1:,k])]>=.1))))
    # Audit original pooled 2005–08 rank, nesting design strata within cycle.
    pooled=[];pf=[]
    for cy in CYCLES[:2]:
        q=refs[cy].copy();q['SDMVSTRA']=cy+'_'+q.SDMVSTRA.astype(str);pooled.append(q)
        qf=frames[cy].copy();qf['SDMVSTRA']=cy+'_'+qf.SDMVSTRA.astype(str);pf.append(qf)
    q=pd.concat(pooled,ignore_index=True);frame=pd.concat(pf,ignore_index=True)
    xx=q[RAW].to_numpy(float);ww=h.design_weights(q,frame,args.reps,np.random.default_rng(SEED+4088))
    rr=[]
    for i,wrep in enumerate(ww):
        try:rr.append(geometry(xx,wrep)[-1])
        except Exception as e:rr.append(np.full(3,np.nan));errors.append(dict(stage='pooled_rank_bootstrap',cycle='2005-2008',rep=i,reason=str(e)))
    rr=np.asarray(rr)
    for k in range(3):rank.append(dict(cycle='2005-2008',reference_n=len(q),pair=k+1,**interval(rr[:,k]),fraction_bootstrap_rho_ge_010=float(np.mean(rr[1:,k][np.isfinite(rr[1:,k])]>=.1))))
    save('canonical_rank_sensitivity',rank)
    # Prior Scripts 104/105/117/119 already established comparative temporal
    # rediscovery and drift. Do not rerun them. Reuse the frozen 0506 map only.
    f0,m0=maps['0506']
    # Rank sensitivity of conditional group associations, using the pooled reference
    # as in the original 44-test analysis. No group semantics inferred from p-values.
    pooled_map=geometry(xx,q.W.to_numpy(float));assoc=[]
    for (anchor,cy),qa in tqdm(samples.items(),desc="135B | Rank sensitivity of associations"):
        w2=qa.W.to_numpy(float);y2=qa.Y.to_numpy(float);c2=s.covariates(qa,anchor)
        cm,cs=standard(c2,w2);c2=(c2-cm)/cs
        ym=norm(w2)@y2;ys=np.sqrt(norm(w2)@((y2-ym)**2));y2=(y2-ym)/ys
        for k in (1,2,3):
            gs=scores(qa[RAW].to_numpy(float),pooled_map,k)
            blocks=[np.ones((len(qa),1)),c2];ix={};offset=1+c2.shape[1]
            for group,zg in gs.items():
                if zg.shape[1]:
                    ix[group]=list(range(offset,offset+zg.shape[1]));offset+=zg.shape[1];blocks.append(zg)
            A=np.column_stack(blocks)
            coef,cov,df=s.survey_wls(A,y2,w2,qa,frames[cy]);full=h.wls_rss(A,y2,norm(w2))
            for group,cols in ix.items():
                red=h.wls_rss(np.delete(A,cols,axis=1),y2,norm(w2));F,pval,df_num=s.wald(coef,cov,cols,df)
                assoc.append(dict(anchor=anchor,cycle=cy,rank=k,group=group,dim=len(cols),n=len(qa),partial_R2=1-full/red,F=F,p=pval,design_df=df))
    ad=pd.DataFrame(assoc);ad['p_Holm_within_rank']=np.nan
    for k in (1,2,3):
        mask=ad['rank'].eq(k);ad.loc[mask,'p_Holm_within_rank']=s.holm(ad.loc[mask,'p'].to_numpy())
    ad['role']=np.where(ad['rank'].eq(2),'reference_control','rank_sensitivity')
    ad['p_Holm_all_ranks']=s.holm(ad.p.to_numpy())
    ad.to_csv(out/'135_rank_associations.csv',index=False)
    # Script 128 already tested HGI+CBC4+D2 outcome performance. Only test
    # the missing algebraic statement: whether the seven columns span Raw7.
    # Construct the linear part by applying the frozen affine map to basis
    # vectors in standardised raw units (intercept cancels by subtraction).
    origin=m0[0][None,:]; basis=origin+np.diag(m0[1]);
    f_origin=f0(origin);f_basis=f0(basis)
    def linear(name):return f_basis[name]-f_origin[name]
    aug=np.c_[linear('HGI_CBC4'),linear('HG_D_r2')]
    col_norm=np.linalg.norm(aug,axis=0); A=aug/col_norm
    sv=np.linalg.svd(A,compute_uv=False); rank_a=int(np.linalg.matrix_rank(A))
    nested=[dict(reference='0506',dimension=7,rank=rank_a,
                 min_singular_value=float(sv[-1]),condition_number=float(sv[0]/sv[-1]),
                 same_full_span=rank_a==7,
                 max_identity_error=float(np.max(np.abs(A@np.linalg.pinv(A)-np.eye(7)))))]
    save('CBC_HGI_augmented_span',nested)
    # Primary anchor groups fixed before this run, but informed by earlier NHANES findings.
    primary={'Ferritin':('HG_S_r2','Hb_RDW'),'sTfR':('HG_D_r2','HGI_RDW'),'CRP':('HG_S_r2','PCA2'),'OGTT':('HG_G_r2','FPG')}
    for anchor,(candidate,clinical) in tqdm(primary.items(),desc="135C | Development-selected raw controls"):
        tr=samples[anchor,'0506'];c=s.covariates(tr,anchor);y=tr.Y.to_numpy(float);w=tr.W.to_numpy(float);z=f0(tr[RAW].to_numpy(float))
        prefix='RawSingle_' if anchor=='OGTT' else 'RawPair_'
        raw={k:v for k,v in z.items() if k.startswith(prefix)}
        best,cv=choose_raw_pair(tr,c,y,w,raw)
        selection.extend(dict(anchor=anchor,method=k,markers=' + '.join(RAW[int(i)] for i in k.split('_')[1:]),development_cv_MSE=v,selected=k==best) for k,v in cv.items())
        # Clinical baseline is an existing control, retained only as context.
        names=[candidate,best,clinical]
        fits={k:fit(c,z[k],y,w) for k in names}
        for cy in CYCLES[1:]:
            if (anchor,cy) not in samples:continue
            q=samples[anchor,cy];c1=s.covariates(q,anchor);y1=q.Y.to_numpy(float);w1=q.W.to_numpy(float);zz=f0(q[RAW].to_numpy(float));loss={}
            ww=h.design_weights(q,frames[cy],args.reps,np.random.default_rng(SEED+int(cy)+100*list(primary).index(anchor)))
            for k,model in fits.items():
                pred=model(c1,zz[k]);loss[k]=(y1-pred)**2;err=mse(y1,pred,w1);var=norm(w1)@((y1-norm(w1)@y1)**2)
                perf.append(dict(anchor=anchor,cycle=cy,method=k,dim=zz[k].shape[1],n=len(q),MSE=err,R2=1-err/var,**{f'MSE_{a}':b for a,b in interval(ww@loss[k]).items()}))
            for k in [best,clinical]:
                v=loss[k]-loss[candidate]
                if np.max(np.abs(v))<=1e-10:pval=1.
                else:
                    b,vc,df=s.survey_wls(np.ones((len(q),1)),v,w1,q,frames[cy]);_,pval,_=s.wald(b,vc,[0],df)
                contrasts.append(dict(anchor=anchor,cycle=cy,candidate=candidate,comparator=k,role='primary_development_selected_raw' if k==best else 'existing_clinical_control_context',matched_dimension=zz[k].shape[1]==zz[candidate].shape[1],p_design=pval,**interval(ww@v)))
    ct=pd.DataFrame(contrasts);mask=ct.role.eq('primary_development_selected_raw');ct['p_Holm_primary']=np.nan;ct.loc[mask,'p_Holm_primary']=s.holm(ct.loc[mask,'p_design'].to_numpy())
    contrasts=ct.to_dict('records')
    save('development_pair_selection',selection);save('frozen_performance',perf);save('frozen_contrasts',contrasts);pd.DataFrame(errors,columns=['stage','cycle','rep','reason']).to_csv(out/'135_bootstrap_failures.csv',index=False)
    status.update(complete=bool(len(ad)==121 and ad.p.notna().all() and len(rank)==12 and len(ct)==14 and mask.sum()==7 and ct.loc[mask,'p_design'].notna().all() and all(r['matched_dimension'] for r in contrasts) and all(r['valid_reps']>=.95*args.reps for r in rank+contrasts)),rank_rows=len(rank),association_rows=len(ad),nested_span_checks=len(nested),association_missing_p=int(ad.p.isna().sum()),prediction_rows=len(perf),contrast_rows=len(contrasts),primary_tests=int(mask.sum()),bootstrap_failures=len(errors),interpretation='Positive MSE difference favors HG7. Marginal intervals; Holm correction across the seven new selected-raw comparisons. Rank bootstrap is descriptive, not a sequential null test. All cycles previously examined.')
    return int(not status['complete'])

def package(work,out,status):
    """Only three top-level artifacts; preserve intermediate results on failure."""
    files=sorted(p for p in work.iterdir() if p.is_file())
    status['outputs']={p.name:{'sha256':sha(p),'bytes':p.stat().st_size} for p in files}
    with zipfile.ZipFile(out/'135_results.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in files:z.write(p,p.name)
    status['archive_sha256']=sha(out/'135_results.zip')
    (out/'135_manifest.json').write_text(json.dumps(status,indent=2,default=str),encoding='utf-8')
    lines=['# Script 135 — Targeted reviewer gap audit','',f"Completed: {status.get('complete',False)}",'',
           '## Evidence reused (not rerun)','',
           '- 104/105/117: comparative subspace rediscovery and conditioned-null stability.',
           '- 116/117: synthetic rank and sharing controls; 122: numerical robustness.',
           '- 123/127/128/129: biological anchors, HGI/CBC comparators and eligibility sensitivity.',
           '- 119/127: calibration, drift and error attribution; 131–134: comparator and screening audits.', '',
           '## New questions only','',
           'A. Survey-design bootstrap of canonical correlation estimates; not a formal rank test.',
           'B. Sensitivity of laboratory group associations to ranks 1 and 3; rank 2 is the reference.',
           'C. Explicit algebraic span of HGI+CBC4+D2; not a novel predictor.',
           'D. Comparison with raw markers selected by development-only masked-stratum CV. Two-dimensional groups retain all seven source measurements upstream; this is an output-dimension comparison, not an equal acquisition-cost comparison.','',
           'All analyses are exploratory. No independent population validation, clinical superiority or biological identifiability is implied.']
    for filename,title,cols,filterfn in [
        ('135_canonical_rank_sensitivity.csv','Canonical correlations and survey bootstrap',['cycle','pair','estimate','lo','hi','valid_reps','fraction_bootstrap_rho_ge_010'],None),
        ('135_CBC_HGI_augmented_span.csv','Augmented span diagnostic',None,None),
        ('135_development_pair_selection.csv','Development-selected raw controls',['anchor','markers','development_cv_MSE'],lambda d:d[d.selected]),
        ('135_frozen_contrasts.csv','Primary frozen prediction comparisons',['anchor','cycle','candidate','comparator','estimate','lo','hi','p_Holm_primary'],lambda d:d[d.role.eq('primary_development_selected_raw')])]:
        path=work/filename
        if path.exists():
            d=pd.read_csv(path,dtype={'cycle':str});d=filterfn(d) if filterfn else d
            lines+=['','## '+title,'','```text', (d[cols] if cols else d).to_string(index=False),'```']
    path=work/'135_rank_associations.csv'
    if path.exists():
        d=pd.read_csv(path);summary=d.groupby('rank').agg(tests=('p','size'),significant_within_rank=('p_Holm_within_rank',lambda x:int((x<.05).sum())),significant_all_ranks=('p_Holm_all_ranks',lambda x:int((x<.05).sum()))).reset_index()
        lines+=['','## Rank-dependent laboratory results','','```text',summary.to_string(index=False),'```','The number of tests differs by rank. Significance counts do not establish an optimal rank. Full effects in ZIP.']
    if status.get('fatal_error'):lines+=['','## Failure','```text',status['fatal_error'],'```']
    lines+=['','## Archive inventory','']+['- '+p.name for p in files]
    (out/'135_readout.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines));print('Outputs:',out)

def main(args):
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise FileExistsError('Use an empty output directory; existing archive preserved')
    status=dict(version=2,complete=False,seed=SEED,reps=args.reps,python=sys.version,platform=platform.platform(),dependencies={k:version(k) for k in ['numpy','pandas','scipy','scikit-learn','threadpoolctl','tqdm']},scope='Previously examined NHANES, frozen rank-two HG7 unchanged')
    with tempfile.TemporaryDirectory(prefix='135_work_') as tmp:
        work=Path(tmp)
        try:code=run(args,work,status)
        except Exception:status['fatal_error']=traceback.format_exc();status['complete']=False;code=1
        package(work,out,status)
    return code

def self_test():
    rng=np.random.default_rng(SEED);x=rng.normal(size=(500,7));x[:,4:6]+=.6*x[:,:2];w=rng.uniform(.5,2,len(x));m=geometry(x,w);f,_=features(x,w);z=f(x)
    for k in (1,2,3):
        g=scores(x,m,k);v=np.c_[g['S'],g['D'],g['H'],g['G']];assert v.shape==(500,7) and np.linalg.matrix_rank(v)==7
        assert np.max(np.abs(np.c_[np.ones(len(x)),v]@np.linalg.lstsq(np.c_[np.ones(len(x)),v],x,rcond=None)[0]-x))<1e-10
        assert np.allclose((g['S']*norm(w)[:,None]).T@g['D'],0,atol=1e-10)
    assert abs(sim(z['HG_S_r2'],z['HG_S_r2'],w)-1)<1e-12
    c=rng.normal(size=(len(x),3));y=x[:,0]+rng.normal(size=len(x));pr=fit(c,x,y,w)(c,x);assert np.isfinite(pr).all()
    # Full-rank equivalence after reference whitening, not merely non-significance.
    p2=fit(c,np.c_[z['HG_S_r2'],z['HG_D_r2'],z['HG_H_r2'],z['HG_G_r2']],y,w)(c,np.c_[z['HG_S_r2'],z['HG_D_r2'],z['HG_H_r2'],z['HG_G_r2']]);assert np.max(np.abs(pr-p2))<1e-9
    tr=pd.DataFrame({'SDMVSTRA':np.repeat(np.arange(10),50)});best,cv=choose_raw_pair(tr,c,y,w,{k:v for k,v in z.items() if k.startswith("RawPair_")});assert best in cv and len(cv)==21
    best,cv=choose_raw_pair(tr,c,y,w,{k:v for k,v in z.items() if k.startswith("RawSingle_")});assert best in cv and len(cv)==7
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp)/"work";out=Path(tmp)/"out";work.mkdir();out.mkdir();(work/"135_test.csv").write_text("x\n1\n");package(work,out,{"complete":False,"fatal_error":"synthetic packaging test"});assert {p.name for p in out.iterdir()}=={"135_results.zip","135_manifest.json","135_readout.md"};assert zipfile.ZipFile(out/"135_results.zip").testzip() is None
    print('135 self-test passed: rank geometry, 7D reversibility, subspace measure, whitening equivalence, development-only pair selection.');return 0

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--self-test',action='store_true');ap.add_argument('--fetch-missing',action='store_true');ap.add_argument('--reps',type=int,default=999);ap.add_argument('--out',type=Path,default=R/'135_distinctive_utility_audit');a=ap.parse_args()
    if a.reps<20:ap.error('--reps must be at least 20; use 999 for manuscript audit')
    with threadpool_limits(limits=1):sys.exit(self_test() if a.self_test else main(a))
