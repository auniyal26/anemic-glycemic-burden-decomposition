#!/usr/bin/env python3
"""134 | Frozen NHANES screening/decision-curve audit, exploratory only.
Run in EDA with existing 123, 125, 131 v2, 132 and local FAnchor checkout.
No participant exports, no CHARLS, no overwrite. Only reference-fitted models.
"""
from pathlib import Path
import argparse, hashlib, importlib.util, json, sys, traceback, zipfile, platform
from types import SimpleNamespace
# Load torch before NumPy/SciPy and before threadpoolctl on Windows.
# A failed native import is recorded; the clinical controls and ProJIVE still run.
TORCH_PRELOAD_ERROR = None
if __name__ == '__main__' and platform.system() == 'Windows' and not any(
    a in sys.argv for a in ('--self-test', '--help', '-h', '--clinical-controls-only', '--skip-fanchor')
):
    try:
        import torch
    except Exception:
        TORCH_PRELOAD_ERROR = traceback.format_exc()
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.optimize import minimize, brentq
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from threadpoolctl import threadpool_limits
from tqdm.auto import tqdm

EDA=Path(__file__).resolve().parent
CYCLES=('0506','0708','2123')
GRID=np.arange(5,31,5)/100
PT=.10
# Primary family: ferritin, two holdouts, three prespecified comparisons.
PRIMARY=[('HG7_shared','Hb_RDW'),('HG7_discordant','HGI_RDW'),('HG7_discordant','HGI_CBC_PC1')]
SECONDARY=[('HG7_full','Raw7'),('HG7_full','Covariates'),('HG7_full','HGI_CBC4'),('HG7_shared','Covariates'),('HG7_discordant','Covariates'),('HG7_shared','ProJIVE_shared'),('HG7_shared','FAnchor_shared'),('HG7_shared','FAnchor_Cond_shared'),('HG7_H_private','ProJIVE_H_private'),('HG7_H_private','FAnchor_H_private'),('HG7_H_private','FAnchor_Cond_H_private'),('HG7_matched5','ProJIVE_matched5'),('HG7_matched5','FAnchor_matched5'),('HG7_matched5','FAnchor_Cond_matched5')]
# Avoid any post-holdout model/threshold selection.
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()
def load(p,n):
    spec=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(spec);sys.modules[n]=m;spec.loader.exec_module(m);return m

def avg(x,w):return np.average(x,weights=w,axis=0)
def whiten(x,w):
    mu=avg(x,w); z=x-mu; a=(z*(w/w.sum())[:,None]).T@z; l,v=np.linalg.eigh(a)
    if l.min()<=1e-10:raise ValueError('Singular feature covariance')
    return mu,(v*l**-.5)@v.T

def fit_classifier(c,z,y,w):
    if len(np.unique(y))!=2:raise ValueError('Training endpoint has one class')
    cm=avg(c,w); cs=np.sqrt(avg((c-cm)**2,w));
    if np.any(cs<=1e-12):raise ValueError('Constant covariate')
    if z.shape[1]:zm,zw=whiten(z,w)
    else:zm=np.empty(0);zw=np.empty((0,0))
    def design(cc,zz):return np.c_[(cc-cm)/cs,(zz-zm)@zw]
    model=LogisticRegression(C=1.,solver='lbfgs',max_iter=2000,tol=1e-10).fit(design(c,z),y,sample_weight=w/w.mean())
    if model.n_iter_.max()>=2000:raise ValueError('Logistic convergence failure')
    def predict(cc,zz):return model.predict_proba(design(cc,zz))[:,1]
    return predict

def threshold80(y,p,w):
    pos=y==1; v=p[pos]; ww=w[pos]; order=np.argsort(-v,kind='stable'); k=np.searchsorted(np.cumsum(ww[order]),.8*ww.sum());return float(v[order[min(k,len(v)-1)]])

def nb_vector(y,p,t):return (p>=t)*(y-(1-y)*t/(1-t))
def safe_ratio(a,b):return float(a/b) if b>0 else np.nan

def metrics(y,p,w,t):
    p=np.clip(p,1e-8,1-1e-8); lp=logit(p); prev=avg(y,w); pred=p>=t
    tp=np.sum(w*pred*y); fp=np.sum(w*pred*(1-y)); pos=np.sum(w*y); neg=np.sum(w*(1-y)); tn=neg-fp
    result=dict(AUC=np.nan,AP=np.nan,Brier=avg((y-p)**2,w),logloss=avg(np.logaddexp(0,lp)-y*lp,w),prevalence=prev,mean_pred=avg(p,w),calibration_intercept=np.nan,calibration_slope=np.nan,calibration_status='unavailable',sensitivity=safe_ratio(tp,pos),specificity=safe_ratio(tn,neg),PPV=safe_ratio(tp,tp+fp),NPV=safe_ratio(tn,tn+pos-tp),referral_rate=avg(pred,w),threshold=t,NB_10=avg(nb_vector(y,p,PT),w))
    if pos>0 and neg>0:
        result['AUC']=roc_auc_score(y,p,sample_weight=w);result['AP']=average_precision_score(y,p,sample_weight=w)
        result['calibration_intercept']=brentq(lambda a:avg(expit(lp+a),w)-prev,-100,100)
        ww=w/w.sum(); X=np.c_[np.ones(len(y)),lp]
        def obj(v):
            eta=X@v;return np.sum(ww*(np.logaddexp(0,eta)-y*eta)), X.T@(ww*(expit(eta)-y))
        if np.ptp(lp)>1e-8:
            r=minimize(obj,[0.,1.],jac=True,method='BFGS',options={'gtol':1e-9,'maxiter':1000})
            if np.max(np.abs(r.jac))<1e-7 and np.max(np.abs(r.x))<100:
                result['calibration_slope']=float(r.x[1]);result['calibration_status']='estimated'
            else:result['calibration_status']='nonconvergent_or_separated'
    return result

def design_weights(q,frame,reps,seed):
    cols=['SDMVSTRA','SDMVPSU'];frame=frame[cols].drop_duplicates().reset_index(drop=True).copy();frame['idx']=np.arange(len(frame)); j=q[cols].merge(frame,on=cols,how='left',validate='many_to_one')['idx']
    if j.isna().any():raise ValueError('Unmatched PSU')
    rng=np.random.default_rng(seed); f=np.zeros((reps,len(frame)))
    for _,g in frame.groupby('SDMVSTRA'):
        ids=g.idx.to_numpy();m=len(ids)
        if m<2:raise ValueError('Singleton design stratum')
        f[:,ids]=rng.multinomial(m-1,np.ones(m)/m,size=reps)*m/(m-1)
    return f[:,j.to_numpy(int)]*q.W.to_numpy()[None,:]

def auc_draws(y,p,W):
    # Weighted Mann–Whitney AUC with exact tie grouping, including resampled zero weights.
    ix=np.argsort(p,kind='stable'); p=p[ix]; y=y[ix]; w=W[:,ix]; starts=np.r_[0,np.flatnonzero(np.diff(p)!=0)+1]
    pos=np.add.reduceat(w*y,starts,axis=1); neg=np.add.reduceat(w*(1-y),starts,axis=1)
    num=np.sum(pos*(np.cumsum(neg,axis=1)-.5*neg),axis=1);den=pos.sum(1)*neg.sum(1)
    return np.divide(num,den,out=np.full(len(W),np.nan),where=den>0)

def draws(y,p,W):
    den=W.sum(1); valid=den>0; out={}
    out['AUC']=auc_draws(y,p,W)
    for name,v in [('Brier',(y-p)**2),('NB_10',nb_vector(y,p,PT))]:
        out[name]=np.divide(W@v,den,out=np.full(len(W),np.nan),where=valid)
    return out

def ci(v):
    v=np.asarray(v);ok=np.isfinite(v)
    if ok.sum()<.95*len(v):return np.nan,np.nan,int(ok.sum())
    return *np.quantile(v[ok],[.025,.975]),int(ok.sum())

def make_features(ref,b,s,m,pmod,args,errors,diag):
    x=ref[b.RAW].to_numpy(float);w=ref.SURVEY_WT.to_numpy(float); hg=s.hg_fit(x,w); hu=s.hg_fit(x)
    hgi_beta=np.linalg.lstsq(np.c_[np.ones(len(x)),x[:,5]]*np.sqrt(w[:,None]/w.mean()),x[:,4]*np.sqrt(w/w.mean()),rcond=None)[0]
    hm=avg(x[:,:4],w); hs=np.sqrt(avg((x[:,:4]-hm)**2,w));h=(x[:,:4]-hm)/hs
    _,v=np.linalg.eigh((h*(w/w.sum())[:,None]).T@h);pc=v[:,-1:]
    mu=avg(x,w);sd=np.sqrt(avg((x-mu)**2,w));xx=(x-mu)/sd;_,vv=np.linalg.eigh((xx*(w/w.sum())[:,None]).T@xx);pca=vv[:,-2:]
    maps={}
    if not args.clinical_controls_only:
        try:
            f,info=pmod.fit_model(x,131,3000,6);diag.append(dict(method='ProJIVE',**info))
            if not info['converged']:raise ValueError('ProJIVE stationarity gate failed')
            maps['ProJIVE']=f
        except Exception as e:errors.append(dict(stage='map',method='ProJIVE',error=repr(e)))
        if args.skip_fanchor:
            diag.append(dict(method='FAnchor_source',status='explicitly_skipped'))
        elif TORCH_PRELOAD_ERROR is not None:
            errors.append(dict(stage='map',method='FAnchor_setup',error=TORCH_PRELOAD_ERROR))
        else:
            try:
                upstream=m.setup_fanchor(args.fanchor);diag.append(dict(method='FAnchor_source',**upstream))
                if upstream['commit']!='d5ae8498336c067bb8765d04cabecbf66d0defcd':
                    raise ValueError('FAnchor checkout differs from 133; restore the audited commit.')
                for name,conditional in [('FAnchor',False),('FAnchor_Cond',True)]:
                    try:
                        f,info=m.fanchor(x,131,SimpleNamespace(threads=1,epochs=100),conditional);maps[name]=f;diag.append(dict(method=name,**info))
                    except Exception:errors.append(dict(stage='map',method=name,error=traceback.format_exc()))
            except Exception:errors.append(dict(stage='map',method='FAnchor_setup',error=traceback.format_exc()))
    def features(q):
        a=q[b.RAW].to_numpy(float); HGI=(a[:,4]-hgi_beta[0]-hgi_beta[1]*a[:,5])[:,None]; h=hg(a); u=hu(a)
        f={'Covariates':np.empty((len(a),0)),'Hb':a[:,0:1],'Hb_RDW':a[:,[0,3]],'Hb_HbA1c':a[:,[0,4]],'CBC4':a[:,:4], 'HGI_FPG':np.c_[HGI,a[:,5]],'HGI_RDW':np.c_[HGI,a[:,3]],'HGI_CBC_PC1':np.c_[HGI,((a[:,:4]-hm)/hs)@pc], 'HGI_CBC4':np.c_[HGI,a[:,:4]],'Raw7_PCA2':((a-mu)/sd)@pca,'Raw7':a,'HG7_full':h['all']}
        # Weighted HG7 is primary for clinical controls. Matched method contrasts use
        # unweighted HG7 (same reference estimation as 131–133).
        f.update(HG7_shared=h['shared'],HG7_discordant=h['discordant'],HG7_H_private=h['H_private'],HG7_G_private=h['G_private'],HG7_unweighted_shared=u['shared'],HG7_unweighted_H_private=u['H_private'],HG7_matched5=np.c_[u['shared'],u['H_private'],u['G_private']])
        for name,fn in maps.items():
            g=fn(a)
            for key in ('shared','H_private','G_private'):f[name+'_'+key]=g[key]
            f[name+'_matched5']=np.c_[g['shared'],g['H_private'],g['G_private']]
        return f
    diag.append(dict(method='HG7_HGI_controls',reference_n=len(x),HGI_intercept=hgi_beta[0],HGI_slope=hgi_beta[1]))
    return features

def decode_phq(q, dpq):
    # SAS XPORT numeric zero may decode as a tiny nonzero IBM float.
    # Correct only near-zero finite values; never turn missing/refused into zero.
    raw=q[dpq].apply(pd.to_numeric,errors='coerce')
    tiny=raw.notna() & raw.ne(0) & raw.abs().le(1e-12)
    items=raw.mask(tiny,0.0)
    valid=items.isin([0,1,2,3]).all(axis=1)
    audit=dict(merged_n=len(q), exact_valid_before=int(raw.isin([0,1,2,3]).all(axis=1).sum()),
        tiny_zero_cells=int(tiny.sum().sum()), tiny_zero_rows=int(tiny.any(axis=1).sum()),
        complete_after=int(valid.sum()), missing_cells=int(raw.isna().sum().sum()),
        invalid_nonmissing_cells=int((items.notna() & ~items.isin([0,1,2,3])).sum().sum()))
    # Check all nine individual item counts, without exporting participant data.
    for col in dpq:
        audit[col+'_zero']=int(items[col].eq(0).sum())
        audit[col+'_missing']=int(items[col].isna().sum())
    q=q.loc[valid].copy()
    q['y']=items.loc[valid].sum(axis=1).ge(10).astype(int)
    return q,audit

def build_samples(b,d,fetch,errors,coverage):
    samples={};frames={}; phq_audit=[]; dpq=[f'DPQ{i:03}' for i in range(10,100,10)]
    for cy in CYCLES:
        try:
            demo=b.read_xpt(cy,'DEMO',['SEQN','SDMVSTRA','SDMVPSU'],fetch);frames[cy]=demo[['SDMVSTRA','SDMVPSU']].dropna().drop_duplicates()
            glu=b.read_xpt(cy,'GLU',['SEQN','WTSAF2YR'],fetch)
            base=d.loc[d.CYCLE.eq(cy)&b.eligible(d)].drop(columns=['SDMVSTRA','SDMVPSU','WTSAF2YR'],errors='ignore').merge(demo,on='SEQN',validate='one_to_one').merge(glu,on='SEQN',validate='one_to_one')
            base=base.dropna(subset=b.BASE_COV+['RIAGENDR','SDMVSTRA','SDMVPSU']);base=base[base.WTSAF2YR.gt(0)].copy();base['W']=base.WTSAF2YR
        except Exception as e:errors.append(dict(stage='sample_base',cycle=cy,error=repr(e)));continue
        for ep in ['Ferritin_lt15','PHQ9_ge10']:
            try:
                if ep=='Ferritin_lt15':
                    lab=b.read_xpt(cy,'FERTIN',['SEQN','LBXFER'],fetch);q=base[base.RIAGENDR.eq(2)&base.RIDAGEYR.between(20,49)].drop(columns=['LBXFER'],errors='ignore').merge(lab,on='SEQN',validate='one_to_one');q=q[q.LBXFER.gt(0)].copy();q['y']=q.LBXFER.lt(15).astype(int)
                else:
                    lab=b.read_xpt(cy,'DPQ',['SEQN']+dpq,fetch);q=base.drop(columns=dpq,errors='ignore').merge(lab,on='SEQN',validate='one_to_one');q,audit=decode_phq(q,dpq);phq_audit.append(dict(cycle=cy,**audit))
                q=q.reset_index(drop=True); y=q.y.to_numpy();w=q.W.to_numpy();n=len(q)
                if n<100 or min(y.sum(),n-y.sum())<10:raise ValueError(f'Insufficient sample/classes: n={n}, positive={y.sum()}')
                samples[ep,cy]=q;coverage.append(dict(endpoint=ep,cycle=cy,n=n,positive=int(y.sum()),weighted_prevalence=avg(y,w),effective_n=w.sum()**2/(w@w),status='available'))
            except Exception as e:errors.append(dict(stage='endpoint',cycle=cy,endpoint=ep,error=repr(e)));coverage.append(dict(endpoint=ep,cycle=cy,status='failed'))
    return samples,frames,phq_audit

def cov(q,ep,b):return q[b.BASE_COV+([] if ep=='Ferritin_lt15' else ['RIAGENDR'])].to_numpy(float)

def run(args,b,s,m,pm,d,errors):
    samples,frames,coverage={}, {}, [];diag=[]; perf=[]; curves=[]; pairs=[]; gates=[]
    samples,frames,phq_audit=build_samples(b,d,args.fetch_missing,errors,coverage)
    ref=d[d.CYCLE.eq('0506')&b.eligible(d)];features=make_features(ref,b,s,m,pm,args,errors,diag)
    for ep in tqdm(['Ferritin_lt15','PHQ9_ge10'],desc='Screening endpoints'):
        if (ep,'0506') not in samples:continue
        tr=samples[ep,'0506']; y0=tr.y.to_numpy();w0=tr.W.to_numpy();c0=cov(tr,ep,b);z0=features(tr);fitted={}
        for name,z in z0.items():
            try:
                f=fit_classifier(c0,z,y0,w0);p0=f(c0,z);fitted[name]=(f,threshold80(y0,p0,w0))
            except Exception as e:errors.append(dict(stage='model_fit',endpoint=ep,method=name,error=repr(e)))
        for cy in ('0708','2123'):
            if (ep,cy) not in samples:continue
            q=samples[ep,cy];y=q.y.to_numpy();w=q.W.to_numpy();c=cov(q,ep,b);z=features(q);W=design_weights(q,frames[cy],args.boot,134+int(cy)); predictions={}; boot={}; values={}
            for name,(f,t) in fitted.items():
                try:
                    p=np.clip(f(c,z[name]),1e-8,1-1e-8); predictions[name]=p; mm=metrics(y,p,w,t);values[name]=mm;boot[name]=draws(y,p,W)
                    row=dict(endpoint=ep,cycle=cy,method=name,n=len(y),dim=z[name].shape[1],**mm)
                    for key,v in boot[name].items():row[key+'_lo'],row[key+'_hi'],row[key+'_valid_boot']=ci(v)
                    perf.append(row)
                    for pt in GRID:
                        v=nb_vector(y,p,pt);den=W.sum(1);dr=np.divide(W@v,den,out=np.full(len(W),np.nan),where=den>0);lo,hi,valid=ci(dr)
                        curves.append(dict(endpoint=ep,cycle=cy,method=name,threshold=pt,net_benefit=avg(v,w),lo=lo,hi=hi,valid_boot=valid))
                except Exception as e:errors.append(dict(stage='model_eval',endpoint=ep,cycle=cy,method=name,error=repr(e)))
            for pt in GRID:
                for name,p in [('Refer_all',np.ones(len(y))),('Refer_none',np.zeros(len(y)))]:
                    v=nb_vector(y,p,pt);den=W.sum(1);lo,hi,valid=ci(np.divide(W@v,den,out=np.full(len(W),np.nan),where=den>0));curves.append(dict(endpoint=ep,cycle=cy,method=name,threshold=pt,net_benefit=avg(v,w),lo=lo,hi=hi,valid_boot=valid))
            if 'HG7_full' in predictions and 'Raw7' in predictions:
                e=float(np.max(np.abs(predictions['HG7_full']-predictions['Raw7'])));gates.append(dict(endpoint=ep,cycle=cy,gate='full_rank_prediction_equivalence',max_abs_error=e,passed=e<1e-5))
            for a,co in PRIMARY+SECONDARY:
                # Use the unweighted map for native comparator comparisons.
                if co.startswith(('ProJIVE_','FAnchor_')) and a in ('HG7_shared','HG7_H_private'):a=a.replace('HG7_','HG7_unweighted_')
                primary=ep=='Ferritin_lt15' and (a,co) in PRIMARY
                row=dict(endpoint=ep,cycle=cy,HG7=a,comparator=co,primary_NB10=primary,p=np.nan,status='unavailable')
                if a in values and co in values and a in boot and co in boot:
                    row['status']='available'
                    for k,sign in [('AUC',1),('Brier',-1),('NB_10',1)]:
                        row['delta_'+k]=sign*(values[a][k]-values[co][k]);row[k+'_lo'],row[k+'_hi'],row[k+'_valid_boot']=ci(sign*(boot[a][k]-boot[co][k]))
                    if primary:
                        try:
                            v=nb_vector(y,predictions[a],PT)-nb_vector(y,predictions[co],PT)
                            if np.all(v==0):row['p']=1.
                            else:
                                beta,vc,df=b.survey_wls(np.ones((len(y),1)),v,w,q,frames[cy]);_,row['p'],_=b.wald(beta,vc,[0],df)
                        except Exception as e:errors.append(dict(stage='wald',endpoint=ep,cycle=cy,method=a,comparator=co,error=repr(e)))
                pairs.append(row)
    # Preserve all six planned tests even when a source/model failed.
    for cy in ('0708','2123'):
        for a,co in PRIMARY:
            if not any(r['primary_NB10'] and r['cycle']==cy and r['HG7']==a and r['comparator']==co for r in pairs):pairs.append(dict(endpoint='Ferritin_lt15',cycle=cy,HG7=a,comparator=co,primary_NB10=True,p=np.nan,status='unavailable'))
    pp=pd.DataFrame(pairs);pp['p_holm']=np.nan; ix=pp.primary_NB10;pp.loc[ix,'p_holm']=b.holm(pp.loc[ix,'p'].to_numpy(float))
    return {k:pd.DataFrame(v) for k,v in dict(coverage=coverage,performance=perf,decision_curves=curves,paired=pp,equivalence=gates,map_diagnostics=diag,phq_decode_audit=phq_audit).items()}

def selftest():
    cols=[f'DPQ{i:03}' for i in range(10,100,10)]
    fixture=pd.DataFrame([[5e-79]*9,[2]*9,[0]*8+[np.nan],[0]*8+[7],[0]*8+[9],[0]*8+[.1]],columns=cols)
    qq,aa=decode_phq(fixture,cols)
    assert qq.y.tolist()==[0,1] and aa['tiny_zero_cells']==9 and aa['complete_after']==2
    print('PASS: SAS tiny-zero decoding; missing, refused and invalid values excluded.')
    rng=np.random.default_rng(134);n=500;x=rng.normal(size=(n,7));c=rng.normal(size=(n,3));w=rng.uniform(.2,3,n);y=rng.binomial(1,expit(x[:,0]-.5*x[:,1]));Q=np.linalg.qr(rng.normal(size=(7,7)))[0];f=fit_classifier(c,x,y,w);g=fit_classifier(c,x@Q,y,w);p=f(c,x);r=g(c,x@Q);assert np.max(np.abs(p-r))<1e-5
    t=threshold80(y,p,w);mm=metrics(y,p,w,t);assert mm['sensitivity']>=.8-1e-12;assert abs(mm['AUC']-auc_draws(y,p,w[None,:])[0])<1e-12
    p=np.round(p,1);assert abs(roc_auc_score(y,p,sample_weight=w)-auc_draws(y,p,w[None,:])[0])<1e-12
    assert abs(avg(nb_vector(y,np.ones(n),PT),w)-(avg(y,w)-(1-avg(y,w))*PT/(1-PT)))<1e-12
    q=pd.DataFrame({'SDMVSTRA':np.repeat(np.arange(5),100),'SDMVPSU':np.tile(np.repeat([1,2],50),5),'W':w});W=design_weights(q,q[['SDMVSTRA','SDMVPSU']],199,134);assert W.shape==(199,n);assert np.isfinite(draws(y,p,W)['AUC']).all();print('PASS: weighted AUC/ties, net benefit, frozen threshold, full-rank logistic equivalence, PSU bootstrap and metric tests')

def main():
    pa=argparse.ArgumentParser(description=__doc__);pa.add_argument('--out',type=Path,default=EDA/'Results/134_clinical_utility_audit_v2');pa.add_argument('--fanchor',type=Path,default=EDA.parent/'fanchor');pa.add_argument('--boot',type=int,default=999);pa.add_argument('--fetch-missing',action='store_true');pa.add_argument('--clinical-controls-only',action='store_true');pa.add_argument('--skip-fanchor',action='store_true');pa.add_argument('--self-test',action='store_true');a=pa.parse_args()
    if a.self_test:return selftest()
    if a.boot<199:pa.error('At least 199 replicates')
    p131=next((p for p in [EDA/'131_bounded_comparator_validation.py',EDA/'131_bounded_comparator_validation_v2.py'] if p.is_file() and sha(p)=='174051d8daf80feecd2ff412646f5e6a0499b5754ed8d3b63958f361793abfe6'),None)
    paths={'123':EDA/'123_biological_specificity_and_leakage_audit.py','125':EDA/'125_adversarial_comparative_validation.py','scaffold':EDA/'Results/73_frozen_phenotype_map_input.csv'}
    if not a.clinical_controls_only:
        if p131 is None:raise SystemExit('Exact 131 v2 file required; restore it or use --clinical-controls-only.')
        paths.update({'131':p131,'132':EDA/'132_projive_convergence_audit.py'})
    for p in paths.values():
        if not p.is_file():raise SystemExit(f'Missing {p}')
    a.out=a.out.resolve();a.out.mkdir(parents=True,exist_ok=True)
    if any(a.out.iterdir()):raise SystemExit('Output directory not empty; use a new --out.')
    errors=[];tables={};completed=False
    with threadpool_limits(limits=1):
        try:
            b=load(paths['123'],'s123_134');s=load(paths['125'],'s125_134');m=load(paths['131'],'s131_134') if '131' in paths else None;pm=load(paths['132'],'s132_134') if '132' in paths else None
            d=b.load_scaffold(paths['scaffold']);tables=run(a,b,s,m,pm,d,errors);completed=True
        except Exception:errors.append(dict(stage='run',error=traceback.format_exc()))
    tables['failures']=pd.DataFrame(errors);z=a.out/'134_results.zip'
    with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as zz:
        for k,v in tables.items():zz.writestr('134_'+k+'.csv',v.to_csv(index=False))
    lines=['# Script 134 v2 — Exploratory screening utility audit','',f'Completed run: {completed}; errors: {len(errors)}.','Primary endpoint: recorded ferritin <15 µg/L, women aged 20–49; secondary: PHQ-9 >=10, complete nine-item score in adults >=20. Not confirmed diagnoses. No assay/inflammation harmonisation or independent population validation.','Train only 2005–2006; frozen 2007–2008 and 2021–2023. All models use identical eligible samples within each endpoint/cycle. Fixed ridge logistic C=1; reference feature whitening, weighted fits. Probability threshold grid 5–30% is illustrative; primary 10% net-benefit comparisons (six Holm-adjusted survey Wald tests) not a clinically endorsed threshold. Classification operating point chosen in training to achieve at least 80% weighted sensitivity. Paired bootstrap CIs conditional on fitted models; no test-based selection.','Decision is hypothetical referral for confirmatory assessment, not treatment. Direct PHQ-9 screening may be simpler than blood-based prediction. All previously examined NHANES cycles; no CHARLS.','']
    if 'phq_decode_audit' in tables and not tables['phq_decode_audit'].empty:
        audit=tables['phq_decode_audit']; cols=['cycle','merged_n','exact_valid_before','tiny_zero_cells','complete_after','missing_cells','invalid_nonmissing_cells'];lines+=['## PHQ decoding audit',audit[cols].to_string(index=False),'']
    if 'coverage' in tables:lines+=['## Coverage',tables['coverage'].to_string(index=False),'']
    if 'paired' in tables:
        p=tables['paired']; cols=[k for k in ['cycle','HG7','comparator','delta_NB_10','NB_10_lo','NB_10_hi','p_holm','status'] if k in p];lines+=['## Primary net-benefit tests (positive favours HG7)',p.loc[p.primary_NB10,cols].to_string(index=False),'']
    if 'equivalence' in tables:lines+=['## Full-rank negative control',tables['equivalence'].to_string(index=False),'']
    lines+=['Native comparators use unweighted reference maps; primary clinical controls use weighted HG7. FAnchor uses fixed 32-width/100-epoch raw-marker adaptation; ProJIVE is the 132 Python likelihood adaptation. Neither is an original-task replication. Missing fits/labels remain explicit. No demonstrated clinical utility unless discrimination, calibration, and net benefit support it, and even then prospective validation is required.']
    rp=a.out/'134_readout.md';rp.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    manifest=dict(args=vars(a),completed=completed,errors=len(errors),python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,source_hashes={str(p):sha(p) for p in [Path(__file__),*paths.values()]},output_hashes={p.name:sha(p) for p in [z,rp]},primary_family=PRIMARY,primary_threshold=PT,threshold_grid=GRID.tolist())
    (a.out/'134_manifest.json').write_text(json.dumps(manifest,indent=2,default=str),encoding='utf-8');print('\n'.join(lines));print('Output:',a.out)

if __name__=='__main__':main()
