#!/usr/bin/env python3
"""Script 17 | Coordinate correspondence, not causal identification.
Run locally beside Scripts 13, 15, 16. No participant records exported.
Matched-panel LOPO CCA/PCA alignment, marker fingerprints and independent
CRP association checks where local source files permit. Provisional assays,
candidate weights and case-bootstrap uncertainty; not survey inference.
"""
from __future__ import annotations
import argparse, importlib.util, itertools, json, hashlib
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd

MODES=('unweighted','age_sex_candidate_weighted')
GAP=.05  # exploratory warning threshold, not an identifiability test
MIN_N=100

def module(path):
    s=importlib.util.spec_from_file_location(path.stem,path); m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def readjson(p):return json.loads(p.read_text(encoding='utf-8-sig'))

def basis(c,panel,h):
    if panel=='G3':
        ev,u=h.eigen(c);return ev,{'PC':u}
    r=min(2,3,len(c)-3);rho,g,_=h.fit_cca(c,3,r);return rho,{k:v for k,v in g.items() if v.shape[1]}

def normal(a,m):
    b=m@a; n=np.linalg.norm(b,axis=0)
    if np.any(n<=1e-12):raise ValueError('zero coefficient norm')
    return b/n

def dot(a,b,m):return np.clip(normal(a,m).T@normal(b,m),-1,1)

def match(a,b,m):
    q=dot(a,b,m); n=q.shape[0]
    perm=max(itertools.permutations(range(n)),key=lambda j:sum(abs(q[i,k]) for i,k in enumerate(j)))
    signs=np.array([1. if q[i,k]>=0 else -1. for i,k in enumerate(perm)])
    return np.array(perm),signs

def aligned(ref,tar,m):
    out={}; indexes={}; signs={}
    if 'shared' in ref:
        # A canonical pair must be matched as a pair: one permutation and sign
        # for BOTH sum and difference. Independent sign flips obscure semantics.
        qs=dot(ref['shared'],tar['shared'],m);qd=dot(ref['discordant'],tar['discordant'],m);q=qs+qd;n=len(q)
        perm=np.array(max(itertools.permutations(range(n)),key=lambda j:sum(abs(q[i,k]) for i,k in enumerate(j))))
        sg=np.where(q[np.arange(n),perm]>=0,1.,-1.)
        for k in ('shared','discordant'):
            out[k]=tar[k][:,perm]*sg;indexes[k]=perm;signs[k]=sg
    for k in ref:
        if k in out:continue
        perm,sg=match(ref[k],tar[k],m);out[k]=tar[k][:,perm]*sg;indexes[k]=perm;signs[k]=sg
    return out,indexes,signs

def corr_fingerprint(c,a):
    return (c@a)/np.sqrt(np.outer(np.diag(c),np.diag(a.T@c@a)))

def gap_at(ev,i,relative=False):
    if len(ev)==1:return float(ev[0]) if not relative else np.inf
    gaps=[abs(ev[i]-ev[j]) for j in (i-1,i+1) if 0<=j<len(ev)]
    if not relative:gaps.append(abs(ev[i]))
    return min(gaps)/(max(abs(ev[0]),1e-12) if relative else 1.)

def compare(panel,refc,tc,h,sd,tag):
    re,rg=basis(refc,panel,h);te,tg=basis(tc,panel,h);metric=h.sqrtcov(refc)
    ag,idx,sg=aligned(rg,tg,metric);rows=[];profiles=[];groups=[]
    for k,a in rg.items():
        b=ag[k];sim,angle=h.similarity(a,b,metric)
        # Group comparison permits arbitrary rotations; individual match does not.
        groups.append({**tag,'group':k,'rank':a.shape[1],'subspace_similarity':sim,'largest_angle_deg':angle,'random_expected_similarity':a.shape[1]/len(sd)})
        fa=corr_fingerprint(refc,a);ff=corr_fingerprint(tc,a);fn=corr_fingerprint(tc,b)
        cs=dot(a,b,metric).diagonal();ct=dot(a,b,h.sqrtcov(tc)).diagonal()
        for j in range(a.shape[1]):
            l=int(idx[k][j]);paired=k in ('shared','discordant');pc=k=='PC'
            # Private null-space axes can rotate freely even with large selected-pair gaps.
            if paired or pc:
                gr=gap_at(re,j,pc);gt=gap_at(te,l,pc);warn=min(gr,gt)<GAP
            else:
                r=rg['shared'].shape[1];gr=float(re[r-1]-(re[r] if r<len(re) else 0));gt=float(te[r-1]-(te[r] if r<len(te) else 0));warn=a.shape[1]>1 or min(gr,gt)<GAP
            rows.append({**tag,'group':k,'coordinate':j+1,'native_index':l+1,'sign':int(sg[k][j]),'reference_metric_cosine':cs[j],'target_score_correlation':ct[j],
              'fingerprint_rmse_reference_vs_frozen':np.sqrt(np.mean((fa[:,j]-ff[:,j])**2)),
              'fingerprint_rmse_reference_vs_aligned_native':np.sqrt(np.mean((fa[:,j]-fn[:,j])**2)),
              'reference_gap':gr,'target_gap':gt,'axis_nonunique_or_small_gap':bool(warn),
              'reference_rho_or_eigenvalue':re[j] if paired or pc else np.nan,'target_rho_or_eigenvalue':te[l] if paired or pc else np.nan})
            for i,marker in enumerate(h.PANELS[panel]):
                # Derivative is with respect to model input: log insulin, not raw insulin.
                profiles.append({**tag,'group':k,'coordinate':j+1,'marker':marker,'reference_loading':a[i,j], 'aligned_native_loading':b[i,j],
                  'reference_derivative_model_units':a[i,j]/sd[i],'native_derivative_model_units':b[i,j]/sd[i],
                  'reference_marker_correlation':fa[i,j],'target_frozen_marker_correlation':ff[i,j],'target_native_marker_correlation':fn[i,j]})
    return rows,profiles,groups

def prepare(s,data,panel,scenario,mode):
    result={};frames={}
    for key,d in data.items():
        markers=s.PANELS[panel]
        if not set(markers)<=set(d):continue
        d=d.copy()
        if scenario=='alternative_HbA1c':
            if key[0]=='KNHANES' and int(key[1])>=2022:d['HbA1c']=1.034*d.HbA1c-.0448
            if key[0]=='MIDJA':
                if 'adjusted' not in d:raise ValueError(f'{key}: adjusted HbA1c missing')
                d['HbA1c']=d.adjusted
        mask=d.age.between(40,74)&d.sex.isin([1,2])&np.isfinite(d[markers].to_numpy(float)).all(1)
        for k in markers:
            if k!='logInsulin':mask &= d[k].gt(0)
        frame=d.loc[mask].reset_index(drop=True); a=s.cohort(d,markers,mode)
        if a is None:raise ValueError(f'{key}: insufficient support')
        if len(frame)!=len(a[0]) or not np.allclose(frame[markers],a[0]):raise RuntimeError('cohort alignment mismatch')
        result[key]=a;frames[key]=frame
    return result,frames

def refs(s,mom,hold=None):
    keys=s.train_keys(mom,hold);raw=s.mean_cov(keys,mom);sd=np.sqrt(np.diag(raw))
    if np.any(sd<=1e-10):raise ValueError('invalid training scale')
    return raw/np.outer(sd,sd),sd

def bootstrap(s,h,panel,prepared,hold,key,reference_axes,rep,rng,standard):
    # Match each replicate's training axes back to the point training axes.
    # This avoids arbitrary bootstrap sign flips and explicitly retains pair matching.
    reference_c,reference_sd,point_groups=reference_axes
    point_metric=h.sqrtcov(reference_c); accum={};fails=0
    for _ in range(rep):
        try:
            keys=set(s.train_keys(prepared,hold))|{key}
            mom={k:s.moment(prepared[k],rng,standard) for k in sorted(keys)}
            rc,sd=refs(s,mom,hold);tc=mom[key][1]/np.outer(sd,sd)
            _,rg=basis(rc,panel,h);_,tg=basis(tc,panel,h)
            # Compare coefficients in POINT standardized units, not replicate units.
            ratio=reference_sd/sd
            rg={k:v*ratio[:,None] for k,v in rg.items()};tg={k:v*ratio[:,None] for k,v in tg.items()}
            rg,_,_=aligned(point_groups,rg,point_metric)
            tg,_,_=aligned(rg,tg,point_metric)
            for k in rg:
                val=dot(rg[k],tg[k],point_metric).diagonal()
                stability=dot(point_groups[k],rg[k],point_metric).diagonal()
                for j,x in enumerate(val):accum.setdefault((k,j+1),[]).append((x,stability[j]))
        except (ValueError,RuntimeError,np.linalg.LinAlgError,FloatingPointError):fails+=1
    return accum,fails

def weighted_fit(y,x,w):
    # Full-rank only, no regularization. Age/sex adjustment, descriptive WLS.
    sw=np.sqrt(w);a=x*sw[:,None];b=y*sw
    if np.linalg.matrix_rank(a)!=a.shape[1]:raise ValueError('rank deficient anchor model')
    beta=np.linalg.lstsq(a,b,rcond=None)[0];err=float(np.sum(w*(y-x@beta)**2));return beta,err

def anchors(panel,frame,a,refc,sd,h,tag):
    if 'CRP' not in frame:return [],'CRP source unavailable'
    valid=frame.CRP.gt(0)&np.isfinite(frame.CRP);n=int(valid.sum())
    if n<MIN_N:return [],'insufficient positive CRP records'
    x=a[0][valid.to_numpy()]/sd;y=np.log(frame.loc[valid,'CRP'].to_numpy(float));w=a[1][valid.to_numpy()].copy();w/=w.sum()
    # Re-standardise weights within complete anchor subset in standardized mode.
    if tag['mode']!='unweighted':
        c=a[2][valid.to_numpy()]
        for j in range(6):
            ix=c==j
            if ix.sum()<10:return [],'anchor age-sex support insufficient'
            w[ix]/=6*w[ix].sum()
    d=frame.loc[valid];age=(d.age.to_numpy(float)-57)/10;sex=(d.sex.to_numpy()==2).astype(float)
    cov=np.column_stack([np.ones(n),age,sex]);_,g=basis(refc,panel,h);z=np.column_stack(list(g.values()));scores=x@z
    # Reference map fitted on all eligible physiological observations, not CRP.
    # Columns already in reference score units (CCA) or reference PC units;
    # explicitly scale each by the reference SD to compare slopes within panel.
    scores/=np.sqrt(np.diag(z.T@refc@z))
    design=np.column_stack([cov,scores]);b,full=weighted_fit(y,design,w);_,base=weighted_fit(y,cov,w);rows=[];j=0
    for name,v in g.items():
        inds=np.arange(j,j+v.shape[1]);keep=np.ones(design.shape[1],bool);keep[3+inds]=False
        _,reduced=weighted_fit(y,design[:,keep],w)
        for k in inds:
            rows.append({**tag,'anchor':'log_CRP_mg_L','n':n,'group':name,'coordinate':int(k-j+1),'beta_per_reference_score_SD':b[3+k],'group_partial_R2':1-full/reduced if reduced>0 else np.nan,'all_coordinates_partial_R2':1-full/base if base>0 else np.nan,'interpretation':'descriptive age-sex adjusted; not causal; no assay equivalence'})
        j+=v.shape[1]
    return rows,'ok'

def add_kn_crp(rec,source,helper,reader,h,d):
    # Re-read same verified SAV, replicate Script 15 selection and assert all
    # shared physiological values match exactly before attaching by row order.
    with helper.local_sav(source/rec['file'],rec['member'] or None) as p:
        if h.sha(p)!=rec['sha256']:raise ValueError('KNHANES source hash mismatch')
        _,meta=reader.read_sav(str(p),metadataonly=True);lookup={x.casefold():x for x in meta.column_names}
        if 'he_hscrp' not in lookup:return d,'CRP not present'
        mapping={k:lookup[v.casefold()] for k,v in h.KN.items() if v.casefold() in lookup};mapping['CRP']=lookup['he_hscrp']
        raw,_=reader.read_sav(str(p),usecols=list(mapping.values()),user_missing=False,apply_value_formats=False,disable_datetime_conversion=True)
    a=pd.DataFrame({k:h.numeric(raw[v]) for k,v in mapping.items()});mask=a.age.between(20,120)&a.sex.isin([1,2])&a.fasting.between(8,72)&~a.pregnancy.eq(1)&a.weight.gt(0)
    a=a.loc[mask].reset_index(drop=True)
    keys=['Hb','RBC','MCV','HbA1c','FPG','age','sex','weight']
    if len(a)!=len(d) or not np.allclose(a[keys],d[keys],equal_nan=True):raise ValueError('KNHANES CRP row alignment failed')
    d=d.copy();d['CRP']=a.CRP.where(a.CRP.gt(0));return d,'HE_hsCRP; positive numeric observations only'

def add_nh_crp(root,path,nh,h):
    # Match locally available official XPT files used by Script 123; no downloads.
    # Restore keys from original scaffold and verify exact row order against h.read_nhanes.
    src=pd.read_csv(path,usecols=['SEQN','CYCLE',*h.NH.values()],dtype={'CYCLE':str},low_memory=False).rename(columns={v:k for k,v in h.NH.items()})
    src.CYCLE=src.CYCLE.str.strip().str.replace(r'\.0$','',regex=True).str.zfill(4)
    for k in h.NH:src[k]=h.numeric(src[k])
    src=src[src.eligible.eq(1)&src.age.between(20,120)&src.sex.isin([1,2])&src.weight.gt(1e-12)].copy()
    evidence=[];lookup={}
    for cyc,folder,filename,var,mul in [('0506','NHANES','CRP_D','LBXCRP',10),('0708','NHANES','CRP_E','LBXCRP',10),('2123','NHANES_Transfer','HSCRP_L','LBXHSCRP',1)]:
        candidates=[root/'Data'/folder/cyc/(filename+ext) for ext in ('.XPT','.xpt')];p=next((p for p in candidates if p.is_file()),None)
        if p is None:evidence.append(dict(cycle=cyc,status='local CRP XPT missing'));continue
        try:
            t=pd.read_sas(p,format='xport',encoding='utf-8')[['SEQN',var]]
            if t.SEQN.isna().any() or t.SEQN.duplicated().any():raise ValueError('nonunique assay IDs')
            lookup[cyc]=t.set_index('SEQN')[var]*mul;evidence.append(dict(cycle=cyc,status='ok',file=p.name,sha256=h.sha(p),conversion=mul))
        except Exception as e:evidence.append(dict(cycle=cyc,status='error',error=str(e)))
    for period,d in nh.items():
        a=src[src.CYCLE.isin(h.CYCLES[period])].reset_index(drop=True)
        if len(a)!=len(d) or not np.allclose(a[list(h.NH)],d[list(h.NH)],equal_nan=True):raise ValueError('NHANES row alignment failed')
        if a.duplicated(['CYCLE','SEQN']).any():raise ValueError('duplicate NHANES participant keys')
        vals=np.full(len(a),np.nan)
        for cyc,series in lookup.items():
            mask=a.CYCLE.eq(cyc);vals[mask]=a.loc[mask,'SEQN'].map(series).to_numpy(float)
        if np.isfinite(vals).any():nh[period]=d.assign(CRP=vals)
    return evidence

def selftest(h,s):
    rng=np.random.default_rng(17)
    for panel,markers in h.PANELS.items():
        d=len(markers);x=rng.normal(size=(800,d));x[:,-1]+=.5*x[:,0];c=np.cov(x,rowvar=False);sd=np.ones(d)
        rows,_,groups=compare(panel,c,c,h,sd,{})
        assert all(abs(r['reference_metric_cosine']-1)<1e-8 for r in rows)
        assert all(abs(r['subspace_similarity']-1)<1e-8 for r in groups)
        _,g=basis(c,panel,h);t={k:v[:,::-1]*-1 for k,v in g.items()};a,_,_=aligned(g,t,h.sqrtcov(c))
        assert all(np.allclose(a[k],v) for k,v in g.items())
        frame=pd.DataFrame(x,columns=markers);frame['age']=rng.integers(40,75,len(x));frame['sex']=rng.integers(1,3,len(x));frame['CRP']=np.exp(.3*x[:,0]+rng.normal(size=len(x)));w=np.ones(len(x))/len(x)
        ar,status=anchors(panel,frame,(x,w,s.cells(frame)),c,sd,h,{'mode':'unweighted'});assert status=='ok' and len(ar)==d
        # Full rank fitted values must be invariant to the full coordinate map.
        assert np.isclose(ar[0]['all_coordinates_partial_R2'],1-weighted_fit(np.log(frame.CRP),np.column_stack([np.ones(len(x)),(frame.age-57)/10,frame.sex.eq(2),x]),w)[1]/weighted_fit(np.log(frame.CRP),np.column_stack([np.ones(len(x)),(frame.age-57)/10,frame.sex.eq(2)]),w)[1])
        prep={('A','1'):(x,w,s.cells(frame)),('B','1'):(x,w,s.cells(frame))};vals,fail=bootstrap(s,h,panel,prep,'B',('B','1'),(c,sd,g),3,rng,False);assert fail==0 and len(vals)==d
    print('PASS: all four panels; identity, coupled sign/permutation, anchor fit invariance, bootstrap.')

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parent.parent);ap.add_argument('--midus-source',type=Path);ap.add_argument('--knhanes-source',type=Path);ap.add_argument('--nhanes',type=Path);ap.add_argument('--out',type=Path);ap.add_argument('--bootstrap',type=int,default=199);ap.add_argument('--self-test',action='store_true');args=ap.parse_args()
    root=args.root.resolve();base=root/'External_Validation';rbase=base/'Results';s=module(Path(__file__).with_name('16_cross_population_consensus.py'));h=module(Path(__file__).with_name('15_cross_population_pca_cca.py'))
    if args.self_test:selftest(h,s);return 0
    if args.bootstrap<0:ap.error('bootstrap must be nonnegative')
    import pyreadstat
    out=(args.out or rbase/'17_coordinate_semantic_correspondence').resolve()
    if out.exists() and any(out.iterdir()):ap.error('Output not empty; choose --out to preserve archive')
    p13=rbase/'13_knhanes_compatibility'/'13_manifest.json';p14=rbase/'14_measurement_harmonisation'/'14_manifest.json';p15=rbase/'15_cross_population_pca_cca'/'15_manifest.json';p16=rbase/'16_cross_population_consensus'/'16_manifest.json'
    a13,a15,a16=map(readjson,(p13,p15,p16));nhpath=args.nhanes or root/'EDA'/'Results'/'73_frozen_phenotype_map_input.csv'
    for k,p in [('script13_manifest',p13),('script14_manifest',p14),('nhanes_scaffold',nhpath),('script',Path(h.__file__))]:
        if a15['source_hashes'][k]!=h.sha(p):ap.error(f'Script 15 provenance mismatch: {p}')
    if a16['source_hashes']['script15_manifest']!=h.sha(p15) or a16['source_hashes']['script16']!=h.sha(Path(s.__file__)):ap.error('Script 16 provenance mismatch')
    if a16['errors']:ap.error('Script 16 incomplete')
    data={};errors=[];coverage=[];source_evidence=[];nh=h.read_nhanes(nhpath)
    try:source_evidence.extend(add_nh_crp(root,nhpath,nh,h))
    except Exception as e:coverage.append(dict(dataset='NHANES',status='CRP unavailable',reason=str(e)))
    data.update({('NHANES',k):v for k,v in nh.items()});helper=h.import13(Path(__file__).with_name('13_knhanes_compatibility_audit.py'));source=args.knhanes_source or Path(a13['source'])
    for y in range(2019,2025):
        print('Reading KNHANES',y,flush=True);rec=[r for r in a13['files'] if r['year']==y and r['role']=='ALL' and r['status']=='aggregate_ok']
        if len(rec)!=1:raise RuntimeError(f'{y}: expected one audited ALL source')
        d,_,_=h.read_kn(rec[0],source,helper,pyreadstat)
        try:d,status=add_kn_crp(rec[0],source,helper,pyreadstat,h,d)
        except Exception as e:status=f'CRP unavailable: {e}'
        data['KNHANES',str(y)]=d;coverage.append(dict(dataset='KNHANES',period=y,status=status))
    for k in s.SPECS:
        print('Reading',*k,flush=True);d,ev=s.read_mid(args.midus_source or root/'data'/'MIDUS'/'raw',k,pyreadstat,h)
        prior=[x for x in a16['midus_midja_sources'] if (x['dataset'],x['period'])==k]
        if len(prior)!=1 or ev['sha256']!=prior[0]['sha256']:raise RuntimeError(f'{k}: source changed since Script 16')
        data[k]=d;source_evidence.append(ev);coverage.append(dict(dataset=k[0],period=k[1],status='no harmonised CRP field audited; geometry only'))
    out.mkdir(parents=True,exist_ok=True);rows=[];profiles=[];groups=[];intervals=[];anchor=[];flow=[];rng=np.random.default_rng(17)
    for scenario in ('recorded','alternative_HbA1c'):
        for panel in s.PANELS:
            if scenario!='recorded' and panel not in ('HG4','HG5'):continue
            for mode in MODES:
                tags=dict(panel=panel,scenario=scenario,mode=mode);print('Aligning',panel,scenario,mode,flush=True)
                try:
                    prep,frames=prepare(s,data,panel,scenario,mode);mom={k:s.moment(a) for k,a in prep.items()};expected={'NHANES','KNHANES'}|({'MIDJA'} if panel=='HG4' else {'MIDUS'} if panel=='G3' else set())
                    if {k[0] for k in s.train_keys(prep)}!=expected:raise ValueError('required population missing')
                    # Reproduce Script16 sample counts before comparing directions.
                    old=pd.read_csv(rbase/'16_cross_population_consensus'/'16_sample_flow.csv',encoding='utf-8-sig');old=old[(old.panel==panel)&(old.scenario==scenario)&(old['mode']==mode)]
                    for k,a in prep.items():
                        n=old[(old.dataset==k[0])&(old.period.astype(str)==k[1])].n
                        if len(n)!=1 or int(n.iloc[0])!=len(a[0]):raise ValueError(f'{k}: Script16 sample mismatch')
                        flow.append({**tags,'dataset':k[0],'period':k[1],'n':len(a[0])})
                    rc0,sd0=refs(s,mom)
                    for k,a in prep.items():
                        tag={**tags,'dataset':k[0],'period':k[1]}
                        try:ar,status=anchors(panel,frames[k],a,rc0,sd0,h,tag);anchor.extend(ar);coverage.append({**tag,'status':status})
                        except Exception as e:coverage.append({**tag,'status':'anchor fit failed','reason':str(e)})
                        rc,sd=refs(s,mom,k[0]);tc=mom[k][1]/np.outer(sd,sd)
                        rr,pp,gg=compare(panel,rc,tc,h,sd,{**tag,'held_out_population':k[0]});rows.extend(rr);profiles.extend(pp);groups.extend(gg)
                        if args.bootstrap and scenario=='recorded' and mode=='age_sex_candidate_weighted':
                            _,point=basis(rc,panel,h);v,fails=bootstrap(s,h,panel,prep,k[0],k,(rc,sd,point),args.bootstrap,rng,True)
                            for r in rr:
                                arr=np.asarray(v.get((r['group'],r['coordinate']),[]));lo=hi=stable=np.nan
                                if len(arr)>=max(20,.9*args.bootstrap):lo,hi=np.quantile(arr[:,0],[.025,.975]);stable=np.quantile(arr[:,1],.025)
                                intervals.append({**r,'lower':lo,'upper':hi,'training_axis_stability_lower':stable,'valid_replicates':len(arr),'failed_replicates':fails})
                except Exception as e:errors.append({**tags,'error':str(e)})
    for name,vals in [('coordinates',rows),('fingerprints',profiles),('groups',groups),('bootstrap',intervals),('crp_associations',anchor),('anchor_coverage',coverage),('sample_flow',flow),('failures',errors)]:pd.DataFrame(vals or [{'status':'no_rows'}]).to_csv(out/f'17_{name}.csv',index=False,encoding='utf-8-sig')
    manifest=dict(script=Path(__file__).name,created_utc=datetime.now(timezone.utc).isoformat(),source_hashes={'script16_manifest':h.sha(p16),'script':h.sha(Path(__file__))},source_evidence=source_evidence,bootstrap=args.bootstrap,axis_gap_warning=GAP,errors=len(errors),analysis_confirmatory=False,notes=['LOPO uses same within-period covariance consensus and age 40–74 as Script 16; matching uses target physiology (not outcomes); a fitted alignment, not a blind prediction.','G3 PCA only. No common four-dataset panel. Shared and discordant coordinates matched with common pair sign/permutation; private axes with dimension>1 are not individually identified.','Jacobians are coefficients in model-input units, including log insulin; Hessian of linear map is zero. Marker fingerprints are internal measurement correlations, not independent biological validation.','CRP uses one common all-training-population basis per panel/scenario/mode, not LOPO axes; MIDJA Wave 2 excluded from training. Only NHANES/KNHANES CRP tested where available; age-sex adjustment, descriptive WLS, no assay or selection equivalence. No phenotype supervision or causal identification.','Bootstrap refits training and held-out moments, matches replicate axes back to point basis, percentile intervals conditional on candidate harmonisation; stratified participant resampling not PSU design inference. Axis thresholds exploratory. No raw rows or IDs saved.'])
    (out/'17_manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    lines=['# Script 17 — Coordinate semantic correspondence','','Exploratory correspondence of matched statistical axes, not identified biological sources.','', '| Panel | Dataset | Cohort | Group | Minimum signed matched cosine | Mean native fingerprint RMSE | Axis warning |','|---|---|---|---|---:|---:|---|']
    r=pd.DataFrame(rows)
    if len(r):
        r=r[(r.scenario=='recorded')&(r['mode']=='age_sex_candidate_weighted')]
        for key,g in r.groupby(['panel','dataset','period','group'],sort=True):lines.append('| '+' | '.join(key)+f" | {g.reference_metric_cosine.min():.4f} | {g.fingerprint_rmse_reference_vs_aligned_native.mean():.4f} | {'yes' if g.axis_nonunique_or_small_gap.any() else 'no'} |")
    lines+=['',f'- Coordinate rows: {len(rows)}',f'- Group rows: {len(groups)}',f'- Bootstrap interval rows: {len(intervals)}',f'- CRP association rows: {len(anchor)}',f'- Core analysis failures: {len(errors)}','- Check 17_anchor_coverage.csv for unavailable or failed anchor tests.','- No causal or universal physiological interpretation established.']
    (out/'17_readout.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');print('\n'.join(lines));print('Results:',out);return int(bool(errors))

if __name__=='__main__':raise SystemExit(main())
