#!/usr/bin/env python3
"""Script 20: exploratory clinical correspondence in frozen matched-panel coordinates.
Local source access only. No raw participant records, scores, predictions, or IDs exported.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, re, zipfile
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd

OUTCOMES=('PHQ9','CESD','log_CRP')
MID_Y={('MIDUS','Core M2'):'B4QCESD',('MIDUS','Refresher MR1'):'RA4QCESD',('MIDJA','Wave 1'):'J2QCESD',('MIDJA','Wave 2'):'K2QCESD'}
TABLES=('coverage','associations','group_associations','local_cv','PHQ_transfer','reference_map','failures')
MIN_N=100

def load(p):
    spec=importlib.util.spec_from_file_location(p.stem,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def normalized(w,c,standard):
    w=np.array(w,float,copy=True)
    if standard:
        for j in range(6):
            ix=c==j
            if not ix.any() or w[ix].sum()<=0:raise ValueError('age-sex support missing')
            w[ix]/=6*w[ix].sum()
    return w/w.sum()

def attach_nh(root,path,nh,h,v):
    evidence=v.add_nh_crp(root,path,nh,h)
    cols=pd.read_csv(path,nrows=0).columns
    extra=['PHQ9_TOTAL'] if 'PHQ9_TOTAL' in cols else []
    src=pd.read_csv(path,usecols=['SEQN','CYCLE',*h.NH.values(),*extra],dtype={'CYCLE':str},low_memory=False).rename(columns={val:k for k,val in h.NH.items()})
    src.CYCLE=src.CYCLE.str.strip().str.replace(r'\.0$','',regex=True).str.zfill(4)
    for k in h.NH:src[k]=h.numeric(src[k])
    src=src[src.eligible.eq(1)&src.age.between(20,120)&src.sex.isin([1,2])&src.weight.gt(1e-12)].copy()
    if src.duplicated(['CYCLE','SEQN']).any():raise ValueError('duplicate NHANES participant keys')
    if extra:
        y=h.numeric(src.PHQ9_TOTAL);src['PHQ9']=y.where(y.between(0,27)&y.eq(np.floor(y)))
        evidence.append(dict(dataset='NHANES',outcome='PHQ9',source='archived PHQ9_TOTAL',sha256=h.sha(path)))
    else:
        src['PHQ9']=np.nan
        for cyc,suffix in zip(('0506','0708','0910','1112','1314','1516','1718','2123'),'DEFGHIJL'):
            folder='NHANES_Transfer' if cyc=='2123' else 'NHANES'
            p=next((p for p in (root/'Data'/folder/cyc/f'DPQ_{suffix}.XPT',root/'Data'/folder/cyc/f'DPQ_{suffix}.xpt') if p.is_file()),None)
            if p is None:evidence.append(dict(dataset='NHANES',cycle=cyc,outcome='PHQ9',status='DPQ XPT not found'));continue
            items=[f'DPQ{i:03d}' for i in range(10,100,10)];t=pd.read_sas(p,format='xport',encoding='utf-8')
            if not set(['SEQN',*items])<=set(t) or t.SEQN.isna().any() or t.SEQN.duplicated().any():raise ValueError(f'{cyc}: invalid DPQ source')
            a=t[items].apply(h.numeric);valid=a.isin([0,1,2,3]).all(1);y=a.sum(1).where(valid);lookup=pd.Series(y.to_numpy(),index=t.SEQN)
            mask=src.CYCLE.eq(cyc);src.loc[mask,'PHQ9']=src.loc[mask,'SEQN'].map(lookup)
            evidence.append(dict(dataset='NHANES',cycle=cyc,outcome='PHQ9',file=p.name,sha256=h.sha(p)))
    for period,d in nh.items():
        a=src[src.CYCLE.isin(h.CYCLES[period])].reset_index(drop=True)
        if len(a)!=len(d) or not np.allclose(a[list(h.NH)],d[list(h.NH)],equal_nan=True):raise ValueError('NHANES row alignment failed')
        nh[period]=d.assign(PHQ9=a.PHQ9.to_numpy())
    return evidence

def attach_kn(rec,source,helper,reader,h,d):
    # Read same hashed file and reproduce eligibility before attaching outcomes.
    with helper.local_sav(source/rec['file'],rec['member'] or None) as p:
        if h.sha(p)!=rec['sha256']:raise RuntimeError('KNHANES SAV changed')
        _,meta=reader.read_sav(str(p),metadataonly=True);lookup={x.casefold():x for x in meta.column_names}
        fields={k:lookup[val.casefold()] for k,val in h.KN.items() if val.casefold() in lookup}
        items=[f'bp_phq_{i}' for i in range(1,10)]
        if all(k in lookup for k in items):fields.update({k:lookup[k] for k in items})
        if 'he_hscrp' in lookup:fields['CRP']=lookup['he_hscrp']
        raw,_=reader.read_sav(str(p),usecols=list(fields.values()),user_missing=False,apply_value_formats=False,disable_datetime_conversion=True)
    a=pd.DataFrame({k:h.numeric(raw[val]) for k,val in fields.items()});mask=a.age.between(20,120)&a.sex.isin([1,2])&a.fasting.between(8,72)&~a.pregnancy.eq(1)&a.weight.gt(0)
    a=a.loc[mask].reset_index(drop=True);check=['Hb','RBC','MCV','HbA1c','FPG','age','sex','weight']
    if len(a)!=len(d) or not np.allclose(a[check],d[check],equal_nan=True):raise ValueError('KNHANES outcome row alignment failed')
    d=d.copy()
    if all(k in a for k in items):d['PHQ9']=a[items].sum(1).where(a[items].isin([0,1,2,3]).all(1))
    if 'CRP' in a:d['CRP']=a.CRP.where(a.CRP.gt(0))
    return d,dict(dataset='KNHANES',period=str(rec['year']),file=rec['file'],sha256=rec['sha256'],outcome_fields={k:val for k,val in fields.items() if k in items or k=='CRP'})

def attach_mid(rawroot,k,d,ev,s,h,reader):
    # Source hash checked before and after the phenotype read; same SAV row order.
    path=next(p for p in rawroot.rglob('*') if p.is_file() and p.name==ev['file'])
    if h.sha(path)!=ev['sha256']:raise RuntimeError('MIDUS/MIDJA source changed')
    _,meta=reader.read_sav(str(path),metadataonly=True);lookup={x.upper():x for x in meta.column_names}
    field=MID_Y[k];age=ev['fields']['age'];sex=ev['fields']['sex']
    if field.upper() not in lookup:return d,{**ev,'CESD_status':'field absent'}
    names=[field,age,sex];t,_=reader.read_sav(str(path),usecols=[lookup[x.upper()] for x in names],user_missing=False,apply_value_formats=False)
    if len(t)!=len(d) or not np.allclose(np.column_stack([h.numeric(t[lookup[x.upper()]]) for x in (age,sex)]),d[['age','sex']],equal_nan=True):raise ValueError('MIDUS/MIDJA row alignment failed')
    y=h.numeric(t[lookup[field.upper()]])
    return d.assign(CESD=y.where(y.between(0,60)).to_numpy()),{**ev,'CESD_field':field,'CESD_label':meta.column_names_to_labels.get(lookup[field.upper()])}

def clinical(frame,a,outcome,mu,A,standard):
    field='CRP' if outcome=='log_CRP' else outcome
    if field not in frame:return None,'source unavailable'
    y=frame[field].to_numpy(float);valid=np.isfinite(y)
    if outcome=='log_CRP':valid &= y>0
    else:valid &= (y>=0)&(y<=(27 if outcome=='PHQ9' else 60))
    n=int(valid.sum());c=a[2][valid];w=a[1][valid]
    if n<MIN_N:return None,'insufficient complete outcomes'
    if standard and min(np.bincount(c,minlength=6))<10:return None,'insufficient outcome age-sex support'
    w=normalized(w,c,standard);y=y[valid];y=np.log(y) if outcome=='log_CRP' else y
    if w@(y-w@y)**2<1e-12:return None,'zero outcome variance'
    x=a[0][valid];cov=np.column_stack([np.ones(n),(frame.age.to_numpy(float)[valid]-57)/10,(frame.sex.to_numpy()[valid]==2).astype(float)])
    return dict(x=x,z=(x-mu)@A,cov=cov,y=y,w=w,c=c),'ok'

def design(d,cols):return np.column_stack([d['cov'],d['z'][:,cols]])

def fit(X,y,w):
    a=X*np.sqrt(w)[:,None];b=y*np.sqrt(w);beta,_,rank,_=np.linalg.lstsq(a,b,rcond=None)
    if rank!=X.shape[1]:raise ValueError('rank-deficient clinical model')
    return beta

def loss(X,y,w,b):return float(w@((y-X@b)**2))

def stats(d,labels,w):
    y=d['y'];ys=np.sqrt(w@(y-w@y)**2);X=design(d,list(range(len(labels))));beta=fit(X,y,w);full=loss(X,y,w,beta);base=loss(d['cov'],y,w,fit(d['cov'],y,w));groups={}
    for g in dict.fromkeys(k[0] for k in labels):
        ix=[i for i,k in enumerate(labels) if k[0]==g];rest=[i for i in range(len(labels)) if i not in ix];R=design(d,rest);red=loss(R,y,w,fit(R,y,w));O=design(d,ix);only=loss(O,y,w,fit(O,y,w));groups[g]=(1-full/red if red>1e-15 else np.nan,1-only/base if base>1e-15 else np.nan)
    return beta[3:]/ys,groups,1-full/base if base>1e-15 else np.nan

def multweights(w,c,rng,standard):
    mult=np.zeros(len(w))
    for j in np.unique(c):
        ix=np.flatnonzero(c==j);mult[ix]=rng.multinomial(len(ix),np.full(len(ix),1/len(ix)))
    return normalized(w*mult,c,standard)

def ci(vals):return np.quantile(vals,[.025,.975],axis=0) if len(vals)>=20 else np.array([np.nan,np.nan])

def association(d,labels,tag,B,rng,standard,t):
    b,g,r2=stats(d,labels,d['w']);bs=[];gs={k:[] for k in g};allr=[];fail=0
    for _ in range(B):
        try:
            bb,gg,rr=stats(d,labels,multweights(d['w'],d['c'],rng,standard));bs.append(bb);allr.append(rr)
            for k in g:gs[k].append(gg[k])
        except (ValueError,np.linalg.LinAlgError):fail+=1
    bounds=ci(bs) if len(bs)>=20 else np.full((2,len(b)),np.nan)
    for i,(group,j) in enumerate(labels):t['associations'].append({**tag,'group':group,'coordinate':j,'beta_per_reference_Z_SD_over_target_Y_SD':b[i],'lower':bounds[0,i],'upper':bounds[1,i],'bootstrap_success':len(bs),'bootstrap_failures':fail,'n':len(d['y'])})
    for k,(part,alone) in g.items():
        cb=ci(gs[k]) if len(gs[k])>=20 else np.full((2,2),np.nan)
        t['group_associations'].append({**tag,'group':k,'conditional_partial_R2':part,'conditional_lower':cb[0,0],'conditional_upper':cb[1,0],'group_alone_partial_R2':alone,'all_Z_partial_R2':r2,'n':len(d['y']),'bootstrap_success':len(bs)})

def specs(labels):
    groups={g:[i for i,k in enumerate(labels) if k[0]==g] for g in dict.fromkeys(k[0] for k in labels)}
    return {'covariates':[], 'all_Z':list(range(len(labels))),**{'only_'+g:i for g,i in groups.items()},**{'without_'+g:[i for i in range(len(labels)) if i not in j] for g,j in groups.items()}}

def matrices(d,labels):return {**{k:design(d,i) for k,i in specs(labels).items()},'raw_markers':np.column_stack([d['cov'],d['x']])}

def cv(d,labels,tag,rng,B,standard,t):
    n=len(d['y']);f=np.zeros(n,int)
    for j in np.unique(d['c']):
        ix=rng.permutation(np.flatnonzero(d['c']==j));f[ix]=np.arange(len(ix))%5
    Xs=matrices(d,labels);pred={k:np.full(n,np.nan) for k in Xs};y=d['y'];w=d['w'];c=d['c']
    for k in range(5):
        tr=f!=k;te=~tr;wt=normalized(w[tr],c[tr],standard)
        for name,X in Xs.items():pred[name][te]=X[te]@fit(X[tr],y[tr],wt)
    gap=float(np.max(np.abs(pred['raw_markers']-pred['all_Z'])))
    if gap>1e-6*max(1,float(np.max(np.abs(y)))):raise ValueError('raw vs all-Z OLS prediction invariance failed')
    report_prediction(d,pred,tag,rng,B,standard,t['local_cv'],'5fold_outcome_CV_fixed_all_population_physiology_map',gap)

def report_prediction(d,pred,tag,rng,B,standard,rows,kind,gap):
    y=d['y'];w=d['w'];c=d['c'];den=float(w@(y-w@y)**2);errors={k:(y-v)**2 for k,v in pred.items()};base=errors['covariates']
    # Paired fixed-prediction resampling; intervals conditional on fitted models.
    bw=[multweights(w,c,rng,standard) for _ in range(B)]
    for name,e in errors.items():
        diff=base-e;gain=float(w@diff);lo,hi=ci([u@diff for u in bw]);rows.append({**tag,'evaluation':kind,'model':name,'n_test':len(y),'MSE':float(w@e),'MAE':float(w@np.sqrt(e)),'R2_target_mean':1-float(w@e)/den,'MSE_gain_vs_covariates':gain,'gain_lower':lo,'gain_upper':hi,'raw_all_Z_max_prediction_difference':gap})

def transfer(train,test,labels,tag,rng,B,standard,t):
    # Equal training period mass; no target outcome calibration or target map fit.
    W=np.concatenate([d['w']/len(train) for d in train]);y=np.concatenate([d['y'] for d in train]);ms=[matrices(d,labels) for d in train];tar=matrices(test,labels)
    pred={k:tar[k]@fit(np.concatenate([m[k] for m in ms]),y,W) for k in tar}
    gap=float(np.max(np.abs(pred['raw_markers']-pred['all_Z'])))
    if gap>1e-6*max(1,float(np.max(np.abs(test['y'])))):raise ValueError('transfer invariance failed')
    report_prediction(test,pred,{**tag,'n_training':len(y)},rng,B,standard,t['PHQ_transfer'],'held_out_dataset_PHQ9_raw_score',gap)

def analyse(data,panel,scenario,mode,h,s,v,g,B,t,rng):
    standard=mode==s.MODES[1];prep,frames=v.prepare(s,data,panel,scenario,mode);mom={k:s.moment(a) for k,a in prep.items()};ref=g.reference(mom,s.train_keys(mom),s);A,labels=g.map_reference(panel,ref,h,v);mu,_=ref
    tag0=dict(panel=panel,scenario=scenario,mode=mode);nb=B if scenario=='recorded' and standard else 0
    def record_map(mu,A,labels,reference):
        for i,m in enumerate(s.PANELS[panel]):
            for j,(grp,num) in enumerate(labels):t['reference_map'].append({**tag0,'reference':reference,'marker':m,'mean':mu[i],'group':grp,'coordinate':num,'coefficient_model_units':A[i,j]})
    record_map(mu,A,labels,'all_population')
    for k,a in prep.items():
        tag={**tag0,'dataset':k[0],'period':k[1],'reference':'all_population'}
        for outcome in OUTCOMES:
            ot={**tag,'outcome':outcome};d,status=clinical(frames[k],a,outcome,mu,A,standard);t['coverage'].append({**ot,'status':status,'n':len(d['y']) if d is not None else 'SUPPRESSED_OR_UNAVAILABLE'})
            if d is None:continue
            try:
                association(d,labels,ot,nb,rng,standard,t);cv(d,labels,ot,rng,nb,standard,t)
            except (ValueError,np.linalg.LinAlgError) as e:t['failures'].append({**ot,'error':str(e)})
    for hold in ('NHANES','KNHANES'):
        keys=s.train_keys(mom,hold);ref=g.reference(mom,keys,s);mu,_=ref;A,labels=g.map_reference(panel,ref,h,v);record_map(mu,A,labels,'LOPO_'+hold)
        train=[];names=[]
        for k in keys:
            if k[0] not in ('NHANES','KNHANES'):continue
            d,status=clinical(frames[k],prep[k],'PHQ9',mu,A,standard)
            if d is not None:train.append(d);names.append('/'.join(k))
        if not train:continue
        for k in prep:
            if k[0]!=hold:continue
            d,status=clinical(frames[k],prep[k],'PHQ9',mu,A,standard)
            if d is None:continue
            tag={**tag0,'dataset':k[0],'period':k[1],'outcome':'PHQ9','reference':'LOPO_'+hold,'training_periods':';'.join(names)}
            try:transfer(train,d,labels,tag,rng,nb,standard,t)
            except (ValueError,np.linalg.LinAlgError) as e:t['failures'].append({**tag,'error':str(e)})
    return {k:len(a[0]) for k,a in prep.items()}

def selftest(h,s,v,g):
    rng=np.random.default_rng(20)
    for panel,markers in s.PANELS.items():
        data={}
        for pop in ('NHANES','KNHANES', 'MIDUS' if panel=='G3' else 'MIDJA'):
            n=360;x=rng.normal(size=(n,len(markers)));x[:,-1]+=.3*x[:,0];d=pd.DataFrame(x+10,columns=markers);d['age']=np.tile([45,45,55,55,65,65],60);d['sex']=np.tile([1,2],180);d['weight']=1.;d['PHQ9']=np.clip(np.round(10+x[:,0]+rng.normal(size=n)),0,27);d['CESD']=d.PHQ9*2;d['CRP']=np.exp(.3*x[:,0]+rng.normal(size=n));data[pop,'1']=d
        t={k:[] for k in TABLES};analyse(data,panel,'recorded',s.MODES[1],h,s,v,g,0,t,rng);assert not t['failures'],t['failures'];assert t['associations'] and t['local_cv'] and t['PHQ_transfer'];assert max(r['raw_all_Z_max_prediction_difference'] for r in t['local_cv']+t['PHQ_transfer'])<1e-7
    print('PASS: all four synthetic panels; association, fixed-map CV, LOPO PHQ transfer, raw/Z OLS invariance.')

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for arg in ('root','nhanes','knhanes-source','midus-source','out'):ap.add_argument('--'+arg,type=Path)
    ap.add_argument('--bootstrap',type=int,default=199);ap.add_argument('--self-test',action='store_true');args=ap.parse_args();here=Path(__file__).resolve().parent;root=(args.root or here.parent).resolve();rb=root/'External_Validation'/'Results'
    names={13:'13_knhanes_compatibility',15:'15_cross_population_pca_cca',16:'16_cross_population_consensus',17:'17_coordinate_semantic_correspondence',18:'18_population_deviation_geometry',19:'19_nonlinear_physiological_geometry'};paths={i:here/(n+'.py') for i,n in names.items()};h,s,v,g=[load(paths[i]) for i in (15,16,17,18)]
    if args.self_test:selftest(h,s,v,g);return 0
    if args.bootstrap<0:ap.error('bootstrap must be nonnegative')
    import pyreadstat
    folders={**names,14:'14_measurement_harmonisation'};mp={i:rb/n/f'{i}_manifest.json' for i,n in folders.items()};m={i:v.readjson(p) for i,p in mp.items()};nhpath=args.nhanes or root/'EDA'/'Results'/'73_frozen_phenotype_map_input.csv';last=m[19]['source_hashes']
    for i,p in paths.items():
        if last[f'script{i}']!=h.sha(p):ap.error(f'Script {i} changed')
    for i,p in mp.items():
        if i!=19 and last[f'manifest{i}']!=h.sha(p):ap.error(f'Manifest {i} changed')
    if last['nhanes_scaffold']!=h.sha(nhpath) or m[19]['rows']['failures']:ap.error('NHANES scaffold changed or Script19 incomplete')
    oldarc=rb/names[19]/'19_results.zip'
    if h.sha(oldarc)!=m[19]['output_hashes']['19_results.zip']:ap.error('Script19 archive changed')
    with zipfile.ZipFile(oldarc) as z:old=pd.read_csv(z.open('sample_flow.csv'),encoding='utf-8-sig')
    out=(args.out or rb/'20_clinical_invariance').resolve()
    if out.exists() and any(out.iterdir()):ap.error('Output exists; use --out to preserve run')
    nh=h.read_nhanes(nhpath);ev=attach_nh(root,nhpath,nh,h,v);data={('NHANES',k):d for k,d in nh.items()};helper=h.import13(paths[13]);source=args.knhanes_source or Path(m[13]['source']);rawroot=args.midus_source or root/'data'/'MIDUS'/'raw'
    for year in range(2019,2025):
        print('Reading KNHANES',year,flush=True);rec=[r for r in m[13]['files'] if r['year']==year and r['role']=='ALL' and r['status']=='aggregate_ok']
        if len(rec)!=1:raise ValueError(f'{year}: audited ALL file not unique')
        d,_,_=h.read_kn(rec[0],source,helper,pyreadstat);d,e=attach_kn(rec[0],source,helper,pyreadstat,h,d);data['KNHANES',str(year)]=d;ev.append(e)
    for k in s.SPECS:
        print('Reading',*k,flush=True);d,e=s.read_mid(rawroot,k,pyreadstat,h);prior=[r for r in m[16]['midus_midja_sources'] if (r['dataset'],r['period'])==k]
        if len(prior)!=1 or prior[0]['sha256']!=e['sha256']:raise ValueError(f'{k}: audited source changed')
        d,e=attach_mid(rawroot,k,d,e,s,h,pyreadstat);data[k]=d;ev.append(e)
    t={k:[] for k in TABLES}
    for scenario in ('recorded','alternative_HbA1c'):
        for panel in s.PANELS:
            if scenario!='recorded' and panel not in ('HG4','HG5'):continue
            for mode in s.MODES:
                tag=dict(panel=panel,scenario=scenario,mode=mode);print('Testing',panel,scenario,mode,flush=True)
                try:
                    prep,_=v.prepare(s,data,panel,scenario,mode);p=old[(old.panel==panel)&(old.scenario==scenario)&(old['mode']==mode)];expected={(str(r.dataset),str(r.period)):int(r.n_calibration+r.n_test) for r in p.itertuples()}
                    if expected!={k:len(a[0]) for k,a in prep.items()}:raise ValueError('Script19 physiology sample mismatch')
                    analyse(data,panel,scenario,mode,h,s,v,g,args.bootstrap,t,np.random.default_rng(20+list(s.PANELS).index(panel)))
                except Exception as e:t['failures'].append({**tag,'error':str(e)})
    out.mkdir(parents=True,exist_ok=True);arc=out/'20_results.zip'
    with zipfile.ZipFile(arc,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for name,rows in t.items():z.writestr(name+'.csv',pd.DataFrame(rows or [{'status':'no_rows'}]).to_csv(index=False).encode('utf-8-sig'))
    notes=['Exploratory outcome associations, not biological invariance or causal validation. No common four-dataset marker panel.','PHQ-9 and CES-D are distinct instruments; never pooled or transferred between instruments. CRP uses log concentration with provisional assay equivalence.','Common all-population physiology-only map includes target physiology; local 5-fold CV holds out outcomes, not the unsupervised map. LOPO PHQ transfer excludes target dataset from scale, basis, and outcome fitting.','Age/sex adjustment only. Age 40–74, candidate weights and equal age-sex cell mass where supported; MIDUS/MIDJA selected samples. No medication, disease or assay adjustment beyond inherited sensitivity scenario.','Full Z and raw-marker OLS are algebraically equivalent; group-only/dropout performance assesses coordinate restrictions, not unique predictive superiority. Multi-axis private coordinates are not individually identified.','Bootstrap intervals are descriptive stratified case intervals, conditional on frozen maps; CV/transfer prediction intervals condition on fixed out-of-fold/frozen predictions. No survey-design adjustment, multiplicity correction, causal inference or clinical thresholds.','MIDJA wave 2 not in reference training; waves overlap participants. No cross-wave causal inference. No raw records exported.']
    lines=['# Script 20 — Clinical correspondence','','Recorded age-sex candidate-weighted results. Each instrument is separate.','', '| Panel | Dataset | Period | Outcome | n | All-Z partial R² | Largest conditional group | Local CV gain |','|---|---|---|---|---:|---:|---|---:|']
    df=pd.DataFrame(t['group_associations']);cvdf=pd.DataFrame(t['local_cv']);trdf=pd.DataFrame(t['PHQ_transfer'])
    if len(df):
        q=df[(df.scenario=='recorded')&(df['mode']==s.MODES[1])];keys=['panel','dataset','period','outcome']
        for kk,r in q.groupby(keys,sort=True):
            best=r.loc[r.conditional_partial_R2.idxmax()];match=cvdf if cvdf.empty else cvdf[(cvdf.scenario=='recorded')&(cvdf['mode']==s.MODES[1])&(cvdf.model=='all_Z')];
            for col,val in zip(keys,kk):
                if len(match):match=match[match[col]==val]
            gain=match.MSE_gain_vs_covariates.iloc[0] if len(match) else np.nan
            lines.append('| '+' | '.join(map(str,kk))+f" | {int(best.n)} | {best.all_Z_partial_R2:.5f} | {best.group} ({best.conditional_partial_R2:.5f}) | {gain:.5f} |")
    lines+=['','## Held-out dataset PHQ-9 transfer','', '| Panel | Dataset | Period | All-Z gain vs age/sex | 95% case interval |','|---|---|---|---:|---|']
    if len(trdf):
        for r in trdf[(trdf.scenario=='recorded')&(trdf['mode']==s.MODES[1])&(trdf.model=='all_Z')].itertuples():lines.append(f'| {r.panel} | {r.dataset} | {r.period} | {r.MSE_gain_vs_covariates:.5f} | [{r.gain_lower:.5f}, {r.gain_upper:.5f}] |')
    lines+=['',*[f'- {k}: {len(rows)}' for k,rows in t.items()],'',*['- '+n for n in notes]];report=out/'20_readout.md';report.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    manifest=dict(script=Path(__file__).name,created_utc=datetime.now(timezone.utc).isoformat(),versions=dict(numpy=np.__version__,pandas=pd.__version__,pyreadstat=pyreadstat.__version__),source_hashes={**{f'script{i}':h.sha(p) for i,p in paths.items()},**{f'manifest{i}':h.sha(p) for i,p in mp.items()},'script20':h.sha(Path(__file__)),'nhanes_scaffold':h.sha(nhpath),'script19_archive':h.sha(oldarc)},output_hashes={arc.name:h.sha(arc),report.name:h.sha(report)},source_evidence=ev,panels=s.PANELS,bootstrap=args.bootstrap,seed=20,analysis_confirmatory=False,rows={k:len(rows) for k,rows in t.items()},notes=notes)
    (out/'20_manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n',encoding='utf-8');print('\n'.join(lines));print('Results:',out);return int(bool(t['failures']))

if __name__=='__main__':raise SystemExit(main())



