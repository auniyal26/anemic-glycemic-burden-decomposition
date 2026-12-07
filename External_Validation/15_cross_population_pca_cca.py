#!/usr/bin/env python3
"""Script 15 | Exploratory NHANES–KNHANES matched-panel PCA/CCA.
Run locally from repository root. Only aggregate outputs and frozen reference
parameters are saved. Does NOT establish harmonisation, biological invariance,
clinical validity or full HG7 transfer. MIDUS/MIDJA deferred until matching.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd

PANELS = {'HG6': ['Hb','RBC','MCV','HbA1c','FPG','logInsulin'],
          'HG5': ['Hb','RBC','MCV','HbA1c','FPG'],
          'HG4': ['Hb','RBC','MCV','HbA1c'],
          'G3': ['HbA1c','FPG','logInsulin']}
NH = dict(Hb='LBXHGB', RBC='LBXRBCSI', MCV='LBXMCVSI', HbA1c='LBXGH',
          FPG='LBXGLU', logInsulin='LOG_IN', age='RIDAGEYR', sex='RIAGENDR',
          weight='SURVEY_WT', eligible='ELIGIBLE_ADULT_NONPREG')
KN = dict(Hb='HE_HB', RBC='HE_RBC', MCV='HE_MCV', HbA1c='HE_HbA1c',
          FPG='HE_glu', insulin='HE_insulin', age='age', sex='sex',
          weight='wt_itvex', fasting='HE_fst', pregnancy='HE_prg')
CYCLES = {'2005–2008':['0506','0708'], '2009–2018':['0910','1112','1314','1516','1718'],
          '2021–2023':['2123']}
EPS=1e-10
MIN_N=100
MIN_CELL=30


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024), b''): h.update(block)
    return h.hexdigest()


def numeric(s): return pd.to_numeric(s, errors='coerce').replace([np.inf,-np.inf],np.nan)


def norm(w):
    w=np.asarray(w,float)
    if not np.isfinite(w).all() or (w<=0).any() or w.sum()<=0: raise ValueError('Nonpositive/nonfinite weights')
    return w/w.sum()


def moments(x,w):
    w=norm(w); mu=w@x; a=x-mu
    return mu, (a*w[:,None]).T@a


def eigen(c):
    v,u=np.linalg.eigh((c+c.T)/2); i=np.argsort(v)[::-1]
    return v[i],u[:,i]


def invsqrt(c):
    v,u=eigen(c)
    if v[-1] <= EPS*max(1.,v[0]): raise ValueError('Near-singular covariance; no silent regularisation')
    return (u*(1/np.sqrt(v)))@u.T


def sqrtcov(c):
    v,u=eigen(c)
    if v[-1] <= EPS*max(1.,v[0]): raise ValueError('Near-singular reference covariance')
    return (u*np.sqrt(v))@u.T


def similarity(a,b,metric=None):
    if a.shape[1]!=b.shape[1] or a.shape[1]==0: raise ValueError('Unequal or zero group dimensions')
    if metric is not None: a,b=metric@a,metric@b
    qa=np.linalg.qr(a,mode='reduced')[0]; qb=np.linalg.qr(b,mode='reduced')[0]
    cos=np.clip(np.linalg.svd(qa.T@qb,compute_uv=False),0,1)
    return float(np.mean(cos**2)),float(np.degrees(np.arccos(cos.min())))


def fit_cca(c,p,r):
    d=len(c); q=d-p
    a=invsqrt(c[:p,:p]); b=invsqrt(c[p:,p:]); u,rho,vt=np.linalg.svd(a@c[:p,p:]@b,full_matrices=True)
    if not np.isfinite(rho).all() or (rho>=1-EPS).any(): raise ValueError('Degenerate canonical correlation')
    uh=np.vstack([a@u,np.zeros((q,p))]); vg=np.vstack([np.zeros((p,q)),b@vt.T])
    s=(uh[:,:r]+vg[:,:r])/np.sqrt(2*(1+rho[:r])); dd=(uh[:,:r]-vg[:,:r])/np.sqrt(2*(1-rho[:r]))
    groups={'shared':s,'discordant':dd,'H_restricted':uh[:,r:],'G_restricted':vg[:,r:]}
    t=np.column_stack(list(groups.values()))
    if np.linalg.matrix_rank(t)!=d: raise ValueError('CCA map not full rank')
    return rho,groups,t


def agecells(df):
    return pd.Series(np.where(df.age<40,'20–39',np.where(df.age<60,'40–59','60+')),index=df.index)+'_'+df.sex.astype(int).astype(str)


def standardise_weights(ref,tar,wr,wt):
    rc,tc=agecells(ref),agecells(tar); wr,wt=norm(wr),norm(wt); out=np.zeros(len(tar)); cells=[]
    for cell in sorted(rc.unique()):
        i=(rc==cell).to_numpy(); j=(tc==cell).to_numpy(); mass=float(wr[i].sum()); nt=int(j.sum())
        if nt<MIN_CELL or i.sum()<MIN_CELL: raise ValueError('Age–sex cell below minimum support')
        out[j]=wt[j]*mass/wt[j].sum(); cells.append((cell,int(i.sum()),nt,mass))
    if (out<=0).any(): raise ValueError('Target contains unsupported age–sex cell')
    return norm(out),cells


def complete(df,markers):
    if not set(markers)<=set(df): return None
    good=np.isfinite(df[markers].to_numpy(float)).all(1)
    for k in markers:
        if k!='logInsulin': good &= df[k].gt(0).to_numpy()
    return df.loc[good].copy().reset_index(drop=True)


def read_nhanes(path):
    wanted=list(NH.values())+['CYCLE']; raw=pd.read_csv(path,usecols=wanted,dtype={'CYCLE':str},low_memory=False)
    raw=raw.rename(columns={v:k for k,v in NH.items()}); raw['CYCLE']=raw.CYCLE.str.strip().str.replace(r'\.0$','',regex=True).str.zfill(4)
    for k in NH: raw[k]=numeric(raw[k])
    # Reuse verified scaffold eligibility and original floor; not an independent re-audit.
    raw=raw[raw.eligible.eq(1)&raw.age.between(20,120)&raw.sex.isin([1,2])&raw.weight.gt(1e-12)].copy()
    return {k:raw[raw.CYCLE.isin(v)].copy().reset_index(drop=True) for k,v in CYCLES.items()}


def import13(path):
    spec=importlib.util.spec_from_file_location('knhanes13',path); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def read_kn(rec,source,helper,reader):
    with helper.local_sav(source/rec['file'],rec['member'] or None) as p:
        if sha(p)!=rec['sha256']: raise RuntimeError('Source SAV changed since Script 13')
        _,meta=reader.read_sav(str(p),metadataonly=True)
        cols={k.casefold():k for k in meta.column_names}; mapped={k:cols[v.casefold()] for k,v in KN.items() if v.casefold() in cols}
        required=set(KN)-{'insulin'}
        if not required<=set(mapped): raise KeyError('Missing required variables: '+str(sorted(required-set(mapped))))
        raw,_=reader.read_sav(str(p),usecols=list(mapped.values()),user_missing=False,apply_value_formats=False,disable_datetime_conversion=True)
    df=pd.DataFrame({k:numeric(raw[v]) for k,v in mapped.items()}); n0=len(df)
    # Candidate pregnancy rule mirrors recorded-pregnancy exclusion only; unknown status retained.
    adult=df.age.between(20,120)&df.sex.isin([1,2]); fasting=df.fasting.between(8,72)
    preg=df.pregnancy.eq(1); wt=df.weight.gt(0); mask=adult&fasting&~preg&wt
    flow=dict(n_all=n0,n_adult=int(adult.sum()),n_adult_fasting=int((adult&fasting).sum()),
              n_after_recorded_pregnancy_exclusion=int((adult&fasting&~preg).sum()),n_eligible_screen=int(mask.sum()))
    df=df.loc[mask].copy(); flow['n_pregnancy_status_unknown_or_other']=int((~df.pregnancy.isin([0,8])).sum())
    if 'insulin' in df:
        # No imputation of left-censored insulin values; values not positive or below documented limit are missing.
        df['logInsulin']=np.log(df.insulin.where(df.insulin>=0.4))
    return df.reset_index(drop=True),flow,mapped


def analyse(panel,markers,reference,target,wr,wt,base,rows):
    xr=reference[markers].to_numpy(float); xt=target[markers].to_numpy(float)
    mr,cr=moments(xr,wr); sd=np.sqrt(np.diag(cr))
    if (sd<=EPS).any(): raise ValueError('Zero reference SD')
    zr=(xr-mr)/sd; zt=(xt-mr)/sd
    _,c0=moments(zr,wr); mt,ct=moments(zt,wt); ev0,u0=eigen(c0); evt,ut=eigen(ct)
    metric=sqrtcov(c0); pca=[]; cca=[]; shifts=[]; maps=[]
    for i,k in enumerate(markers):
        shifts.append({**base,'marker':k,'reference_mean_model_units':mr[i],'reference_sd_model_units':sd[i],
                       'target_mean_reference_sd':mt[i],'target_sd_ratio':np.sqrt(ct[i,i])})
    for k in range(1,len(markers)):
        sim,ang=similarity(u0[:,:k],ut[:,:k]);
        frozen=float(np.trace(u0[:,:k].T@ct@u0[:,:k])/np.trace(ct))
        pca.append({**base,'rank':k,'reference_variance_fraction':ev0[:k].sum()/ev0.sum(),
                    'target_native_variance_fraction':evt[:k].sum()/evt.sum(),'target_frozen_centered_variance_fraction':frozen,
                    'mean_squared_cosine':sim,'largest_angle_deg':ang})
    for j in range(len(markers)):
        for i,k in enumerate(markers): maps.append({**base,'family':'PCA','group':'PC','coordinate':j+1,'marker':k,'reference_coefficient':u0[i,j]})
    for k in ['reference','target']:
        c=c0 if k=='reference' else ct
        if np.min(eigen(c)[0])<=EPS: raise ValueError(f'Near-singular {k} covariance')
    if panel!='G3':
        rank=min(2,3,len(markers)-3)
        r0,g0,t0=fit_cca(c0,3,rank); rt,gt,tt=fit_cca(ct,3,rank)
        err=float(np.max(np.abs((zt@t0)@np.linalg.inv(t0)-zt)))
        for j,(a,b) in enumerate(zip(r0,rt),1):
            cca.append({**base,'kind':'canonical_correlation','component':j,'reference_rho':a,'target_rho':b,'rho_delta':b-a,'selected_pair':j<=rank})
        for group in g0:
            n=g0[group].shape[1]
            if n==0: continue
            sim,ang=similarity(g0[group],gt[group],metric)
            cca.append({**base,'kind':'group_subspace','group':group,'rank':n,'mean_squared_cosine':sim,'largest_angle_deg':ang,
                        'frozen_map_max_roundtrip_error':err})
            for j in range(n):
                for i,k in enumerate(markers): maps.append({**base,'family':'CCA','group':group,'coordinate':j+1,'marker':k,'reference_coefficient':g0[group][i,j]})
    rows['pca'].extend(pca); rows['cca'].extend(cca); rows['marker_shift'].extend(shifts); rows['reference_parameters'].extend(maps)


def self_test():
    rng=np.random.default_rng(15); a=rng.normal(size=(500,6)); a[:,3]+=0.6*a[:,0]; a[:,4]+=0.5*a[:,1]; w=np.ones(len(a)); c=moments(a,w)[1]; rho,g,t=fit_cca(c,3,2)
    assert np.max(np.abs((a@t)@np.linalg.inv(t)-a))<1e-10
    assert np.allclose((t.T@c@t)[:4,:4],np.eye(4),atol=1e-10)
    assert similarity(g['shared'],g['shared'],sqrtcov(c))[0]>1-1e-12
    for name,markers in PANELS.items():
        n=len(markers); d=pd.DataFrame(a[:,:n],columns=markers);d['age']=rng.integers(20,80,len(a));d['sex']=rng.integers(1,3,len(a)); ww,_=standardise_weights(d,d,w,w);assert np.allclose(ww,norm(w))
        rows={k:[] for k in ('pca','cca','marker_shift','reference_parameters')};analyse(name,markers,d,d,w,w,{'panel':name},rows)
        assert all(abs(r['mean_squared_cosine']-1)<1e-10 for r in rows['pca'])
        assert all(abs(r['mean_squared_cosine']-1)<1e-10 for r in rows['cca'] if r['kind']=='group_subspace')
    print('Synthetic identity, CCA whitening/inversion, subspace and standardisation tests passed.');return 0


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parent.parent)
    ap.add_argument('--source',type=Path);ap.add_argument('--nhanes',type=Path);ap.add_argument('--out',type=Path)
    ap.add_argument('--self-test',action='store_true');ap.add_argument('--hba1c-sensitivity',action='store_true',help='Also test previously reported but not independently verified 1.034*x-0.0448 scenario in 2022–24')
    args=ap.parse_args()
    if args.self_test:return self_test()
    root=args.root.resolve(); base=root/'External_Validation'; results=base/'Results'; out=args.out or results/'15_cross_population_pca_cca'; out=out.resolve()
    if out.exists() and any(out.iterdir()): ap.error('Output folder not empty; use --out for a new run to preserve archived results')
    p13=results/'13_knhanes_compatibility'/'13_manifest.json'; p14=results/'14_measurement_harmonisation'/'14_manifest.json'; helper=base/'13_knhanes_compatibility_audit.py'
    nhpath=args.nhanes or root/'EDA'/'Results'/'73_frozen_phenotype_map_input.csv'
    for p in (p13,p14,helper,nhpath):
        if not p.is_file():ap.error(f'Missing {p}')
    try: import pyreadstat
    except ImportError:ap.error('Install pyreadstat: python -m pip install pyreadstat')
    a13=json.loads(p13.read_text(encoding='utf-8-sig')); a14=json.loads(p14.read_text(encoding='utf-8-sig'))
    if a14['script13_manifest_sha256']!=sha(p13):ap.error('Script 14 provenance mismatch; rerun Script 14')
    if set(a14['years_status'])!={str(y) for y in range(2019,2025)} or any(v!='ok' for v in a14['years_status'].values()):ap.error('Script 14 incomplete')
    source=args.source or Path(a13['source']); mod=import13(helper); out.mkdir(parents=True,exist_ok=True)
    rows={k:[] for k in ('pca','cca','marker_shift','reference_parameters','sample_flow','age_sex_cells','failures')}; nh=read_nhanes(nhpath); datasets={('NHANES',k,'recorded'):v for k,v in nh.items()}; source_maps={}
    for year in range(2019,2025):
        try:
            rec=[r for r in a13['files'] if r['year']==year and r['role']=='ALL' and r['status']=='aggregate_ok']
            if len(rec)!=1:raise ValueError('Expected one audited ALL file')
            print('Reading KNHANES',year,flush=True); df,flow,mapping=read_kn(rec[0],source,mod,pyreadstat)
            source_maps[str(year)]=mapping;datasets[('KNHANES',str(year),'recorded')]=df
            # No small-count releases. These are screening counts, not approved survey estimates.
            rows['sample_flow'].append(dict(dataset='KNHANES',period=str(year),panel='all_screen',**{k:(v if v==0 or v>=10 else '<10') for k,v in flow.items()}))
            if args.hba1c_sensitivity and year>=2022:
                adj=df.copy();adj['HbA1c']=1.034*adj.HbA1c-0.0448;datasets[('KNHANES',str(year),'unverified_conversion_scenario')]=adj
        except Exception as exc:rows['failures'].append(dict(dataset='KNHANES',period=str(year),stage='read',error=str(exc)))
    for panel,markers in PANELS.items():
        ref=complete(nh['2005–2008'],markers)
        if ref is None or len(ref)<MIN_N: rows['failures'].append(dict(panel=panel,stage='reference',error='Missing or insufficient reference'));continue
        for (dataset,period,assay),df in datasets.items():
            tar=complete(df,markers)
            if tar is None or len(tar)<MIN_N:
                rows['sample_flow'].append(dict(dataset=dataset,period=period,panel=panel,assay=assay,status='panel_unavailable_or_insufficient'));continue
            for mode in ('unweighted','candidate_weighted','age_sex_standardised'):
                basekey=dict(panel=panel,dataset=dataset,period=period,assay=assay,mode=mode,n_reference=len(ref),n_target=len(tar))
                try:
                    wr=np.ones(len(ref)) if mode=='unweighted' else ref.weight.to_numpy(float);wt=np.ones(len(tar)) if mode=='unweighted' else tar.weight.to_numpy(float)
                    cells=[]
                    if mode=='age_sex_standardised':wt,cells=standardise_weights(ref,tar,wr,wt)
                    wr,wt=norm(wr),norm(wt);basekey.update(reference_effective_n=float(1/(wr@wr)),target_effective_n=float(1/(wt@wt)))
                    analyse(panel,markers,ref,tar,wr,wt,basekey,rows)
                    rows['sample_flow'].append({**basekey,'status':'ok'})
                    for cell,nr,nt,mass in cells: rows['age_sex_cells'].append({**basekey,'cell':cell,'reference_n':nr,'target_n':nt,'reference_weight_mass':mass})
                except Exception as exc:rows['failures'].append({**basekey,'stage':'analysis','error':str(exc)})
    for k,v in rows.items():pd.DataFrame(v or [{'status':'no_rows'}]).to_csv(out/f'15_{k}.csv',index=False,encoding='utf-8-sig')
    manifest=dict(script=Path(__file__).name,created_utc=datetime.now(timezone.utc).isoformat(),source_hashes={'script13_manifest':sha(p13),'script14_manifest':sha(p14),'nhanes_scaffold':sha(nhpath),'script':sha(Path(__file__))},panels=PANELS,reference='NHANES 2005–2008, separately refitted per panel and weight mode',knhanes_mappings=source_maps,versions=dict(numpy=np.__version__,pandas=pd.__version__,pyreadstat=pyreadstat.__version__),mapping_verified=False,analysis_confirmatory=False,formula_scenario_enabled=args.hba1c_sensitivity,notes=['KNHANES candidate weight wt_itvex; not yet verified for each marker and year. Unweighted mode uses same eligible sample.','Candidate eligibility: age 20–120, sex 1/2, fasting 8–72 hours, positive candidate weights, pregnancy code 1 excluded; unknown retained. NHANES inherits archived eligibility and weight floor.','Insulin below 0.4 or missing excluded; no imputation. NHANES LOG_IN already log transformed.','Age-sex standardisation uses age 20–39,40–59,60+ crossed with sex, reference weighted cell masses, minimum 30 in both cohorts. No adjustment for health status or assays.','Reference covariance uses normalised population-moment weights. PCA uses common reference scaling; CCA uses local covariance within each block. Group similarities computed in reference score covariance metric. Fixed pair rank min(2,p,q), not estimated true rank.','NHANES internal comparison periods are not independent external cohorts. No cross-year Korea pooling, participant linkage, p values or design-adjusted uncertainty. Full-dimensional inversion is algebraic, not evidence of common biology.','Optional conversion scenario is hypothetical, not verified harmonisation. No MIDUS/MIDJA transfer or phenotypes in this script.'],errors=len(rows['failures']))
    (out/'15_manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    lines=['# Script 15 — Exploratory matched-panel PCA/CCA','', '**Provisional harmonisation; descriptive results only.** Each panel has its own NHANES reference. Do not compare distances or ranks across panels as if identical.','', '| Panel | KNHANES year | Eligible n | PC1–2 similarity | Shared similarity | Discordant similarity |','|---|---|---:|---:|---:|---:|']
    def fmt(x):return '—' if x is None else f'{x:.4f}'
    for panel in PANELS:
        for year in range(2019,2025):
            f=lambda r:r['panel']==panel and r['dataset']=='KNHANES' and r['period']==str(year) and r['assay']=='recorded' and r['mode']=='age_sex_standardised'
            pp=[r for r in rows['pca'] if f(r) and r['rank']==2]; gg={r['group']:r['mean_squared_cosine'] for r in rows['cca'] if f(r) and r['kind']=='group_subspace'}
            if pp:lines.append(f'| {panel} | {year} | {pp[0]["n_target"]} | {fmt(pp[0]["mean_squared_cosine"])} | {fmt(gg.get("shared"))} | {fmt(gg.get("discordant"))} |')
    lines+=['',f'- Successful panel/mode comparisons: {sum(r.get("status")=="ok" for r in rows["sample_flow"])}',f'- Failures: {len(rows["failures"])}','- Similarity is mean squared cosine of principal angles; 1 = identical compared subspaces.','- The reference is a historical survey sample, not a healthy or universal physiological target.','- Next: review all aggregate tables, then quantify distance and uncertainty in matched spaces.']
    (out/'15_readout.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');print('\n'.join(lines));print(f'\nResults: {out}')
    return 1 if rows['failures'] else 0

if __name__=='__main__':raise SystemExit(main())
