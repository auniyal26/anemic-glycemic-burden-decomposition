#!/usr/bin/env python3
"""Script 16: matched-panel population consensus and held-out population tests.
Requires local Scripts 13/15, Script 13/14/15 manifests and staged SAVs.
Exploratory only: unverified assays/weights, case bootstrap NOT survey inference.
No participant records, IDs or participant scores written. Run locally.
"""
from __future__ import annotations
import argparse, importlib.util, json, re
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd

PANELS={'HG6':['Hb','RBC','MCV','HbA1c','FPG','logInsulin'], 'HG5':['Hb','RBC','MCV','HbA1c','FPG'], 'HG4':['Hb','RBC','MCV','HbA1c'], 'G3':['HbA1c','FPG','logInsulin']}
MODES=('unweighted','age_sex_candidate_weighted')
MIN_CELL=10
MIN_N=100
# Previously audited local field mappings from Scripts 09 and 10; no CES-D selection.
SPECS={
 ('MIDUS','Core M2'): (r'^M2_BIO_AGGREGATE_.*\.sav$', 'M2ID',dict(HbA1c='B4BHA1C',FPG='B4BGLUC',insulin='B4BINSLN',age='B4ZAGE',sex='B1PRSEX')),
 ('MIDUS','Refresher MR1'): (r'^MR1_BIO_AGGREGATE_.*\.sav$', 'MRID',dict(HbA1c='RA4BHA1C',FPG='RA4BGLUC',insulin='RA4BINSLN',age='RA4ZAGE',sex='RA1PRSEX')),
 ('MIDJA','Wave 1'): (r'^MIDJA_1_Biomarker_.*\.sav$', 'MIDJA_IDS',dict(Hb='J2CHGB',RBC='J2CRBC',MCV='J2CMCV',HbA1c='J2CHBA1C',adjusted='J2BHA1CA',age='J2CAGE',sex='J1SQ1')),
 ('MIDJA','Wave 2'): (r'^MIDJA[ _]2_Biomarker_.*\.sav$', 'MIDJA_IDS',dict(Hb='K2CHGB',RBC='K2CRBC',MCV='K2CMCV',HbA1c='K2CHBA1C',adjusted='K2BHA1CA',age='K2CAGE',sex='K2CSEX')),
}

def load_module(p):
    spec=importlib.util.spec_from_file_location('s15',p); m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def read_mid(root,key,reader,h):
    pat,idcol,fields=SPECS[key]
    matches=[p for p in root.rglob('*') if p.is_file() and re.fullmatch(pat,p.name,re.I)]
    if len(matches)!=1:raise ValueError(f'{key}: expected one SAV, found {len(matches)}')
    path=matches[0];_,meta=reader.read_sav(str(path),metadataonly=True);lookup={x.upper():x for x in meta.column_names}
    required=[idcol]+[x for k,x in fields.items() if k!='adjusted']
    if any(x.upper() not in lookup for x in required):raise ValueError(f'{key}: missing fields {[x for x in required if x.upper() not in lookup]}')
    fields={k:v for k,v in fields.items() if v.upper() in lookup}
    raw,_=reader.read_sav(str(path),usecols=[lookup[x.upper()] for x in [idcol,*fields.values()]],user_missing=False,apply_value_formats=False)
    ids=raw[lookup[idcol.upper()]]
    if ids.isna().any() or ids.duplicated().any():raise ValueError(f'{key}: invalid IDs')
    d=pd.DataFrame({k:h.numeric(raw[lookup[v.upper()]]) for k,v in fields.items()});d['weight']=1.
    # Broad screening ranges inherited from Scripts 09/10. No imputation.
    if key[0]=='MIDUS':
        for k,lo,hi in [('HbA1c',2.5,20),('FPG',40,600),('insulin',.01,500)]:d[k]=d[k].where(d[k].between(lo,hi))
        d['logInsulin']=np.log(d.insulin.where(d.insulin>=.4))
    else:
        # Japanese CBC RBC source recorded on ~150–850 scale in Script 10.
        # Candidate conversion (10^4/uL -> 10^6/uL); verify source label/codebook.
        # Fail rather than silently guess another scale.
        med=d.RBC[d.RBC.between(150,850)].median()
        if not np.isfinite(med) or not 250<=med<=650:raise ValueError(f'{key}: RBC source scale not as expected')
        d['RBC']=d.RBC.where(d.RBC.between(150,850))/100
        for k,lo,hi in [('Hb',3,25),('MCV',40,140),('HbA1c',2.5,20),('adjusted',2.5,20)]:
            if k in d:d[k]=d[k].where(d[k].between(lo,hi))
    evidence=dict(dataset=key[0],period=key[1],file=path.name,sha256=h.sha(path),fields=fields,
      labels={k:meta.column_names_to_labels.get(lookup[v.upper()]) for k,v in fields.items()},RBC_conversion='divide by 100, provisional' if key[0]=='MIDJA' else None)
    return d,evidence

def cells(d):return np.asarray(np.where(d.age<50,0,np.where(d.age<60,1,2))*2+(d.sex.to_numpy()==2),int)

def cohort(d,markers,mode):
    d=d[d.age.between(40,74)&d.sex.isin([1,2])].copy()
    if not set(markers)<=set(d):return None
    good=np.isfinite(d[markers].to_numpy(float)).all(1)
    for k in markers:
        if k!='logInsulin':good &= d[k].gt(0).to_numpy()
    d=d.loc[good].reset_index(drop=True)
    if len(d)<MIN_N:return None
    x=d[markers].to_numpy(float); c=cells(d); w=np.ones(len(d)) if mode=='unweighted' else d.weight.to_numpy(dtype=float,copy=True)
    if not np.isfinite(w).all() or (w<=0).any():raise ValueError('invalid weight')
    if mode!='unweighted':
        for j in range(6):
            m=c==j
            if m.sum()<MIN_CELL:raise ValueError('age-sex cell below support threshold')
            w[m]/=6*w[m].sum()
    w=w/w.sum();return x,w,c

def moment(a, rng=None, standard=False):
    x,w,c=a
    if rng is not None:
        # Stratified participant case bootstrap; retains fixed demographic target.
        # Weights are not PSU replicate weights.
        mult=np.zeros(len(x))
        for j in np.unique(c):
            ix=np.flatnonzero(c==j);mult[ix]=rng.multinomial(len(ix),np.full(len(ix),1/len(ix)))
        w=w*mult
        if standard:
            for j in range(6):
                z=c==j;w[z]/=6*w[z].sum()
        w=w/w.sum()
    mu=w@x; a=x-mu;return mu,(a*w[:,None]).T@a

def eig(c):
    v,u=np.linalg.eigh((c+c.T)/2);return v[::-1],u[:,::-1]

def orth(a):return np.linalg.qr(a,mode='reduced')[0]

def sim(a,b):
    c=np.clip(np.linalg.svd(orth(a).T@orth(b),compute_uv=False),0,1)
    return float(np.mean(c*c))

def mean_cov(keys,mom):
    # Equal population weighting; equal cohort/period weighting within population.
    pops=sorted({k[0] for k in keys});return np.mean([np.mean([mom[k][1] for k in keys if k[0]==p],axis=0) for p in pops],axis=0)

def train_keys(mom,hold=None):return [k for k in mom if k[0]!=hold and k!=('MIDJA','Wave 2')]

def estimate(panel,mom,h,controls=0,rng=None):
    rows=[]; spectrum=[]; maps=[]; d=len(PANELS[panel]); ranks=range(1,d)
    # LOPO scale estimated ONLY from remaining populations, not NHANES fixed scale.
    for hold in [None,*sorted({k[0] for k in mom})]:
        tr=train_keys(mom,hold)
        if not tr:continue
        te=list(mom) if hold is None else [k for k in mom if k[0]==hold]
        raw=mean_cov(tr,mom);sd=np.sqrt(np.diag(raw));
        if (sd<=1e-10).any():raise ValueError('zero training scale')
        cv={k:c/np.outer(sd,sd) for k,(_,c) in mom.items()};pool=raw/np.outer(sd,sd)
        ev,u=eig(pool); popmetric=h.sqrtcov(pool)
        base=dict(held_out_population=hold or 'none',training_populations=';'.join(sorted({k[0] for k in tr})),training_cohorts=len(tr))
        for j,val in enumerate(ev):spectrum.append({**base,'coordinate':j+1,'eigenvalue':val,'eigengap_next':val-ev[j+1] if j+1<d else np.nan})
        native={k:eig(c) for k,c in cv.items()}
        r=min(2,3,d-3) if panel!='G3' else 0
        if r:
            rho,groups,t=h.fit_cca(pool,3,r)
            local={k:h.fit_cca(cv[k],3,r) for k in cv}
            # Full rank map remains algebraically reversible, not biological proof.
            for name,g in groups.items():
                for j in range(g.shape[1]):
                    for i,m in enumerate(PANELS[panel]):maps.append({**base,'family':'CCA','group':name,'coordinate':j+1,'marker':m,'coefficient':g[i,j],'training_sd':sd[i]})
        for k in te:
            c=cv[k]; vals,v=native[k]; key={**base,'dataset':k[0],'period':k[1]}
            for j in ranks:
                # Two consensus definitions: equal-pop covariance PCA and projector consensus.
                proj={tkey:native[tkey][1][:,:j]@native[tkey][1][:,:j].T for tkey in tr}
                pops=sorted({tkey[0] for tkey in tr}); mp=np.mean([np.mean([proj[tkey] for tkey in tr if tkey[0]==p],axis=0) for p in pops],axis=0)
                pev,pv=eig(mp)
                for method,b in [('covariance_PCA',u[:,:j]),('projector_consensus',pv[:,:j])]:
                    s=sim(b,v[:,:j]);ret=float(np.trace(b.T@c@b)/np.trace(c));opt=float(vals[:j].sum()/vals.sum())
                    row={**key,'method':method,'group':'PC','rank':j,'similarity':s,'target_variance_retained':ret,'native_variance_retained':opt,'variance_loss':opt-ret,'random_expected_similarity':j/d,'consensus_eigengap':(ev[j-1]-ev[j] if method=='covariance_PCA' else pev[j-1]-pev[j])}
                    if controls:
                        null=np.array([sim(orth(rng.normal(size=(d,j))),v[:,:j]) for _ in range(controls)])
                        row['random_95_percentile']=float(np.quantile(null,.95));row['random_fraction_below']=float(np.mean(null<s))
                    rows.append(row)
            if r:
                lr,lg,lt=local[k]
                for j,(x,y) in enumerate(zip(rho,lr),1):rows.append({**key,'method':'consensus_CCA','group':'rho','rank':j,'reference_rho':x,'target_rho':y,'rho_delta':y-x})
                for name,g in groups.items():
                    j=g.shape[1]
                    if not j:continue
                    b=popmetric@g;v=popmetric@lg[name];s=sim(b,v)
                    row={**key,'method':'consensus_CCA','group':name,'rank':j,'similarity':s,'random_expected_similarity':j/d}
                    if controls:
                        null=np.array([sim(orth(rng.normal(size=(d,j))),v) for _ in range(controls)]);row['random_95_percentile']=float(np.quantile(null,.95));row['random_fraction_below']=float(np.mean(null<s))
                    rows.append(row)
        for j in range(d):
            for i,m in enumerate(PANELS[panel]):maps.append({**base,'family':'PCA','group':'PC','coordinate':j+1,'marker':m,'coefficient':u[i,j],'training_sd':sd[i]})
    return rows,spectrum,maps

def self_test(h):
    rng=np.random.default_rng(16);x=rng.normal(size=(600,4));x[:,3]+=.5*x[:,0];c=np.cov(x,rowvar=False);mom={(p,'1'):(np.zeros(4),c.copy()) for p in ('NHANES','KNHANES','MIDJA')};mom['MIDJA','Wave 2']=(np.zeros(4),c.copy())
    rows,_,_=estimate('HG4',mom,h);assert all(abs(x['similarity']-1)<1e-9 for x in rows if 'similarity' in x)
    assert all('MIDJA' not in x['training_populations'] for x in rows if x['held_out_population']=='MIDJA')
    assert len(train_keys(mom))==3
    print('Synthetic consensus identity, holdout exclusion and follow-up exclusion passed.')

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parent.parent);ap.add_argument('--midus-source',type=Path);ap.add_argument('--knhanes-source',type=Path);ap.add_argument('--nhanes',type=Path);ap.add_argument('--out',type=Path);ap.add_argument('--bootstrap',type=int,default=199);ap.add_argument('--random-controls',type=int,default=199);ap.add_argument('--self-test',action='store_true');args=ap.parse_args()
    root=args.root.resolve();base=root/'External_Validation';rbase=base/'Results';hpath=base/'15_cross_population_pca_cca.py';h=load_module(hpath if hpath.exists() else Path(__file__).with_name('15_cross_population_pca_cca.py'))
    if args.self_test:self_test(h);return 0
    import pyreadstat
    if args.bootstrap<0 or args.random_controls<0:ap.error('replicates must be nonnegative')
    out=args.out or rbase/'16_cross_population_consensus';out=out.resolve()
    if out.exists() and any(out.iterdir()):ap.error('Output not empty: use --out to preserve archived results')
    p13=rbase/'13_knhanes_compatibility'/'13_manifest.json';p14=rbase/'14_measurement_harmonisation'/'14_manifest.json';p15=rbase/'15_cross_population_pca_cca'/'15_manifest.json';a13=json.loads(p13.read_text(encoding='utf-8-sig'));a15=json.loads(p15.read_text(encoding='utf-8-sig'));nhpath=args.nhanes or root/'EDA'/'Results'/'73_frozen_phenotype_map_input.csv'
    for k,p in [('script13_manifest',p13),('script14_manifest',p14),('nhanes_scaffold',nhpath),('script',hpath)]:
        if a15['source_hashes'][k]!=h.sha(p):ap.error(f'Script 15 provenance mismatch: {p}')
    nh=h.read_nhanes(nhpath);data={('NHANES',k):v for k,v in nh.items()};helper=h.import13(base/'13_knhanes_compatibility_audit.py');source=args.knhanes_source or Path(a13['source']); errors=[];evidence=[]
    for y in range(2019,2025):
        try:
            print('Reading KNHANES',y,flush=True);rec=[r for r in a13['files'] if r['year']==y and r['role']=='ALL' and r['status']=='aggregate_ok'];assert len(rec)==1
            d,_,mapping=h.read_kn(rec[0],source,helper,pyreadstat);data['KNHANES',str(y)]=d
        except Exception as e:errors.append(dict(stage='read',dataset='KNHANES',period=y,error=str(e)))
    for k in SPECS:
        try:
            print('Reading',*k,flush=True);data[k],ev=read_mid(args.midus_source or root/'data'/'MIDUS'/'raw',k,pyreadstat,h);evidence.append(ev)
        except Exception as e:errors.append(dict(stage='read',dataset=k[0],period=k[1],error=str(e)))
    out.mkdir(parents=True,exist_ok=True);results=[];spectra=[];maps=[];flow=[];intervals=[];rng=np.random.default_rng(16)
    # Only recorded assays enter primary analyses; repeat alternative assay scenario separately.
    for scenario in ('recorded','alternative_HbA1c'):
        for panel,markers in PANELS.items():
            if scenario!='recorded' and panel not in ('HG4','HG5'):continue
            for mode in MODES:
                tags=dict(panel=panel,scenario=scenario,mode=mode);prepared={}
                for k,d0 in data.items():
                    d=d0
                    if scenario!='recorded':
                        if k[0]=='KNHANES' and int(k[1])>=2022:d=d.copy();d['HbA1c']=1.034*d.HbA1c-.0448
                        if k[0]=='MIDJA':
                            if 'adjusted' not in d:errors.append({**tags,'dataset':k[0],'period':k[1],'stage':'assay','error':'adjusted HbA1c absent'});continue
                            d=d.copy();d['HbA1c']=d.adjusted
                    if not set(markers)<=set(d):continue
                    try:
                        a=cohort(d,markers,mode)
                        if a is None:raise ValueError('insufficient complete sample')
                        prepared[k]=a;flow.append({**tags,'dataset':k[0],'period':k[1],'n':len(a[0]),'effective_n':1/(a[1]@a[1]),'status':'ok'})
                    except Exception as e:errors.append({**tags,'dataset':k[0],'period':k[1],'stage':'support','error':str(e)})
                expected={'NHANES','KNHANES'}|({'MIDJA'} if panel=='HG4' else {'MIDUS'} if panel=='G3' else set())
                if not expected<={k[0] for k in train_keys(prepared)}:
                    errors.append({**tags,'stage':'population coverage','error':'required population missing; no partial consensus'});continue
                print('Estimating',panel,scenario,mode,flush=True)
                try:
                    mom={k:moment(a) for k,a in prepared.items()};rr,ss,mm=estimate(panel,mom,h,args.random_controls,rng);results.extend({**tags,**r} for r in rr);spectra.extend({**tags,**r} for r in ss);maps.extend({**tags,**r} for r in mm)
                    # Bootstrap primary standardized scenario only; LOPO all cohorts refitted.
                    if args.bootstrap and mode=='age_sex_candidate_weighted' and scenario=='recorded':
                        keys=lambda r:(r['held_out_population'],r['dataset'],r['period'],r['method'],r['group'],r['rank'])
                        vals={keys(r):[] for r in rr if 'similarity' in r and r['held_out_population']!='none'};failed=0
                        for b in range(args.bootstrap):
                            try:
                                bm={k:moment(a,rng,True) for k,a in prepared.items()};br,_,_=estimate(panel,bm,h);tmp={keys(r):r['similarity'] for r in br if 'similarity' in r and r['held_out_population']!='none'}
                                for k in vals:vals[k].append(tmp[k])
                            except Exception:failed+=1
                        for r in rr:
                            if keys(r) not in vals:continue
                            v=vals[keys(r)];lo,hi=np.quantile(v,[.025,.975]) if len(v)>=max(20,.9*args.bootstrap) else (np.nan,np.nan)
                            intervals.append({**tags,**{k:r[k] for k in ('held_out_population','dataset','period','method','group','rank','similarity')},'lower':lo,'upper':hi,'valid_replicates':len(v),'failed_replicates':failed})
                except Exception as e:errors.append({**tags,'stage':'consensus','error':str(e)})
    for name,rows in [('similarity',results),('eigenspectrum',spectra),('loadings',maps),('sample_flow',flow),('bootstrap',intervals),('failures',errors)]:pd.DataFrame(rows or [{'status':'no_rows'}]).to_csv(out/f'16_{name}.csv',index=False,encoding='utf-8-sig')
    manifest=dict(script=Path(__file__).name,created_utc=datetime.now(timezone.utc).isoformat(),panels=PANELS,age_range=[40,74],age_sex_target='equal mass in 6 cells (40–49,50–59,60–74 by sex)',min_cell=MIN_CELL,bootstrap=args.bootstrap,random_controls=args.random_controls,source_hashes={'script15_manifest':h.sha(p15),'script16':h.sha(Path(__file__))},midus_midja_sources=evidence,errors=len(errors),analysis_confirmatory=False,notes=['Physiology-only samples. MIDUS/MIDJA unweighted base, no survey representativeness. NHANES/KNHANES candidate survey weights only in standardized mode.','Equal population, equal period weights; average within-period covariance, not covariance of pooled participant rows. MIDJA Wave 2 excluded from training; overlaps Wave 1.','LOPO scaling estimated from training populations only. Fixed CCA rank min(2,p,q); no biological rank claim.','MIDJA RBC /100 provisional; alternative assay scenario combines MIDJA adjusted HbA1c with hypothetical Korean post-2021 conversion; neither establishes comparability.','NHANES inherited eligibility, KNHANES candidate fasting/pregnancy screening, MIDUS/MIDJA biomarker-file eligibility; not equivalent confirmed fasting or pregnancy rules.','Case bootstrap stratified by age-sex, not design adjusted; MIDJA wave-specific intervals marginal, not joint inference. Random controls are descriptive ambient Haar benchmarks, not significance tests.','PCA covariance consensus and projector consensus are distinct; high rank similarity can arise geometrically. No all-four shared panel, no phenotype or clinical inference.'])
    (out/'16_manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    lines=['# Script 16 — Cross-population consensus','', 'Exploratory. Age 40–74. Equal population contributions. Held-out population excluded from scale and basis estimation.','', '| Panel | Held-out population | Cohort | PC1–2 consensus similarity | Shared | Discordant |','|---|---|---|---:|---:|---:|']
    mainrows=[r for r in results if r['scenario']=='recorded' and r['mode']=='age_sex_candidate_weighted' and r['held_out_population']!='none'];g={(r['panel'],r['dataset'],r['period'],r['group']):r.get('similarity') for r in mainrows if r['method']=='consensus_CCA'}
    fmt=lambda x:'—' if x is None else f'{x:.4f}'
    for r in mainrows:
        if r['method']=='covariance_PCA' and r['rank']==2:
            k=(r['panel'],r['dataset'],r['period']);lines.append(f"| {k[0]} | {k[1]} | {k[2]} | {fmt(r['similarity'])} | {fmt(g.get((*k,'shared')))} | {fmt(g.get((*k,'discordant')))} |")
    lines+=['',f'- Successful similarity/CCA rows: {len(results)}',f'- Bootstrap intervals: {len(intervals)}',f'- Recorded failures/support limitations: {len(errors)}','- MIDJA Wave 2 is a follow-up cohort, not independent people.','- No universal structure or exact HG7 external validation established. See manifest and failures.']
    (out/'16_readout.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');print('\n'.join(lines));print('Results:',out);return 1 if errors else 0

if __name__=='__main__':raise SystemExit(main())
