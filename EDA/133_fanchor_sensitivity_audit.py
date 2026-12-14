#!/usr/bin/env python3
"""133 | Bounded FAnchor seed, width and training-budget sensitivity.
Reuses exact Script 131 generators, adapters and frozen NHANES protocol.
No tuning on test outcomes, participant-level export or manuscript changes.
"""
from pathlib import Path
from types import SimpleNamespace
import argparse, hashlib, importlib.util, inspect, json, platform, sys, time, traceback, zipfile
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from threadpoolctl import threadpool_limits

EDA=Path(__file__).resolve().parent
EXPECTED={
 '131':'174051d8daf80feecd2ff412646f5e6a0499b5754ed8d3b63958f361793abfe6',
 '125':'088f0472f0e66d02c9a844fca70b6dc5375f506d324cf81de9e6d909f274b6cb',
 '123':'b2e0d7287c704fb795dbd0ba7195b9d69fb99125866b7fca2ed34cfa3c90c5f8',
 'scaffold':'92b1266d63e8841f173683b01a42a5051db6434c03fd3ecc895b872af2a92962',
 'previous':'01bdae68b58034e3dc1b0d21fc64181432fead97e35b1f05dcfb7d4dba539294'}
UPSTREAM={'models/fanchor.py':'b6004b85d1c51bc725582b781b3f9694f2fbce4ef98c1550ac2c5da867104c1b', 'models/base.py':'bb59d1683c931be461bb8e9d3c085cae797cdf3663450acb4a2b3f69264ec13a'}
COMMIT='d5ae8498336c067bb8765d04cabecbf66d0defcd'
FAMILIES=('FAnchor','FAnchor_Cond')
# Full 2x2 grid, two optimisation seeds per cell; first 12 of the original 50
# repetitions in each scenario. Fixed before looking at sensitivity outcomes.
WIDTHS=(32,64); EPOCHS=(100,300); SLOTS=(0,1)
TOL=1e-10

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p,n):
    spec=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(spec);sys.modules[n]=m;spec.loader.exec_module(m);return m

def require(p,h):
    if not p.is_file() or sha(p)!=h:raise SystemExit(f'Missing or changed input: {p}. Restore the exact Script 131 input; nothing written.')
    return p

def configs():
    return {f'{f}_w{w}_e{e}_s{k}':dict(family=f,width=w,epochs=e,seed_slot=k) for f in FAMILIES for w in WIDTHS for e in EPOCHS for k in SLOTS}

def fit_seed(seed,k):return int(seed) if k==0 else int(np.random.SeedSequence([int(seed),133,k]).generate_state(1)[0] % (2**31-1))

def adapted_function(m):
    # Change ONLY the three widths in the verified Script 131 adapter. All
    # upstream objectives, preprocessing, optimizer, batch size, and PCA stay.
    src=inspect.getsource(m.fanchor)
    for k in ('shared_hidden','private_hidden','decoder_hidden'):
        old=k+'=32';assert src.count(old)==1,old;src=src.replace(old,k+'=args.width')
    ns=dict(vars(m));exec(compile(src,'<verified 131 width adapter>','exec'),ns);return ns['fanchor']

def holm(p):
    p=np.asarray(p,float);out=np.full(len(p),np.nan);idx=np.flatnonzero(np.isfinite(p));idx=idx[np.argsort(p[idx])]
    if len(idx):out[idx]=np.minimum(1,np.maximum.accumulate(p[idx]*(len(idx)-np.arange(len(idx)))))
    return out

def signed_p(v):
    v=np.asarray(v,float);v=np.where(abs(v)<=TOL,0,v)
    return float(wilcoxon(v).pvalue) if np.any(v) else 1.

def tagged(d,conf):
    if d.empty or 'method' not in d:return d.copy()
    return d.assign(**{k:d.method.map({n:v[k] for n,v in conf.items()}) for k in ('family','width','epochs','seed_slot')})

def sim_summary(d,conf,reps,boot):
    # Independent unit is simulation repetition, not seed. Complete two-seed
    # pairs only. A missing seed/repetition prevents confirmatory classification.
    d=tagged(d,conf);eligible=(d.group.eq(d.target)&d.group.isin(['shared','H_private','G_private']))|(d.group.eq('matched5')&d.target.eq('input_std'))
    q=d[eligible&d.valid_fit.eq(True)&d.scenario.ne('independent_blocks')].copy()
    keys=['scenario','rep','group','target','dim'];h=q[q.method.eq('HG7')][keys+['R2']].rename(columns={'R2':'HG7_R2'})
    c=q[q.family.notna()].merge(h,on=keys,validate='many_to_one');c['delta_R2']=c.HG7_R2-c.R2
    ks=keys+['family','width','epochs'];r=c.groupby(ks,as_index=False).agg(n_seeds=('seed_slot','nunique'),HG7_R2=('HG7_R2','first'),FAnchor_R2=('R2','mean'),delta_R2=('delta_R2','mean'),seed_spread=('R2',lambda v:v.max()-v.min()))
    results=[];rng=np.random.default_rng(134)
    for key,z in r.groupby([k for k in ks if k!='rep']):
        z=z[z.n_seeds.eq(len(SLOTS))];v=z.delta_R2.to_numpy();n=len(v)
        if not n:continue
        bs=v[rng.integers(n,size=(boot,n))].mean(1)
        results.append(dict(zip([k for k in ks if k!='rep'],key),n=n,complete=n==reps,HG7_R2=z.HG7_R2.mean(),FAnchor_R2=z.FAnchor_R2.mean(),delta_R2=v.mean(),lo=np.quantile(bs,.025),hi=np.quantile(bs,.975),mean_seed_spread=z.seed_spread.mean(),p=signed_p(v) if n==reps else np.nan))
    out=pd.DataFrame(results)
    if len(out):
        out['p_holm']=holm(out.p);out['direction']=np.select([out.p_holm.lt(.05)&out.delta_R2.gt(TOL),out.p_holm.lt(.05)&out.delta_R2.lt(-TOL)],['HG7','FAnchor'],default='inconclusive');out.loc[~out.complete,'direction']='incomplete'
    return r,out

def bio_summary(d,conf):
    # Sensitivity range across frozen configurations. NOT independent repeats
    # of patients. No p-value pooling, selection, or holdout-trained tuning.
    d=tagged(d,conf);ks=['anchor','cycle','group'];h=d[d.method.eq('HG7')][ks+['MSE']].rename(columns={'MSE':'HG7_MSE'});c=d[d.family.notna()].merge(h,on=ks,validate='many_to_one');c['delta_MSE']=c.MSE-c.HG7_MSE
    return c.groupby(ks+['family'],as_index=False).agg(n_settings=('method','nunique'),HG7_MSE=('HG7_MSE','first'),min_FAnchor_MSE=('MSE','min'),max_FAnchor_MSE=('MSE','max'),min_delta_MSE=('delta_MSE','min'),max_delta_MSE=('delta_MSE','max'),mean_delta_MSE=('delta_MSE','mean'))

def baseline_check(new,old,conf,keys,col):
    q=new.copy(); mapping={n:c['family'] for n,c in conf.items() if c['width']==32 and c['epochs']==100 and c['seed_slot']==0};mapping['HG7']='HG7';q=q[q.method.isin(mapping)].copy();q['method']=q.method.map(mapping)
    # Preserve unexpected missing/multiple rows in the check (left join on new).
    d=q[keys+[col]].merge(old[keys+[col]],on=keys,how='left',suffixes=('_133','_131'),validate='one_to_one');d['delta']=d[col+'_133']-d[col+'_131'];return d

def selftest():
    c=configs();assert len(c)==16 and fit_seed(131,0)==131 and fit_seed(131,1)!=131
    rows=[]
    for rep in range(12):
        for n in ['HG7',*c]:rows.append(dict(scenario='asymmetric_mixing',rep=rep,method=n,group='shared',target='shared',dim=2,valid_fit=True,R2=.9 if n=='HG7' else .5))
    r,s=sim_summary(pd.DataFrame(rows),c,12,199);assert len(s)==8 and s.complete.all() and s.direction.eq('HG7').all();assert np.allclose(s.delta_R2,.4)
    _,s2=sim_summary(pd.DataFrame(rows[:-1]),c,12,199);assert (~s2.complete).sum()==1
    assert np.allclose(holm([.01,.03,.04]),[.03,.06,.06]);assert signed_p([1e-15,-1e-15])==1
    print('PASS: configuration grid, deterministic seeds, seed aggregation, missing-seed gate, Holm and numerical tolerance.')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--script131',type=Path);p.add_argument('--previous',type=Path,default=EDA/'Results/131_bounded_comparator_validation/131_results.zip');p.add_argument('--fanchor',type=Path,default=EDA.parent/'fanchor');p.add_argument('--out',type=Path,default=EDA/'Results/133_fanchor_sensitivity_audit');p.add_argument('--reps',type=int,default=12);p.add_argument('--threads',type=int,default=1);p.add_argument('--simulation-only',action='store_true');p.add_argument('--biology-only',action='store_true');p.add_argument('--self-test',action='store_true');a=p.parse_args()
    if a.self_test:return selftest()
    if a.simulation_only and a.biology_only:p.error('choose one phase')
    if not 5<=a.reps<=50 or a.threads<1:p.error('reps must be 5..50 and threads positive')
    paths=[EDA/'131_bounded_comparator_validation.py',EDA/'131_bounded_comparator_validation_v2.py'];path=a.script131 or next((p for p in paths if p.is_file() and sha(p)==EXPECTED['131']),None)
    if path is None:raise SystemExit('Exact 131 v2 not found. Pass --script131 PATH.')
    inputs={'131':require(path,EXPECTED['131']),'125':require(EDA/'125_adversarial_comparative_validation.py',EXPECTED['125']),'previous':require(a.previous,EXPECTED['previous'])}
    if not a.simulation_only:
        inputs['123']=require(EDA/'123_biological_specificity_and_leakage_audit.py',EXPECTED['123']);inputs['scaffold']=require(EDA/'Results/73_frozen_phenotype_map_input.csv',EXPECTED['scaffold'])
    for f,h in UPSTREAM.items():require(a.fanchor/f,h)
    m=load(path,'s131_133');s=load(inputs['125'],'s125_133');up=m.setup_fanchor(a.fanchor)
    if up['commit']!=COMMIT:raise SystemExit('FAnchor checkout differs from Script 131. Restore the exact commit first.')
    fanchor=adapted_function(m);conf=configs();methods=['HG7',*conf];orig=m.fit
    a.out=a.out.resolve();a.out.mkdir(parents=True,exist_ok=True)
    if any(a.out.iterdir()):raise SystemExit('Output directory must be empty; previous results preserved.')
    cfg=SimpleNamespace(reps=a.reps,n_train=500,n_test=1500,epochs=100,em_iters=500,em_starts=3,threads=a.threads,boot=999,seed=131,out=a.out,fetch_missing=False)
    total=len(conf)*(0 if a.biology_only else len(m.SCENARIOS)*a.reps)+(0 if a.simulation_only else len(conf));count=0
    try:
        from tqdm import tqdm
        progress=tqdm(total=total,desc='133 FAnchor fits',unit='fit')
    except ImportError:progress=None
    def fit(name,x,seed,args,s):
        nonlocal count
        if name=='HG7':return orig(name,x,seed,args,s)
        c=conf[name];actual=fit_seed(seed,c['seed_slot']); local=SimpleNamespace(**vars(args));local.width=c['width'];local.epochs=c['epochs'];start=time.perf_counter()
        try:
            f,info=fanchor(x,actual,local,c['family']=='FAnchor_Cond');return f,dict(info,**{k:v for k,v in c.items() if k!='epochs'},actual_seed=actual,fit_seconds=time.perf_counter()-start)
        finally:
            count+=1
            if progress:progress.update(1)
            elif count%10==0 or count==total:print(f'133 fits {count}/{total}',flush=True)
    m.fit=fit;tables={};errors=[];completed=[]
    try:
        with threadpool_limits(limits=a.threads):
            for phase,fn,skip in [('simulation',m.run_sim,a.biology_only),('biology',m.run_bio,a.simulation_only)]:
                if skip:continue
                try:tables.update(fn(cfg,s,methods,errors));completed.append(phase)
                except Exception:errors.append(dict(stage=phase,error=traceback.format_exc()))
    finally:
        if progress:progress.close()
    lines=['# Script 133 — FAnchor sensitivity audit','',f'Completed: {completed}; recorded failures: {len(errors)}; attempted FAnchor fits: {count}/{total}.',f'Grid: widths {WIDTHS}, epochs {EPOCHS}, seed slots {SLOTS}, both FAnchor variants; {a.reps} original repetitions per scenario. HG7 unchanged.','No test-based selection. Primary simulation inference averages two seeds within each independent repetition and applies one Holm correction across all complete signal-bearing configuration/group comparisons. Per-seed Script 131-format tables are diagnostic, not a separate primary family.']
    with zipfile.ZipFile(a.previous) as z:
        if 'sim_recovery' in tables and len(tables['sim_recovery']):
            d=tables['sim_recovery'];r,q=sim_summary(d,conf,a.reps,cfg.boot);tables['sim_seed_average']=r;tables['sim_sensitivity_primary']=q
            old=pd.read_csv(z.open('131_sim_recovery.csv'));keys=['scenario','rep','method','group','target','dim'];check=baseline_check(d,old,conf,keys,'R2');tables['sim_baseline_reproduction']=check
            lines+=['',f'Baseline reproduction: max HG7 absolute R2 difference {check.loc[check.method.eq("HG7"),"delta"].abs().max():.3g}; max FAnchor absolute R2 difference {check.loc[check.method.ne("HG7"),"delta"].abs().max():.3g}; unmatched rows {check.delta.isna().sum()}. Differences may reflect software/hardware; inspect before claims.']
            if len(q):
                lines+=['',q.groupby(['family','width','epochs','direction']).size().unstack(fill_value=0).to_string()]
                primary=q[q.group.eq('shared')];lines+=['','Shared factor R2, mean over scenario-level estimates (not a pooled test):',primary.groupby(['family','width','epochs'])[['HG7_R2','FAnchor_R2','mean_seed_spread']].mean().to_string()]
                lines+=[f'Expected primary contrast cells: {len(FAMILIES)*len(WIDTHS)*len(EPOCHS)*(len(m.SCENARIOS)-1)*4}; observed {len(q)}; incomplete {int((~q.complete).sum())}.']
        if 'bio_performance' in tables and len(tables['bio_performance']):
            d=tables['bio_performance'];tables['bio_sensitivity_range']=q=bio_summary(d,conf)
            old=pd.read_csv(z.open('131_bio_performance.csv'),dtype={'cycle':str});d=d.copy();d['cycle']=d.cycle.astype(str);keys=['anchor','cycle','method','group','dim'];check=baseline_check(d,old,conf,keys,'MSE');tables['bio_baseline_reproduction']=check
            lines+=['',f'Biology: {len(q)} group/target/period/family ranges; incomplete settings: {int(q.n_settings.ne(len(WIDTHS)*len(EPOCHS)*len(SLOTS)).sum())}. All ranges descriptive; positive delta favours HG7. Max baseline MSE difference {check.delta.abs().max():.3g}; unmatched {check.delta.isna().sum()}.']
            if 'bio_paired' in tables and len(tables['bio_paired']):
                bp=tagged(tables['bio_paired'],conf);bp['direction']=np.select([bp.p_holm.lt(.05)&bp.delta_MSE.gt(TOL),bp.p_holm.lt(.05)&bp.delta_MSE.lt(-TOL)],['HG7','FAnchor'],default='inconclusive');tables['bio_paired']=bp;lines+=['','Per-setting frozen paired tests (one Holm family; same participants, not independent confirmations):',bp.groupby(['family','direction']).size().unstack(fill_value=0).to_string()]
    for k in list(tables):
        if isinstance(tables[k],pd.DataFrame) and 'method' in tables[k] and 'family' not in tables[k]:tables[k]=tagged(tables[k],conf)
    tables['failures']=pd.DataFrame(errors);tables['configurations']=pd.DataFrame([dict(method=k,**v) for k,v in conf.items()])
    lines+=['','Limits: raw-marker adaptation of official FAnchor, not its original embedding task; width/epoch grid is bounded, two seeds do not establish exhaustive robustness. Existing NHANES cycles are not independent populations. No diagnostic utility, causal specificity, or global superiority established. No CHARLS access.']
    rp=a.out/'133_readout.md';zp=a.out/'133_results.zip';rp.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    with zipfile.ZipFile(zp,'w',zipfile.ZIP_DEFLATED) as z:
        for k,v in tables.items():z.writestr('133_'+k+'.csv',v.to_csv(index=False))
    manifest=dict(args=vars(a),configs=conf,completed=completed,errors=len(errors),attempted=count,expected=total,python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,upstream=up,source_hashes={str(p):sha(p) for p in [Path(__file__),*inputs.values()]},output_hashes={p.name:sha(p) for p in (rp,zp)})
    (a.out/'133_manifest.json').write_text(json.dumps(manifest,indent=2,default=str),encoding='utf-8');print('\n'.join(lines));print('Output:',a.out)

if __name__=='__main__':main()
