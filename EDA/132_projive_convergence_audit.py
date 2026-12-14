#!/usr/bin/env python3
"""132 | Numerical convergence audit for the adapted ProJIVE model in Script 131.
Run inside the same repository/environment as 131. This is NOT official ProJIVE.
No participant-level export, no manuscript modifications, no overwrite.
"""
from pathlib import Path
import argparse, importlib.util, sys, hashlib, json, time, traceback, zipfile, re
import numpy as np
import pandas as pd
from scipy.optimize import minimize, check_grad
from threadpoolctl import threadpool_limits

EDA=Path(__file__).resolve().parent
MASK=np.ones((7,5),dtype=bool); MASK[:4,4]=False; MASK[4:,2:4]=False
FLOOR=np.log(1e-6)

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p,n):
    spec=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(spec); sys.modules[n]=m; spec.loader.exec_module(m); return m

def unpack(v):
    W=np.zeros((7,5)); W[MASK]=v[:-2]; psi=np.repeat(np.exp(v[-2:]),[4,3]); return W,psi

def objective(v,S):
    W,psi=unpack(v); C=W@W.T+np.diag(psi)
    L=np.linalg.cholesky(C); inv=np.linalg.solve(L.T,np.linalg.solve(L,np.eye(7)))
    f=np.log(np.diag(L)).sum()+.5*np.sum(inv*S)
    G=.5*(inv-inv@S@inv); grad=2*G@W
    g=np.r_[grad[MASK],psi[0]*np.trace(G[:4,:4]),psi[4]*np.trace(G[4:,4:])]
    return float(f),g

def projected_gradient(v,g):
    g=g.copy(); g[-2:]=np.where((v[-2:]<=FLOOR+1e-8)&(g[-2:]>0),0,g[-2:]);return float(np.max(np.abs(g)))

def fit_model(x,seed,max_iter=3000,starts=6,tol=1e-5):
    # Same standardized Gaussian likelihood, shared/private zero pattern, block-isotropic
    # noise and 1e-6 variance floor as 131. Only the numerical optimiser changes.
    mu=x.mean(0); sd=x.std(0)
    if np.any(sd<1e-12): raise ValueError('constant input')
    t=(x-mu)/sd; S=t.T@t/len(t); rng=np.random.default_rng(seed)
    bounds=[(None,None)]*int(MASK.sum())+[(FLOOR,None)]*2
    records=[]; candidates=[]
    for k in range(starts):
        W=np.zeros((7,5)); W[:4,:4]=rng.normal(0,.35,(4,4)); W[4:,[0,1,4]]=rng.normal(0,.35,(3,3)); v=np.r_[W[MASK],np.log([.5,.5])]
        r=minimize(objective,v,args=(S,),jac=True,method='L-BFGS-B',bounds=bounds,options={'maxiter':max_iter,'ftol':1e-14,'gtol':1e-9,'maxls':80,'maxcor':20})
        f,g=objective(r.x,S); pg=projected_gradient(r.x,g); ll=-len(t)*(f+3.5*np.log(2*np.pi)); w,psi=unpack(r.x)
        valid=bool(np.isfinite(f) and pg<=tol)
        records.append(dict(start=k,iterations=int(r.nit),converged=valid,optimizer_success=bool(r.success),message=str(r.message),loglik=float(ll),projected_gradient=pg,noise_H=float(psi[0]),noise_G=float(psi[4]),likelihood_decreases=0))
        candidates.append((float(ll),r.x.copy()))
    # Do not cherry-pick a lower-likelihood converged start: the maximum likelihood start must pass.
    chosen=max(range(starts),key=lambda k:candidates[k][0]); W,psi=unpack(candidates[chosen][1]); V=np.linalg.inv(np.eye(5)+(W.T/psi)@W)
    def transform(y):
        z=(((y-mu)/sd)/psi)@W@V
        return {'shared':z[:,:2],'H_private':z[:,2:4],'G_private':z[:,4:5],'all':z}
    transform.loadings=W.copy()
    d=records[chosen]
    return transform,dict(starts=records,selected_start=chosen,converged=d['converged'],loglik=d['loglik'],projected_gradient=d['projected_gradient'],optimizer_success=d['optimizer_success'],solver='L-BFGS-B analytic marginal likelihood; monotonic EM check not applicable')

def selftest():
    rng=np.random.default_rng(132); W=rng.normal(size=(7,5)); W[~MASK]=0; x=rng.normal(size=(500,5))@W.T+rng.normal(0,.4,(500,7)); t=(x-x.mean(0))/x.std(0); S=t.T@t/len(t)
    v=np.r_[W[MASK],np.log([.5,.5])]; err=check_grad(lambda v:objective(v,S)[0],lambda v:objective(v,S)[1],v)
    assert err<1e-5,err
    f,d=fit_model(x,132,3000,3); assert d['converged'],d; assert f(x[:10])['all'].shape==(10,5)
    print('PASS gradient finite differences:',err,'projected gradient:',d['projected_gradient'])

def old_ll(row):
    # Script 131 serialized Python reprs, including np.float64(...).
    vals=re.findall(r"['\"]loglik['\"]:\s*(?:np\.float64\()?([-+0-9.eE]+)",str(row['starts']))
    return float(vals[int(row['selected_start'])]) if vals else np.nan

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--script131',type=Path); p.add_argument('--previous',type=Path,default=EDA/'Results/131_bounded_comparator_validation/131_results.zip');p.add_argument('--out',type=Path,default=EDA/'Results/132_projive_convergence_audit');p.add_argument('--starts',type=int,default=6);p.add_argument('--iters',type=int,default=3000);p.add_argument('--simulation-only',action='store_true');p.add_argument('--self-test',action='store_true');a=p.parse_args()
    if a.self_test:return selftest()
    paths=[EDA/'131_bounded_comparator_validation.py',EDA/'131_bounded_comparator_validation_v2.py']
    expected='174051d8daf80feecd2ff412646f5e6a0499b5754ed8d3b63958f361793abfe6'
    path=a.script131 or next((x for x in paths if x.is_file() and sha(x)==expected),None)
    if path is None or sha(path)!=expected:raise SystemExit('Exact Script 131 v2 required (pass --script131); no output written.')
    if not a.previous.is_file():raise SystemExit('Prior results ZIP missing; pass --previous PATH.')
    if sha(a.previous)!='01bdae68b58034e3dc1b0d21fc64181432fead97e35b1f05dcfb7d4dba539294':raise SystemExit('Prior ZIP hash differs from the uploaded 131 archive; no output written.')
    m=load(path,'s131_132'); s=load(EDA/'125_adversarial_comparative_validation.py','s125_132');
    if sha(EDA/'125_adversarial_comparative_validation.py')!='088f0472f0e66d02c9a844fca70b6dc5375f506d324cf81de9e6d909f274b6cb':raise SystemExit('Script 125 changed since 131; exact reproduction not established.')
    if not a.simulation_only:
        for file, expected_hash in [('123_biological_specificity_and_leakage_audit.py','b2e0d7287c704fb795dbd0ba7195b9d69fb99125866b7fca2ed34cfa3c90c5f8'),('Results/73_frozen_phenotype_map_input.csv','92b1266d63e8841f173683b01a42a5051db6434c03fd3ecc895b872af2a92962')]:
            f=EDA/file
            if not f.is_file() or sha(f)!=expected_hash:raise SystemExit(f'Biology input differs from 131: {file}. Use --simulation-only or restore exact input.')
    a.out=a.out.resolve();a.out.mkdir(parents=True,exist_ok=True)
    if any(a.out.iterdir()):raise SystemExit('Use a new empty --out directory; existing results preserved.')
    # Retain the identical 131 generators, seeds, metrics, reference and bootstrap settings.
    from types import SimpleNamespace
    cfg=SimpleNamespace(reps=50,n_train=500,n_test=1500,epochs=100,em_iters=a.iters,em_starts=a.starts,threads=1,boot=999,seed=131,out=a.out,fetch_missing=False)
    original_fit=m.fit
    count=0
    def fit(name,x,seed,args,s):
        nonlocal count
        if name!='ProJIVE_EM':return original_fit(name,x,seed,args,s)
        start=time.perf_counter(); f,d=fit_model(x,seed,a.iters,a.starts);count+=1
        if count%10==0 or count==401:print(f'132 ProJIVE fit {count}/{400 if a.simulation_only else 401}; last stationary={d["converged"]}',flush=True)
        return f,dict(d,fit_seconds=time.perf_counter()-start)
    m.fit=fit
    errors=[];tables={};methods=['HG7','ProJIVE_EM'];completed=[]
    with threadpool_limits(limits=1):
        for phase,fn in [('simulation',m.run_sim),('biology',m.run_bio)]:
            if phase=='biology' and a.simulation_only:continue
            try:tables.update(fn(cfg,s,methods,errors));completed.append(phase)
            except Exception:errors.append(dict(stage=phase,error=traceback.format_exc()))
    with zipfile.ZipFile(a.previous) as z:
        for oldname,newname,keys in [('fit_diagnostics','fit_diagnostics',['scenario','rep','method']),('bio_fit_diagnostics','bio_fit_diagnostics',['method'])]:
            if newname not in tables:continue
            old=pd.read_csv(z.open('131_'+oldname+'.csv'));old=old[old.method=='ProJIVE_EM'].copy();old['old_loglik']=old.apply(old_ll,axis=1); old=old[keys+['old_loglik','converged']].rename(columns={'converged':'old_converged'})
            q=tables[newname];q=q[q.method=='ProJIVE_EM'].copy();q=q.merge(old,on=keys,how='outer',validate='one_to_one');q['likelihood_gain']=q.loglik-q.old_loglik;q['not_worse_than_old']=q.likelihood_gain.ge(-1e-5);q['audit_pass']=q.converged.eq(True)&q.not_worse_than_old;tables['comparison_'+newname]=q
        if 'sim_recovery' in tables:
            old=pd.read_csv(z.open('131_sim_recovery.csv'));new=tables['sim_recovery'];keys=['scenario','rep','method','group','target','dim'];cols=keys+['R2','valid_fit'];q=new[cols].merge(old[cols],on=keys,suffixes=('_new','_old'),validate='one_to_one');q['delta_R2_new_minus_old']=q.R2_new-q.R2_old;tables['same_rep_recovery']=q
    tables['failures']=pd.DataFrame(errors);lines=['# Script 132 — adapted ProJIVE convergence audit','',f'Completed phases: {completed}; failures: {len(errors)}.','Same Gaussian model as Script 131; direct marginal likelihood optimisation with analytic gradient. This is not an official R replication. No change to HG7.']
    for name in ['comparison_fit_diagnostics','comparison_bio_fit_diagnostics']:
        if name in tables:
            q=tables[name];lines+=['',f'{name}: {len(q)} fits; previously converged {int(q.old_converged.eq(True).sum())}; new stationary {int(q.converged.eq(True).sum())}; audit passes (stationary and likelihood not worse) {int(q.audit_pass.sum())}.']
            if 'scenario' in q:lines+=['',q.groupby('scenario').audit_pass.agg(['sum','count']).to_string()]
    if 'same_rep_recovery' in tables:
        q=tables['same_rep_recovery'];h=q[q.method=='HG7'];lines+=[f'\nHG7 same-repetition maximum absolute R2 difference: {h.delta_R2_new_minus_old.abs().max():.3g} ({len(h)} rows).']
    for k,col in [('sim_paired','delta_R2'),('bio_paired','delta_MSE')]:
        if k in tables and len(tables[k]):
            q=tables[k];sig=q.p_holm.lt(.05);lines+=[f'\n{k}: {len(q)} targeted contrasts; HG7 favoured {int((sig&q[col].gt(1e-10)).sum())}, comparator favoured {int((sig&q[col].lt(-1e-10)).sum())}. Holm applies to this targeted family only.']
    lines+=['','Check convergence AND comparison likelihood gates before interpreting paired estimates. Any failure requires review, not silent exclusion. The direct solver is not a global-optimality proof. FAnchor seed/width sensitivity is a separate audit. No independent population validation.']
    rp=a.out/'132_readout.md';rp.write_text('\n'.join(lines)+'\n',encoding='utf-8');zp=a.out/'132_results.zip'
    with zipfile.ZipFile(zp,'w',zipfile.ZIP_DEFLATED) as z:
        for name,q in tables.items():z.writestr('132_'+name+'.csv',q.to_csv(index=False))
    (a.out/'132_manifest.json').write_text(json.dumps(dict(args=vars(a),completed=completed,errors=len(errors),source_hashes={str(x):sha(x) for x in [Path(__file__),path,EDA/'125_adversarial_comparative_validation.py',a.previous]},output_hashes={x.name:sha(x) for x in [rp,zp]}),default=str,indent=2),encoding='utf-8');print('\n'.join(lines));print(a.out)

if __name__=='__main__':main()
