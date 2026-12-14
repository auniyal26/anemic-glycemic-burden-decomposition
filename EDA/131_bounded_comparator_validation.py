#!/usr/bin/env python3
"""131 | Bounded HG7 comparator audit: ProJIVE-model EM and official FAnchor adapter.
Place in EDA beside 125_adversarial_comparative_validation.py and 123.
No manuscript edits, no new cohort, no participant-level output.
ProJIVE is a transparent Python implementation of the Gaussian model, NOT the
released R package. FAnchor uses released model code with small raw-marker
adapters, NOT the original pretrained-embedding experiments.
"""
from pathlib import Path
import argparse, hashlib, importlib.util, json, platform, subprocess, sys, time, traceback, zipfile
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, roc_auc_score
from threadpoolctl import threadpool_limits

EDA = Path(__file__).resolve().parent
GROUPS = {'shared':2, 'H_private':2, 'G_private':1}
METHODS = ['HG7','Raw7','DCCA_identity_control','ProJIVE_EM','FAnchor','FAnchor_Cond']
SCENARIOS = ['asymmetric_mixing','nonlinear_coupling','correlated_factors','heteroskedastic','contamination','independent_blocks','projive_model','shared_private_nonlinear']
SOURCES = {'ProJIVE':'https://doi.org/10.1080/10618600.2026.2639081','ProJIVE_code':'https://github.com/thebrisklab/ProJIVE','FAnchor':'https://arxiv.org/abs/2611.36054','FAnchor_code':'https://github.com/vothuckhanhhuyen/fanchor'}

def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec); sys.modules[name]=m; spec.loader.exec_module(m); return m

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def std(x):
    mu=x.mean(0); sd=x.std(0)
    if np.any(sd<1e-12): raise ValueError('constant input')
    return mu,sd

def posterior(x,W,psi):
    # E[z|x] = x Psi^-1 W (I+W'Psi^-1 W)^-1
    V=np.linalg.inv(np.eye(W.shape[1])+(W.T/psi)@W)
    M=(x/psi)@W@V
    return M,V

def loglik(x,W,psi):
    C=W@W.T+np.diag(psi); sign,ld=np.linalg.slogdet(C)
    if sign<=0: raise ValueError('invalid covariance')
    return float(-.5*(len(x)*(x.shape[1]*np.log(2*np.pi)+ld)+np.sum(x*np.linalg.solve(C,x.T).T)))

def projive(x,seed,max_iter=500,starts=3,tol=1e-7):
    # Model: common N(0,I2), private N(0,I2)/N(0,I1), block-isotropic noise.
    # EM M-step enforces zero cross-block private loadings; fit only reference.
    mu,sd=std(x); t=(x-mu)/sd; n=len(t); best=None; diagnostics=[]
    blocks=[(slice(0,4),np.array([0,1,2,3])),(slice(4,7),np.array([0,1,4]))]
    rng=np.random.default_rng(seed)
    for start in range(starts):
        W=np.zeros((7,5)); psi=np.ones(7)*.5
        for sl,ix in blocks: W[sl,ix]=rng.normal(0,.35,(sl.stop-sl.start,len(ix)))
        old=loglik(t,W,psi); converged=False; decreases=0
        for it in range(max_iter):
            M,V=posterior(t,W,psi); E=M.T@M+n*V
            new=np.zeros_like(W); noise=psi.copy()
            for sl,ix in blocks:
                X=t[:,sl]; EX=X.T@M[:,ix]; EE=E[np.ix_(ix,ix)]
                A=np.linalg.solve(EE,EX.T).T; new[sl,ix]=A
                residual=np.sum(X*X)-2*np.sum(A*EX)+np.sum((A@EE)*A)
                noise[sl]=max(float(residual/(n*X.shape[1])),1e-6)
            ll=loglik(t,new,noise)
            if ll<old-1e-7*max(1,abs(old)): decreases+=1
            W,psi=new,noise
            if abs(ll-old)<=tol*max(1,abs(old)): converged=True; break
            old=ll
        diagnostics.append(dict(start=start,iterations=it+1,converged=converged,loglik=ll,noise_H=psi[0],noise_G=psi[4],likelihood_decreases=decreases))
        # Prefer converged starts; if none converge keep best and flag explicitly.
        key=(converged,ll)
        if best is None or key>best[0]: best=(key,W.copy(),psi.copy(),start)
    _,W,psi,chosen=best
    def transform(y):
        z,_=posterior((y-mu)/sd,W,psi)
        return {'shared':z[:,:2],'H_private':z[:,2:4],'G_private':z[:,4:5],'all':z}
    transform.loadings=W.copy()
    return transform,{'starts':diagnostics,'selected_start':chosen,'converged':diagnostics[chosen]['converged']}

def fanchor(x,seed,args,conditional=False):
    import torch
    import torch.nn.functional as F
    from models.fanchor import FAnchorModel
    torch.set_num_threads(args.threads); torch.manual_seed(seed)
    mu,sd=std(x); t=(x-mu)/sd
    # Official synthetic config: additive_matryoshka, detached anchor, Adam,
    # shared/private LR 1e-3/1e-4. Adapt width to small marker panel.
    model=FAnchorModel(embed_dims=(4,3),shared_dim=2,private_dim=2,
        shared_hidden=32,private_hidden=32,decoder_hidden=32,
        shared_layers=3,private_layers=3,decoder_layers=3,share_decoder=True,
        hier_cond=conditional,stop_grad=True,lam=1.,recon_loss_type='additive_matryoshka',cl_loss_type='fanchor')
    opt=model.build_optimizer(lr_shared=1e-3,lr_private=1e-4)
    def blocks(a): return [torch.tensor(a[:,:4],dtype=torch.float32),torch.tensor(a[:,4:],dtype=torch.float32)]
    b=blocks(t); rng=np.random.default_rng(seed)
    model.train()
    for ep in range(args.epochs):
        for ix in np.array_split(rng.permutation(len(t)),max(1,int(np.ceil(len(t)/256)))):
            if len(ix)<2: continue
            opt.zero_grad(); loss,_=model(*(v[ix] for v in b))
            if not torch.isfinite(loss): raise ValueError('nonfinite FAnchor loss')
            loss.backward(); opt.step()
    model.eval()
    def native(y):
        with torch.no_grad():
            s1,p1,s2,p2=model.get_embedding_from_z(*blocks((y-mu)/sd))
            a=F.normalize((F.normalize(s1,dim=-1)+F.normalize(s2,dim=-1))/2,dim=-1)
            return [v.cpu().numpy().astype(float) for v in (a,p1,p2,s1,s2)]
    a,h,g,_,_=native(x); gm=g.mean(0); _,_,vt=np.linalg.svd(g-gm,full_matrices=False); gv=vt[:1].T
    def transform(y):
        a,h,g,s1,s2=native(y); g1=(g-gm)@gv
        return {'shared':a,'H_private':h,'G_private':g1,'all':np.c_[a,h,g], 'G_native2':g,'s1':s1,'s2':s2,'p1':h,'p2':g}
    return transform,{'epochs':args.epochs,'last_batch_loss':float(loss.detach()),'G_private_reduction':'reference-only PCA 2->1; native 2D retained in all'}

def setup_fanchor(path):
    if path is None or not (path/'models'/'fanchor.py').is_file():
        raise FileNotFoundError('Clone FAnchor and pass --fanchor path/to/fanchor')
    sys.path.insert(0,str(path.resolve()))
    import models.fanchor as mod
    if Path(mod.__file__).resolve()!=(path/'models/fanchor.py').resolve(): raise ImportError('wrong models package imported')
    import torch
    return {'torch':torch.__version__,'files':{str(p.relative_to(path)):sha(p) for p in [path/'models/fanchor.py',path/'models/base.py']},'commit':git_head(path)}

def git_head(path):
    try: return subprocess.check_output(['git','-C',str(path),'rev-parse','HEAD'],text=True,stderr=subprocess.DEVNULL).strip()
    except Exception:return None

def fit(name,x,seed,args,s):
    start=time.perf_counter()
    if name=='HG7': f,diag=s.hg_fit(x),{}
    elif name=='ProJIVE_EM': f,diag=projive(x,seed,args.em_iters,args.em_starts)
    elif name=='DCCA_identity_control': f,diag=s.hg_fit(x),{'equivalence_control':True}
    elif name=='Raw7':
        mu,sd=std(x)
        def f(y): return {'all':(y-mu)/sd}
        diag={'neutral_control':True}
    elif name in ('FAnchor','FAnchor_Cond'): f,diag=fanchor(x,seed,args,name=='FAnchor_Cond')
    else: raise ValueError(name)
    return f,dict(diag,fit_seconds=time.perf_counter()-start)

def groups(z):
    if 'shared' not in z: return {'native_all':z['all']}
    d={k:z[k] for k in GROUPS}; d['matched5']=np.column_stack([d[k] for k in GROUPS]); d['native_all']=z['all']
    if 'discordant' in z:d['discordant']=z['discordant']
    return d

def sim_generator(s,rng,n,sc,rot,params):
    if sc=='shared_private_nonlinear':
        a,b,c,d=np.split(rng.normal(size=(n,7)),[2,4,6],axis=1)
        h=np.c_[a,c]; g=np.c_[a,d]
        h=np.tanh(h@rot[0])+rng.normal(0,.1,(n,4));g=np.tanh(g@rot[1])+rng.normal(0,.1,(n,3))
        return np.c_[h,g],{'shared':a,'discordant':b,'H_private':c,'G_private':d}
    if sc!='projive_model':return s.generator(rng,n,sc,rot)
    a,b,c,d=np.split(rng.normal(size=(n,7)),[2,4,6],axis=1)
    A,B,C,D=params
    h=a@A.T+c@B.T+rng.normal(0,.25,(n,4)); g=a@C.T+d@D.T+rng.normal(0,.25,(n,3))
    return np.c_[h@rot[0],g@rot[1]],{'shared':a,'discordant':b,'H_private':c,'G_private':d}

def metrics(y,p,mu,w=None):
    y=np.asarray(y); p=np.asarray(p); w=np.ones(len(y)) if w is None else np.asarray(w); w=w/w.sum()
    if y.ndim==1:y=y[:,None];p=p[:,None]
    mse=float(np.sum(w[:,None]*(y-p)**2)/y.shape[1]); var=float(np.sum(w[:,None]*(y-mu)**2)/y.shape[1])
    return {'R2':1-mse/max(var,1e-20),'RMSE':np.sqrt(mse),'MAE':float(np.sum(w[:,None]*abs(y-p))/y.shape[1])}

def basis(x,center=True):
    x=np.asarray(x,float); x=x-x.mean(0) if center else x
    u,d,_=np.linalg.svd(x,full_matrices=False)
    return u[:,d>max(1e-10,d[0]*1e-8)] if len(d) else u[:,:0]

def chordal(a,b,center=True):
    # Equal-dimensional normalized chordal distance; unequal ranks not compared.
    u,v=basis(a,center),basis(b,center)
    if u.shape[1]!=v.shape[1] or not u.shape[1]: return np.nan
    return float(np.sqrt(np.clip(1-np.linalg.norm(u.T@v,'fro')**2/u.shape[1],0,1)))

def cka(a,b):
    a=a-a.mean(0);b=b-b.mean(0)
    den=np.linalg.norm(a.T@a,'fro')*np.linalg.norm(b.T@b,'fro')
    return float(np.linalg.norm(a.T@b,'fro')**2/den) if den>1e-20 else np.nan

def probe_accuracy(z,v,l,u):
    # Explicit synthetic binary target: sign of first generating coordinate.
    a=(l[:,0]>0).astype(int); b=(u[:,0]>0).astype(int)
    if len(np.unique(a))<2:return np.nan
    sc=StandardScaler().fit(z); model=LogisticRegression(max_iter=1000).fit(sc.transform(z),a)
    return float(model.score(sc.transform(v),b))

def calibration(y,p,w):
    w=w/w.sum(); my=w@y;mp=w@p;vy=w@((y-my)**2);vp=w@((p-mp)**2);cv=w@((y-my)*(p-mp))
    r=cv/np.sqrt(vy*vp) if vy*vp>1e-20 else 0.
    return dict(cal_intercept=my-cv/max(vp,1e-20)*mp if vp>1e-20 else np.nan,cal_slope=cv/vp if vp>1e-20 else np.nan,mean_bias2=(my-mp)**2,slope_error=(np.sqrt(vp)-r*np.sqrt(vy))**2,residual_error=vy*(1-r*r))

def extra_sim(s,a,b,raw_a,raw_b,t,u,x,y,sc,params,rot,sd,mu,f,meta):
    recovery=[]; alignment=[]; gain=[]; loading=[]
    # Original FAnchor-style block probes, plus common groups. No invented native discordance.
    aa=dict(a);bb=dict(b)
    for k in ('s1','s2','p1','p2','G_native2'):
        if k in raw_a:aa[k]=raw_a[k];bb[k]=raw_b[k]
    if 's1' in aa:aa['s_concat']=np.c_[aa['s1'],aa['s2']];bb['s_concat']=np.c_[bb['s1'],bb['s2']]
    for g,z in aa.items():
        v=bb[g]
        for k,l in t.items():
            pred=s.pred(v,s.affine(z,l))
            recovery.append(dict(**meta,group=g,target=k,dim=z.shape[1],accuracy=probe_accuracy(z,v,l,u[k]),R2_test_mean_uniform=float(r2_score(u[k],pred,multioutput='uniform_average')),score_chordal=chordal(v,u[k])))
    for i,g in enumerate(bb):
        for h in list(bb)[i+1:]:
            if g in ('native_all','matched5') or h in ('native_all','matched5'):continue
            alignment.append(dict(**meta,group_a=g,group_b=h,dim_a=bb[g].shape[1],dim_b=bb[h].shape[1],CKA=cka(bb[g],bb[h])))
    if 'shared' in aa:
        for sl,g in [(slice(0,4),'H_private'),(slice(4,7),'G_private')]:
            target=(x[:,sl]-mu[sl])/sd[sl]; truth=(y[:,sl]-mu[sl])/sd[sl]
            def r(z,v): return float(r2_score(truth,s.pred(v,s.affine(z,target)),multioutput='uniform_average'))
            sh=r(aa['shared'],bb['shared']); pr=r(aa[g],bb[g]);both=r(np.c_[aa['shared'],aa[g]],np.c_[bb['shared'],bb[g]])
            gain.append(dict(**meta,group=g,shared_R2=sh,private_R2=pr,joint_R2=both,reconstruction_gain=both-max(sh,pr),decoder='common affine; not original FAnchor MLP'))
        if sc=='projive_model':
            A,B,C,D=params
            for sl,g,truth,ix in [(slice(0,4),'shared',A,[0,1]),(slice(4,7),'shared',C,[0,1]),(slice(0,4),'H_private',B,[2,3]),(slice(4,7),'G_private',D,[4])]:
                j=int(sl.start!=0);true=(rot[j].T@truth)/sd[sl,None]
                # Common decoded loading proxy: joint affine regression on shared+private scores.
                priv='H_private' if j==0 else 'G_private';z=np.c_[aa['shared'],aa[priv]];coef=s.affine(z,(x[:,sl]-mu[sl])/sd[sl])[1:]
                estimated=(coef[:2] if g=='shared' else coef[2:]).T
                loading.append(dict(**meta,group=g,block=j,kind='affine_decoder_proxy',chordal=chordal(estimated,true,False)))
                if hasattr(f,'loadings'):loading.append(dict(**meta,group=g,block=j,kind='native_EM_loading',chordal=chordal(f.loadings[sl][:,ix],true,False)))
    return recovery,alignment,gain,loading

def run_sim(args,s,methods,errors):
    rows=[]; diag=[]; select=[]; probes=[]; align=[]; gains=[]; loadings=[]
    for si,sc in enumerate(SCENARIOS):
        print('131 simulation:',sc,flush=True)
        for rep in range(args.reps):
            rng=np.random.default_rng(np.random.SeedSequence([args.seed,si,rep])); rot=[np.linalg.qr(rng.normal(size=(k,k)))[0] for k in (4,3)]
            # Independent draws, same mixing and rotations for reference/holdout.
            params=[rng.normal(size=(4,2)),rng.normal(size=(4,2)),rng.normal(size=(3,2)),rng.normal(size=(3,1))] if sc=='projive_model' else None
            x,t=sim_generator(s,rng,args.n_train,sc,rot,params); y,u=sim_generator(s,rng,args.n_test,sc,rot,params)
            seed=int(rng.integers(2**31-1)); mu,sd=std(x)
            for name in methods:
                try:
                    f,info=fit(name,x,seed,args,s); raw_a,raw_b=f(x),f(y); a,b=groups(raw_a),groups(raw_b); diag.append(dict(scenario=sc,rep=rep,method=name,**info))
                    valid_fit=bool(info.get('converged',True)) and (name!='ProJIVE_EM' or info['starts'][info['selected_start']]['likelihood_decreases']==0)
                    for g,z in a.items():
                        if s.rank(z)!=z.shape[1] or not np.isfinite(b[g]).all():raise ValueError(f'Invalid group: {g}')
                    e=extra_sim(s,a,b,raw_a,raw_b,t,u,x,y,sc,params,rot,sd,mu,f,dict(scenario=sc,rep=rep,method=name,valid_fit=valid_fit))
                    for dest,src in zip((probes,align,gains,loadings),e):dest.extend(src)
                    for g,z in a.items():
                        v=b[g]; dim=z.shape[1]; rank=s.rank(z)
                        if rank!=dim:raise ValueError(f'{g} rank {rank} != {dim}')
                        targets=dict(t); test=dict(u)
                        if g in ('matched5','native_all'):targets['input_std']=(x-mu)/sd;test['input_std']=(y-mu)/sd
                        rr={}
                        for target,l in targets.items():
                            p=s.pred(v,s.affine(z,l)); rr[target]=metrics(test[target],p,l.mean(0))
                            rows.append(dict(scenario=sc,rep=rep,method=name,group=g,target=target,dim=dim,valid_fit=valid_fit,**rr[target]))
                        if g in GROUPS or g=='discordant':
                            select.append(dict(scenario=sc,rep=rep,method=name,group=g,dim=dim,valid_fit=valid_fit,selectivity=rr[g]['R2']-max(r['R2'] for k,r in rr.items() if k!=g)))
                except Exception as e:errors.append(dict(stage='simulation',scenario=sc,rep=rep,method=name,error=repr(e)))
    d=pd.DataFrame(rows); sel=pd.DataFrame(select); dg=pd.DataFrame(diag)
    paired=[]
    if not d.empty:
        # Primary comparisons: native intended groups + matched5 reconstruction.
        eligible=(d.group.eq(d.target)&d.group.isin(GROUPS))|(d.group.isin(['matched5','native_all'])&d.target.eq('input_std'))
        q=d[eligible&d.scenario.ne('independent_blocks')&d.valid_fit]; keys=['scenario','rep','group','target','dim']
        h=q[q.method.eq('HG7')]; c=q[~q.method.isin(['HG7','DCCA_identity_control'])].merge(h[keys+['R2','RMSE','MAE']],on=keys,suffixes=('','_HG'),validate='many_to_one')
        for key,z in c.groupby(['scenario','method','group','target','dim']):
            v=(z.R2_HG-z.R2).to_numpy(); n=len(v)
            if n<5:continue
            boot=v[np.random.default_rng(args.seed+1).integers(n,size=(args.boot,n))].mean(1)
            paired.append(dict(zip(['scenario','method','group','target','dim'],key),n=n,delta_R2=v.mean(),lo=np.quantile(boot,.025),hi=np.quantile(boot,.975),delta_RMSE=(z.RMSE-z.RMSE_HG).mean(),delta_MAE=(z.MAE-z.MAE_HG).mean(),p=wilcoxon(v).pvalue if np.any(v) else 1.))
    p=pd.DataFrame(paired);s.adjust(p,'p')
    ep=pd.DataFrame(probes); eg=pd.DataFrame(gains); el=pd.DataFrame(loadings)
    extra_pairs=[]
    for tab,ks,cols in [(ep,['group','target','dim'],[('accuracy',1),('R2_test_mean_uniform',1),('score_chordal',-1)]),(eg,['group'],[('reconstruction_gain',1)]),(el[el.kind.eq('affine_decoder_proxy')] if len(el) else el,['group','block','kind'],[('chordal',-1)])]:
        if tab.empty:continue
        q=tab[tab.valid_fit & tab.scenario.ne('independent_blocks')]; keys=['scenario','rep']+ks
        h=q[q.method.eq('HG7')];c=q[~q.method.isin(['HG7','DCCA_identity_control'])].merge(h[keys+[k for k,_ in cols]],on=keys,suffixes=('','_HG'),validate='many_to_one')
        for key,z in c.groupby(['scenario','method']+ks):
            for col,direction in cols:
                v=(direction*(z[col+'_HG']-z[col])).dropna().to_numpy();n=len(v)
                if n<5:continue
                boot=v[np.random.default_rng(args.seed+1).integers(n,size=(args.boot,n))].mean(1)
                extra_pairs.append(dict(zip(['scenario','method']+ks,key),metric=col,n=n,delta_favour_HG=v.mean(),lo=np.quantile(boot,.025),hi=np.quantile(boot,.975),p=wilcoxon(v).pvalue if np.any(v) else 1.))
    extra=pd.DataFrame(extra_pairs);s.adjust(extra,'p')
    ac=pd.DataFrame(align); cp=pd.DataFrame()
    if len(ac):
        keys=['scenario','rep','group_a','group_b','dim_a','dim_b']; q=ac[ac.valid_fit];h=q[q.method.eq('HG7')]
        cp=q[~q.method.isin(['HG7','DCCA_identity_control'])].merge(h[keys+['CKA']],on=keys,suffixes=('','_HG'),validate='many_to_one');cp['CKA_minus_HG']=cp.CKA-cp.CKA_HG

    return {'sim_recovery':d,'sim_selectivity':sel,'fit_diagnostics':dg,'sim_paired':p,'sim_probes':ep,'sim_CKA':ac,'sim_CKA_paired_descriptive':cp,'sim_reconstruction_gain':eg,'sim_loading_chordal':el,'sim_extra_paired':extra}

def run_bio(args,s,methods,errors):
    b=load(EDA/'123_biological_specificity_and_leakage_audit.py','s123_131'); b.OUT=args.out
    d=b.load_scaffold(EDA/'Results/73_frozen_phenotype_map_input.csv');ref=d[d.CYCLE.eq('0506')&b.eligible(d)]
    x=ref[b.RAW].to_numpy(float); samples,frames,coverage=b.build_samples(d,args.fetch_missing)
    maps={}; diag=[]; perf=[]; paired=[]; assoc=[]
    for name in methods:
        try:
            f,info=fit(name,x,args.seed,args,s);diag.append(dict(method=name,**info));maps[name]=f
            if name=='ProJIVE_EM' and (not info['converged'] or info['starts'][info['selected_start']]['likelihood_decreases']):
                del maps[name];errors.append(dict(stage='biology_reference',method=name,error='Selected EM fit did not meet convergence/monotonicity gate; not used for paired biology'))
        except Exception as e:errors.append(dict(stage='biology_reference',method=name,error=repr(e)))
    for anchor in b.ANCHORS:
        if (anchor,'0506') not in samples:continue
        tr=samples[anchor,'0506']; w=tr.W.to_numpy(float); y=tr.Y.to_numpy(float); c=b.covariates(tr,anchor);cm,cs=s.std(c,w);c=(c-cm)/cs
        base=Ridge(alpha=10).fit(c,y,sample_weight=w/w.mean()); fitted={}
        for name,f in maps.items():
            for g,z in groups(f(tr[b.RAW].to_numpy(float))).items():
                if g=='native_all' and name not in ('HG7','Raw7','DCCA_identity_control'):continue # full rank controls only
                try:
                    zm,zw=s.centered_whiten(z,w);model=Ridge(alpha=10).fit(np.c_[c,(z-zm)@zw],y,sample_weight=w/w.mean());fitted[name,g]=(zm,zw,model)
                except Exception as e:errors.append(dict(stage='biology_fit',method=name,anchor=anchor,group=g,error=repr(e)))
        for cy in ('0708','2123'):
            if (anchor,cy) not in samples:continue
            q=samples[anchor,cy]; ww=q.W.to_numpy(float); yy=q.Y.to_numpy(float);cc=(b.covariates(q,anchor)-cm)/cs; baseline=(yy-base.predict(cc))**2;losses={}
            for (name,g),(zm,zw,model) in fitted.items():
                try:
                    z=groups(maps[name](q[b.RAW].to_numpy(float)))[g]; pred=model.predict(np.c_[cc,(z-zm)@zw]);loss=(yy-pred)**2;losses[name,g]=loss
                    perf.append(dict(anchor=anchor,cycle=cy,method=name,group=g,dim=z.shape[1],n=len(q),MSE=np.average(loss,weights=ww),delta_cov_MSE=np.average(baseline-loss,weights=ww),**metrics(yy,pred,np.average(y,weights=w),ww),**calibration(yy,pred,ww/ww.sum())))
                except Exception as e:errors.append(dict(stage='biology_eval',method=name,anchor=anchor,cycle=cy,group=g,error=repr(e)))
            # Conditional relevance in each method's own matched group model; HG7 includes discordance.
            # Unequal group sets are distinct estimands, not direct superiority comparisons.
            for name,f in maps.items():
                try:
                    zz=groups(f(q[b.RAW].to_numpy(float))); gg=[k for k in ('shared','discordant','H_private','G_private') if k in zz]
                    if not gg:continue
                    des=np.c_[np.ones(len(q)),cc,*[zz[k] for k in gg]]; beta,vc,df=b.survey_wls(des,yy,ww,q,frames[cy]);full=b.mse(yy,des@beta,ww);start=1+cc.shape[1]
                    for g in gg:
                        ids=list(range(start,start+zz[g].shape[1]));start+=len(ids);red=np.delete(des,ids,axis=1);reduced=b.mse(yy,red@b.fit_wls(red,yy,ww),ww);_,pv,_=b.wald(beta,vc,ids,df)
                        assoc.append(dict(anchor=anchor,cycle=cy,method=name,group=g,n=len(q),conditioning_groups=';'.join(k for k in gg if k!=g),partial_R2=1-full/max(reduced,1e-20),p=pv))
                except Exception as e:errors.append(dict(stage='conditional_association',method=name,anchor=anchor,cycle=cy,error=repr(e)))
            keys=[(m,g) for m,g in losses if m not in ('HG7','DCCA_identity_control') and ('HG7',g) in losses]
            if keys:
                delta=np.column_stack([losses[k]-losses['HG7',k[1]] for k in keys]);pt,lo,hi=b.bootstrap_contrasts(q,frames[cy],delta,args.boot,np.random.default_rng(args.seed+2))
                for i,(m,g) in enumerate(keys):
                    # Paired loss design-adjusted test, no participant-level export.
                    try:
                        beta,vc,df=b.survey_wls(np.ones((len(q),1)),delta[:,i],ww,q,frames[cy]);_,p,_=b.wald(beta,vc,[0],df)
                    except Exception as e:p=np.nan;errors.append(dict(stage='biology_wald',method=m,group=g,anchor=anchor,cycle=cy,error=repr(e)))
                    paired.append(dict(anchor=anchor,cycle=cy,method=m,group=g,n=len(q),delta_MSE=float(pt[i]),lo=float(lo[i]),hi=float(hi[i]),p=p))
    p=pd.DataFrame(paired);s.adjust(p,'p');a=pd.DataFrame(assoc);s.adjust(a,'p');return {'bio_performance':pd.DataFrame(perf),'bio_paired':p,'bio_fit_diagnostics':pd.DataFrame(diag),'bio_conditional':a}

def self_test():
    rng=np.random.default_rng(131); z=rng.normal(size=(400,5)); W=rng.normal(size=(7,5));W[:4,4]=0;W[4:,2:4]=0;x=z@W.T+rng.normal(0,.4,(400,7))
    f,d=projive(x,131,500,2);a=f(x);assert a['all'].shape==(400,5) and np.isfinite(a['all']).all();assert all(v['likelihood_decreases']==0 for v in d['starts']);assert f(x[:3])['shared'].shape==(3,2)
    assert metrics(x,x,x.mean(0))['R2']==1
    assert chordal(z,z)<1e-7 and abs(cka(z,z)-1)<1e-10
    assert abs(sum(calibration(x[:,0],x[:,0],np.ones(len(x))/len(x))[k] for k in ('mean_bias2','slope_error','residual_error')))<1e-10
    print('PASS: ProJIVE-model EM monotonicity, frozen posterior, shape and metric checks; convergence:',d['converged'])

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--fanchor',type=Path,default=EDA.parent/'fanchor');p.add_argument('--out',type=Path,default=EDA/'Results/131_bounded_comparator_validation');p.add_argument('--reps',type=int,default=50);p.add_argument('--n-train',type=int,default=500);p.add_argument('--n-test',type=int,default=1500);p.add_argument('--epochs',type=int,default=100);p.add_argument('--em-iters',type=int,default=500);p.add_argument('--em-starts',type=int,default=3);p.add_argument('--threads',type=int,default=1);p.add_argument('--boot',type=int,default=999);p.add_argument('--seed',type=int,default=131);p.add_argument('--simulation-only',action='store_true');p.add_argument('--biology-only',action='store_true');p.add_argument('--fetch-missing',action='store_true');p.add_argument('--allow-missing-fanchor',action='store_true');p.add_argument('--self-test',action='store_true');a=p.parse_args()
    if a.self_test:return self_test()
    if a.simulation_only and a.biology_only:p.error('choose one phase')
    if min(a.reps,a.em_starts,a.epochs,a.em_iters,a.threads)<1 or min(a.n_train,a.n_test)<50 or a.boot<199:p.error('invalid settings')
    s=load(EDA/'125_adversarial_comparative_validation.py','s125_131');errors=[];methods=METHODS.copy();upstream={}
    try:upstream=setup_fanchor(a.fanchor)
    except Exception as e:
        if not a.allow_missing_fanchor:raise
        methods=[m for m in methods if not m.startswith('FAnchor')];errors.append(dict(stage='setup',method='FAnchor',error=repr(e)))
    a.out=a.out.resolve();a.out.mkdir(parents=True,exist_ok=True)
    if any(a.out.iterdir()):raise FileExistsError('Use a new empty --out; existing results preserved')
    tables={};completed=[]
    with threadpool_limits(limits=a.threads):
        for phase,fn,skip in [('simulation',run_sim,a.biology_only),('biology',run_bio,a.simulation_only)]:
            if skip:continue
            try:tables.update(fn(a,s,methods,errors));completed.append(phase)
            except Exception:errors.append(dict(stage=phase,error=traceback.format_exc()))
    tables['failures']=pd.DataFrame(errors); zpath=a.out/'131_results.zip'
    with zipfile.ZipFile(zpath,'w',zipfile.ZIP_DEFLATED) as zz:
        for name,d in tables.items():zz.writestr(f'131_{name}.csv',d.to_csv(index=False))
    diag=[tables[k] for k in ['fit_diagnostics','bio_fit_diagnostics'] if k in tables]; d=pd.concat(diag,ignore_index=True) if diag else pd.DataFrame();nc=0
    if 'converged' in d:nc=int(d.converged.eq(False).sum())
    lines=['# Script 131 — Bounded comparator validation','',f'Phases completed: {completed}',f'Methods attempted: {methods}',f'Recorded failures: {len(errors)}; ProJIVE selected fits not converged: {nc}.','', '## Matched comparisons','', 'Positive deltas favour HG7. Marginal intervals are unadjusted; Holm p values are separate. Primary simulation pairs exclude nonconverged or nonmonotonic selected EM fits; raw rows retained. Simulation R2 uses training target mean; matched5 excludes HG7 discordance and reduces FAnchor G-private 2D to 1D using reference PCA. Native totals are unequal and descriptive, except full-rank HG7/Raw7/D-CCA equivalence controls. DCCA_identity_control is the algebraic HG7 identity, not a fresh official D-CCA fit.']
    for key in ['sim_paired','bio_paired']:
        q=tables.get(key,pd.DataFrame());lines+=['',f'### {key}',f'Rows: {len(q)}']
        if len(q) and 'p_holm' in q:
            col={'sim_paired':'delta_R2','sim_extra_paired':'delta_favour_HG','bio_paired':'delta_MSE'}[key]; sig=q.p_holm.lt(.05);lines+=[f'Holm significant favour HG7: {int((sig&q[col].gt(0)).sum())}; favour comparator: {int((sig&q[col].lt(0)).sum())}; remaining: {int((~sig).sum())}.']
    lines+=['','## Interpretation limits','', 'ProJIVE-model EM is an adapted Python implementation, not an official R replication. FAnchor uses released model code with raw-marker inputs and reduced widths. Neither comparator has native discordance; no synthetic competitor discordance is invented. Reconstruction uses a common frozen affine decoder, not each method\'s native decoder. ProJIVE convergence and FAnchor seed/width sensitivity need review before manuscript claims. NHANES holdouts were previously examined. Survey bootstrap intervals condition on fitted maps. Added original-style synthetic probes (test-mean uniform R2, sign classification accuracy, linear CKA), equal-rank normalized chordal distance, standardized loading proxies and native EM loadings, common affine reconstruction gain, conditional survey partial R2 and calibration. Classification labels are synthetic signs only. Loading truth exists only in the declared linear generative setting. CKA is descriptive; lower is not always better. No CMI estimate or exact upstream dataset replication. Reconstruction gain is a complementarity measure, not a standalone quality ranking; extra metric contrasts are exploratory. Future comparator policy: evaluate relevant original metrics, shared scientific estimands, matched budgets, and settings favourable to each method. This audit is exploratory, not a publication gate.']
    rp=a.out/'131_readout.md';rp.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    files=[Path(__file__),EDA/'125_adversarial_comparative_validation.py',EDA/'123_biological_specificity_and_leakage_audit.py',EDA/'Results/73_frozen_phenotype_map_input.csv']
    manifest=dict(evaluation_policy='Relevant original competitor metrics plus common claim-specific metrics, matched dimensions, favourable and adverse settings, report all results; no forced semantic matching.',version='2.0',arguments=vars(a),sources=SOURCES,upstream=upstream,python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,repo_commit=git_head(EDA),input_hashes={str(f):sha(f) for f in files if f.is_file()},methods=methods,completed_phases=completed,failures=len(errors),nonconverged_selected_fits=nc,output_hashes={p.name:sha(p) for p in [rp,zpath]})
    (a.out/'131_manifest.json').write_text(json.dumps(manifest,indent=2,default=str),encoding='utf-8');print('\n'.join(lines));print('Output:',a.out)

if __name__=='__main__':main()
