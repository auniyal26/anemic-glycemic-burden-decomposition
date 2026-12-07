#!/usr/bin/env python3
"""Script 19: matched-panel nonlinear conditional geometry, not causal identification.
Local quadratic ridge vs linear ridge, held-out dataset transfer and independent
within-cohort calibration/test. Exact derivative comparison on synthetic common
support. Three aggregate output files; no participant rows or identifiers saved.
"""
from __future__ import annotations
import argparse, io, json, zipfile, itertools, hashlib
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd


def load(path):
    import importlib.util
    spec=importlib.util.spec_from_file_location(path.stem,path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def norm_weights(w,c,standard):
    w=np.array(w,float,copy=True)
    if standard:
        for j in range(6):
            ix=c==j
            if ix.sum()<1 or w[ix].sum()<=0:raise ValueError('missing age-sex cell')
            w[ix]/=6*w[ix].sum()
    return w/w.sum()


def partition(a,rng,standard):
    x,w,c=a;tr=[];te=[]
    for j in np.unique(c):
        ix=rng.permutation(np.flatnonzero(c==j));cut=int(np.floor(.6*len(ix)))
        if min(cut,len(ix)-cut)<1:raise ValueError('insufficient split support')
        tr.extend(ix[:cut]);te.extend(ix[cut:])
    def sub(ix):
        ix=np.array(ix);return x[ix],norm_weights(w[ix],c[ix],standard),c[ix]
    return sub(tr),sub(te)


def directions(panel,markers):
    if panel=='G3':return [('G_internal',[1,2],[0])]
    return [('H_to_G',list(range(3)),list(range(3,len(markers)))),('G_to_H',list(range(3,len(markers))),list(range(3)))]


def features(x,quadratic):
    cols=[np.ones(len(x)),*x.T]
    if quadratic:cols.extend(x[:,i]*x[:,j] for i in range(x.shape[1]) for j in range(i,x.shape[1]))
    return np.column_stack(cols)


def fit(x,y,w,quadratic,alpha):
    f=features(x,quadratic);p=np.eye(f.shape[1])*alpha;p[0,0]=0
    return np.linalg.solve((f*w[:,None]).T@f+p,(f*w[:,None]).T@y)


def derivatives(b,x,quadratic):
    n,d=x.shape;q=b.shape[1];j=np.broadcast_to(b[1:d+1].T,(n,q,d)).copy();hs=np.zeros((q,d,d))
    if quadratic:
        k=d+1
        for a in range(d):
            for z in range(a,d):
                if a==z:hs[:,a,a]+=2*b[k]
                else:hs[:,a,z]+=b[k];hs[:,z,a]+=b[k]
                k+=1
        j+=np.einsum('qij,nj->nqi',hs,x)
    return j,hs


def combine(prep,keys,mu,sd):
    pops=sorted({k[0] for k in keys});xs=[];ws=[]
    for p in pops:
        kk=[k for k in keys if k[0]==p]
        for k in kk:
            x,w,_=prep[k];xs.append((x-mu)/sd);ws.append(w/len(pops)/len(kk))
    return np.concatenate(xs),np.concatenate(ws)


def weighted_quantile(x,w,qs):
    ix=np.argsort(x);x=x[ix];w=w[ix];return np.interp(qs,(np.cumsum(w)-w/2)/w.sum(),x)


def support_points(x,w,y,v):
    # Intersect central marginal support, then enforce joint empirical 95% ellipsoids.
    lo=np.maximum([weighted_quantile(x[:,i],w,[.1])[0] for i in range(x.shape[1])],[weighted_quantile(y[:,i],v,[.1])[0] for i in range(y.shape[1])])
    hi=np.minimum([weighted_quantile(x[:,i],w,[.9])[0] for i in range(x.shape[1])],[weighted_quantile(y[:,i],v,[.9])[0] for i in range(y.shape[1])])
    if np.any(lo>=hi):return np.empty((0,x.shape[1]))
    points=np.array(list(itertools.product(*[np.linspace(a,b,5) for a,b in zip(lo,hi)])))
    for z,ww in [(x,w),(y,v)]:
        mu=ww@z;d=z-mu;cov=(d*ww[:,None]).T@d;iv=np.linalg.pinv(cov,rcond=1e-10)
        md=lambda t:np.einsum('ni,ij,nj->n',t-mu,iv,t-mu)
        cut=weighted_quantile(md(z),ww,[.95])[0];points=points[md(points)<=cut]
    return points


def cosine(a,b):
    den=np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.sum(a*b)/den) if den>1e-12 else np.nan


def interval(diff,w,c,rng,B,standard):
    vals=[]
    for _ in range(B):
        mult=np.zeros(len(w))
        for j in np.unique(c):
            ix=np.flatnonzero(c==j);mult[ix]=rng.multinomial(len(ix),np.full(len(ix),1/len(ix)))
        vals.append(norm_weights(w*mult,c,standard)@diff)
    return np.quantile(vals,[.025,.975]) if B>=20 else [np.nan,np.nan]


def analyse(prep,panel,mode,scenario,h,s,v,g,alpha,B,rng,tables):
    markers=s.PANELS[panel];standard=mode==s.MODES[1];mom={k:s.moment(a) for k,a in prep.items()}
    for hold in sorted({k[0] for k in prep}):
        keys=s.train_keys(prep,hold);ref=g.reference(mom,keys,s);mu,cv=ref;sd=np.sqrt(np.diag(cv))
        if np.any(sd<=1e-10):raise ValueError('degenerate scale')
        # Frozen Z map for derivative projection of the response component only.
        a,labels=g.map_reference(panel,ref,h,v);a=sd[:,None]*a
        x,w=combine(prep,keys,mu,sd)
        for i,marker in enumerate(markers):
            for j,(group,coordinate) in enumerate(labels):
                tables['reference_map'].append(dict(panel=panel,scenario=scenario,mode=mode,held_out_dataset=hold,marker=marker,reference_mean=float(mu[i]),reference_SD=float(sd[i]),group=group,coordinate=coordinate,coefficient_standardized_input=float(a[i,j])))
        for key in sorted(k for k in prep if k[0]==hold):
            tag=dict(panel=panel,scenario=scenario,mode=mode,dataset=key[0],period=key[1],training_cohorts=';'.join('/'.join(k) for k in keys))
            split_seed=int.from_bytes(hashlib.sha256(repr((19,panel,key)).encode()).digest()[:8],'little')
            cal,test=partition(prep[key],np.random.default_rng(split_seed),standard)
            c,cw,_=cal;t,tw,tc=test;c=(c-mu)/sd;t=(t-mu)/sd
            tables['sample_flow'].append({**tag,'n_training':len(x),'n_calibration':len(c),'n_test':len(t)})
            for direction,ii,oo in directions(panel,markers):
                dt={**tag,'direction':direction};xx=x[:,ii];yy=x[:,oo];cx=c[:,ii];cy=c[:,oo];tx=t[:,ii];ty=t[:,oo]
                fs={};errors={}
                for model,fx,fy,fw in [('LOPO',xx,yy,w),('local_calibration',cx,cy,cw)]:
                    for quad in [False,True]:
                        name='quadratic' if quad else 'linear';b=fit(fx,fy,fw,quad,alpha);fs[model,name]=b
                        pred=features(tx,quad)@b;errors[model,name]=(ty-pred)**2
                        for j,outcome in enumerate([markers[i] for i in oo]+['all_responses']):
                            err=errors[model,name][:,j] if j<len(oo) else errors[model,name].mean(1)
                            base=(ty-(fw@fy))**2;base=base[:,j] if j<len(oo) else base.mean(1)
                            mse=float(tw@err);den=float(tw@base)
                            tables['prediction'].append({**dt,'fit':model,'model':name,'response':outcome,'mse_reference_SD_sq':mse,'baseline_mse':den,'skill_vs_training_mean':1-mse/den if den>1e-15 else np.nan})
                    diff=(errors[model,'linear']-errors[model,'quadratic']).mean(1)
                    lo,hi=interval(diff,tw,tc,rng,B,standard) if scenario=='recorded' and standard else (np.nan,np.nan)
                    tables['gain'].append({**dt,'fit':model,'quadratic_gain':float(tw@diff),'lower':lo,'upper':hi,'n_test':len(t),'bootstrap_replicates':B if scenario=='recorded' and standard else 0})
                pts=support_points(xx,w,cx,cw)
                if len(pts)<5:
                    tables['support_limitations'].append({**dt,'reason':'fewer than five common support grid nodes','n_nodes':len(pts)});continue
                jr,hr=derivatives(fs['LOPO','quadratic'],pts,True);jt,ht=derivatives(fs['local_calibration','quadratic'],pts,True)
                tables['derivative_summary'].append({**dt,'n_nodes':len(pts),'jacobian_cosine':cosine(jr,jt),'jacobian_rmse':float(np.sqrt(np.mean((jr-jt)**2))),'hessian_cosine':cosine(hr,ht),'hessian_rmse':float(np.sqrt(np.mean((hr-ht)**2))),'LOPO_hessian_norm':float(np.linalg.norm(hr)),'local_hessian_norm':float(np.linalg.norm(ht))})
                for q,output in enumerate(oo):
                    for j,inp in enumerate(ii):
                        tables['jacobian'].append({**dt,'response':markers[output],'input':markers[inp],'LOPO_mean':float(jr[:,q,j].mean()),'local_mean':float(jt[:,q,j].mean()),'node_sign_agreement':float(np.mean(np.sign(jr[:,q,j])==np.sign(jt[:,q,j])))})
                        for k in range(j,len(ii)):
                            tables['hessian'].append({**dt,'response':markers[output],'input1':markers[inp],'input2':markers[ii[k]],'LOPO':float(hr[q,j,k]),'local':float(ht[q,j,k])})
                for group in dict.fromkeys(k[0] for k in labels):
                    idx=[i for i,k in enumerate(labels) if k[0]==group];proj=a[np.ix_(oo,idx)]
                    # Only response-mediated component; omits direct predictor loading, whose curvature is zero.
                    rz=np.einsum('nqi,qg->ngi',jr,proj);tz=np.einsum('nqi,qg->ngi',jt,proj)
                    rh=np.einsum('qij,qg->gij',hr,proj);th=np.einsum('qij,qg->gij',ht,proj)
                    tables['Z_geometry'].append({**dt,'group':group,'rank':len(idx),'jacobian_cosine':cosine(rz,tz),'jacobian_rmse':float(np.sqrt(np.mean((rz-tz)**2))),'hessian_cosine':cosine(rh,th),'hessian_rmse':float(np.sqrt(np.mean((rh-th)**2))),'LOPO_curvature_norm':float(np.linalg.norm(rh)),'local_curvature_norm':float(np.linalg.norm(th))})
                for name,b in fs.items():
                    for j,row in enumerate(b):
                        for q,outcome in enumerate(oo):tables['coefficients'].append({**dt,'fit':name[0],'model':name[1],'term_index':j,'term':(['intercept']+[markers[i] for i in ii]+([markers[ii[u]]+'*'+markers[ii[z]] for u in range(len(ii)) for z in range(u,len(ii))] if name[1]=='quadratic' else []))[j],'response':markers[outcome],'coefficient':float(row[q])})


def self_test(h,s,v,g):
    rng=np.random.default_rng(19)
    x=rng.normal(size=(1000,3));y=(2*x[:,0]+x[:,1]*x[:,2]+.4*x[:,0]**2)[:,None];w=np.full(len(x),1/len(x))
    b=fit(x,y,w,True,0);j,hs=derivatives(b,x[:10],True)
    assert np.max(np.abs(features(x,True)@b-y))<1e-10
    assert np.allclose(hs[0],[[.8,0,0],[0,0,1],[0,1,0]])
    for i in range(3):
        eps=np.eye(3)[i]*1e-5;fd=(features(x[:10]+eps,True)@b-features(x[:10]-eps,True)@b)/(2e-5);assert np.allclose(fd,j[:,:,i])
    for panel,markers in s.PANELS.items():
        prep={}
        for pop in ['A','B','C']:
            xx=rng.normal(size=(240,len(markers)));xx[:,-1]+=.3*xx[:,0]+.2*xx[:,0]**2;cc=np.tile(np.arange(6),40);prep[pop,'1']=(xx,np.full(len(xx),1/len(xx)),cc)
        tb={k:[] for k in TABLES};analyse(prep,panel,s.MODES[1],'recorded',h,s,v,g,.01,0,rng,tb)
        assert len(tb['prediction'])>0 and len(tb['derivative_summary'])>0
    print('PASS: analytic Jacobian/Hessian, finite differences, all four synthetic panel pipelines.')

TABLES=('sample_flow','prediction','gain','derivative_summary','jacobian','hessian','Z_geometry','reference_map','coefficients','support_limitations','failures')

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for arg in ('root','nhanes','knhanes-source','midus-source','out'):
        ap.add_argument('--'+arg,type=Path)
    ap.add_argument('--bootstrap',type=int,default=199)
    ap.add_argument('--alpha',type=float,default=.01)
    ap.add_argument('--self-test',action='store_true')
    args=ap.parse_args()
    here=Path(__file__).resolve().parent;root=(args.root or here.parent).resolve()
    base=root/'External_Validation';rb=base/'Results'
    files={13:'13_knhanes_compatibility_audit.py',15:'15_cross_population_pca_cca.py',
        16:'16_cross_population_consensus.py',17:'17_coordinate_semantic_correspondence.py'}
    paths={i:here/f for i,f in files.items()}
    h,s,v=[load(paths[i]) for i in (15,16,17)]
    paths[18]=here/'18_population_deviation_geometry.py';g=load(paths[18])
    if args.self_test:self_test(h,s,v,g);return 0
    if not np.isfinite(args.alpha) or args.alpha<=0:ap.error('alpha must be positive')
    if args.bootstrap<0:ap.error('bootstrap must be nonnegative')
    import pyreadstat
    folders={13:'13_knhanes_compatibility',14:'14_measurement_harmonisation',
        15:'15_cross_population_pca_cca',16:'16_cross_population_consensus',17:'17_coordinate_semantic_correspondence',18:'18_population_deviation_geometry'}
    manifests={i:rb/f/f'{i}_manifest.json' for i,f in folders.items()}
    m={i:v.readjson(p) for i,p in manifests.items()}
    nhpath=args.nhanes or root/'EDA'/'Results'/'73_frozen_phenotype_map_input.csv'
    for key,path in [('script13_manifest',manifests[13]),('script14_manifest',manifests[14]),('nhanes_scaffold',nhpath),('script',paths[15])]:
        if m[15]['source_hashes'][key]!=h.sha(path):ap.error(f'Script15 provenance mismatch: {path.name}')
    for i,j,k in [(16,15,'script15_manifest'),(17,16,'script16_manifest')]:
        if m[i]['source_hashes'][k]!=h.sha(manifests[j]):ap.error(f'Script{i} provenance mismatch')
    for i,k in [(16,'script16'),(17,'script')]:
        if m[i]['source_hashes'][k]!=h.sha(paths[i]) or m[i]['errors']:ap.error(f'Script{i} incomplete or changed')
    if m[18]['source_hashes']['script18']!=h.sha(paths[18]) or m[18]['rows']['failures'] or m[18]['source_hashes']['manifest17']!=h.sha(manifests[17]):ap.error('Script18 incomplete or changed')
    out=(args.out or rb/'19_nonlinear_physiological_geometry').resolve()
    if out.exists() and any(out.iterdir()):ap.error('Output exists: use --out for a new run')
    data={('NHANES',k):d for k,d in h.read_nhanes(nhpath).items()}
    helper=h.import13(paths[13]);source=args.knhanes_source or Path(m[13]['source'])
    for year in range(2019,2025):
        print('Reading KNHANES',year,flush=True)
        rec=[r for r in m[13]['files'] if r['year']==year and r['role']=='ALL' and r['status']=='aggregate_ok']
        if len(rec)!=1:raise RuntimeError(f'{year}: expected exactly one audited source')
        data['KNHANES',str(year)],_,_=h.read_kn(rec[0],source,helper,pyreadstat)
    evidence=[]
    for k in s.SPECS:
        print('Reading',*k,flush=True)
        d,ev=s.read_mid(args.midus_source or root/'data'/'MIDUS'/'raw',k,pyreadstat,h)
        prior=[x for x in m[16]['midus_midja_sources'] if (x['dataset'],x['period'])==k]
        if len(prior)!=1 or prior[0]['sha256']!=ev['sha256']:raise RuntimeError(f'{k}: source changed')
        data[k]=d;evidence.append(ev)
    prior_archive=rb/folders[18]/'18_results.zip'
    if h.sha(prior_archive)!=m[18]['output_hashes']['18_results.zip']:ap.error('Script18 archive mismatch')
    with zipfile.ZipFile(prior_archive) as z:old=pd.read_csv(z.open('sample_flow.csv'),encoding='utf-8-sig')
    tables={k:[] for k in TABLES}
    for scenario in ('recorded','alternative_HbA1c'):
        for panel in s.PANELS:
            if scenario!='recorded' and panel not in ('HG4','HG5'):continue
            for mode in s.MODES:
                tag=dict(panel=panel,scenario=scenario,mode=mode);print('Modelling',panel,scenario,mode,flush=True)
                try:
                    prep,_=v.prepare(s,data,panel,scenario,mode)
                    prior=old[(old.panel==panel)&(old.scenario==scenario)&(old['mode']==mode)]
                    if {(str(r.dataset),str(r.period)):int(r.n) for r in prior.itertuples()}!={k:len(a[0]) for k,a in prep.items()}:raise ValueError('Script18 sample coverage mismatch')
                    # Stable bootstrap seed by panel; cohort split uses independent deterministic seed. Alternative assay missingness may change the eligible sample.
                    rng=np.random.default_rng(19+list(s.PANELS).index(panel))
                    analyse(prep,panel,mode,scenario,h,s,v,g,args.alpha,args.bootstrap,rng,tables)
                except Exception as e:tables['failures'].append({**tag,'error':str(e)})
    out.mkdir(parents=True,exist_ok=True);archive=out/'19_results.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for key,rows in tables.items():z.writestr(key+'.csv',pd.DataFrame(rows or [{'status':'no_rows'}]).to_csv(index=False).encode('utf-8-sig'))
    notes=['Exploratory quadratic conditional mean models, not a nonlinear invertible HG map or causal mechanism. G3 predicts HbA1c from FPG/log insulin; no H/G decomposition there.',
           'LOPO scaling and fitting exclude the entire target dataset. Local models use separate 60% calibration samples; all models evaluated on remaining 40%. MIDJA Wave 2 never trains LOPO references; wave-specific local models and tests may overlap people across waves.',
           'Equal population and period training mass; candidate age-sex weights; ridge objective mean weighted loss plus alpha times non-intercept coefficient squared norm. Quadratic features are monomials, not variance-normalised; results are model/penalty dependent.',
           'Derivative units: reference-SD model inputs and outputs; log insulin is already transformed. Quadratic Hessians are constant within each fitted function. Common support grid is synthetic, intersecting central marginal ranges and empirical covariance ellipsoids; not proof of joint positivity.',
           'Z derivative projections are response-mediated terms in a frozen LOPO linear basis, not causal effects. Private axes can be nonunique; curvature in a group is basis/scale dependent. Zero response loading implies zero projected curvature.',
           'Paired test-case bootstrap intervals conditional on fixed models, stratified by age-sex; not survey-design inference, no multiplicity correction. No derivative confidence intervals. No time trajectories inferred from cross-sectional measurements.',
           'Candidate harmonisation and assay/fasting equivalence remain provisional. No raw data, individual predictions or participant IDs saved.']
    lines=['# Script 19 — Nonlinear physiological geometry','','Recorded, age-sex candidate-weighted results. Positive gain = quadratic improves over linear on identical held-out rows.','', '| Panel | Dataset | Period | Direction | LOPO gain | Local gain | Jacobian cosine | Hessian cosine |','|---|---|---|---|---:|---:|---:|---:|']
    for r in tables['gain']:
        if r['scenario']!='recorded' or r['mode']!=s.MODES[1] or r['fit']!='LOPO':continue
        keys=('panel','scenario','mode','dataset','period','direction');match=lambda t:all(t[k]==r[k] for k in keys)
        loc=next((t['quadratic_gain'] for t in tables['gain'] if match(t) and t['fit']=='local_calibration'),np.nan)
        d=next((t for t in tables['derivative_summary'] if match(t)),{})
        lines.append(f"| {r['panel']} | {r['dataset']} | {r['period']} | {r['direction']} | {r['quadratic_gain']:.5f} | {loc:.5f} | {d.get('jacobian_cosine',np.nan):.4f} | {d.get('hessian_cosine',np.nan):.4f} |")
    lines+=['',*[f'- {k}: {len(rows)}' for k,rows in tables.items()],'',*['- '+n for n in notes]]
    report=out/'19_readout.md';report.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    manifest=dict(script=Path(__file__).name,created_utc=datetime.now(timezone.utc).isoformat(),versions=dict(numpy=np.__version__,pandas=pd.__version__,pyreadstat=pyreadstat.__version__),source_hashes={**{f'script{i}':h.sha(p) for i,p in paths.items()},**{f'manifest{i}':h.sha(p) for i,p in manifests.items()},'script19':h.sha(Path(__file__)),'nhanes_scaffold':h.sha(nhpath),'script18_archive':h.sha(prior_archive)},output_hashes={archive.name:h.sha(archive),report.name:h.sha(report)},midus_midja_sources=evidence,panels=s.PANELS,alpha=args.alpha,bootstrap=args.bootstrap,seed=19,analysis_confirmatory=False,rows={k:len(rows) for k,rows in tables.items()},notes=notes)
    (out/'19_manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print('\n'.join(lines));print('Results:',out);return int(bool(tables['failures']))

if __name__=='__main__':raise SystemExit(main())
