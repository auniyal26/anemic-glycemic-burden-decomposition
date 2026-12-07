#!/usr/bin/env python3
"""Script 18: matched-panel population deviation in frozen physiological coordinates.
Three outputs: readout, aggregate ZIP, provenance JSON. Raw data stay local.
Exploratory candidate harmonisation, not causal or survey-design inference.
"""
from __future__ import annotations
import argparse, json, io, zipfile
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd

def load(path):
    import importlib.util
    spec=importlib.util.spec_from_file_location(path.stem,path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def symmetric_power(c,power):
    c=(c+c.T)/2
    v,u=np.linalg.eigh(c)
    if v.min()<=max(v.max()*1e-12,1e-15):raise ValueError("Non-positive or ill-conditioned covariance")
    return (u*v**power)@u.T

def reference(mom,keys,s):
    if not keys:raise ValueError("Empty reference")
    pops=sorted({k[0] for k in keys})
    mu=np.mean([np.mean([mom[k][0] for k in keys if k[0]==p],axis=0) for p in pops],axis=0)
    return mu,s.mean_cov(keys,mom)

def map_reference(panel,ref,h,v):
    mu,c=ref;sd=np.sqrt(np.diag(c));rc=c/np.outer(sd,sd)
    _,groups=v.basis(rc,panel,h)
    a=np.column_stack(list(groups.values()))/sd[:,None]
    # Unit marginal variances, but unselected canonical pairs can leave
    # cross-covariance between the two restricted groups.
    a=a/np.sqrt(np.diag(a.T@c@a))
    if np.linalg.matrix_rank(a)!=len(c):raise ValueError("Reference map not full rank")
    labels=[(name,j+1) for name,g in groups.items() for j in range(g.shape[1])]
    return a,labels

def distance(ref,target,a,labels):
    mr,cr=ref;mt,ct=target
    # Symmetric whitening in frozen Z frame; can mix restricted coordinates
    # if unselected canonical pairs remain correlated. Bootstrap keeps axes fixed.
    w=symmetric_power(a.T@cr@a,-.5)
    delta=(mt-mr)@a@w
    c=w@a.T@ct@a@w;c=(c+c.T)/2
    ev=np.linalg.eigvalsh(c)
    if ev.min()<=max(ev.max()*1e-12,1e-15):raise ValueError("Degenerate target covariance")
    d=symmetric_power(c,.5)-np.eye(len(c))
    mean=delta**2;cov=np.sum(d*d,axis=1)
    total=float(mean.sum()+cov.sum())
    metrics=dict(mean_mahalanobis_sq=float(mean.sum()),covariance_bures_sq=float(cov.sum()),
        whitened_W2_sq=total,whitened_W2=float(np.sqrt(total)),
        gaussian_KL_target_to_ref=float(.5*(np.trace(c)+mean.sum()-len(c)-np.log(ev).sum())),
        covariance_eigen_min=float(ev.min()),covariance_eigen_max=float(ev.max()),reference_Z_whitening_max_mixing=float(np.max(np.abs(w-np.diag(np.diag(w))))))
    groups=[]
    for name in dict.fromkeys(k[0] for k in labels):
        idx=[i for i,k in enumerate(labels) if k[0]==name]
        ag=a[:,idx]; wg=symmetric_power(ag.T@cr@ag,-.5); dg=(mt-mr)@ag@wg
        cg=wg@ag.T@ct@ag@wg; bg=symmetric_power(cg,.5)-np.eye(len(idx))
        groups.append(dict(group=name,rank=len(idx),marginal_group_W2_sq=float(dg@dg+np.sum(bg*bg)),mean_sq=float(mean[idx].sum()),
            covariance_sq=float(cov[idx].sum()),total_sq=float((mean[idx]+cov[idx]).sum()),
            share_of_W2_sq=float((mean[idx]+cov[idx]).sum()/total) if total>1e-20 else np.nan))
    coordinates=[dict(group=k[0],coordinate=k[1],mean_shift_reference_SD=float(delta[i]),
        variance_ratio=float(c[i,i]),native_Z_mean_shift_SD=float(((mt-mr)@a)[i]/np.sqrt((a.T@cr@a)[i,i])),native_Z_variance_ratio=float((a.T@ct@a)[i,i]/(a.T@cr@a)[i,i]),mean_sq=float(mean[i]),covariance_sq=float(cov[i]))
        for i,k in enumerate(labels)]
    # Full-dimensional distance is invariant to orthogonal changes of the
    # whitened coordinate basis; group allocation is not.
    assert np.isclose(sum(g['total_sq'] for g in groups),total,rtol=1e-9,atol=1e-10)
    return metrics,groups,coordinates

def check(h,v,s):
    rng=np.random.default_rng(18)
    for panel,markers in s.PANELS.items():
        n=len(markers);x=rng.normal(size=(1000,n));x[:,-1]+=.5*x[:,0]
        c=np.cov(x,rowvar=False);m=np.zeros(n);ref=(m,c);a,l=map_reference(panel,ref,h,v)
        z,_,_=distance(ref,ref,a,l);assert z['whitened_W2_sq']<1e-20
        target=(np.ones(n)*.2,2*c);d,g,_=distance(ref,target,a,l)
        assert np.isclose(d['covariance_bures_sq'],n*(np.sqrt(2)-1)**2)
        assert np.isclose(d['mean_mahalanobis_sq'],target[0]@np.linalg.solve(c,target[0]))
        q=np.linalg.qr(rng.normal(size=(n,n)))[0]
        assert np.isclose(d['whitened_W2_sq'],distance(ref,target,a@q,l)[0]['whitened_W2_sq'])
    print('PASS: all four panels; identity, analytic distance, additive allocation, rotation invariance.')

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for arg in ('root','nhanes','knhanes-source','midus-source','out'):
        ap.add_argument('--'+arg,type=Path)
    ap.add_argument('--bootstrap',type=int,default=199)
    ap.add_argument('--self-test',action='store_true')
    args=ap.parse_args()
    here=Path(__file__).resolve().parent;root=(args.root or here.parent).resolve()
    base=root/'External_Validation';rb=base/'Results'
    files={13:'13_knhanes_compatibility_audit.py',15:'15_cross_population_pca_cca.py',
        16:'16_cross_population_consensus.py',17:'17_coordinate_semantic_correspondence.py'}
    paths={i:here/f for i,f in files.items()}
    h,s,v=[load(paths[i]) for i in (15,16,17)]
    if args.self_test:check(h,v,s);return 0
    if args.bootstrap<0:ap.error('bootstrap must be nonnegative')
    import pyreadstat
    folders={13:'13_knhanes_compatibility',14:'14_measurement_harmonisation',
        15:'15_cross_population_pca_cca',16:'16_cross_population_consensus',17:'17_coordinate_semantic_correspondence'}
    manifests={i:rb/f/f'{i}_manifest.json' for i,f in folders.items()}
    m={i:v.readjson(p) for i,p in manifests.items()}
    nhpath=args.nhanes or root/'EDA'/'Results'/'73_frozen_phenotype_map_input.csv'
    for key,path in [('script13_manifest',manifests[13]),('script14_manifest',manifests[14]),('nhanes_scaffold',nhpath),('script',paths[15])]:
        if m[15]['source_hashes'][key]!=h.sha(path):ap.error(f'Script15 provenance mismatch: {path.name}')
    for i,j,k in [(16,15,'script15_manifest'),(17,16,'script16_manifest')]:
        if m[i]['source_hashes'][k]!=h.sha(manifests[j]):ap.error(f'Script{i} provenance mismatch')
    for i,k in [(16,'script16'),(17,'script')]:
        if m[i]['source_hashes'][k]!=h.sha(paths[i]) or m[i]['errors']:ap.error(f'Script{i} incomplete or changed')
    out=(args.out or rb/'18_population_deviation_geometry').resolve()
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
    prev=rb/folders[17]/'17_sample_flow.csv';old=pd.read_csv(prev,encoding='utf-8-sig')
    tables={k:[] for k in ('distances','group_deviation','coordinates','marker_shift','reference_map','bootstrap','sample_flow','failures')}
    rng=np.random.default_rng(18)
    for scenario in ('recorded','alternative_HbA1c'):
        for panel in s.PANELS:
            if scenario!='recorded' and panel not in ('HG4','HG5'):continue
            for mode in s.MODES:
                tag=dict(panel=panel,scenario=scenario,mode=mode)
                print('Quantifying',panel,scenario,mode,flush=True)
                try:
                    prep,_=v.prepare(s,data,panel,scenario,mode)
                    prior=old[(old.panel==panel)&(old.scenario==scenario)&(old['mode']==mode)]
                    if set(zip(prior.dataset,prior.period.astype(str)))!=set(prep):raise ValueError('Script17 cohort coverage differs')
                    for k,a in prep.items():
                        n=prior[(prior.dataset==k[0])&(prior.period.astype(str)==k[1])].n
                        if len(n)!=1 or int(n.iloc[0])!=len(a[0]):raise ValueError(f'{k}: sample mismatch')
                        tables['sample_flow'].append({**tag,'dataset':k[0],'period':k[1],'n':len(a[0])})
                    mom={k:s.moment(a) for k,a in prep.items()}
                    specs=[('historical_NHANES',[('NHANES','2005–2008')],list(prep)),
                           ('all_population_consensus',s.train_keys(prep),list(prep))]
                    specs.extend(('LOPO_'+pop,s.train_keys(prep,pop),[k for k in prep if k[0]==pop]) for pop in sorted({k[0] for k in prep}))
                    for name,keys,targets in specs:
                        ref=reference(mom,keys,s);a,labels=map_reference(panel,ref,h,v)
                        rt={**tag,'reference':name,'training_cohorts':';'.join('/'.join(k) for k in keys)}
                        for j,(group,idx) in enumerate(labels):
                            for i,marker in enumerate(s.PANELS[panel]):
                                tables['reference_map'].append({**rt,'group':group,'coordinate':idx,'marker':marker,'coefficient_model_units':a[i,j],'whitened_coefficient_model_units':(a@symmetric_power(a.T@ref[1]@a,-.5))[i,j],'reference_mean':ref[0][i]})
                        for k in targets:
                            tt={**rt,'dataset':k[0],'period':k[1],'target_in_reference':k in keys}
                            d,g,z=distance(ref,mom[k],a,labels)
                            tables['distances'].append({**tt,**d})
                            tables['group_deviation'].extend({**tt,**r} for r in g)
                            tables['coordinates'].extend({**tt,**r} for r in z)
                            for i,marker in enumerate(s.PANELS[panel]):
                                tables['marker_shift'].append({**tt,'marker':marker,'mean_shift_reference_SD':(mom[k][0][i]-ref[0][i])/np.sqrt(ref[1][i,i])})
                            # Bootstrap LOPO only, on primary standardised assay.
                            # Same draw for shared reference/target keys if applicable.
                            if not(args.bootstrap and name.startswith('LOPO') and mode==s.MODES[1] and scenario=='recorded'):continue
                            acc={};fail=0
                            for b in range(args.bootstrap):
                                try:
                                    bm={j:s.moment(prep[j],rng,True) for j in sorted(set(keys)|{k})}
                                    bd,bg,_=distance(reference(bm,keys,s),bm[k],a,labels)
                                    for metric in ('mean_mahalanobis_sq','covariance_bures_sq','whitened_W2_sq'):
                                        acc.setdefault(('all',metric),[]).append(bd[metric])
                                    for row in bg:
                                        acc.setdefault((row['group'],'total_sq'),[]).append(row['total_sq'])
                                except (ValueError,np.linalg.LinAlgError,FloatingPointError):fail+=1
                            for (group,metric),vals in acc.items():
                                lo,hi=np.quantile(vals,[.025,.975]) if len(vals)>=max(20,.9*args.bootstrap) else (np.nan,np.nan)
                                point=d[metric] if group=='all' else next(r['total_sq'] for r in g if r['group']==group)
                                tables['bootstrap'].append({**tt,'group':group,'metric':metric,'estimate':point,'lower':lo,'upper':hi,'valid_replicates':len(vals),'failed_replicates':fail})
                            if fail:tables['failures'].append({**tt,'stage':'bootstrap','error':f'{fail} failed replicates'})
                except Exception as e:
                    tables['failures'].append({**tag,'stage':'analysis','error':str(e)})
    out.mkdir(parents=True,exist_ok=True)
    archive=out/'18_results.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for key,rows in tables.items():
            z.writestr(key+'.csv',pd.DataFrame(rows or [{'status':'no_rows'}]).to_csv(index=False).encode('utf-8-sig'))
    notes=['Matched panel comparisons only; distances across dimensions or different reference definitions not directly comparable.',
           'Reference mean equal population/equal period; covariance average within-period, not pooled mixture covariance.',
           'Historical and all-population references descriptive; LOPO excludes target dataset; MIDJA Wave 2 never trains.',
           'Whitened Gaussian W2 is mean Mahalanobis squared plus Bures covariance term in reference-whitened space; not empirical full-distribution distance.',
           'Z group allocations partition rowwise squared norm after symmetric whitening; whitening can mix groups. Basis-dependent, not unique biological effects. Marginal group W2 and native Z shifts are separate, non-additive metrics.',
           'Bootstrap refits reference and target moments with fixed point-fit Z axes; conditional on alignment, not survey-design inference.',
           'Assay and fasting equivalence remain provisional; candidate weights; MIDUS/MIDJA selected samples not population-representative.',
           'No causal identification, healthy reference or clinical thresholds. Raw data, IDs and participant scores never exported.',
           'No arbitrary access lock. Reproduction requires lawful source access, exact dependencies and code versions.']
    lines=['# Script 18 — Population deviation geometry','','Exploratory; age 40–74. All-population reference shown for comparability within panel.','',
           '| Panel | Dataset | Period | Mean D² | Covariance B² | W² | Largest whitened allocation |','|---|---|---|---:|---:|---:|---|']
    for r in tables['distances']:
        if r['scenario']!='recorded' or r['mode']!=s.MODES[1] or r['reference']!='all_population_consensus':continue
        gg=[g for g in tables['group_deviation'] if all(g[k]==r[k] for k in ('panel','scenario','mode','reference','dataset','period'))]
        top=max(gg,key=lambda x:x['total_sq'])['group']
        lines.append(f"| {r['panel']} | {r['dataset']} | {r['period']} | {r['mean_mahalanobis_sq']:.4f} | {r['covariance_bures_sq']:.4f} | {r['whitened_W2_sq']:.4f} | {top} |")
    lines+=['',f"- Distance rows: {len(tables['distances'])}",f"- Bootstrap rows: {len(tables['bootstrap'])}",f"- Failures: {len(tables['failures'])}",'',*['- '+x for x in notes]]
    report=out/'18_readout.md';report.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    manifest=dict(script=Path(__file__).name,created_utc=datetime.now(timezone.utc).isoformat(),
        versions=dict(numpy=np.__version__,pandas=pd.__version__,pyreadstat=pyreadstat.__version__),
        source_hashes={**{f'script{i}':h.sha(p) for i,p in paths.items()},**{f'manifest{i}':h.sha(p) for i,p in manifests.items()},
        'script18':h.sha(Path(__file__)),'nhanes_scaffold':h.sha(nhpath),'script17_sample_flow':h.sha(prev)},
        output_hashes={archive.name:h.sha(archive),report.name:h.sha(report)},midus_midja_sources=evidence,
        panels=s.PANELS,bootstrap=args.bootstrap,seed=18,analysis_confirmatory=False,
        rows={k:len(vv) for k,vv in tables.items()},notes=notes)
    (out/'18_manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print('\n'.join(lines));print('Results:',out);return int(bool(tables['failures']))

if __name__=='__main__':raise SystemExit(main())
