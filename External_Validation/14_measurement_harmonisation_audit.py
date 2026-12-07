#!/usr/bin/env python3
"""Script 14 | Measurement harmonisation audit (KNHANES 2019–2024).

Uses Script 13's local metadata and source manifest. Produces an explicit
mapping review, panel coverage and provisional eligibility diagnostics.
No participant data, fitted models, pooled estimates or confirmed harmonised
measurements are exported. Official year-specific codebooks must be reviewed
before the mapping can be frozen. Run locally in External_Validation/.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import re
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd

YEARS = range(2019, 2025)
PANELS = {
    'HG7': ['Hb','RBC','MCV','RDW','HbA1c','FPG','Insulin'],
    'HG6_no_RDW': ['Hb','RBC','MCV','HbA1c','FPG','Insulin'],
    'HG5_no_RDW_insulin': ['Hb','RBC','MCV','HbA1c','FPG'],
    'HG4_MIDJA_overlap': ['Hb','RBC','MCV','HbA1c'],
    'G3_MIDUS_overlap': ['HbA1c','FPG','Insulin'],
}
MARKERS = PANELS['HG7']
ANCHORS = ['Ferritin','sTfR','CRP','OGTT']
PHQ = [f'PHQ{i}' for i in range(1,10)]
CONCEPTS = MARKERS + ANCHORS + ['Age','Sex','BMI','Pregnancy','Fasting_hours',
    'Creatinine','eGFR','Education','Income','Smoking','Diabetes','Cognition',
    'PHQ_total','Depression_other','ID','Stratum','PSU','Weight_interview_exam',
    'Weight_exam','Weight_other','Retinal'] + PHQ
TARGET_UNITS = {'Hb':'g/dL','RBC':'10^6/uL','MCV':'fL','RDW':'% (RDW-CV)',
    'HbA1c':'% (NGSP)','FPG':'mg/dL','Insulin':'uIU/mL before natural log',
    'Ferritin':'ug/L','sTfR':'mg/L (assay comparability required)',
    'CRP':'mg/L','OGTT':'mg/dL (2 h)','Age':'years','BMI':'kg/m^2',
    'Fasting_hours':'hours','Creatinine':'mg/dL','eGFR':'mL/min/1.73 m^2'}
# These are ADDITIONAL metadata search hints, not verified mappings.
EXTRA = {'Fasting_hours': ['HE_ft','HE_fasting_time','HE_fastinghour'],
         'Pregnancy':['HE_prg','HE_preg','HE_pregnancy','HE_PREG'],
         'Insulin':['HE_insulin','HE_ins','HE_insu'],
         'PHQ_total':['BP_PHQ','BP_PHQ_total','BP_PHQ9','BP_PHQ_sum'],
         'Cognition':[]}

def load13(path):
    spec = importlib.util.spec_from_file_location('knhanes13', path)
    if spec is None or spec.loader is None: raise RuntimeError(f'Cannot import {path}')
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod

def safe(n, k):
    n = int(n); return n if n == 0 or n >= k else f'<{k}'

def csv_out(path, rows, fields):
    pd.DataFrame(rows, columns=fields).to_csv(path,index=False,encoding='utf-8-sig')

def clean_num(s):
    return pd.to_numeric(s,errors='coerce').replace([np.inf,-np.inf],np.nan)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parent.parent)
    ap.add_argument('--source',type=Path,help='Override Script 13 source directory')
    ap.add_argument('--min-cell',type=int,default=10)
    args=ap.parse_args()
    if args.min_cell < 10: ap.error('--min-cell must be >=10')
    root=args.root.resolve(); base=root/'External_Validation'; prev=base/'Results'/'13_knhanes_compatibility'
    out=base/'Results'/'14_measurement_harmonisation';out.mkdir(parents=True,exist_ok=True)
    required=[prev/'13_manifest.json',prev/'13_variable_catalog.csv',prev/'13_candidate_variables.csv',base/'13_knhanes_compatibility_audit.py']
    for p in required:
        if not p.is_file(): ap.error(f'Missing {p}; run Script 13 first')
    try: import pyreadstat
    except ImportError: ap.error('Install pyreadstat in the active environment: python -m pip install pyreadstat')
    mod=load13(required[-1]); manifest=json.loads(required[0].read_text(encoding='utf-8-sig'))
    source=args.source.resolve() if args.source else Path(manifest['source'])
    cat=pd.read_csv(required[1],dtype=str,keep_default_na=False,encoding='utf-8-sig')
    hits=pd.read_csv(required[2],dtype=str,keep_default_na=False,encoding='utf-8-sig')
    maps=[]; candidate_rows=[]; profiles=[]; flows=[]; links=[]; failures=[]; design=[]
    years_status={}
    for year in YEARS:
        yy=str(year)
        records=[r for r in manifest['files'] if r['year']==year and r['role']=='ALL' and r['status']=='aggregate_ok']
        if len(records)!=1:
            failures.append({'year':year,'error':f'Expected exactly one audited ALL source, found {len(records)}'})
            continue
        rec=records[0]; f,m=rec['file'],rec['member']; key={'year':year,'file':f,'member':m}
        subset=cat[(cat.year==yy)&(cat.file==f)&(cat.member==m)&(cat.role=='ALL')]
        h=hits[(hits.year==yy)&(hits.file==f)&(hits.member==m)&(hits.role=='ALL')]
        # The codebook review preserves all name/label alternatives. Only a
        # unique exact-name candidate is allowed into provisional profiles.
        chosen={}
        for concept in CONCEPTS:
            q=h[h.concept==concept]
            exact=set(q.loc[q['match'].isin(['name_candidate','ambiguous_names']),'variable'])
            extra={x.casefold() for x in EXTRA.get(concept,[])}
            exact.update(v for v in subset.variable if v.casefold() in extra)
            candidates=sorted(set(q.variable)|exact)
            if len(exact)==1:
                chosen[concept]=next(iter(exact)); status='provisional_exact_name'
            elif len(exact)>1: status='ambiguous_exact_names'
            elif candidates: status='label_review_required'
            else: status='not_detected'
            for v in candidates:
                z=subset[subset.variable==v]
                if len(z)!=1: continue
                z=z.iloc[0]
                candidate_rows.append({**key,'concept':concept,'variable':v,'label':z.label,
                    'format':z['format'],'missing_ranges':z.missing_ranges,'value_labels':z.value_labels,
                    'name_match':v in exact,'selected_for_screening':chosen.get(concept)==v})
            v=chosen.get(concept,''); z=subset[subset.variable==v]
            maps.append({**key,'concept':concept,'proposed_variable':v,'status':status,
                'other_candidates':';'.join(x for x in candidates if x!=v),
                'source_label':z.iloc[0].label if len(z)==1 else '',
                'source_unit_verified':'','target_unit':TARGET_UNITS.get(concept,''),
                'conversion_multiplier':'','conversion_offset':'','valid_codes_or_range':'',
                'assay_or_instrument':'','eligibility_and_missing_rules':'',
                'official_guide_page':'','review_status':'UNVERIFIED'})
        # No joins are attempted. Record possible supplementary ID names only.
        ss=hits[(hits.year==yy)&(hits.role=='SUP')&(hits.concept.isin(['ID']+MARKERS+ANCHORS+['Cognition','Fasting_hours','Pregnancy','Weight_other']))]
        for _,r in ss.iterrows():
            links.append({'year':year,'file':r.file,'member':r.member,'concept':r.concept,
                          'variable':r.variable,'label':r.label,'match':r['match'], 'status':'unlinked'})
        try:
            p=source/f
            with mod.local_sav(p,m or None) as sav:
                digest=mod.hash_file(sav)
                if digest!=rec['sha256']: raise RuntimeError('SAV hash changed since Script 13; rerun Script 13')
                cols=sorted(set(chosen.values()))
                if not cols: raise RuntimeError('No unique name candidates')
                df,_=pyreadstat.read_sav(str(sav),usecols=cols,user_missing=False,apply_value_formats=False,disable_datetime_conversion=True)
            num={k:clean_num(df[v]) for k,v in chosen.items() if k!='ID'}
            adult=num['Age'].between(20,120) if 'Age' in num else None
            fasting=num['Fasting_hours'].between(8,72) if 'Fasting_hours' in num else None
            # 8–72 is a SCREENING range, not a KDCA eligibility rule.
            # No automatic sentinel deletion other than SPSS user missingness.
            weight=num.get('Weight_interview_exam')
            wvalid=weight.gt(0) if weight is not None else None
            valid={k:num[k].gt(0)&num[k].notna() for k in MARKERS+ANCHORS if k in num}
            for k in MARKERS+ANCHORS+['Age','BMI','Fasting_hours','Weight_interview_exam','Weight_exam']:
                if k not in num: continue
                x=num[k].dropna(); n=len(x)
                row={**key,'concept':k,'variable':chosen[k],'n_numeric':safe(n,args.min_cell),
                     'n_nonpositive':safe((x<=0).sum(),args.min_cell),'status':'raw_units_unverified'}
                if n>=max(20,args.min_cell):
                    for prob,name in [(0.05,'p05'),(.25,'p25'),(.5,'median'),(.75,'p75'),(.95,'p95')]:row[name]=float(x.quantile(prob))
                profiles.append(row)
            phq=None
            if all(k in num for k in PHQ) and len({chosen[k] for k in PHQ})==9:
                phq=pd.concat([num[k].isin([0,1,2,3]) for k in PHQ],axis=1).all(axis=1)
            for name,markers in PANELS.items():
                missing=[k for k in markers if k not in valid]
                row={**key,'panel':name,'dimensions':len(markers),'missing_candidates':';'.join(missing),
                     'status':'unresolved' if missing else 'provisional_only','n_all':safe(len(df),args.min_cell)}
                if not missing and len({chosen[k] for k in markers})==len(markers):
                    joint=pd.concat([valid[k] for k in markers],axis=1).all(axis=1)
                    row['n_positive_joint']=safe(joint.sum(),args.min_cell)
                    if adult is not None:
                        aj=joint&adult;row['n_adult_joint']=safe(aj.sum(),args.min_cell)
                        if fasting is not None:row['n_adult_fasting_screen']=safe((aj&fasting).sum(),args.min_cell)
                        if wvalid is not None:row['n_adult_positive_candidate_weight']=safe((aj&wvalid).sum(),args.min_cell)
                        if fasting is not None and wvalid is not None:row['n_adult_fasting_weight_screen']=safe((aj&fasting&wvalid).sum(),args.min_cell)
                        if phq is not None:row['n_adult_PHQ_screen']=safe((aj&phq).sum(),args.min_cell)
                        for a in ANCHORS:
                            if a in valid:row['n_adult_'+a]=safe((aj&valid[a]).sum(),args.min_cell)
                elif not missing: row['status']='duplicate_variable_mapping'
                flows.append(row)
            # Only aggregate design counts; do not output IDs, strata or PSU values.
            d={**key,'candidate_id':chosen.get('ID',''),'candidate_strata':chosen.get('Stratum',''),
               'candidate_psu':chosen.get('PSU',''),'candidate_weight':chosen.get('Weight_interview_exam',''),
               'status':'design_not_verified'}
            if 'ID' in chosen:
                ids=df[chosen['ID']].dropna();d['n_missing_id']=safe(len(df)-len(ids),args.min_cell);d['n_duplicate_id_rows']=safe(ids.duplicated(keep=False).sum(),args.min_cell)
            if 'Stratum' in chosen and 'PSU' in chosen:
                des=df[[chosen['Stratum'],chosen['PSU']]].dropna();d['n_strata']=safe(des.iloc[:,0].nunique(),args.min_cell);d['n_nested_psus']=safe(len(des.drop_duplicates()),args.min_cell)
            design.append(d);years_status[year]='ok'
        except Exception as exc:
            failures.append({'year':year,'error':f'{type(exc).__name__}: {exc}'});years_status[year]='error'
    keys=['year','file','member']
    outputs={
       '14_mapping_review.csv':(maps,keys+['concept','proposed_variable','status','other_candidates','source_label','source_unit_verified','target_unit','conversion_multiplier','conversion_offset','valid_codes_or_range','assay_or_instrument','eligibility_and_missing_rules','official_guide_page','review_status']),
       '14_candidate_evidence.csv':(candidate_rows,keys+['concept','variable','label','format','missing_ranges','value_labels','name_match','selected_for_screening']),
       '14_raw_unit_profiles.csv':(profiles,keys+['concept','variable','n_numeric','n_nonpositive','p05','p25','median','p75','p95','status']),
       '14_panel_eligibility_screen.csv':(flows,keys+['panel','dimensions','missing_candidates','status','n_all','n_positive_joint','n_adult_joint','n_adult_fasting_screen','n_adult_positive_candidate_weight','n_adult_fasting_weight_screen','n_adult_PHQ_screen']+['n_adult_'+a for a in ANCHORS]),
       '14_supplementary_candidates.csv':(links,keys+['concept','variable','label','match','status']),
       '14_design_screen.csv':(design,keys+['candidate_id','candidate_strata','candidate_psu','candidate_weight','n_missing_id','n_duplicate_id_rows','n_strata','n_nested_psus','status']),
       '14_failures.csv':(failures,['year','error'])}
    for f,(rows,fields) in outputs.items():csv_out(out/f,rows,fields)
    report=['# Script 14 — Measurement harmonisation audit','',
      'All mappings and eligibility counts remain provisional. No raw observations exported. No survey estimates, joins, modelling or unit conversions performed.', '',
      '| Year | HG7 | HG6 | HG5 | HG4 overlap | G3 overlap |','|---|---:|---:|---:|---:|---:|']
    for y in YEARS:
        vals=[]
        for name in PANELS:
            rr=[r for r in flows if r['year']==y and r['panel']==name]
            vals.append(str(rr[0].get('n_adult_joint','unresolved')) if len(rr)==1 else 'not audited')
        report.append(f'| {y} | '+ ' | '.join(vals)+' |')
    report += ['', 'Counts: age 20–120 and positive candidate marker values, using SPSS missing definitions only.',
        'Fasting and positive candidate-weight counts are separate screening columns, not verified eligibility.',
        'No pregnancy exclusion was inferred. HG4 and G3 are candidate overlap spaces, not confirmation of MIDJA/MIDUS assay equivalence.', '',
        f'Years profiled: {sum(v=="ok" for v in years_status.values())}/6',f'Errors: {len(failures)}',
        'Harmonisation gate: **BLOCKED — official year-specific codebook and assay review required.**', '',
        'Next: review 14_mapping_review.csv and 14_candidate_evidence.csv with KDCA manuals; then freeze panel definitions and NHANES reference.']
    (out/'14_readout.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    provenance={'script':Path(__file__).name,'created_utc':datetime.now(timezone.utc).isoformat(),
        'script13_manifest_sha256':hashlib.sha256(required[0].read_bytes()).hexdigest(),
        'versions':{'numpy':np.__version__,'pandas':pd.__version__,'pyreadstat':pyreadstat.__version__},
        'years_status':years_status,'panels':PANELS,'min_cell':args.min_cell,'mapping_verified':False,
        'analysis_ready':False,'errors':failures}
    (out/'14_manifest.json').write_text(json.dumps(provenance,indent=2)+'\n',encoding='utf-8')
    print('\n'.join(report));print(f'\nResults: {out}')
    return 1 if failures else 0

if __name__=='__main__':raise SystemExit(main())
