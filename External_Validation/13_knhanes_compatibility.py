#!/usr/bin/env python3
"""Script 13 | KNHANES compatibility audit, 2019–2024.

Place in External_Validation/. Run locally; reads ZIP/SAV files without
changing the originals. Exports aggregate counts and schema metadata only.
No harmonisation, weighting, scoring, imputation or modelling is performed.
Candidate names/labels are hypotheses until verified against year-specific
KDCA codebooks. Dietary archives are inventoried but not read by default.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import re
import shutil
import sys
import tempfile
import zipfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

YEARS = range(2019, 2025)
# Exact aliases are candidate identifiers, not confirmed measurement mappings.
# Regexes apply to metadata labels or variable names; label-only matches are
# never automatically included in the panel completeness calculations.
SPEC = {
    'Hb': (['HE_Hb','HE_HGB','Hb','HGB'], r'혈색소|헤모글로빈|\bhaemoglobin\b|\bhemoglobin\b'),
    'RBC': (['HE_RBC','RBC'], r'적혈구수|적혈구 수|red blood cell count|erythrocyte count'),
    'MCV': (['HE_MCV','MCV'], r'평균적혈구용적|평균 적혈구 용적|mean corpuscular volume'),
    'RDW': (['HE_RDW','HE_RDW_CV','RDW','RDW_CV'], r'적혈구.*분포.*폭|적혈구.*분포.*너비|red cell distribution width|red blood cell distribution width|\bRDW\b'),
    'HbA1c': (['HE_HbA1c','HbA1c'], r'당화혈색소|glycated haemoglobin|glycated hemoglobin|\bHbA1c\b'),
    'FPG': (['HE_glu','HE_FPG','FPG'], r'공복혈당|공복 혈당|fasting (?:plasma |blood )?glucose|fasting blood sugar'),
    'Insulin': (['HE_insulin','HE_ins','insulin','HE_insu'], r'인슐린|\binsulin\b'),
    'Ferritin': (['HE_ferritin','HE_ferrit','HE_ferr','ferritin'], r'페리틴|혈청철저장|\bferritin\b'),
    'sTfR': (['HE_sTfR','sTfR'], r'트랜스페린.*수용체|soluble transferrin receptor|\bstfr\b'),
    'CRP': (['HE_hsCRP','HE_CRP','hsCRP','CRP'], r'고감도.*반응|C[ -]reactive protein|\bhs.?crp\b'),
    'OGTT': (['HE_OGTT','HE_glu120','OGTT'], r'경구당부하|oral glucose tolerance|2.hour.*glucose'),
    'Age': (['age'], r'^연령$|^age(?: in years)?$|^만 나이$'),
    'Sex': (['sex'], r'^성별$|^sex$|^gender$'),
    'BMI': (['HE_BMI','BMI'], r'체질량지수|body mass index'),
    'Pregnancy': (['HE_PREG','preg','pregnant'], r'임신|pregnan'),
    'Fasting_hours': (['HE_fst','HE_fast','HE_fasting','fasting_hours'], r'공복.*시간|금식.*시간|fasting.*(?:hour|duration)|hours.*fasting'),
    'Creatinine': (['HE_crea','HE_creatinine'], r'크레아티닌|creatinine'),
    'eGFR': (['HE_eGFR','eGFR'], r'사구체여과율|glomerular filtration'),
    'Education': (['edu'], r'교육수준|교육 수준|educational attainment'),
    'Income': (['incm','ho_incm','ainc'], r'가구소득|소득수준|household income'),
    'Smoking': (['BS3_1','sm_presnt'], r'현재.*흡연|current smok'),
    'Diabetes': (['DE1_dg','HE_DM'], r'당뇨병|diabetes'),
    'Cognition': (['MMSE','MoCA','K_MMSE','K_MoCA'], r'인지기능|인지 기능|인지장애|기억력|cogniti|memory|\bMMSE\b|\bMoCA\b'),
    'Retinal': ([], r'안저|망막|retina|fundus'),
    'PHQ_total': (['BP_PHQ_9','BP_PHQ9','PHQ9_total','BP_PHQ_sum'], r'PHQ.?9.*(?:총점|total|sum)|(?:총점|total|sum).*PHQ'),
    'Depression_other': (['BP5','BP6_10','DF2_dg'], r'우울|depress'),
    'ID': (['ID','IDind'], r'^개인.*(?:번호|아이디)$|^participant id$'),
    'Stratum': (['kstrata','strata'], r'층화|strat(?:um|a)'),
    'PSU': (['psu'], r'조사구|primary sampling unit'),
    'Weight_interview_exam': (['wt_itvex'], r'건강설문.*검진.*가중치|interview.*examination.*weight'),
    'Weight_exam': (['wt_ex','wt_exam'], r'검진.*가중치|examination.*weight'),
    'Weight_other': ([], r'가중치|sampling weight|survey weight'),
}
for i in range(1,10):
    SPEC[f'PHQ{i}'] = ([f'BP_PHQ_{i}',f'PHQ_{i}',f'PHQ{i}'], r'(?!)')
# BP_PHQ_9 is normally item 9, not total. Never allow an item as the total.
SPEC['PHQ_total'][0].remove('BP_PHQ_9')
HG = ['Hb','RBC','MCV','RDW','HbA1c','FPG','Insulin']
PANELS = {'HG7':HG, 'HG6_no_RDW':[x for x in HG if x!='RDW'],
          'HG6_no_insulin':[x for x in HG if x!='Insulin'],
          'HG5_no_RDW_insulin':[x for x in HG if x not in ('RDW','Insulin')]}
ANCHORS = ['Ferritin','sTfR','CRP','OGTT']

def year_role(name):
    n = name.upper()
    m = re.search(r'HN[ _-]?(19|20|21|22|23|24)(?!\d)', n)
    year = int(m.group(1))+2000 if m else None
    role = 'DIET' if ('24RC' in n or '24H' in n) else ('SUP' if 'SUP' in n else ('ALL' if 'ALL' in n else 'OTHER'))
    return year, role

def hash_file(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''): h.update(b)
    return h.hexdigest()

def dump_csv(path, rows, fields):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)

@contextmanager
def local_sav(path, member):
    if member is None:
        yield path; return
    # Extract exactly one archive member into a temporary location, not into
    # the source directory. Ignore archive member path components.
    with tempfile.TemporaryDirectory(prefix='knhanes13_') as d:
        target=Path(d)/'input.sav'
        with zipfile.ZipFile(path) as z, z.open(member) as src, target.open('wb') as dst:
            shutil.copyfileobj(src,dst)
        yield target

def candidates(columns, labels):
    rows=[]; resolved={}
    for key,(aliases,pattern) in SPEC.items():
        exact=[c for c in columns if c.casefold() in {x.casefold() for x in aliases}]
        # More than one exact alias is ambiguous: do not select either.
        if len(exact)==1: resolved[key]=exact[0]
        for c in columns:
            lab=labels.get(c) or ''
            if c in exact: status='name_candidate' if len(exact)==1 else 'ambiguous_names'
            elif re.search(pattern,lab+' '+c,re.I) or re.search(pattern,lab,re.I): status='label_review'
            elif key=='Weight_other' and c.casefold().startswith('wt_'): status='label_review'
            else: continue
            rows.append({'concept':key,'variable':c,'label':lab,'match':status})
    return rows,resolved

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parent.parent)
    parser.add_argument('--source',type=Path,help='KNHANES folder containing ZIP or extracted SAV files')
    parser.add_argument('--metadata-only',action='store_true')
    parser.add_argument('--include-diet',action='store_true',help='Also inspect 24RC schemas; never use diet rows for panel counts')
    parser.add_argument('--min-cell',type=int,default=10,help='Suppress counts smaller than this, except zero')
    args=parser.parse_args()
    if args.min_cell<10: parser.error('--min-cell must be >=10')
    root=args.root.resolve(); out=root/'External_Validation'/'Results'/'13_knhanes_compatibility'; out.mkdir(parents=True,exist_ok=True)
    if args.source: source=args.source.resolve()
    else:
        possibilities=[root/'data'/'KNHANES'/'raw',root/'Data'/'KNHANES'/'raw',root/'data'/'KNHANES',root/'Data'/'KNHANES']
        source=next((p for p in possibilities if p.is_dir() and any(q.is_file() and q.suffix.lower() in ('.zip','.sav','.rar') for q in p.rglob('*'))),possibilities[0])
    if not source.is_dir(): parser.error(f'Source folder not found: {source}; use --source "path"')
    try:
        import pyreadstat
        import pandas as pd
        import numpy as np
    except ImportError as e:
        parser.error(f'{e}; install with python -m pip install pyreadstat pandas numpy')
    def safe(n):
        return n if n==0 or n>=args.min_cell else f'<{args.min_cell}'
    inventory=[]; catalog=[]; hits=[]; coverage=[]; panels=[]; weights=[]; errors=[]; docs=[]; manifests=[]
    sources=sorted(p for p in source.rglob('*') if p.is_file())
    sav_jobs=[]
    for p in sources:
        rel=p.relative_to(source).as_posix(); suf=p.suffix.lower(); y,r=year_role(p.name)
        if suf in ('.pdf','.xlsx','.xls','.docx','.hwp','.txt','.csv'):
            docs.append({'path':rel,'archive_member':'','year':y,'type':suf});continue
        if suf not in ('.zip','.sav','.rar'): continue
        if suf=='.rar' and not zipfile.is_zipfile(p):
            errors.append({'file':rel,'member':'','error':'RAR not supported; extract manually, retain SAV files'});continue
        if suf=='.sav':
            sav_jobs.append((p,None,y,r));continue
        try:
            with zipfile.ZipFile(p) as z:
                for m in z.infolist():
                    if m.is_dir():continue
                    sy,sr=year_role(m.filename); sy=sy or y; sr=sr if sr!='OTHER' else r
                    ext=Path(m.filename).suffix.lower()
                    if ext=='.sav': sav_jobs.append((p,m.filename,sy,sr))
                    elif ext in ('.pdf','.xlsx','.xls','.docx','.hwp','.txt','.csv'):
                        docs.append({'path':rel,'archive_member':m.filename,'year':sy,'type':ext})
        except Exception as e: errors.append({'file':rel,'member':'','error':f'{type(e).__name__}: {e}'})
    if not sav_jobs:
        print('No SAV files or ZIP-contained SAV files found.');return 1
    # If both archived and extracted copies are present, do not pool counts.
    # All sources are identified by path/member. Duplicate byte hashes are
    # detected after extraction; exact duplicates are only audited once.
    seen={}
    for p,member,year,role in sav_jobs:
        rel=p.relative_to(source).as_posix(); key={'file':rel,'member':member or '', 'year':year,'role':role}
        rec={**key,'status':'pending','rows':None,'columns':None,'sha256':None,'duplicate_of':''}
        inventory.append(rec)
        if role=='DIET' and not args.include_diet:
            rec['status']='diet_inventory_only';continue
        print(f'Auditing {rel} {member or ""}',flush=True)
        try:
            with local_sav(p,member) as sav:
                digest=hash_file(sav);rec['sha256']=digest
                if digest in seen:
                    rec.update(status='duplicate',duplicate_of=seen[digest]);continue
                _,meta=pyreadstat.read_sav(str(sav),metadataonly=True,user_missing=True)
                seen[digest]=rel+'::'+(member or '')
                columns=list(meta.column_names);labels=meta.column_names_to_labels or {}
                rec.update(status='schema_ok',rows=getattr(meta,'number_rows',None),columns=len(columns))
                for col in columns:
                    catalog.append({**key,'variable':col,'label':labels.get(col) or '',
                        'format':(meta.original_variable_types or {}).get(col,''),
                        'missing_ranges':json.dumps((meta.missing_ranges or {}).get(col,[]),ensure_ascii=False,default=str),
                        'value_labels':json.dumps((meta.variable_value_labels or {}).get(col,{}),ensure_ascii=False,default=str)})
                rr,res=candidates(columns,labels)
                hits.extend({**key,**row} for row in rr)
                manifests.append({**key,'resolved_name_candidates':res,'unresolved_HG7':[k for k in HG if k not in res]})
                # Numeric counts use system and SPSS-declared user missingness.
                # Undocumented sentinel values can survive, so these are NOT
                # validated clinical complete cases or eligible survey samples.
                if args.metadata_only or role!='ALL':continue
                use=sorted(set(res.values()))
                if not use:continue
                df,_=pyreadstat.read_sav(str(sav),usecols=use,user_missing=False,apply_value_formats=False,disable_datetime_conversion=True)
                rec['rows']=len(df);rec['status']='aggregate_ok'
                num={k:pd.to_numeric(df[c],errors='coerce').replace([np.inf,-np.inf],np.nan) for k,c in res.items() if k!='ID'}
                adult=num['Age'].between(20,120) if 'Age' in num else None
                valid={k:num[k].gt(0) & num[k].notna() for k in HG+ANCHORS if k in num}
                # Counts under positive-value rule only, without assay range
                # or pregnancy/fasting eligibility assumptions.
                for k,c in res.items():
                    n=int(df[c].notna().sum()); a=int((df[c].notna() & adult).sum()) if adult is not None else None
                    pos=int(valid[k].sum()) if k in valid else None
                    coverage.append({**key,'concept':k,'variable':c,'n_nonmissing':safe(n),
                         'n_adult_nonmissing':safe(a) if a is not None else '', 'n_positive_numeric':safe(pos) if pos is not None else ''})
                phq_keys=[f'PHQ{i}' for i in range(1,10)]
                phq=None
                if all(k in num for k in phq_keys) and len({res[k] for k in phq_keys})==9:
                    phq=pd.concat([num[k].isin([0,1,2,3]) for k in phq_keys],axis=1).all(axis=1)
                for pname,ks in PANELS.items():
                    absent=[k for k in ks if k not in valid]
                    row={**key,'panel':pname,'dimensions':len(ks),'unresolved':';'.join(absent),'status':'unresolved' if absent else 'provisional_same_file'}
                    if not absent and len({res[k] for k in ks})==len(ks):
                        joint=pd.concat([valid[k] for k in ks],axis=1).all(axis=1)
                        row['n_positive_joint']=safe(int(joint.sum()))
                        if adult is not None:
                            aj=joint&adult;row['n_adult_positive_joint']=safe(int(aj.sum()))
                            if phq is not None:row['n_adult_joint_phq_items_0_3']=safe(int((aj&phq).sum()))
                            for anchor in ANCHORS:
                                if anchor in valid:row['n_adult_joint_'+anchor]=safe(int((aj&valid[anchor]).sum()))
                            for w in ('Weight_interview_exam','Weight_exam'):
                                if w in num:row['n_adult_joint_'+w]=safe(int((aj&num[w].gt(0)).sum()))
                    elif not absent:row['status']='duplicate_variable_mapping'
                    panels.append(row)
                for w in ('Weight_interview_exam','Weight_exam'):
                    if w in num:
                        mask=num[w].gt(0)
                        weights.append({**key,'weight':res[w],'n_positive':safe(int(mask.sum())),
                            'n_adult_positive':safe(int((mask&adult).sum())) if adult is not None else '',
                            'stratum_candidate':res.get('Stratum',''),'psu_candidate':res.get('PSU',''),
                            'status':'not validated for fasting/lab eligibility'})
        except Exception as e:
            rec['status']='error';errors.append({**key,'error':f'{type(e).__name__}: {e}'})
    base=['file','member','year','role']
    outputs={
      '13_file_inventory.csv':(inventory,base+['status','rows','columns','sha256','duplicate_of']),
      '13_variable_catalog.csv':(catalog,base+['variable','label','format','missing_ranges','value_labels']),
      '13_candidate_variables.csv':(hits,base+['concept','variable','label','match']),
      '13_measurement_coverage.csv':(coverage,base+['concept','variable','n_nonmissing','n_adult_nonmissing','n_positive_numeric']),
      '13_panel_feasibility.csv':(panels,base+['panel','dimensions','unresolved','status','n_positive_joint','n_adult_positive_joint','n_adult_joint_phq_items_0_3']+['n_adult_joint_'+x for x in ANCHORS+['Weight_interview_exam','Weight_exam']]),
      '13_weight_audit.csv':(weights,base+['weight','n_positive','n_adult_positive','stratum_candidate','psu_candidate','status']),
      '13_document_inventory.csv':(docs,['path','archive_member','year','type']),
      '13_errors.csv':(errors,base+['error']),
    }
    for name,(rows,fields) in outputs.items():dump_csv(out/name,rows,fields)
    manifest={'script':Path(__file__).name,'created_utc':datetime.now(timezone.utc).isoformat(),
              'source':str(source),'years_expected':list(YEARS),'versions':{'python':sys.version.split()[0],'pyreadstat':pyreadstat.__version__,'pandas':pd.__version__,'numpy':np.__version__},
              'metadata_only':args.metadata_only,'include_diet':args.include_diet,'min_cell':args.min_cell,
              'scope':'Local schema and aggregate screening only; no harmonisation or validation claims',
              'files':inventory,'candidate_maps':manifests,'errors':errors}
    (out/'13_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2,default=str)+'\n',encoding='utf-8')
    md=['# Script 13 — KNHANES compatibility audit','','All panel counts are **provisional**. No codes, units, assays, fasting rules, pregnancy eligibility or survey weight choices have been verified. PHQ item range checks assume 0–3 coding only for screening. No person-level data exported. Counts are per file, never pooled.','','| Year | ALL schemas audited | Candidate HG7 markers | Provisional adult HG7 n | Provisional adult HG6 (no RDW) n |','|---|---:|---|---:|---:|']
    for y in YEARS:
        maps=[m for m in manifests if m['year']==y and m['role']=='ALL']
        pp=[p for p in panels if p['year']==y and p['role']=='ALL']
        cov='; '.join(f'{7-len(m["unresolved_HG7"])}/7' for m in maps) or 'not audited'
        def cell(panel):return '; '.join(str(p.get('n_adult_positive_joint','unresolved')) for p in pp if p['panel']==panel) or 'not computed'
        md.append(f'| {y} | {len(maps)} | {cov} | {cell("HG7")} | {cell("HG6_no_RDW")} |')
    md+=['',f'- Source SAV entries: {len(inventory)}',f'- Schema catalog rows: {len(catalog)}',f'- Documentation entries: {len(docs)}',f'- Errors: {len(errors)}','', '## Next step','Verify candidate mappings and missing-value codes against official year-specific documentation. Inspect supplementary candidates and linkage keys before any joins. Select the matched panel and freeze an NHANES reference before fitting KNHANES outcomes. A reduced panel does not validate the original seven-dimensional map.']
    (out/'13_readout.md').write_text('\n'.join(md)+'\n',encoding='utf-8')
    print('\n'+'\n'.join(md));print(f'\nResults: {out}')
    return 1 if errors else 0

if __name__=='__main__':raise SystemExit(main())
