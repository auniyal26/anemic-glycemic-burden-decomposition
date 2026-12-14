#!/usr/bin/env python3
"""130 | JBI editorial-fit and targeted literature-gap audit (HG7 Paper 1).

Place in EDA/. No changes to manuscript, data, bibliography or prior outputs.
Run: python EDA/130_jbi_editorial_literature_audit.py --bib path/to/references.bib
Optional: --draft path/to/HG7_Alankar_Draft2.pdf (hash only, not text extraction)
No third-party dependencies. Internet required for the live searches.
This is a bounded narrative-review support exercise, not a systematic review.
"""
from __future__ import annotations
import argparse
import csv
import datetime as dt
import hashlib
import html
import io
import json
from pathlib import Path
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile

VERSION = '1.0'
EDA = Path(__file__).resolve().parent
EPMC = 'https://www.ebi.ac.uk/europepmc/webservices/rest/search'
CROSSREF = 'https://api.crossref.org/works'
SCOPE = 'https://amia.org/news-publications/journals/journal-of-biomedical-informatics'
JBI = '(ISSN:1532-0464 OR ISSN:1532-0480 OR JOURNAL:"J Biomed Inform")'
# Predeclared, deliberately bounded to Paper 1; no encoding or retinal expansion.
TOPICS = {
    'representation': '("representation learning" OR "data integration" OR "multimodal" OR "multi-modal") AND (decomposition OR interpretab* OR latent OR invertib*)',
    'transportability': '(transportability OR "dataset shift" OR "temporal shift" OR "domain shift" OR "external validation") AND (calibration OR representation OR invariance)',
    'canonical_discordance': '("canonical correlation" OR "shared private" OR "shared and private" OR "joint and individual" OR "common and distinctive") AND (decomposition OR multimodal OR discordance OR whitening)',
    'physiological_discordance': '("hemoglobin glycation index" OR "haemoglobin glycation index" OR "glycation gap" OR "HbA1c discordance" OR "glycation mismatch") AND (erythrocyte OR anemia OR anaemia OR ferritin OR hematolog* OR haematolog*)',
    'validation_design': '("representation learning" OR "latent representation" OR "multimodal integration") AND ("biological validation" OR "construct validity" OR "biological interpretability" OR "structural recovery")',
}
# Crossref supplements biomedical indexing for proceedings / methods literature.
CR_TOPICS = {
    'canonical_discordance': 'canonical correlation decomposition shared private distinctive discordant representation',
    'representation': 'multimodal shared private anchor representation learning invertible physiological decomposition',
    'transportability': 'clinical representation stability temporal dataset shift calibration transportability',
    'fanchor_lookup': 'FAnchor anchor guided shared private multimodal representation learning',
    'physiological_discordance': 'hemoglobin glycation index erythrocyte iron status discordance HbA1c',
}
# Manuscript-specific editorial questions, not automatically inferred judgments.
CHECKS = [
 ('J1','Conceptual contribution','Abstract; 1; 3.3; 5.1','Explicit full-dimensional coordinate organisation; derived D-CCA contrast equivalent under matched definitions.','Can a reader identify a generalisable methodological lesson beyond applying CCA?','Clarify the method-of-methods contribution; do not claim a new canonical operator.'),
 ('J2','Biomedical motivation','1; 2.2; 4.4','Haematology/glycaemia motivated by erythrocyte effects on HbA1c; sTfR association replicated.','Is the methodological problem defined independently of a single target?','Keep the anaemia/diabetes testbed; link to coupled-measurement problems.'),
 ('J3','Review-led synthesis','2; Table S1','Narrative review of indices, CCA, JIVE, D-CCA, multimodal learning and transport.','Does the synthesis compare objectives, assumptions and failure modes rather than list papers?','Add only directly relevant missing work; no systematic-review claim.'),
 ('J4','Comparative adequacy','3.4; 4.2; 4.4.4','Native-group comparisons and compact controls; CBC-inclusive results mixed.','Are comparison budgets, group semantics and adverse results fairly represented?','Retain equivalence and negative results; benchmark only a genuine close comparator.'),
 ('J5','Generalisability','4.7; 5.4–5.5','NHANES temporal tests distinguish structural stability from prediction drift. One block pair; no independent cohort.','Is the transferable evaluation protocol clear without asserting universal validity?','Bound the claim; second testbed only if required and project-aligned.'),
 ('J6','Clinical relevance','4.4–4.6; 5.2–5.3','Laboratory anchors, PHQ-9 and objective cognition; no clinical utility established.','Are endpoints and interpretation appropriate for geriatric screening foundations?','Do not conflate depression, cognition, diagnosis or causal physiology.'),
 ('J7','Statistical inference','3.6; 4.3–4.4; S6–S8','Survey inference, partial R2, bootstrap, influence diagnostics, multiplicity and calibration.','Does any remaining question require a new estimand rather than another metric?','Nonlinear analysis optional and justified only by a specific hypothesis.'),
 ('J8','Reproducibility','Data and code availability; S8','Reference reconciliation completed; immutable release and full independent rerun unresolved.','Can a reviewer recover input versions, environment, scripts, seeds and results?','Freeze release, dependency spec and execution guide.'),
 ('J9','Article type and declarations','2; end matter','Targeted narrative synthesis plus original methodological evaluation.','Confirm current JBI article type, author contributions, funding, competing interests and other required declarations.','Use original research positioning; verify current guide and supervisor approval.'),
]


def utcnow():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def clean(s):
    return re.sub(r'\s+', ' ', html.unescape(re.sub(r'<[^>]*>', ' ', str(s or '')))).strip()


def norm_doi(s):
    s = str(s or '').strip().lower()
    s = re.sub(r'^(https?://(dx\.)?doi\.org/|doi:\s*)', '', s)
    return s.rstrip('.,;') if s.startswith('10.') else ''


def norm_title(s):
    return re.sub(r'[^a-z0-9]', '', clean(s).lower())


def csv_bytes(rows, fields):
    buf = io.StringIO(newline='')
    w = csv.DictWriter(buf, fieldnames=fields, extrasaction='ignore')
    w.writeheader(); w.writerows(rows)
    return buf.getvalue().encode('utf-8-sig')


def request_json(url, params, email=None):
    query = urllib.parse.urlencode(params)
    agent = 'HG7-LiteratureAudit/1.0' + (f' (mailto:{email})' if email else '')
    for attempt in range(3):
        try:
            req = urllib.request.Request(url + '?' + query, headers={'User-Agent': agent, 'Accept': 'application/json'})
            with urllib.request.urlopen(req, timeout=35) as res:
                return json.load(res)
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or attempt == 2:
                raise
            try: delay = min(60, float(e.headers.get('Retry-After', 2 ** (attempt + 1))))
            except ValueError: delay = 2 ** (attempt + 1)
        except (urllib.error.URLError, TimeoutError):
            if attempt == 2: raise
            delay = 2 ** (attempt + 1)
        time.sleep(delay)


def epmc_record(x):
    j = x.get('journalInfo') or {}
    return dict(title=clean(x.get('title')), doi=norm_doi(x.get('doi')),
                journal=clean((j.get('journal') or {}).get('title') or x.get('journalTitle')),
                year=str(x.get('pubYear') or ''), date=x.get('firstPublicationDate') or '',
                abstract=clean(x.get('abstractText')), authors=clean(x.get('authorString')),
                publication_type='; '.join((x.get('pubTypeList') or {}).get('pubType') or []),
                url=('https://doi.org/' + norm_doi(x.get('doi'))) if norm_doi(x.get('doi')) else
                    f"https://europepmc.org/article/{x.get('source','')}/{x.get('id','')}",
                database='Europe PMC', source_id=f"{x.get('source','')}:{x.get('id','')}",
                cited_by=x.get('citedByCount',''))


def cr_record(x):
    dates = (x.get('published') or x.get('issued') or {}).get('date-parts') or [[]]
    p = dates[0]; date = '-'.join(f'{v:02d}' if i else str(v) for i,v in enumerate(p))
    return dict(title=clean((x.get('title') or [''])[0]), doi=norm_doi(x.get('DOI')),
                journal=clean((x.get('container-title') or [''])[0]), year=str(p[0]) if p else '',
                date=date, abstract=clean(x.get('abstract')),
                authors='; '.join(clean((a.get('given','')+' '+a.get('family','')).strip() or a.get('name','')) for a in x.get('author',[])),
                publication_type=x.get('type',''), url=x.get('URL',''), database='Crossref',
                source_id=norm_doi(x.get('DOI')), cited_by=x.get('is-referenced-by-count',''))


def bib_dois(path):
    if not path: return set()
    s = path.read_text(encoding='utf-8-sig', errors='replace')
    return {norm_doi(m) for m in re.findall(r'(?i)\bdoi\s*=\s*[{"]\s*([^}\"]+)', s) if norm_doi(m)}


def dedupe(records, known):
    # DOI is authoritative. Title/year fallback only for DOI-less records.
    groups = {}; title_to_dois = {}
    for r in records:
        t = (norm_title(r['title']), r['year'])
        if r['doi'] and t[0]: title_to_dois.setdefault(t,set()).add(r['doi'])
    for r in records:
        t = (norm_title(r['title']), r['year'])
        if not t[0] and not r['doi']: continue
        poss = title_to_dois.get(t,set())
        key = r['doi'] or (next(iter(poss)) if len(poss)==1 else 'title:' + ':'.join(t))
        if key not in groups:
            groups[key] = dict(r, topics=set(), collections=set(), databases=set(), query_ids=set())
        a = groups[key]
        for k in ('doi','journal','year','date','abstract','authors','publication_type','url','cited_by'):
            if not a.get(k) and r.get(k): a[k]=r[k]
        a['topics'].add(r['topic']); a['collections'].add(r['collection']); a['databases'].add(r['database']); a['query_ids'].add(r['query_id'])
    rows=[]
    for a in groups.values():
        a['topic_count']=len(a['topics'])
        for k in ('topics','collections','databases','query_ids'): a[k]='; '.join(sorted(a[k]))
        a['is_jbi']=bool(re.search(r'\bj(?:ournal of)?\.?\s+biomed(?:ical)?\.?\s+inform(?:atics)?\b', a['journal'], re.I))
        a['bibliography_match'] = ('not checked' if known is None else 'DOI match' if a['doi'] in known else 'no DOI match; verify manually')
        a['abstract_available']=bool(a['abstract'])
        a['screening_status']='unreviewed'
        rows.append(a)
    return sorted(rows, key=lambda a: (-int(a['is_jbi']),-a['topic_count'], -int(a['abstract_available']), -int(a['year'] or '0') if a['year'].isdigit() else 0,a['title']))


def build_queries(start, end, cap):
    dates=f'FIRST_PDATE:[{start} TO {end}]'
    queries=[]
    for topic, terms in TOPICS.items():
        for coll in ('jbi_precedents','biomedical_gap'):
            # Older foundational references remain eligible for the gap search.
            period=dates if coll=='jbi_precedents' else f'FIRST_PDATE:[1990-01-01 TO {end}]'
            q=f'({terms}) AND {period}' + (f' AND {JBI}' if coll=='jbi_precedents' else '')
            queries.append(dict(id=f'epmc_{coll}_{topic}',database='Europe PMC',collection=coll,topic=topic,query=q,cap=cap))
    for topic,q in CR_TOPICS.items():
        queries.append(dict(id=f'crossref_{topic}',database='Crossref',collection='methods_gap',topic=topic,query=q,cap=min(cap,100)))
    return queries


def retrieve(q, end, email):
    if q['database']=='Europe PMC':
        p={'query':q['query'],'format':'json','resultType':'core','pageSize':q['cap'],'cursorMark':'*'}
        raw=request_json(EPMC,p,email)
        items=(raw.get('resultList') or {}).get('result',[])
        hits=raw.get('hitCount',len(items)); rows=[epmc_record(x) for x in items]
    else:
        p={'query.bibliographic':q['query'],'rows':q['cap'],'filter':f'from-pub-date:1990-01-01,until-pub-date:{end}'}
        if email: p['mailto']=email
        raw=request_json(CROSSREF,p,email); msg=raw['message']; items=msg.get('items',[])
        hits=msg.get('total-results',len(items)); rows=[cr_record(x) for x in items]
    for r in rows: r.update(topic=q['topic'],collection=q['collection'],query_id=q['id'])
    return raw, rows, hits


def md(s): return str(s).replace('|','\\|').replace('\n',' ')


def readout(rows, logs, bib, draft, start, end, demo=False):
    ok=sum(x['status']=='ok' for x in logs); bad=len(logs)-ok
    lines=['# Script 130 — JBI editorial-fit and literature-gap audit','',
           f'- Mode: {"OFFLINE TEST FIXTURE — not literature evidence" if demo else "Live bibliographic search"}',
           f'- JBI precedent window: {start} to {end}. Gap search: 1990 to {end}.',
           f'- Searches completed: {ok}/{len(logs)}; failed: {bad}.',
           f'- Unique candidate records: {len(rows)}; JBI-labelled records: {sum(r["is_jbi"] for r in rows)}.',
           f'- Records with abstracts: {sum(r["abstract_available"] for r in rows)}.',
           f'- Bibliography DOI check: {bib.name if bib else "not supplied"}; draft fingerprint: {draft.name if draft else "not supplied"}.',
           f'- Editorial scope reference: {SCOPE}', '',
           '**Interpretation:** Candidate retrieval only. JBI publication is not proof of editorial fit. '
           'No keyword or ranking score establishes novelty, paper quality or acceptance likelihood. '
           'Review actual methods and full texts before making gap or citation claims. Draft-specific observations below refer to Draft 2; they are not live PDF analysis.', '',
           '## 1. Search coverage', '', '| Query | Retrieved / reported hits | Status |', '|---|---:|---|']
    for x in logs: lines.append(f'| {md(x["id"])} | {x.get("returned",0)} / {x.get("hits","unknown")} | {md(x["status"])} |')
    lines+=['','Searches retrieve only the first relevance-ranked page per query; counts are not systematic-review counts. Crossref abstracts and coverage vary. arXiv-only work may be absent. Preprints, duplicates and article types require manual verification.','', '## 2. JBI precedent shortlist','', '| Year | Title | Topics | Link |','|---|---|---|---|']
    for r in [r for r in rows if r['is_jbi']][:12]: lines.append(f'| {md(r["year"])} | {md(r["title"])} | {md(r["topics"])} | {md(r["url"])} |')
    lines+=['','## 3. Editorial checks (manual decision required)','', '| ID | Check | Draft 2 evidence | Question | Bounded action |','|---|---|---|---|---|']
    for cid,name,section,evidence,question,action in CHECKS: lines.append(f'| {cid} | {md(name)} ({md(section)}) | {md(evidence)} | {md(question)} | {md(action)} |')
    lines+=['','## 4. Review and decision gate','',
            '1. Screen candidates in `130_screening.csv`. Verify article type, methods, dimensions, evidence, comparator relevance and whether the paper is actually cited. Record supporting page/section and DOI.',
            '2. Complete `130_editorial_checks.csv` with human judgments. Distinguish established methods, empirical contribution and unresolved generalisability.',
            '3. Classify each action: editorial-only / experiment justified / defer to Paper 2 / no action. Select only changes addressing a concrete claim or reviewer risk.',
            '4. Keep Draft 2 frozen pending supervisory review. Do not add encoding, reverse routing, fundus or broad clinical experiments to this paper.',
            '5. Record final human verdict separately; this script cannot determine whether the paper should be accepted.','']
    return '\n'.join(lines)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--bib',type=Path); ap.add_argument('--draft',type=Path)
    ap.add_argument('--from-date',default='2022-01-01'); ap.add_argument('--to-date',default=dt.date.today().isoformat())
    ap.add_argument('--per-query',type=int,default=40); ap.add_argument('--email',help='Optional contact email for Crossref polite API access')
    ap.add_argument('--out',type=Path,default=EDA/'Results'/'130_jbi_editorial_literature_audit')
    ap.add_argument('--self-test',action='store_true'); args=ap.parse_args()
    if not 1<=args.per_query<=100: ap.error('--per-query must be 1–100')
    if not dt.date.fromisoformat(args.from_date)<=dt.date.fromisoformat(args.to_date)<=dt.date.today(): ap.error('Invalid date range')
    for p in (args.bib,args.draft):
        if p and not p.is_file(): ap.error(f'File not found: {p}')
    known=bib_dois(args.bib) if args.bib else None
    if args.self_test:
        fixture={'title':'Synthetic test: physiological representation', 'doi':'10.0000/fixture','journal':'Journal of Biomedical Informatics','year':'2025','date':'2025-01-01','abstract':'', 'authors':'Test','publication_type':'fixture','url':'','database':'Europe PMC','source_id':'fixture','cited_by':0,'topic':'representation','collection':'jbi_precedents','query_id':'fixture1'}
        rows=dedupe([fixture,dict(fixture, database='Crossref',abstract='Fixture text',query_id='fixture2')],{'10.0000/fixture'})
        assert len(rows)==1 and rows[0]['is_jbi'] and rows[0]['abstract_available'] and rows[0]['bibliography_match']=='DOI match'
        assert len(build_queries(args.from_date,args.to_date,args.per_query))==15
        assert 'OFFLINE TEST FIXTURE' in readout(rows,[{'id':'test','status':'ok','returned':2,'hits':2}],None,None,args.from_date,args.to_date,True)
        print('130 self-test PASS (offline; no live API validation)'); return 0
    out=args.out.resolve(); out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()): raise FileExistsError('Use a new empty --out directory; archived results preserved.')
    queries=build_queries(args.from_date,args.to_date,args.per_query); logs=[]; all_rows=[]; raw_responses={}
    for i,q in enumerate(queries,1):
        print(f'130 | {i}/{len(queries)} | {q["id"]}',flush=True)
        entry=dict(q,started_utc=utcnow())
        try:
            raw,rows,hits=retrieve(q,args.to_date,args.email); all_rows.extend(rows)
            raw_responses[q['id']]=raw; entry.update(status='ok',returned=len(rows),hits=hits,truncated=len(rows)<hits)
        except Exception as e: entry.update(status='failed',error=f'{type(e).__name__}: {e}')
        logs.append(entry); time.sleep(0.8)
    rows=dedupe(all_rows,known)
    fields=['title','doi','journal','year','date','authors','publication_type','url','topics','collections','databases','query_ids','topic_count','is_jbi','bibliography_match','abstract_available','abstract','screening_status']
    screenfields=[x for x in fields if x!='abstract']+['include_exclude','exclusion_reason','verified_article_type','actual_method','study_objective','shared_private_discordant','reversibility','validation_design','transportability','relation_to_hg7','evidence_section','citation_needed','action','reviewer_notes']
    checks=[dict(zip(['id','criterion','draft_section','draft_evidence','review_question','bounded_action'],c)) for c in CHECKS]
    checkfields=['id','criterion','draft_section','draft_evidence','review_question','bounded_action','status','supporting_doi','evidence_location','decision','notes']
    manifest=dict(version=VERSION,created_utc=utcnow(),python=sys.version,script_sha256=sha(Path(__file__)),
                  date_window={'jbi_from':args.from_date,'to':args.to_date,'gap_from':'1990-01-01'},
                  source_urls=[EPMC,CROSSREF,SCOPE],scope_reference_note='Human review of live scope required; script does not scrape scope text.',
                  input_hashes={p.name:sha(p) for p in (args.bib,args.draft) if p},
                  bibliography_dois=len(known) if known is not None else None,queries=logs,
                  unique_candidates=len(rows),complete_search_execution=all(x['status']=='ok' for x in logs),
                  limitations=['Bounded first-page relevance retrieval','Crossref metadata may lack abstracts','No exhaustive CS/preprint search','DOI absence is not citation absence','No automated novelty or editorial verdict','Draft notes specific to Draft 2'])
    with zipfile.ZipFile(out/'130_results.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr('130_candidates.csv',csv_bytes(rows,fields))
        z.writestr('130_screening.csv',csv_bytes(rows,screenfields))
        z.writestr('130_editorial_checks.csv',csv_bytes(checks,checkfields))
        z.writestr('130_query_log.csv',csv_bytes(logs,['id','database','collection','topic','query','cap','started_utc','status','returned','hits','truncated','error']))
        for key,raw in raw_responses.items(): z.writestr(f'raw/{key}.json',json.dumps(raw,ensure_ascii=False))
    (out/'130_readout.md').write_text(readout(rows,logs,args.bib,args.draft,args.from_date,args.to_date),encoding='utf-8')
    manifest['output_hashes']={p.name:sha(p) for p in (out/'130_results.zip',out/'130_readout.md')}
    (out/'130_manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
    print(f'130 | {len(rows)} unique candidates | {sum(x["status"]=="failed" for x in logs)} failed queries | {out}')
    return 0 if manifest['complete_search_execution'] else 2


if __name__=='__main__':
    raise SystemExit(main())
