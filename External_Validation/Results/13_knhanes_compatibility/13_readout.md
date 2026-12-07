# Script 13 — KNHANES compatibility audit

All panel counts are **provisional**. No codes, units, assays, fasting rules, pregnancy eligibility or survey weight choices have been verified. PHQ item range checks assume 0–3 coding only for screening. No person-level data exported. Counts are per file, never pooled.

| Year | ALL schemas audited | Candidate HG7 markers | Provisional adult HG7 n | Provisional adult HG6 (no RDW) n |
|---|---:|---|---:|---:|
| 2019 | 1 | 6/7 | unresolved | 6075 |
| 2020 | 1 | 6/7 | unresolved | 5728 |
| 2021 | 1 | 6/7 | unresolved | 5467 |
| 2022 | 1 | 5/7 | unresolved | unresolved |
| 2023 | 1 | 5/7 | unresolved | unresolved |
| 2024 | 1 | 5/7 | unresolved | unresolved |

- Source SAV entries: 15
- Schema catalog rows: 4987
- Documentation entries: 0
- Errors: 0

## Next step
Verify candidate mappings and missing-value codes against official year-specific documentation. Inspect supplementary candidates and linkage keys before any joins. Select the matched panel and freeze an NHANES reference before fitting KNHANES outcomes. A reduced panel does not validate the original seven-dimensional map.
