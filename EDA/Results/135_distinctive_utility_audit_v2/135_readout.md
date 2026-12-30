# Script 135 — Targeted reviewer gap audit

Completed: True

## Evidence reused (not rerun)

- 104/105/117: comparative subspace rediscovery and conditioned-null stability.
- 116/117: synthetic rank and sharing controls; 122: numerical robustness.
- 123/127/128/129: biological anchors, HGI/CBC comparators and eligibility sensitivity.
- 119/127: calibration, drift and error attribution; 131–134: comparator and screening audits.

## New questions only

A. Survey-design bootstrap of canonical correlation estimates; not a formal rank test.
B. Sensitivity of laboratory group associations to ranks 1 and 3; rank 2 is the reference.
C. Explicit algebraic span of HGI+CBC4+D2; not a novel predictor.
D. Comparison with raw markers selected by development-only masked-stratum CV. Two-dimensional groups retain all seven source measurements upstream; this is an output-dimension comparison, not an equal acquisition-cost comparison.

All analyses are exploratory. No independent population validation, clinical superiority or biological identifiability is implied.

## Canonical correlations and survey bootstrap

```text
    cycle  pair  estimate       lo       hi  valid_reps  fraction_bootstrap_rho_ge_010
     0506     1  0.353141 0.303607 0.409228         999                       1.000000
     0506     2  0.216858 0.179126 0.271057         999                       1.000000
     0506     3  0.027117 0.007307 0.081149         999                       0.003003
     0708     1  0.283679 0.246885 0.343660         999                       1.000000
     0708     2  0.240002 0.181431 0.284995         999                       1.000000
     0708     3  0.035682 0.005989 0.096211         999                       0.018018
     2123     1  0.319381 0.267994 0.382356         999                       1.000000
     2123     2  0.190135 0.142413 0.252122         999                       1.000000
     2123     3  0.078416 0.036114 0.125724         999                       0.235235
2005-2008     1  0.303981 0.272720 0.341650         999                       1.000000
2005-2008     2  0.246423 0.206334 0.292609         999                       1.000000
2005-2008     3  0.025078 0.005237 0.064064         999                       0.000000
```

## Augmented span diagnostic

```text
 reference  dimension  rank  min_singular_value  condition_number  same_full_span  max_identity_error
       506          7     7            0.002465        673.261181            True        8.526513e-14
```

## Development-selected raw controls

```text
  anchor         markers  development_cv_MSE
Ferritin LBXHGB + LBXRDW            0.553381
    sTfR LBXHGB + LBXRDW            0.063337
     CRP  LBXGH + LOG_IN            1.236277
    OGTT          LBXGLU            0.086873
```

## Primary frozen prediction comparisons

```text
  anchor cycle candidate  comparator  estimate        lo        hi  p_Holm_primary
Ferritin  0708   HG_S_r2 RawPair_0_3 -0.121245 -0.220910 -0.033557        0.290686
Ferritin  2123   HG_S_r2 RawPair_0_3  0.252804  0.037271  0.474801        0.297369
    sTfR  0708   HG_D_r2 RawPair_0_3 -0.027826 -0.047423 -0.009846        0.060991
    sTfR  2123   HG_D_r2 RawPair_0_3  0.019190 -0.003911  0.043964        0.452517
     CRP  0708   HG_S_r2 RawPair_4_6  0.011965 -0.006885  0.027820        0.452517
     CRP  2123   HG_S_r2 RawPair_4_6 -0.001513 -0.018208  0.017218        0.863962
    OGTT  0708   HG_G_r2 RawSingle_5 -0.013206 -0.017524 -0.009089        0.000137
```

## Rank-dependent laboratory results

```text
 rank  tests  significant_within_rank  significant_all_ranks
    1     44                       23                     22
    2     44                       21                     19
    3     33                       20                     16
```
The number of tests differs by rank. Significance counts do not establish an optimal rank. Full effects in ZIP.

## Archive inventory

- 123_anchor_coverage.csv
- 135_bootstrap_failures.csv
- 135_canonical_rank_sensitivity.csv
- 135_CBC_HGI_augmented_span.csv
- 135_development_pair_selection.csv
- 135_frozen_contrasts.csv
- 135_frozen_performance.csv
- 135_protocol.json
- 135_rank_associations.csv
