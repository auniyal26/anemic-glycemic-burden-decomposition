# Script 134 v2 — Exploratory screening utility audit

Completed run: True; errors: 0.
Primary endpoint: recorded ferritin <15 µg/L, women aged 20–49; secondary: PHQ-9 >=10, complete nine-item score in adults >=20. Not confirmed diagnoses. No assay/inflammation harmonisation or independent population validation.
Train only 2005–2006; frozen 2007–2008 and 2021–2023. All models use identical eligible samples within each endpoint/cycle. Fixed ridge logistic C=1; reference feature whitening, weighted fits. Probability threshold grid 5–30% is illustrative; primary 10% net-benefit comparisons (six Holm-adjusted survey Wald tests) not a clinically endorsed threshold. Classification operating point chosen in training to achieve at least 80% weighted sensitivity. Paired bootstrap CIs conditional on fitted models; no test-based selection.
Decision is hypothetical referral for confirmatory assessment, not treatment. Direct PHQ-9 screening may be simpler than blood-based prediction. All previously examined NHANES cycles; no CHARLS.

## PHQ decoding audit
cycle  merged_n  exact_valid_before  tiny_zero_cells  complete_after  missing_cells  invalid_nonmissing_cells
 0506      1688                  15            11432            1590            783                        15
 0708      2071                  14            13529            1952           1017                        16
 2123      2415                  31            13514            2118           2512                        23

## Coverage
     endpoint cycle    n  positive  weighted_prevalence  effective_n    status
Ferritin_lt15  0506  416        61             0.118378   298.447505 available
    PHQ9_ge10  0506 1590        95             0.053662  1107.725500 available
Ferritin_lt15  0708  513        85             0.156810   350.389394 available
    PHQ9_ge10  0708 1952       171             0.071173  1213.589131 available
Ferritin_lt15  2123  519        67             0.135500   358.494323 available
    PHQ9_ge10  2123 2118       258             0.122152  1330.000028 available

## Primary net-benefit tests (positive favours HG7)
cycle            HG7  comparator  delta_NB_10  NB_10_lo  NB_10_hi   p_holm    status
 0708     HG7_shared      Hb_RDW    -0.002533 -0.021214  0.013658 1.000000 available
 0708 HG7_discordant     HGI_RDW    -0.009271 -0.030360  0.009238 1.000000 available
 0708 HG7_discordant HGI_CBC_PC1    -0.010866 -0.031747  0.011049 1.000000 available
 2123     HG7_shared      Hb_RDW    -0.005617 -0.018235  0.005236 1.000000 available
 2123 HG7_discordant     HGI_RDW     0.009632 -0.000912  0.019657 0.464401 available
 2123 HG7_discordant HGI_CBC_PC1    -0.001330 -0.017596  0.014565 1.000000 available

## Full-rank negative control
     endpoint cycle                             gate  max_abs_error  passed
Ferritin_lt15  0708 full_rank_prediction_equivalence   2.270406e-14    True
Ferritin_lt15  2123 full_rank_prediction_equivalence   2.176037e-14    True
    PHQ9_ge10  0708 full_rank_prediction_equivalence   1.249001e-15    True
    PHQ9_ge10  2123 full_rank_prediction_equivalence   1.776357e-15    True

Native comparators use unweighted reference maps; primary clinical controls use weighted HG7. FAnchor uses fixed 32-width/100-epoch raw-marker adaptation; ProJIVE is the 132 Python likelihood adaptation. Neither is an original-task replication. Missing fits/labels remain explicit. No demonstrated clinical utility unless discrimination, calibration, and net benefit support it, and even then prospective validation is required.
