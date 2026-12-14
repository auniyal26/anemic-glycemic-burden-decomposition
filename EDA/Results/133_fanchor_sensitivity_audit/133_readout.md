# Script 133 — FAnchor sensitivity audit

Completed: ['simulation', 'biology']; recorded failures: 0; attempted FAnchor fits: 1552/1552.
Grid: widths (32, 64), epochs (100, 300), seed slots (0, 1), both FAnchor variants; 12 original repetitions per scenario. HG7 unchanged.
No test-based selection. Primary simulation inference averages two seeds within each independent repetition and applies one Holm correction across all complete signal-bearing configuration/group comparisons. Per-seed Script 131-format tables are diagnostic, not a separate primary family.

Baseline reproduction: max HG7 absolute R2 difference 1.11e-16; max FAnchor absolute R2 difference 1.11e-16; unmatched rows 0. Differences may reflect software/hardware; inspect before claims.

direction                  inconclusive
family       width epochs              
FAnchor      32.0  100.0             28
                   300.0             28
             64.0  100.0             28
                   300.0             28
FAnchor_Cond 32.0  100.0             28
                   300.0             28
             64.0  100.0             28
                   300.0             28

Shared factor R2, mean over scenario-level estimates (not a pooled test):
                             HG7_R2  FAnchor_R2  mean_seed_spread
family       width epochs                                        
FAnchor      32.0  100.0   0.779935    0.396984          0.057371
                   300.0   0.779935    0.318685          0.056367
             64.0  100.0   0.779935    0.379583          0.066178
                   300.0   0.779935    0.304705          0.078534
FAnchor_Cond 32.0  100.0   0.779935    0.396984          0.057371
                   300.0   0.779935    0.318685          0.056367
             64.0  100.0   0.779935    0.379583          0.066178
                   300.0   0.779935    0.304705          0.078534
Expected primary contrast cells: 224; observed 224; incomplete 0.

Biology: 56 group/target/period/family ranges; incomplete settings: 0. All ranges descriptive; positive delta favours HG7. Max baseline MSE difference 2.22e-16; unmatched 0.

Per-setting frozen paired tests (one Holm family; same participants, not independent confirmations):
direction     FAnchor  HG7  inconclusive
family                                  
FAnchor            12    1           211
FAnchor_Cond        1    3           220

Limits: raw-marker adaptation of official FAnchor, not its original embedding task; width/epoch grid is bounded, two seeds do not establish exhaustive robustness. Existing NHANES cycles are not independent populations. No diagnostic utility, causal specificity, or global superiority established. No CHARLS access.
