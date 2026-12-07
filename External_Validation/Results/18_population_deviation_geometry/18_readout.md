# Script 18 — Population deviation geometry

Exploratory; age 40–74. All-population reference shown for comparability within panel.

| Panel | Dataset | Period | Mean D² | Covariance B² | W² | Largest whitened allocation |
|---|---|---|---:|---:|---:|---|
| HG6 | NHANES | 2005–2008 | 0.6048 | 0.0924 | 0.6972 | shared |
| HG6 | NHANES | 2009–2018 | 0.3054 | 0.0615 | 0.3669 | shared |
| HG6 | NHANES | 2021–2023 | 0.4172 | 0.1695 | 0.5867 | H_restricted |
| HG6 | KNHANES | 2019 | 0.3859 | 0.1130 | 0.4989 | shared |
| HG6 | KNHANES | 2020 | 0.4519 | 0.1118 | 0.5637 | shared |
| HG6 | KNHANES | 2021 | 0.4419 | 0.1180 | 0.5599 | H_restricted |
| HG5 | NHANES | 2005–2008 | 0.5349 | 0.0799 | 0.6148 | shared |
| HG5 | NHANES | 2009–2018 | 0.2093 | 0.0534 | 0.2626 | H_restricted |
| HG5 | NHANES | 2021–2023 | 0.3284 | 0.1481 | 0.4765 | shared |
| HG5 | KNHANES | 2019 | 0.4800 | 0.1093 | 0.5893 | discordant |
| HG5 | KNHANES | 2020 | 0.5708 | 0.1062 | 0.6770 | shared |
| HG5 | KNHANES | 2021 | 0.5328 | 0.1020 | 0.6348 | H_restricted |
| HG5 | KNHANES | 2022 | 0.1373 | 0.0901 | 0.2274 | shared |
| HG5 | KNHANES | 2023 | 0.2537 | 0.1177 | 0.3714 | shared |
| HG5 | KNHANES | 2024 | 0.3418 | 0.1433 | 0.4851 | H_restricted |
| HG4 | NHANES | 2005–2008 | 1.6872 | 0.0835 | 1.7707 | H_restricted |
| HG4 | NHANES | 2009–2018 | 1.1916 | 0.1199 | 1.3116 | H_restricted |
| HG4 | NHANES | 2021–2023 | 1.3726 | 0.2774 | 1.6500 | H_restricted |
| HG4 | KNHANES | 2019 | 0.2974 | 0.0231 | 0.3204 | discordant |
| HG4 | KNHANES | 2020 | 0.2195 | 0.0239 | 0.2434 | discordant |
| HG4 | KNHANES | 2021 | 0.1641 | 0.0214 | 0.1855 | discordant |
| HG4 | KNHANES | 2022 | 0.1322 | 0.0408 | 0.1730 | H_restricted |
| HG4 | KNHANES | 2023 | 0.1144 | 0.0421 | 0.1565 | H_restricted |
| HG4 | KNHANES | 2024 | 0.0468 | 0.0382 | 0.0850 | shared |
| HG4 | MIDJA | Wave 1 | 1.9746 | 0.2064 | 2.1810 | H_restricted |
| HG4 | MIDJA | Wave 2 | 0.8875 | 0.2895 | 1.1769 | H_restricted |
| G3 | NHANES | 2005–2008 | 0.2039 | 0.0783 | 0.2822 | PC |
| G3 | NHANES | 2009–2018 | 0.1281 | 0.0342 | 0.1623 | PC |
| G3 | NHANES | 2021–2023 | 0.1285 | 0.0952 | 0.2237 | PC |
| G3 | KNHANES | 2019 | 0.1986 | 0.1051 | 0.3037 | PC |
| G3 | KNHANES | 2020 | 0.1333 | 0.1020 | 0.2352 | PC |
| G3 | KNHANES | 2021 | 0.1232 | 0.1309 | 0.2541 | PC |
| G3 | MIDUS | Core M2 | 0.2582 | 0.0705 | 0.3287 | PC |
| G3 | MIDUS | Refresher MR1 | 0.2558 | 0.0825 | 0.3383 | PC |

- Distance rows: 324
- Bootstrap rows: 194
- Failures: 0

- Matched panel comparisons only; distances across dimensions or different reference definitions not directly comparable.
- Reference mean equal population/equal period; covariance average within-period, not pooled mixture covariance.
- Historical and all-population references descriptive; LOPO excludes target dataset; MIDJA Wave 2 never trains.
- Whitened Gaussian W2 is mean Mahalanobis squared plus Bures covariance term in reference-whitened space; not empirical full-distribution distance.
- Z group allocations partition rowwise squared norm after symmetric whitening; whitening can mix groups. Basis-dependent, not unique biological effects. Marginal group W2 and native Z shifts are separate, non-additive metrics.
- Bootstrap refits reference and target moments with fixed point-fit Z axes; conditional on alignment, not survey-design inference.
- Assay and fasting equivalence remain provisional; candidate weights; MIDUS/MIDJA selected samples not population-representative.
- No causal identification, healthy reference or clinical thresholds. Raw data, IDs and participant scores never exported.
- No arbitrary access lock. Reproduction requires lawful source access, exact dependencies and code versions.
