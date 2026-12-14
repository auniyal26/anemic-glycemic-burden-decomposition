# Script 131 — Bounded comparator validation

Phases completed: ['simulation', 'biology']
Methods attempted: ['HG7', 'Raw7', 'DCCA_identity_control', 'ProJIVE_EM', 'FAnchor', 'FAnchor_Cond']
Recorded failures: 1; ProJIVE selected fits not converged: 105.

## Matched comparisons

Positive deltas favour HG7. Marginal intervals are unadjusted; Holm p values are separate. Primary simulation pairs exclude nonconverged or nonmonotonic selected EM fits; raw rows retained. Simulation R2 uses training target mean; matched5 excludes HG7 discordance and reduces FAnchor G-private 2D to 1D using reference PCA. Native totals are unequal and descriptive, except full-rank HG7/Raw7/D-CCA equivalence controls. DCCA_identity_control is the algebraic HG7 identity, not a fresh official D-CCA fit.

### sim_paired
Rows: 91
Holm significant favour HG7: 63; favour comparator: 6; remaining: 22.

### bio_paired
Rows: 63
Holm significant favour HG7: 1; favour comparator: 6; remaining: 56.

## Interpretation limits

ProJIVE-model EM is an adapted Python implementation, not an official R replication. FAnchor uses released model code with raw-marker inputs and reduced widths. Neither comparator has native discordance; no synthetic competitor discordance is invented. Reconstruction uses a common frozen affine decoder, not each method's native decoder. ProJIVE convergence and FAnchor seed/width sensitivity need review before manuscript claims. NHANES holdouts were previously examined. Survey bootstrap intervals condition on fitted maps. Added original-style synthetic probes (test-mean uniform R2, sign classification accuracy, linear CKA), equal-rank normalized chordal distance, standardized loading proxies and native EM loadings, common affine reconstruction gain, conditional survey partial R2 and calibration. Classification labels are synthetic signs only. Loading truth exists only in the declared linear generative setting. CKA is descriptive; lower is not always better. No CMI estimate or exact upstream dataset replication. Reconstruction gain is a complementarity measure, not a standalone quality ranking; extra metric contrasts are exploratory. Future comparator policy: evaluate relevant original metrics, shared scientific estimands, matched budgets, and settings favourable to each method. This audit is exploratory, not a publication gate.
