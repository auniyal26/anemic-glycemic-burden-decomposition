# Script 132 — adapted ProJIVE convergence audit

Completed phases: ['simulation', 'biology']; failures: 0.
Same Gaussian model as Script 131; direct marginal likelihood optimisation with analytic gradient. This is not an official R replication. No change to HG7.

comparison_fit_diagnostics: 400 fits; previously converged 296; new stationary 400; audit passes (stationary and likelihood not worse) 400.

                          sum  count
scenario                            
asymmetric_mixing          50     50
contamination              50     50
correlated_factors         50     50
heteroskedastic            50     50
independent_blocks         50     50
nonlinear_coupling         50     50
projive_model              50     50
shared_private_nonlinear   50     50

comparison_bio_fit_diagnostics: 1 fits; previously converged 0; new stationary 1; audit passes (stationary and likelihood not worse) 1.

HG7 same-repetition maximum absolute R2 difference: 1.11e-16 (10400 rows).

sim_paired: 28 targeted contrasts; HG7 favoured 16, comparator favoured 6. Holm applies to this targeted family only.

bio_paired: 28 targeted contrasts; HG7 favoured 0, comparator favoured 1. Holm applies to this targeted family only.

Check convergence AND comparison likelihood gates before interpreting paired estimates. Any failure requires review, not silent exclusion. The direct solver is not a global-optimality proof. FAnchor seed/width sensitivity is a separate audit. No independent population validation.
