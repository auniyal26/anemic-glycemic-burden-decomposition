> **Reading path:** NHANES feasibility → seven-marker decomposition/reconstruction →
> phenotype mapping → temporal transfer → encoding/reverse-inference limits →
> external validation and causal-identification audit.

### Quick navigation

| Stage | Research entries |
| --- | --- |
| Initial feasibility | [20 Aug](#log-aug-20) · [21 Aug](#log-aug-21) |
| Representation and replication | [14 Sep](#log-sep-14) · [16 Sep](#log-sep-16) · [Scripts 25+ backfill](#log-backfill) |
| Simulation and falsification | [17 Sep](#log-sep-17) · [21 Sep](#log-sep-21) |
| Decomposition interpretation | [24 Sep](#log-sep-24) · [25 Sep](#log-sep-25) · [30 Sep](#log-sep-30) |
| Bidirectional / temporal analysis | [2 Oct](#log-oct-02) · [3 Oct](#log-oct-03) |
| Encoding and phenotype equations | [12 Oct](#log-oct-12) · [13 Oct](#log-oct-13) · [14 Oct](#log-oct-14) |
| External / causal stress tests | [15 Oct](#log-oct-15) |
| Script inventory and corrections | [EDA coverage backfill](#log-script-coverage) |
| Manuscript figures | [8 Nov](#log-nov-08) |
| Expanded structural validation | [12 Nov](#log-nov-12) |

---

<a id="log-aug-20"></a>

# Research Log — 20 August 2026

## Project

**Hematological and Glycemic Decomposition of Depression**

## Goal for Today

Test whether the proposed decomposition framework is empirically viable using NHANES 2005–06 and 2007–08 before moving further into the PhD proposal and presentation.

## Conceptual Framework

Working mechanism:

1. Preserve the original mapping/reference.
2. Work on copies rather than overwrite the original representation.
3. Replace one large function with smaller components.
4. Quantify reconstruction/information loss after transformations.
5. Use domain knowledge to preserve clinically meaningful structure.
6. Decompose residual/latent structure where appropriate.
7. Test whether recovered components are stable and reproducible.

For this problem:

- $A$ = hematological burden
- $G$ = glycemic burden
- $P$ = depressive phenotype
- $X$ = demographic/confounding variables

Initial model:

$$
P=f(A,G,A\times G,X)
$$

---

## Data

NHANES 2005–06 and 2007–08.

Core dataset:

- CBC
- demographics
- HbA1c
- PHQ-9

Matched sample:

- Raw matched: **11,329**
- Complete A/G/P: **9,743**
- PHQ-9 ≥ 10: **776**

A PHQ encoding issue was identified and corrected: values representing zero were stored as approximately `5.397605e-79`.

---

## 01–04 — Initial Representation Tests

### Naive representation

$$
A=-z(Hb)
$$

$$
G=z(HbA1c)
$$

Results:

- $A$: $\beta=0.0033,\ p=.961$
- $G$: $\beta=0.3113,\ p\approx5\times10^{-6}$
- $A\times G$: $\beta=0.0124,\ p=.869$
- $R^2\approx.023$
- reconstruction error = **0**

The algebra reconstructed perfectly, but the naive anemia representation showed essentially no useful signal.

### Domain-informed representation

Anemia burden:

$$
A^*=\max(Hb_{\text{threshold(sex)}}-Hb,0)
$$

Thresholds:

- male: 13 g/dL
- female: 12 g/dL

Glycemic burden:

$$
G^*=\max(HbA1c-5.7,0)
$$

Interaction:

$$
A^*G^*=A^*\times G^*
$$

Model results:

- $A$: $\beta=0.640,\ p=.000107$
- $G$: $\beta=0.320,\ p=.000050$
- $A\times G$: $\beta=-0.268,\ p=.047$

The anemia signal reappeared after changing the representation.

**Key result:** representation choice can erase or recover phenotype-relevant information.

---

## 05 — Cross-Cycle Replication and Nonlinearity

The main $A$ and $G$ effects were more stable across cycles than the interaction.

Nonlinear pooled models slightly improved training fit but generalized poorly across cycles.

Cross-cycle nonlinear prediction produced negative test $R^2$.

Current interpretation:

$$
P\approx f_A(A)+f_G(G)+\text{residual}
$$

rather than requiring a large reproducible $A\times G$ interaction.

---

## 06–09 — Depression Phenotype Decomposition

The first residual ICA design incorrectly removed $A$ and $G$ before decomposition, forcing their later associations to zero. The design was corrected by removing only confounders before ICA.

Four-component ICA retained approximately **70.5%** of standardized residual information.

Independent decomposition in each cycle produced component similarities of approximately:

- IC1: **0.859**
- IC2: **0.875**
- IC3: **0.956**
- IC4: **0.561**

ICA repeated across 100 random seeds showed very high stability for IC1–IC3.

IC4 was less stable, especially in 2005–06.

### Current position

The strongest evidence supports approximately **three reproducible latent phenotype dimensions**, rather than assuming all four ICA components are equally reliable.

---

## Current Scientific Interpretation

The framework is empirically viable as a proof-of-concept.

What survived:

1. Original data/reference can be preserved.
2. Reconstruction can be explicitly checked.
3. Representation choice materially affects recovered signal.
4. $A$ and $G$ are more stable than a large nonlinear interaction.
5. Depression is not behaving as one homogeneous variable.
6. Reproducible latent phenotype structure exists across cycles.
7. The main latent structures are highly stable to ICA initialization.

### Main limitations

- Cross-sectional data cannot establish causality.
- Physiological effect sizes are small.
- ICA initialization stability is not sampling stability.
- $A\times G$ is not reliably replicated.
- External validation is still required.
- Full NHANES survey implementation still needs strengthening.

## Next Steps

1. Bootstrap sampling stability.
2. Determine the appropriate number of phenotype components.
3. Implement full NHANES survey design.
4. Formalize phenotype interpretation.
5. Add richer hematological features.
6. Test latent hematological and glycemic representations.
7. Compare alternative statistical frameworks.
8. Move toward external/Indian validation.

---

<a id="log-aug-21"></a>

# Research Log — 21 August 2026

## Project

**Disentangling Hematological and Glycemic Contributions to Depressive Symptoms**

## Objective

Strengthen the initial A/G findings using proper confounding control, complex-survey analysis, phenotype validation, alternative glycemic definitions and internal physiological decomposition.

---

## Data Integrity and Analysis Freeze

A full integrity audit confirmed:

- required raw NHANES files
- unique SEQN identifiers
- PHQ-9 encoding
- complete A/G/P sample: **N = 9,743**
- raw-file hashes and transformation ledger
- reproducible latent-component structure

The exploratory analysis was frozen with:

- raw hashes
- transformation parameters
- ICA/scaler settings
- participant mappings
- seeds
- thresholds

---

## Confounding and Survey Design

Staged adjustment sets were defined:

- X0 = age + sex + race/ethnicity
- X1 = X0 + income + education + smoking
- X2 = X1 + BMI
- X3 = X2 + kidney function

Additional decisions:

- age ≥20
- known pregnancy excluded
- kidney function treated cautiously
- HbA1c/RBC measurement coupling explicitly acknowledged
- NHANES weights, strata and PSU retained

Matched survey sample:

**n = 7,957**

---

## Somatic Depression Signal

Somatic score defined a priori from:

- sleep
- fatigue
- appetite

Across survey-weighted models:

- $A$ survives adjustment
- $G$ survives adjustment
- pooled $A\times G$ remains sub-additive rather than synergistic

Independent-cycle replication showed similar negative interaction direction and magnitude, but confidence intervals crossed zero.

Therefore:

> Direction replicated better than strict interaction significance.

---

## Glycemia Sensitivity

Using fasting glucose instead of HbA1c:

- $A$ remained
- fasting-glucose $G$ remained
- $A\times G$ remained directionally similar but uncertain

This reduced concern that the glycemic signal was simply an HbA1c artifact caused by RBC turnover.

Clinical diabetes categories were less informative than continuous glycemic physiology.

---

## Formal Phenotype Validation

### Ordinal CFA

A two-factor PHQ structure outperformed a one-factor model in both cycles.

Somatic factor:

- sleep
- fatigue
- appetite

The measurement structure was approximately invariant across cycles.

### MIMIC / SEM

Model fit:

- **CFI = 0.996**
- **RMSEA = 0.011**
- **SRMR = 0.039**

Somatic factor:

- $A$: **replicates**
- $G$: **replicates**
- $A\times G$: **partial**

Cognitive-affective factor showed weaker physiological associations.

### DIF audit

No FDR-stable direct item effect was found for:

- $A$
- $G$
- $A\times G$

This suggests the signal operates at the broader somatic-factor level rather than being driven by one PHQ item.

---

## Internal Composition of A and G

### Hematological block

Exploratory variables:

- Hb
- hematocrit
- RBC count
- MCV
- MCH
- MCHC
- RDW

Complete sample:

**n = 8,686**

Three PCA dimensions were strongly reproducible across cycles.

Cross-cycle loading similarities:

- PC1: **0.999**
- PC2: **0.996**
- PC3: **0.995**

The hematological state is therefore clearly **multidimensional**.

The original Hb-deficit scalar captures only part of this structure.

### Glycemic block

Variables:

- HbA1c
- fasting glucose

Complete fasting sample:

**n = 4,204**

PC1 explained approximately **91%** of variance in both cycles and correlated strongly with the original scalar $G$.

Therefore the two-marker glycemic state appeared much closer to one dominant dimension.

---

## Current Scientific Position

1. A reproducible somatic depressive phenotype exists.
2. Hematological burden is associated with it.
3. Glycemic burden contributes independently.
4. Survey-weighted and latent-variable analyses converge.
5. The signal is not driven by one PHQ item.
6. Hematological state is substantially multidimensional.
7. The simple two-marker glycemic state is largely dominated by one axis.
8. $A\times G$ remains secondary because it is less robust than the main effects.

### Main interpretation

The original proxies were:

$$
A\approx\text{hemoglobin deficit}
$$

$$
G\approx\text{HbA1c excess}
$$

They are not equally informative.

Scalar $G$ approximates the available glycemic state reasonably well.

Scalar $A$ does not adequately represent hematological state.

## Next Step

Use stable physiological components to determine:

- which $A_i$ predict the somatic phenotype
- which $G_j$ predict it
- whether specific $A_i\times G_j$ interactions reproduce

Do not yet treat exploratory PCA components as final physiological representations.

---

<a id="log-sep-14"></a>

# Research Log — 14 September 2026

## Project

**Computational Physiological Decomposition — Hematological and Glycemic Testbed**

## Objective

Move from exploratory A/G models toward finalized, outcome-independent physiological representations and test:

1. structural stability
2. reconstruction
3. phenotype information beyond scalar burdens
4. frozen temporal transfer

---

## Final Reduced Hematological Representation

Final primitive basis:

$$
A_{\text{raw}}=
\{Hb,\ RBC,\ MCV,\ RDW\}
$$

Three components were retained.

Discovery sample:

**n = 8,686**

Cross-cycle loading similarities:

- PC1: **0.993**
- PC2: **0.993**
- PC3: **0.999**

Reconstruction energy:

- 2005–06 → 2007–08: **0.989**
- pooled 2005–08: **0.992**

The reduced hematological state therefore preserves >99% of standardized information using three stable dimensions.

---

## Frozen Hematological Transfer

The 2005–08 transform was projected forward without refitting.

Reconstruction:

- 2009–18: **0.993**
- 2021–23: **0.996**

The hematological representation remains structurally stable through 2021–23.

This means later failure of the simple Hb-deficit scalar cannot automatically be interpreted as failure of the underlying hematological state.

---

## Glycemic Representation

### Minimal G baseline

HbA1c + fasting glucose remained dominated by one common axis and is now treated as a **minimal glycemic measurement baseline**, not proof that glycemic physiology is inherently one-dimensional.

### Deep G3 representation

$$
G3=
\{HbA1c,\ fasting\ glucose,\ \log(fasting\ insulin)\}
$$

Discovery sample:

**n = 4,145**

Approximate variance:

- PC1: **63%**
- PC2: **31%**
- PC3: **6%**

Cross-cycle loading similarity was approximately **0.9997–0.9999**.

Correlation with log-HOMA-IR:

- G3-PC1: **0.556**
- G3-PC2: **0.828**
- G3-PC3: **0.037**

Descriptive interpretation:

- PC1 = broad/common glycemic state
- PC2 = insulin-related dimension
- PC3 = smaller glucose-measurement discordance dimension

These remain descriptive rather than mechanistic labels.

---

## Extended G4 Representation

$$
G4=
\{HbA1c,\ fasting\ glucose,\ \log(fasting\ insulin),\ 2h\ OGTT\}
$$

Adding OGTT revealed additional challenge-response structure.

Cross-cycle loading similarities remained approximately **0.985–0.997**.

Important limitation:

> OGTT is unavailable after 2015–16, so G4 cannot support the full temporal ladder through 2021–23.

---

## Combined A + G3 Discovery Model

Joint fasting phenotype sample:

**n = 3,815**

Somatic phenotype:

- A PCs given G PCs + X: **p = 0.001546**
- G PCs given A PCs + X: **p = 0.027443**
- all six PCs beyond scalar A + G: **p = 0.014596**
- scalar A + G beyond all six PCs: **p = 0.955583**

Incremental information:

- scalar A + G beyond X: $\Delta R^2=0.004638$
- all PCs beyond X: $\Delta R^2=0.015235$
- PCs beyond scalar model: $\Delta R^2=0.010642$
- scalars beyond PCs: $\Delta R^2=0.000046$

### Main discovery conclusion

The multidimensional A + G3 representation contains substantially more somatic-phenotype information than conventional scalar A + G.

The information loss is asymmetric:

- scalar anemia loses substantial information
- scalar glycemia preserves more of the relevant G3 signal

---

## A/G Separability

Cross-block component correlations were generally weak.

Maximum absolute correlation:

**≈ 0.20**

This supports **statistical nonredundancy**, not biological independence.

---

## Frozen Temporal Phenotype Transfer

The discovery representations were projected forward unchanged.

No:

- representation refitting
- temporal re-standardization
- component reordering

### 2009–18

Somatic phenotype:

- A PCs given G PCs + X3: **p = 0.000070**
- G PCs given A PCs + X3: **p = 0.005769**
- all PCs beyond scalar A + G: **p = 0.006570**
- scalar pair beyond all PCs: **p = 0.176**

Incremental information:

- scalar model beyond X: $\Delta R^2=0.003869$
- all PCs beyond X: $\Delta R^2=0.007014$
- PCs beyond scalars: $\Delta R^2=0.003643$
- scalars beyond PCs: $\Delta R^2=0.000497$

The discovery decomposition advantage therefore formally replicated in 2009–18.

### Component-level replication

Major directions also reproduced:

- A-PC1: negative
- A-PC3: positive
- G-PC1: positive

This indicates that transfer is not limited to a global model statistic.

---

## 2021–23 Modern Holdout

The frozen representation remained structurally stable.

The full phenotype model became design-limited because the single modern cycle provides insufficient survey denominator degrees of freedom for the full block tests.

Effect-size pattern:

- scalar model beyond X: $\Delta R^2=0.002373$
- all PCs beyond X: $\Delta R^2=0.010668$
- PCs beyond scalar model: $\Delta R^2=0.011688$
- scalars beyond PCs: $\Delta R^2=0.003392$

This remains suggestive but is **not treated as confirmatory inference**.

---

## Current Scientific Position

The first physiological testbed now supports:

$$
\text{raw biomarkers}
\rightarrow
\text{outcome-independent decomposition}
\rightarrow
\text{reconstruction}
\rightarrow
\text{separability}
\rightarrow
\text{phenotype mapping}
\rightarrow
\text{scalar information-loss test}
\rightarrow
\text{frozen temporal transfer}
$$

Current evidence supports:

1. Hematological state is multidimensional and structurally stable.
2. Glycemic state becomes multidimensional once insulin and OGTT are included.
3. Scalar anemia loses phenotype-relevant information.
4. G3 independently contributes alongside A.
5. The combined A + G3 representation contains more information than scalar A + G.
6. The decomposition advantage replicates in 2009–18.
7. The representations remain structurally valid through 2021–23.
8. The 2021–23 phenotype analysis remains design-limited.
9. Scalar association failure can occur while multidimensional physiological structure remains preserved.

## Important Boundaries

Do not currently claim:

- causality
- clinical prediction or diagnostic utility
- biological independence of A and G
- stable A×G interaction
- final biological mechanisms for the PCs
- confirmatory 2021–23 significance
- that scalar-A failure has a known biological cause

---

<a id="log-sep-16"></a>

# Research Log — 16 September 2026

## Objective

Test whether G4 should replace G3, and stress-test:

- broad A×G interactions
- age modification
- sex modification
- BMI modification
- eGFR modification

---

## G4 Structural Test

Extended glycemic representation:

$$
G4=
\{HbA1c,\ FPG,\ \log(fasting\ insulin),\ 2h\ OGTT\}
$$

Outcome-independent G4 discovery fit:

**n = 3,308**

K3 reconstruction:

- 2005–08: **92.83%**
- frozen 2009–16: **93.12%**

G4 therefore transfers structurally well.

---

## Same-Sample G3 vs G4

Exact OGTT analytic samples:

- 2005–08: **n = 2,972**
- 2009–16: **n = 6,248**

Weighted $R^2$:

| Period | A + G3 | A + G4 |
|---|---:|---:|
| 2005–08 | 0.08263 | 0.08278 |
| 2009–16 | 0.08174 | 0.08269 |

2h OGTT beyond full G3:

- 2005–08: **p = 0.416**
- 2009–16: **p = 0.062**

G4 adds physiological challenge-response information, but there is currently **no replicated evidence that OGTT adds substantial depressive-phenotype information beyond G3**.

Therefore:

$$
G3=\text{primary transferable glycemic representation}
$$

$$
G4=\text{extended physiological representation}
$$

---

## Hematology Under G4 Adjustment

A components remained informative after adjustment for G4:

- 2005–08: **p = 0.00738**
- 2009–16: **p = 0.000332**

G4 given A:

- 2005–08: **p = 0.0226**
- 2009–16: **p = 0.150**

The hematological representation therefore remains particularly robust across periods.

---

## A × G4 Interaction

No reproducible multiplicative phenotype interaction was detected.

2009–16:

- PC1 × PC1: **p = 0.392**
- all 9 A×G4 terms: **p = 0.250**

Discovery interaction inference remained survey-df limited.

Current evidence therefore favors:

$$
P\approx A+G+X
$$

over requiring:

$$
P\approx A+G+A\times G+X
$$

This does **not** imply that hematology and glycemia are biologically independent.

The stronger literature-supported A–G coupling remains erythrocyte-state effects on HbA1c interpretation.

---

## X Effect Modification

Prespecified modifiers:

- age
- sex
- BMI
- eGFR

No modifier survived multiplicity correction.

The closest nominal result was the combined age-interaction block in 2009–16:

- **p = 0.063**
- BH-adjusted **q = 0.646**

No robust X-dependent heterogeneity is currently supported.

---

## Current Working Hierarchy

### Core

- A basis: Hb + RBC + MCV + RDW
- G3: HbA1c + FPG + insulin
- additive phenotype model with X adjustment

### Useful Extensions

- G4 with 2h OGTT
- temporal drift analysis
- targeted mechanistic A–G measurement coupling

### Secondary / Sensitivity

- broad A×G interactions
- age / sex / BMI / eGFR effect modification

---

## Next Session

1. Fix the Script 49 development-vs-replication temporal-shift contrast.
2. Review auxiliary physiological markers.
3. Classify candidates as:
   - core stable
   - useful extension
   - sensitivity only
4. Avoid indiscriminate biomarker expansion.
5. Preserve A + G3 as the primary framework unless new evidence justifies changing it.

<a id="log-backfill"></a>

# Research Log Backfill — Work Completed After Script 24

## Project
**Computational Physiological Decomposition — Haematological × Glycaemic Testbed**

## Reason for Backfill

The previous experiment log ended after Script 24.

A substantial set of validation, transfer, falsification, simulation, and interpretability experiments was subsequently completed but not added to the running log.

This section reconstructs that work from the repository artifacts and generated results.

---

# Phase 1 — Formalizing Separability, Information Gain, and Transfer

## Scripts 25–27 — Validity, Separability, and Incremental Information

### Script 25
`25_pre_presentation_validity_audit.py`

A pre-presentation validity audit was run to challenge the preliminary conclusions before treating them as stable evidence.

The focus shifted from:

`A and G associate with depression`

toward:

`Do A and G contain distinguishable physiological information, and does a richer representation retain useful information that scalar proxies lose?`

### Script 26
`26_formal_separability_test.py`

Formalized the separability question.

The important distinction established was:

- low statistical correlation does **not** imply biological independence;
- biological coupling, measurement coupling, and observed statistical dependence are separate questions.

The original scalar burdens showed weak weighted correlation:

`rho_w ≈ 0.045`

This supported **statistical non-redundancy**, not biological independence.

### Script 27
`27_incremental_information_test.py`

Tested whether richer physiological information contributes beyond the clinical scalar burdens.

This introduced the central asymmetry test:

`rich representation beyond scalar`

versus

`scalar beyond rich representation`

This became one of the core methodological criteria used throughout the later work.

---

# Phase 2 — Frozen Temporal Transfer

## Scripts 28–33 — Temporal Validation Pipeline

### Script 28
`28_freeze_temporal_transfer_protocol.py`

A formal frozen-transfer protocol was established.

Rules:

- discovery transformations are frozen;
- no future-cycle refitting;
- no silent future re-standardization;
- future data are projected into the discovery coordinate system;
- later failure is treated as evidence rather than corrected post hoc.

### Scripts 29–31
- `29_download_temporal_validation_data.py`
- `30_build_frozen_transfer_cohort.py`
- `31_amend_transfer_weight_and_finalize_cohort.py`

Later NHANES cycles were harmonized and the survey-weighted temporal cohorts were constructed.

This extended the testbed beyond NHANES 2005–08 into:

- NHANES 2009–18
- NHANES 2021–23

### Script 32
`32_run_frozen_temporal_transfer_test.py`

The simple first-pass A/G representations were transferred forward.

Results:

### 2009–18
Both first-pass signals reproduced:

- A: beta ≈ **0.158**, p ≈ **0.001**
- G: beta ≈ **0.107**, p ≈ **0.00013**

### 2021–23
The simple haematological scalar no longer reproduced:

- A X0: beta ≈ **0.055**, p ≈ **0.73**

The glycaemic scalar remained positive:

- G X0: beta ≈ **0.200**, p ≈ **0.006**

The fully adjusted X3 model was design-limited in the single modern NHANES cycle.

### Script 33
`33_audit_2021_2023_transfer_failure.py`

The modern A failure was audited rather than automatically attributed to a biological cause.

Potential explanations considered included:

- survey design;
- measurement context;
- changing population composition;
- missingness;
- assay context;
- broader distribution shift.

No causal explanation was assigned.

This failure became scientifically useful:

> A scalar representation can work in discovery, reproduce for a decade, and still fail under later distribution shift.

---

## Scripts 34–36 — Evidence Consolidation

- `34_build_presentation_evidence_pack.py`
- `35_cleanup_presentation_visuals.py`
- `36_build_final_presentation_candidates.py`

The accumulated discovery and temporal results were consolidated into an auditable evidence pack and presentation-ready outputs.

At this point the research question had shifted from simple association toward **representation quality, preservation, separability, and transfer**.

---

# Phase 3 — Component-Level Physiological Analysis

## Scripts 37–38 — Component-Level Phenotype Mapping

### Script 37
`37_component_level_phenotype_models.py`

The physiological PCA components were tested directly against the depressive phenotype rather than treating the entire A or G block as a single number.

A major result emerged:

- information beyond A-PC1 remained;
- A-PC2/3 jointly added phenotype information;
- scalar A did not recover the information contained in the multivariate A representation.

This suggested that haematological phenotype information was not confined to a simple haemoglobin-deficit direction.

### Script 38
`38_cross_cycle_component_replication.py`

The component-level relationships were challenged across independent discovery cycles.

Specific A-component directions showed reproducibility, motivating construction of a final reduced and frozen haematological representation.

---

# Phase 4 — Final Reduced Haematological Representation

## Script 39 — Reduced A Representation

`39_freeze_reduced_A_representation.py`

The earlier seven-variable CBC representation contained substantial algebraic redundancy.

The final reduced basis became:

- haemoglobin;
- RBC count;
- MCV;
- RDW.

Complete reduced-CBC sample:

**n = 8,686**

Three components were retained outcome-independently.

Approximate variance:

- PC1: **47–48%**
- PC2: **36–37%**
- PC3: **14–16%**
- PC4: only **~0.6–0.7%**

Cross-cycle loading similarity:

- PC1 ≈ **0.993**
- PC2 ≈ **0.993**
- PC3 ≈ **0.999**

Final pooled reconstruction:

**~99.2%**

Frozen 2005–06 → 2007–08 reconstruction:

**~98.9%**

Conclusion:

> The reduced haematological state can be compressed into three stable dimensions while preserving essentially all measured information.

No depression outcome was used to construct the representation.

---

## Script 40 — Frozen A Temporal Projection

`40_project_frozen_A_temporal.py`

The discovery A transform was projected unchanged into later NHANES periods.

Reconstruction:

- 2009–18: **~99.3%**
- 2021–23: **~99.6%**

Therefore the **haematological coordinate system itself remained structurally valid**, even when the crude Hb-deficit scalar weakened later.

This established an important distinction:

> representation stability ≠ phenotype-mapping stability.

---

# Phase 5 — Deep Glycaemic Representation

## Script 41 — Two-Marker Baseline

`41_freeze_and_transfer_G_representation.py`

Initial glycaemic representation:

- HbA1c
- fasting glucose

The space was dominated by one common dimension:

- PC1 ≈ **91%** variance in discovery;
- similar structure persisted temporally.

This was treated only as a minimal glycaemic measurement baseline.

---

## Script 42 — Deep G Structure and Assay Audit

`42_deep_G_structure_and_assay_audit.py`

Core transferable representation:

`G3 = {HbA1c, fasting glucose, log fasting insulin}`

Extended representation:

`G4 = {HbA1c, fasting glucose, log fasting insulin, 2h OGTT}`

### G3 discovery

n ≈ **4,145**

Variance:

- PC1 ≈ **63%**
- PC2 ≈ **31%**
- PC3 ≈ **5–6%**

Cross-cycle loading similarities were all approximately **0.999+**.

Physiological anchors using log-HOMA-IR:

- G-PC1: r ≈ **0.556**
- G-PC2: r ≈ **0.828**
- G-PC3: r ≈ **0.037**

Working interpretation:

- G-PC1 = broad/common glycaemic state;
- G-PC2 = insulin-related dimension;
- G-PC3 = smaller glucose-measurement discordance dimension.

These remained descriptive labels, not final mechanistic identities.

Insulin assay changes across NHANES periods were explicitly audited rather than silently calibrated away.

---

## Script 43 — Deep G Phenotype Mapping

`43_deep_G_phenotype_mapping.py`

G3 and G4 representations were tested against somatic depressive phenotype using survey-aware inference.

G3 contributed phenotype information alongside the haematological representation.

However, much of the transferable glycaemic signal remained concentrated in the common G-PC1 axis.

This differed from haematology, where meaningful information was distributed across multiple axes.

---

# Phase 6 — Final Combined A + G Representation

## Script 44 — Combined Discovery Model

`44_final_reduced_A_deep_G3_combined_discovery.py`

Final discovery representation:

- 3 frozen A components
- 3 G3 components

Joint fasting phenotype sample:

**n ≈ 3,815–3,830**, depending on outcome completeness.

Somatic phenotype results showed:

- A PCs given G PCs + covariates: significant;
- G PCs given A PCs + covariates: significant;
- A PCs beyond scalar A/G: significant;
- scalar burdens beyond PCs: essentially no added information.

Approximate discovery information gains:

- scalar A+G beyond X: ΔR² ≈ **0.0046**
- all six PCs beyond X: ΔR² ≈ **0.015**
- PCs beyond scalars: ΔR² ≈ **0.010–0.011**
- scalars beyond PCs: approximately **zero**

Cross-block A/G component correlations were generally weak.

Maximum |r| ≈ **0.20**

Conclusion:

> The A and G component spaces were statistically distinguishable and the multivariate representation retained considerably more phenotype-associated information than threshold scalars.

This did **not** establish biological independence.

---

# Phase 7 — Frozen Combined Temporal Transfer

## Script 45

`45_frozen_combined_AG_temporal_phenotype_transfer.py`

The entire discovery representation was frozen and projected forward.

No refitting.

No future re-standardization.

### 2009–18 replication

The multivariate advantage formally reproduced.

Approximate findings:

- A PCs given G PCs + X3: p ≈ **7 × 10^-5**
- G PCs given A PCs + X3: p ≈ **0.0058**
- A-PC2/3 beyond A-PC1: p ≈ **0.0019**
- G-PC2/3 beyond G-PC1: p ≈ **0.84**
- all PCs beyond scalar A+G: p ≈ **0.0066**
- scalars beyond all PCs: p ≈ **0.18**

Specific replicated mappings included:

- A-PC1: negative somatic association;
- A-PC3: positive somatic association;
- G-PC1: positive somatic association.

Thus transfer was not merely a global R² phenomenon.

Specific physiological component–phenotype relationships also persisted.

### 2021–23

Formal full-model survey inference was design-limited.

However, the information pattern remained:

- PCs contained substantially more phenotype information than the scalar model;
- the multidimensional A representation remained intact despite weakening of the simple scalar-A result.

This suggested that phenotype-relevant information can redistribute across physiological dimensions while the underlying representation remains structurally preserved.

---

# 15–16 September — Outcome-Independent Refreeze and Falsification

## Script 46 — Refreeze Outcome-Independent Representations

`46_refreeze_outcome_independent_representations.py`

The final A and G representations were rebuilt/frozen under an explicitly outcome-independent pipeline.

This removed any remaining ambiguity about outcome leakage.

The representation construction remained independent of PHQ/depression.

---

## Script 47 — Domain-Corrected Combined Inference

`47_domain_corrected_combined_AG_inference.py`

The complex-survey implementation was corrected to preserve the full survey design before applying analysis-domain restrictions.

This became the authoritative inferential scaffold.

Final primary discovery somatic sample:

**n = 3,830**

Final 2009–18 replication:

**n = 9,919**

The component-over-scalar result remained.

---

## Script 48 — Comparator and Sensitivity Audit

`48_comparator_and_sensitivity_audit.py`

Several alternative explanations were challenged.

### Raw physiology vs PCA

Raw physiology performed extremely similarly to the PCA representation.

Difference in weighted R²:

- discovery: approximately **0.0007**
- replication: approximately **0.00003**

Raw variables still added information beyond threshold scalars.

Interpretation:

> PCA is not manufacturing new information.

It is acting mainly as a compact, stable coordinate system for information already present in the raw physiology.

### Model sensitivity

The result survived:

- quasi-Poisson outcome modelling;
- removal of insulin;
- removal of HbA1c;
- alternative physiological representations.

This strengthened the interpretation that the result was not dependent on one marker or one exact regression family.

---

# 16 September — Interaction, Temporal Drift, and G4 Challenge

## Script 49 — Interaction and Temporal Drift Audit

`49_interaction_and_temporal_drift_audit.py`

Explicit temporal mapping tests were run.

Time was represented as ordered NHANES cycle.

Component × time terms tested whether phenotype mapping changed while keeping the physiological coordinates frozen.

Results:

### Haematology
Linear temporal drift:

**p ≈ 0.858**

No evidence that the A-component mapping changed systematically with time.

### Glycaemia
G block temporal drift:

**p ≈ 0.0189**

Evidence of block-level temporal change.

However:

- no individual G temporal interaction survived BH correction;
- minimum BH-adjusted p ≈ **0.061**.

Arbitrary cycle-specific slope heterogeneity:

- A: p ≈ **0.605**
- G: p ≈ **0.131**

Interpretation:

> There is some evidence that the overall glycaemic phenotype mapping changes through time, but not enough evidence to identify one specific glycaemic component as the stable source of that drift.

---

## Script 50 — G4 Extension and Modifier Audit

`50_g4_extension_and_modifier_audit.py`

2-hour OGTT was added as a fourth glycaemic marker.

G4 produced additional physiological structure but only tiny phenotype-model improvement.

OGTT beyond G3:

- discovery: p ≈ **0.42**
- replication: p ≈ **0.06**

Incremental R² gain from G4 was approximately:

- discovery: **0.00015**
- replication: **0.00095**

No G4 modifier survived multiplicity correction.

Therefore G3 remained the preferred transferable glycaemic representation.

G4 is physiologically richer, but its extra complexity was not justified for the core temporal model.

---

<a id="log-sep-17"></a>

# 17 September — Synthetic Longitudinal Ground-Truth Experiment

A separate `Synthetic_Longitudinal` analysis branch was created.

Important:

The script numbering in this branch overlaps later NHANES script numbers; these are separate experiment namespaces.

---

## Simulation Script 51 — Calibration Cohort

`51_prepare_simulation_calibration.py`

A simulation calibration cohort was constructed using **only NHANES 2005–08 discovery information**.

Leakage guards explicitly prevented future NHANES cycles from informing the simulator calibration.

The frozen outcome-independent A/G representations from Script 46 were used as the real-data reference.

Purpose:

> Build synthetic longitudinal experiments without pretending that repeated cross-sectional NHANES provides true individual trajectories.

---

## Simulation Script 52 — Synthetic Baseline Humans

`52_generate_synthetic_humans.py`

A synthetic baseline population was generated from the discovery-period physiological and demographic structure.

These participants were synthetic individuals rather than copied longitudinal NHANES subjects.

---

## Simulation Script 53 — Longitudinal Lives V1

`53_simulate_longitudinal_lives.py`

Synthetic individuals were evolved for approximately 15 years.

Hidden physiological truth was deliberately defined separately from the PCA representation.

Four prespecified worlds were generated:

1. `stable_additive`
2. `mapping_drift`
3. `ag_interaction`
4. `measurement_shift`

This gave known ground truth for questions that NHANES itself cannot answer.

### Stable additive
A and G contribute without a true interaction or mapping drift.

### Mapping drift
A/G → phenotype coefficients change with time.

### A×G interaction
A true interaction is deliberately introduced.

### Measurement shift
Observed HbA1c changes because of an assay-like shift despite the underlying glycaemic state remaining unchanged.

---

## Simulation Script 54 — Frozen Dynamic Framework Test

`54_test_dynamic_framework.py`

The framework was tested **without access to hidden truth**.

Models included:

- persistence;
- scalar additive;
- component additive;
- component + time;
- component + time + A×G interactions.

Ridge regression was used as a stable initial comparison model.

Training:

- years 0–4

Validation:

- years 5–9

Future test:

- years 10–14

Additionally:

**20% of synthetic people were never used for model fitting.**

This created both:

- future-time testing;
- unseen-person testing.

The frozen Script 46 physiological representation was projected into all synthetic years without refitting.

---

## Simulation Script 55 — Hidden-Truth Validation

`55_validate_against_hidden_truth.py`

Only **after predictions had been frozen** was the hidden simulator truth opened.

Hash checks ensured predictions could not be changed after seeing the answer.

This allowed three separate questions:

1. Do components outperform scalars when the true physiological state is known?
2. Do explicit time terms help specifically when the mapping truly drifts?
3. Do A×G terms help when an interaction truly exists?

This was the first controlled ground-truth validation of the framework logic.

---

## Simulation Script 56 — Reality Check Against Later NHANES

`56_compare_synthetic_to_future_nhanes.py`

Synthetic trajectories were compared against actual later repeated-cross-sectional NHANES cycles.

Comparison cycles:

- 2007–08
- 2009–10
- 2011–12
- 2013–14
- 2015–16
- 2017–18

2021–23 was deliberately left untouched.

Age/sex post-stratification was used before comparing synthetic and actual distributions.

The first simulator showed non-trivial discrepancies from later real NHANES, with some maximum standardized differences around or above 1 SD.

This was treated as simulator misspecification rather than ignored.

---

# Synthetic Longitudinal V2

## Script 57 — Corrected Longitudinal Lives

`57_simulate_longitudinal_lives_v2.py`

The first simulator had an important phenotype-dynamics problem:

the autoregressive formulation could pull individual depressive phenotype trajectories toward zero rather than preserving an individual's baseline symptom set-point.

V2 corrected this.

Each synthetic person was assigned an individual baseline latent set-point.

Temporal persistence then occurred **around that set-point** rather than shrinking everyone toward zero.

Physiological transition assumptions were otherwise kept unchanged.

This was an important failure-and-correction step.

---

## Scripts 58–60 — V2 Framework, Truth Audit, Reality Check

- `58_test_dynamic_framework_v2.py`
- `59_validate_against_hidden_truth_v2.py`
- `60_compare_synthetic_v2_to_future_nhanes.py`

The full frozen prediction → hidden-truth validation → later-NHANES reality-check pipeline was rerun using the corrected simulator.

The design preserved:

- chronological train/validation/test splitting;
- unseen-person holdout;
- frozen A/G transforms;
- hidden-truth isolation;
- hash-verified prediction freezing.

The synthetic experiments established the conceptual distinction:

> **representation stability asks whether the physiological coordinate system survives; mapping stability asks whether its relationship with the phenotype survives.**

They also demonstrated why time-dependent terms should only be rewarded when the underlying mapping actually changes.

The simulator was treated as a **methodological sandbox**, not as evidence that NHANES contains true individual longitudinal trajectories.

---

<a id="log-sep-21"></a>

# 21 September — Formal Lock-In / Falsification Suite

## NHANES Script 51 — Lock-In Falsification Suite

`51_lock_in_falsification_suite.py`

A formal attempt was made to break the core result before moving forward.

Final status:

**53 PASS**
**2 WARN**
**0 FAIL**
**3 INFO**
**7 UNTESTABLE**

The core result survived:

- survey-design checks;
- adjustment-ladder tests;
- raw-variable comparisons;
- outcome sensitivities;
- marker-removal sensitivities;
- multiplicity correction;
- temporal heterogeneity checks;
- complexity controls;
- VIF checks;
- selection audits;
- reproducibility checks.

Adjustment ladder:

### Discovery
PCs beyond scalars:

- X0: p ≈ **4.3 × 10^-5**
- X1: p ≈ **0.00043**
- X2: p ≈ **0.010**
- X3: p ≈ **0.014**

### 2009–18
PCs beyond scalars remained significant through X3:

- X3: p ≈ **0.0061**

No adjustment set showed a supported reverse advantage for the threshold scalars.

Locked claim:

> **In NHANES, a frozen outcome-independent multidimensional physiological representation retains phenotype-associated information beyond simple threshold scalars, and that advantage reproduces under frozen 2009–18 temporal transfer.**

Explicit boundary:

> **The result remains associative, not causal.**

Irreducible limitations included:

- unmeasured confounding;
- reverse causation;
- collider / overadjustment ambiguity;
- MNAR missingness;
- external transportability;
- true longitudinal change.

---

<a id="log-sep-24"></a>

# 24 September — Mechanistic / Interpretability Audit

The work then moved from:

`Does the representation work?`

to:

`Why does it work?`

---

## EDA Script 58 — Cohort and PHQ Structure

`EDA/58_cohort_phq_eda.py`

The locked analysis scaffold was used to reconstruct raw PHQ items and physiological variables without touching locked outputs.

Primary somatic X3 samples:

- 2005–08: **n = 3,830**
- 2009–18: **n = 9,919**
- 2021–23: **n = 2,261**

Full PHQ-9 samples:

- 2005–08: **n = 3,815**
- 2009–18: **n = 9,893**
- 2021–23: **n = 2,247**

Weighted PHQ-9 zero prevalence:

- 2005–08: **33.1%**
- 2009–18: **32.4%**
- 2021–23: **25.1%**

Thus the modern cohort did not contain fewer depressive symptoms.

Descriptively, depressive symptom burden was greater.

---

## EDA Script 59 — Clinical Overlap

`EDA/59_clinical_overlap_eda.py`

Threshold groups were explicitly counted.

Weighted prevalence:

### 2005–08
- anaemia: **4.94%**
- diabetes-range HbA1c: **6.39%**
- PHQ-9 ≥ 10: **6.26%**
- all three: **0.038%**

### 2009–18
- anaemia: **6.33%**
- diabetes-range HbA1c: **8.95%**
- PHQ-9 ≥ 10: **7.67%**
- all three: **0.086%**

### 2021–23
- anaemia: **7.30%**
- diabetes-range HbA1c: **9.78%**
- PHQ-9 ≥ 10: **12.02%**
- all three: **0.097%**

The triple-threshold subgroup is therefore extremely sparse.

The main multivariate effect cannot simply be interpreted as a special "anaemia + diabetes + depression" disease subgroup.

---

## EDA Script 60 — Non-Anaemic Signal Audit

`EDA/60_nonanaemic_signal_audit.py`

The critical diagnostic question became:

> Does the haematological representation still contain phenotype information among people for whom the anaemia scalar is exactly zero?

Weighted proportion with `A = 0`:

- 2005–08: **95.0%**
- 2009–18: **93.7%**
- 2021–23: **92.6%**

Thus the scalar collapses the overwhelming majority of the population to exactly the same value.

Yet among these non-anaemic participants:

### Somatic phenotype

A-PC block:

- 2005–08: p ≈ **0.0075**
- 2009–18: p ≈ **0.00066**

RBC + MCV + RDW beyond continuous Hb:

- 2005–08: p ≈ **0.021**
- 2009–18: p ≈ **0.00094**

Hb beyond RBC + MCV + RDW:

- 2005–08: p ≈ **0.37**
- 2009–18: p ≈ **0.97**

This provided the first direct explanation of the scalar information-loss result:

> The PCA advantage is not simply caused by retaining continuous Hb above the anaemia threshold.

Other erythrocyte characteristics contain phenotype-associated information.

---

## EDA Script 61 — Component Decoding

`EDA/61_component_decoding.py`

The existing frozen PCA was decoded without refitting.

### A-PC1
Predominantly an **Hb / RBC abundance axis**.

### A-PC2
Predominantly an **MCV versus RBC-count contrast**.

### A-PC3
Predominantly an **RDW / red-cell heterogeneity axis**, with additional MCV contribution.

Among non-anaemic participants, PC3–RDW correlation:

- 2005–08: **~0.58**
- 2009–18: **~0.67**
- 2021–23: **~0.68**

PC3 somatic association:

- 2005–08: beta ≈ **+0.172**, BH p ≈ **0.032**
- 2009–18: beta ≈ **+0.126**, BH p ≈ **0.0014**

Raw RDW independently reproduced the same direction:

- 2005–08: beta ≈ **+0.230**, p ≈ **0.0064**
- 2009–18: beta ≈ **+0.143**, p ≈ **0.00015**

Thus the working explanation became:

`Hb threshold`
→ loses most non-anaemic variation

whereas

`Hb + RBC + MCV + RDW`
→ preserves continuous red-cell state

and one particularly reproducible phenotype-relevant direction is:

`RDW / erythrocyte heterogeneity-like state`.

This remains an associative physiological interpretation, not a causal mechanism.

---

# New Research Strategy

The project has now entered a **differential-diagnosis phase**.

Instead of treating PCA as a black box, each observed model behaviour will be treated as a symptom requiring competing explanations.

Questions now include:

1. Why exactly does A-PCA outperform scalar A?
2. Why does G-PCA gain less over scalar G?
3. What physiological state does each A-PC and G-PC represent?
4. Why is the A×G interaction weak / unstable?
5. Are there specific A_i × G_j interactions hidden by the coarse scalar product?
6. Which covariates attenuate which component effects?
7. Is the signal concentrated in a small number of dimensions or distributed?
8. Would raw variables, sparse PCA, ICA, factor analysis, Ridge, LASSO, or Elastic Net yield the same physiological conclusion?
9. Which interpretations remain stable under temporal transfer?

Future sparse / regularized modelling may also be used as a mechanism-discovery tool for larger candidate libraries containing:

- component main effects;
- nonlinear terms;
- A_i × G_j terms;
- component × time terms;
- eventual dynamical terms.

The objective is no longer simply to show that PCA works.

The objective is to determine:

> **why it works, what physiological information it preserves, why simple clinical scalars lose that information, and under what conditions the representation, mapping, and interactions remain valid.**

<a id="log-sep-25"></a>

# 25 Sep 2026 — Research Log

## Representation mechanics
- Extended the frozen PCA baseline with an ICA/source-space rotation.
- Tested bidirectional physiology ↔ latent mapping:
  X → Z → X → Z → X
- Haematology remained highly reconstructable despite 4D → 3D compression.
- Glycaemia was effectively lossless in the current 3D → 3D setup.
- Frozen mappings remained stable across 2009–18 and 2021–23.
- Independent future ICA solutions strongly rediscovered the discovery source structure.

## Jacobian / sensitivity experiment
- Computed dZ/dX and dX/dZ for the learned linear maps.
- No measured biomarker was completely ignored.
- Haematology showed one null direction, as expected from 4D → 3D compression.
- Glycaemia had no null direction.
- Component sensitivities matched the earlier physiological interpretations.

## Phenotype bidirectional experiment
Tested the actual phenotype as Y:

X → Y → X → Y → X

- Physiology → somatic phenotype explained ~4.9% of holdout variance.
- Phenotype → physiology was a poor inverse.
- Repeating the phenotype cycle did not recover the original physiology.
- Therefore the reversible structure belongs to the physiological representation, not to the phenotype itself.

## Architecture clarification
From now on:

X = raw physiology  
Z = physiological decomposition / latent representation  
Y = phenotype

Working structure:

X ↔ Z → Y

Z → X is the reconstruction/decoder route.
Y → X is not treated as a unique inverse because many physiological states may produce the same phenotype.

## Later experiments
- Phenotype decomposition.
- Derivatives of the actual phenotype mapping.
- Latent-space simulation using Z → X.
- VAE / β-VAE benchmark against the current linear system.

## Stop point
The physiology/latent architecture is now much clearer, but phenotype decomposition and the full conceptual architecture needs to be revisited fresh rather than pushed further today.

<a id="log-sep-30"></a>

## 30 Sep 2026 — Shared/Private Decomposition + Phenotype-Map Transfer

### Shared/private physiological decomposition

Extended the A–G framework from separate latent blocks into:

$$
X_{\text{phys}}
\rightarrow
\{Z_{\text{shared}}, Z_{\text{discordance}}, Z_{\text{A-private}}, Z_{\text{G-private}}\}
$$

Using outcome-independent weighted CCA learned only on NHANES 2005–08 adults.

- Discovery physiology n = 4,088
- Two reproducible shared A–G axes:
  - $\rho_1 = 0.304$
  - $\rho_2 = 0.246$
- Third canonical correlation was weak ($\rho_3 = 0.025$); retained as private rather than shared.
- Transformation remains full-rank and preserves the original physiological information.
- Phenotype was not used to construct the decomposition.

### Corrected phenotype mapping

After correcting an initial outcome-column error, the model used the actual:

- Somatic PHQ score
- Cognitive-affective PHQ score
- PHQ-9 total

The emerging pattern is that phenotype-relevant information exists in both **shared A–G physiology** and **A-specific physiology**, rather than being explained well by a simple multiplicative $A \times G$ term.

Working architecture:

$$
X \xrightarrow{T} Z_{\text{shared/private}} \xrightarrow{h} Y
$$

### Frozen phenotype-map time travel

Learned both $T$ and $h$ on 2005–08 only and applied them unchanged to later NHANES periods.

#### Somatic phenotype

- 2005–08: $R^2 = 0.0906$, physiology $\Delta R^2 = +0.0186$
- 2009–18: $R^2 = 0.0786$, $\Delta R^2 = +0.0042$, calibration slope = 0.940
- 2021–23: $R^2 = 0.0353$, $\Delta R^2 = +0.0314$, calibration slope = 0.829

#### PHQ-9 total

- 2005–08: $R^2 = 0.1043$, physiology $\Delta R^2 = +0.0186$
- 2009–18: $R^2 = 0.0806$, $\Delta R^2 = +0.0035$, calibration slope = 0.931
- 2021–23: overall calibration deteriorated, but physiology still improved the frozen model by $\Delta R^2 = +0.0324$.

### Interpretation

The physiological coordinate system appears more stable than the physiology-to-phenotype mapping.

$$
X \leftrightarrow Z
$$

remains structurally stable, while

$$
Z \rightarrow Y
$$

shows temporal drift/recalibration.

Working hypothesis:

$$
Y = h(Z,t)
$$

rather than one permanently frozen phenotype map.

In the time-travel analogy: **the physiological GPS still works, but the destination/city changes with time.**

### Next step

Test a **time-aware phenotype map**:

$$
Y = h(Z,t)
$$

to determine whether temporal change is mainly:

- baseline/intercept drift,
- changing component coefficients,
- or both.

After temporal behaviour is understood, extend the same idea to external-population transfer:

$$
Y = h(Z,t,\text{population})
$$

This will connect temporal transfer with later LASI-DAD / external-population validation.

<a id="log-oct-02"></a>

## 02 Oct 2026 — Bidirectional Gradient Audit + Functional Dependence

### Four-way gradient / reconstruction audit

Audited the frozen physiological transformation in both directions:

$$
X \leftrightarrow Z
$$

where:

$$
X =
[Hb,\ RBC,\ MCV,\ RDW,\ HbA1c,\ Glucose,\ logInsulin]
$$

and

$$
Z =
[Shared_1,\ Shared_2,\ Discord_1,\ Discord_2,\ A_{private3},\ A_{private4},\ G_{private3}]
$$

Main findings:

- The $X \rightarrow Z$ transformation is full-rank and invertible.
- The forward and backward Jacobians reconstruct one another to numerical precision.
- Finite-difference checks matched the analytical derivatives.
- Hessians were approximately zero, confirming that the current transformation is affine/linear.

### Structural dependence inside the decomposition

Partial derivatives showed:

- Shared1 and Shared2 depend on both A and G variables.
- Discord1 and Discord2 depend on both A and G variables.
- A-private3 and A-private4 depend only on hematology and have zero dependence on glycemia.
- G-private3 depends only on glycemia and has zero dependence on hematology.

The reverse reconstruction showed the same structure.

Therefore the shared/private decomposition behaves structurally as intended.

### Phenotype-function derivative test

Applied Prof. Saeed's derivative idea directly to the learned phenotype function:

$$
\frac{\partial \hat P}{\partial z_i}
$$

For the current linear phenotype model:

$$
\frac{\partial \hat P}{\partial z_i} = \beta_i
$$

Tested:

- Shared1
- Shared2
- Discord1
- Discord2
- A-private3
- A-private4
- G-private3

across:

- cognitive-affective phenotype,
- PHQ-9 total,
- somatic phenotype.

Result:

**All seven fitted partial derivatives were nonzero for all three phenotypes.**

Therefore none of the learned physiological components is completely ignored by the fitted phenotype function.

### Direct A-block / G-block derivative audit

Extended the same test back to the original physiological variables using the chain rule:

$$
\frac{\partial P}{\partial X}
=
\frac{\partial P}{\partial Z}
\frac{\partial Z}{\partial X}
$$

Hematology block:

$$
\nabla_A P =
\left[
\frac{\partial P}{\partial Hb},
\frac{\partial P}{\partial RBC},
\frac{\partial P}{\partial MCV},
\frac{\partial P}{\partial RDW}
\right]
$$

Glycemia block:

$$
\nabla_G P =
\left[
\frac{\partial P}{\partial HbA1c},
\frac{\partial P}{\partial Glucose},
\frac{\partial P}{\partial logInsulin}
\right]
$$

Results:

- All 4 hematological derivatives were nonzero.
- All 3 glycemic derivatives were nonzero.
- This held for somatic, cognitive-affective and total PHQ-9 phenotypes.
- Chain-rule reconstruction error was approximately $2.8 \times 10^{-17}$.

Therefore all seven original physiological variables are functionally used by the current fitted model.

### Standardized block-gradient results

| Phenotype | A block | G block |
|---|---:|---:|
| Cognitive-affective | 0.660 | 0.121 |
| PHQ-9 total | 1.040 | 0.258 |
| Somatic | 0.412 | 0.131 |

Within the current fitted model:

- RBC had the largest standardized derivative within the A block.
- log-insulin had the largest standardized derivative within the G block.

These magnitudes are descriptive and are not yet causal or proof of variable indispensability.

### Current interpretation

We now have a mathematically verified route:

$$
X \rightarrow Z \rightarrow Y
$$

and can trace phenotype dependence all the way from the learned phenotype back to the original physiological measurements.

Current evidence says:

- all selected raw variables enter the fitted phenotype function,
- all learned shared/private components enter the fitted phenotype function,
- the $X \leftrightarrow Z$ bridge is stable and reversible,
- but the current $Z \rightarrow Y$ bridge is not yet established as stable or reversible.

### Next work

- Interpret the derivative magnitudes and establish what can and cannot be given a causal interpretation.
- Perform variable-removal and combination/ablation tests to determine whether each variable is genuinely necessary.
- Build a complete table of derivatives across variables, components and phenotypes.
- Propagate uncertainty through the full derivative chain.
- Apply the same derivative-based dependence test to external published datasets where data/code are available.
- Compare this approach with studies relying mainly on correlation and use the comparison as a methodological critique where justified.
- Build and validate a stable phenotype equation.
- Develop the second bidirectional bridge:

$$
Z \leftrightarrow Y
$$

so that the eventual complete system becomes:

$$
X \leftrightarrow Z \leftrightarrow Y
$$

- Once the full bridge is stable, use simulated data to test recovery, identifiability, perturbations and failure modes.

<a id="log-oct-03"></a>

# 03 October 2026 — Phenotype-Map Stability, Reverse Inference, Longitudinal Proof-of-Concept, and MoM Closeout

## Objective

Complete the open work from the 23 September supervisor meeting by extending the derivative audit into:

1. uncertainty and ablation testing,
2. temporal stability of the phenotype map,
3. reverse phenotype-to-physiology inference,
4. probabilistic calibration,
5. longitudinal simulation,
6. PHQ severity and component-by-time auditing,
7. final literature / external-validation / causal-positioning closeout.

The physiological architecture remains:

$$
X \leftrightarrow Z \rightarrow Y
$$

where:

- $X$ = raw physiology,
- $Z$ = shared / discordant / private physiological representation,
- $Y$ = depressive phenotype.

---

## Script 77 — Derivative Uncertainty and Component Ablation

`77_derivative_uncertainty_and_component_ablation.py`

The derivative results from Scripts 75–76 were extended with uncertainty estimates and leave-one-component-out ablation.

A critical guardrail first verified that the refitted phenotype model reproduced the accepted Script 72 coefficients exactly.

### Component ablation

Approximate $\Delta R^2$ from removing each component:

| Component | COGAFF | PHQ-9 | Somatic |
|---|---:|---:|---:|
| Shared1 | 0.00191 | 0.00291 | 0.00261 |
| Shared2 | 0.00010 | 0.00047 | 0.00091 |
| Discord1 | 0.00051 | 0.00088 | 0.00088 |
| Discord2 | 0.00101 | 0.00267 | 0.00363 |
| A-private3 | **0.00595** | **0.00882** | **0.00842** |
| A-private4 | 0.00123 | 0.00121 | 0.00076 |
| G-private3 | 0.00078 | 0.00111 | 0.00109 |

Main result:

> **A-private3 is the strongest single phenotype-relevant component across all three outcomes.**

Shared1 contributes consistently.

Discord2 appears particularly relevant to the somatic phenotype.

### Raw-block gradient tests

Joint block-level gradient tests:

| Phenotype | A block | G block |
|---|---:|---:|
| COGAFF | p = 0.00195 | p = 0.0928 |
| PHQ-9 | p = 0.000215 | p = 0.0183 |
| Somatic | p = 0.000095 | p = 0.0105 |

The A block is strongly supported across all outcomes.

The G block is supported for PHQ-9 total and somatic phenotype and is weaker for COGAFF.

---

# Temporal Phenotype-Map Stability

## Script 78 — Frozen Z → Y Stability Audit

`78_Z_to_Y_stability_audit.py`

The physiological representation was kept frozen and the stability of the phenotype bridge was examined across:

- 2005–08,
- 2009–18,
- 2021–23.

This explicitly separates:

$$
X \leftrightarrow Z
$$

from:

$$
Z \rightarrow Y
$$

### Frozen versus period-refitted performance

| Outcome | 2005–08 | 2009–18 | 2021–23 |
|---|---:|---:|---:|
| Somatic frozen/refit | 0.0906 / 0.0906 | 0.0786 / 0.0877 | 0.0353 / 0.0995 |
| COGAFF frozen/refit | 0.0820 / 0.0820 | 0.0590 / 0.0698 | -0.0355 / 0.0644 |
| PHQ-9 frozen/refit | 0.1043 / 0.1043 | 0.0806 / 0.0902 | -0.0056 / 0.0848 |

2009–18 remains reasonably close to the discovery mapping.

2021–23 shows much larger phenotype-map drift.

Several component coefficients also changed magnitude or sign.

### Interpretation

> **The physiological coordinate system is more temporally stable than the mapping from physiology to depressive phenotype.**

The emerging model is therefore:

$$
Y = h(Z,t)
$$

rather than assuming one permanently invariant $h(Z)$.

---

## Script 79 — Time-Travel / GPS Recalibration

`79_time_travel_gps_recalibration.py`

Tested whether the 2005–08 phenotype map could be rescued in later periods using only a target-period intercept and slope:

$$
Y_t \approx \alpha_t + \gamma_t \hat Y_{2005}
$$

For 2021–23, simple recalibration recovered approximately:

- **36%** of the Somatic performance gap,
- **60%** of the COGAFF gap,
- **56%** of the PHQ-9 gap.

A residual $R^2$ gap of approximately **0.04** remained.

Therefore:

> Some temporal change is calibration drift, but simple intercept/slope correction does not explain all of the change.

The component structure of the phenotype map itself also shifts.

---

# Reverse Phenotype → Physiology Problem

## Script 80 — Minimum Residual Augmentation

Tested whether phenotype information could deterministically reconstruct the seven-dimensional physiological state.

Using:

$$
Y \rightarrow Z
$$

baseline reconstruction was extremely weak.

Discovery mean $R^2$ was approximately:

$$
R^2 \approx 0.0065
$$

To recover approximately 80% of $Z$, around **six additional residual dimensions** were required.

Using all seven residual dimensions produced exact reconstruction.

### Interpretation

This demonstrated that a deterministic phenotype inverse is not meaningful.

Adding enough residual dimensions simply reintroduces the missing physiological information.

---

## Script 81 — Multidimensional Phenotype Bridge

The reverse test was repeated using increasingly rich phenotype representations:

- PHQ-9 total,
- somatic + cognitive-affective scores,
- all nine individual PHQ items.

Even the full nine-item representation performed poorly for reconstructing individual physiological state.

Approximate $Y \rightarrow Z$ mean $R^2$ remained around:

- **0.01** in discovery,
- negative in later periods.

Important distinction:

> **Having enough phenotype dimensions to span the latent space algebraically does not mean those phenotype measurements identify an individual's physiological state.**

Therefore the reverse object should not be:

$$
Z = g(Y)
$$

as a unique deterministic function.

Instead:

$$
p(Z \mid Y)
$$

is the appropriate formulation.

---

# Probabilistic Reverse Inference

## Script 82 — Conditional Gaussian Reverse

A conditional Gaussian model was used to estimate:

$$
p(Z \mid Y)
$$

Approximate 95% region coverage:

- discovery: **0.922**
- 2009–18: **0.898**
- 2021–23: **0.877**

Mahalanobis distance increased across time:

$$
7.00 \rightarrow 7.88 \rightarrow 8.68
$$

The reverse distribution remained usable, but Gaussian calibration deteriorated under temporal shift.

---

## Script 83 — Conformal Reverse Bridge

A distribution-free conformal calibration strategy was then tested.

Training:

- 2005–06

Calibration:

- 2007–08

Future evaluation:

- 2009–18
- 2021–23

Calibration thresholds were constructed for:

- 50% regions,
- 80% regions,
- 95% regions.

Observed coverage:

| Period | 50% | 80% | 95% |
|---|---:|---:|---:|
| 2007–08 calibration | 0.500 | 0.800 | 0.950 |
| 2009–18 | 0.523 | 0.797 | 0.944 |
| 2021–23 | 0.558 | 0.815 | 0.958 |

### Main result

> **Probabilistic reverse regions transfer substantially better than deterministic phenotype → physiology reconstruction.**

The next methodological question is not only coverage but also **sharpness**:

> Does conditioning on phenotype produce meaningfully smaller physiological uncertainty than the unconditional baseline $p(Z)$?

---

# Longitudinal Proof-of-Concept

## Script 84 — Prior-State / Skip-Informed Simulation

NHANES is repeated cross-sectional rather than genuinely longitudinal.

Therefore a controlled simulation was used to test the longitudinal idea without pretending NHANES contains within-person trajectories.

The proposed structure is:

$$
p(Z_t \mid Z_{t-1},Y_t,t)
$$

Three models were compared:

1. phenotype only,
2. previous physiology only,
3. phenotype + previous physiology.

Physiological temporal continuity was varied using $\rho$.

### Combined-model performance

| $\rho$ | $R^2$ |
|---:|---:|
| 0.00 | 0.004 |
| 0.25 | 0.063 |
| 0.50 | 0.242 |
| 0.75 | 0.551 |
| 0.90 | 0.802 |

Relative uncertainty volume compared with phenotype-only inference:

| $\rho$ | Relative volume |
|---:|---:|
| 0.00 | 0.995 |
| 0.25 | 0.928 |
| 0.50 | 0.423 |
| 0.75 | 0.052 |
| 0.90 | 0.004 |

### Interpretation

When physiology is temporally persistent, knowing the previous physiological state sharply constrains the plausible current state.

Phenotype adds comparatively little once strong prior physiological information is available.

---

## Script 85 — Delta-State Simulation

The next simulation examined physiological change:

$$
\Delta Z_t
$$

using:

- $\Delta Y$ only,
- $Z_{t-1}$ only,
- $Z_{t-1} + \Delta Y$.

Phenotype change provided a **modest additional contribution** beyond the previous physiological state.

The contribution became larger when persistent person-specific phenotype noise was introduced because differencing partially cancelled that nuisance variation.

### Current longitudinal target

The resulting conceptual model is:

$$
p(Z_t \mid Z_{t-1},Y_t,\Delta Y_t,t)
$$

This remains a **simulation-derived design target**, not a claim of observed within-person NHANES dynamics.

---

# Script 86 — MoM Closeout Audit

The final NHANES closeout script directly addressed the remaining supervisor-requested EDA and temporal checks.

## Cohort counts

| Period | Eligible | PHQ available | All Z available | Both |
|---|---:|---:|---:|---:|
| 2005–08 | 4,869 | 4,407 | 4,506 | 4,145 |
| 2009–18 | 13,223 | 11,777 | 12,230 | 11,002 |
| 2021–23 | 3,397 | 2,892 | 3,010 | 2,590 |

---

## PHQ-9 Severity Distribution

Weighted PHQ-9 mean:

- 2005–08: **2.77**
- 2009–18: **3.04**
- 2021–23: **3.80**

Weighted prevalence of PHQ-9 ≥ 10:

- 2005–08: **6.4%**
- 2009–18: **7.7%**
- 2021–23: **11.7%**

Weighted prevalence of PHQ-9 ≥ 15:

- 2005–08: **1.9%**
- 2009–18: **2.8%**
- 2021–23: **3.0%**

Weighted prevalence of PHQ-9 ≥ 20:

- 2005–08: **0.5%**
- 2009–18: **0.8%**
- 2021–23: **1.2%**

### Interpretation

The poorer 2021–23 phenotype-map transfer is **not explained by an absence of depressive-symptom variation**.

The modern period actually contains a larger proportion of participants with higher PHQ burden.

---

## Component × Time Audit

After FDR correction:

### Cognitive-affective phenotype

Significant component-by-time interactions:

- A-private3: **q = 0.0211**
- Shared2: **q = 0.0393**

### PHQ-9 total

Significant:

- A-private3: **q = 0.00929**

### Somatic phenotype

No interaction survived FDR correction.

A-private3 was borderline:

- **q ≈ 0.066**

### Interpretation

Temporal drift is not purely a global calibration issue.

At least some component-to-phenotype relationships change with period.

---

# MoM / Supervisor-Request Closeout

The following requests from the 23 September meeting have now been addressed:

- stronger cohort and PHQ EDA,
- PHQ severity / high-burden analysis,
- informed simulation,
- explanation of why the representation works,
- shared / discordant / private decomposition,
- partial-derivative testing,
- raw-variable derivative propagation,
- derivative uncertainty,
- component ablation,
- temporal sensitivity,
- component × time interaction testing,
- temporal proof-of-concept modelling,
- probabilistic reverse inference,
- mathematical strengthening of the architecture.

---

# External Evidence and Validation Position

A literature-based external triangulation was completed before participant-level external transport.

Relevant independent evidence now includes:

- UK Biobank evidence linking glycaemic and haematological biomarkers with later major depressive disorder,
- longitudinal Chinese evidence linking RDW / RBC measures with depression risk,
- Japanese population evidence linking haemoglobin with depressive symptom burden,
- LASI-DAD / HRS evidence connecting haemoglobin / anaemia with cognitive outcomes.

This supports the plausibility of the individual physiological variables outside NHANES.

It does **not** replace the future stronger experiment:

> transport or independently rediscover one frozen physiological component in a genuinely external participant-level dataset.

LASI-DAD remains the preferred India / cognition bridge once the required individual-level data are available.

---

# Causal Roadmap

The current derivative:

$$
\frac{\partial \hat Y}{\partial X_j}
$$

describes sensitivity of the fitted phenotype function.

A future causal quantity would instead require something such as:

$$
\frac{\partial}{\partial x}
E[Y \mid do(X_j=x)]
$$

The proposed identification ladder is:

1. current NHANES association / functional-dependence analysis,
2. genuine repeated-measures data with longitudinal g-methods where appropriate,
3. target-trial-style observational emulation for clinically meaningful interventions,
4. genetic or quasi-experimental triangulation where valid,
5. negative controls and quantitative sensitivity analysis.

The latent coordinates themselves are primarily treated as a representation and hypothesis-generation system.

Causal targets should ultimately be defined using physiologically interpretable exposures or interventions.

---

# Evidence-Pack / Visualization Work

Scripts 87–88 were used to produce and audit publication-quality figures covering:

- PHQ severity,
- physiological structure,
- temporal coefficient behaviour,
- probabilistic reverse inference,
- longitudinal simulation.

Script 89 explored interactive / 3D mathematical visualization.

That visualization branch is now **parked** because it does not add scientific evidence to the current update.


<a id="log-oct-13"></a>

# Research Log — 13 October 2026

## Script 95 — Physiological Configuration Atlas

### Objective

Investigate whether identical PHQ-9 scores correspond to different haematological and glycaemic physiological configurations, and whether recurring physiological patterns can be identified and reproduced across NHANES cycles.

This experiment extends Scripts 90–94 by examining physiological heterogeneity rather than attempting deterministic reverse reconstruction.

### Experimental Setup

- **Dataset:** NHANES, using the frozen seven-component decomposition from Script 73.
- **Discovery:** 2005–06 (n = 1,805).
- **Validation:** 2007–08 (n = 2,340), 2009–18 (n = 11,002), 2021–23 (n = 2,590).
- **Method:** Survey-weighted KMeans, K = 4, fitted on discovery physiology only.
- **Components:** Shared1/2, Discord1/2, A-private3/4, G-private3.
- **Predictors compared:** PHQ-9 total, nine PHQ items, age/sex/BMI, and combinations.
- **Baselines:** Prior-only group identification and covariate-only prediction.

The frozen physiological transformation was not modified.

### Results

#### 1. Physiological Heterogeneity at PHQ-9 = 10

The discovery sample contained 22 observations with PHQ-9 = 10.

Their group assignments were:

| Group | Observations |
|---|---:|
| Group 0 | 14 |
| Group 1 | 1 |
| Group 2 | 6 |
| Group 3 | 1 |

Despite having the same observed phenotype score, participants occupied different positions in the physiological component space.

**Finding:** Identical PHQ-9 scores do not imply identical haematological–glycaemic physiological states.

The four assigned groups should not be interpreted as validated subtypes, particularly because two groups contain only one observation at this score.

#### 2. Physiological Group Profiles

The four exploratory groups displayed different mean patterns across the seven components.

Group 3 showed particularly elevated glycaemic measurements in the discovery data:

- Group 3: mean HbA1c approximately 9.68%, glucose approximately 229 mg/dL.
- Group 0: mean HbA1c approximately 5.26%, glucose approximately 97 mg/dL.

These differences support physiological interpretability of the group profiles but do not establish distinct disease mechanisms.

#### 3. Cluster Quality

| Metric | Result |
|---|---:|
| Discovery silhouette | 0.1089 |
| Bootstrap adjusted Rand index | 0.4617 |
| Bootstrap ARI SD | 0.1451 |
| Smallest weighted group prevalence | 2.7% |

**Finding:** Cluster separation was weak, and reproducibility was imperfect. K = 4 was imposed rather than established as the natural number of physiological groups.

#### 4. Phenotype-Based Group Identification

Held-out NHANES 2009–18:

| Model | Weighted log loss | Information gain vs prior |
|---|---:|---:|
| Prior-only | 1.2103 | 0.0000 |
| PHQ-9 total | 1.2082 | +0.0022 |
| Nine PHQ items | 1.2192 | -0.0088 |
| Covariates only | 1.0222 | +0.1882 |
| PHQ total + covariates | 1.0215 | +0.1888 |

Lower log loss is better.

**Finding:** PHQ-9 contained little additional information for identifying physiological groups. Age, sex and BMI were substantially more informative.

Adding PHQ-9 to these covariates produced only a small additional improvement.

#### 5. Cross-Cycle Transfer

| Period | Outside discovery 95% radius | Group prevalence variation |
|---|---:|---:|
| 2005–06 | 3.00% | 0.0000 |
| 2007–08 | 3.85% | 0.0557 |
| 2009–18 | 4.87% | 0.1154 |
| 2021–23 | 5.69% | 0.1133 |

The assigned physiological group distribution changed across cycles, indicating some population shift.

### Consolidated Interpretation — Scripts 90–95

1. The seven-dimensional physiological representation can be encoded and decoded with negligible quantization error.
2. The same observed phenotype score can correspond to multiple distinct physiological configurations.
3. The tested encoding methods did not improve forward phenotype prediction or reverse physiological reconstruction.
4. Physiological configurations exhibit heterogeneous component profiles, but the current clustering does not establish robust biological subtypes.
5. PHQ-9 alone carries limited information for distinguishing these configurations.
6. Covariates appear substantially more informative than PHQ-9 for the tested group-identification task.
7. No reliable individual-level reverse bridge has yet been demonstrated.

### Limitations

- Exploratory clustering, not validated clinical phenotyping.
- Weak cluster separation and imperfect bootstrap reproducibility.
- No demonstrated causal decomposition of depressive symptoms.
- No reliable recovery of individual physiology from PHQ-9.
- NHANES cycles are repeated cross-sectional observations, not within-person longitudinal data.
- No external participant-level validation.
- Full complex-survey variance inference remains outstanding.

### Research Discussion and Future Directions

Three directions were identified:

**1. Physiological fingerprints**

Investigate stable physiological configurations independently of PHQ-9. Evaluate biological interpretability, subgroup stability and reproducibility without presupposing a fixed number of clusters.

**2. Universal data-harmonization adapter**

Develop a preprocessing interface that transforms compatible external datasets into the seven-variable physiological input expected by the frozen decomposition.

Assess units, assay differences, missing biomarkers, normalization and dataset compatibility before transfer.

**3. Cognitive phenotype extension**

Move toward cognitive outcomes and genuine longitudinal measurements, preserving the outcome-independent physiological decomposition.

Prof. Saeed's reversible coding methods, physiological-frequency analysis, Bayesian reverse inference and PDE-related modelling remain research directions. No additional benefit from those methods is claimed at this stage.

### Decision — 13 October 2026

**Research session closed.**

- Scripts 90–95 completed locally.
- Script 95 figures and experimental results preserved.
- Reverse-bridge experimentation paused.
- No additional experiment authorized for today.
- Future work will be selected based on scientific value rather than continuing experiment numbering.

**Current scientific position:** Physiological heterogeneity at identical phenotype scores is demonstrated descriptively, but reliably identifying an individual's physiological configuration from phenotype information remains unresolved.
# Current Scientific Position — 03 October 2026

The project now supports the following architecture:

$$
X_{\text{physiology}}
\leftrightarrow
Z_{\text{physiology}}
\rightarrow
Y_{\text{phenotype}}
$$

with reverse inference represented as:

$$
p(Z \mid Y)
$$

and the future longitudinal formulation:

$$
p(Z_t \mid Z_{t-1},Y_t,\Delta Y_t,t)
$$

Current evidence supports:

1. The raw physiological state can be transformed into a full-rank shared / discordant / private representation.
2. The current $X \leftrightarrow Z$ transformation is mathematically auditable and reversible.
3. Every retained raw physiological variable contributes to the fitted phenotype map.
4. Every retained latent component participates in the fitted phenotype map.
5. A-private3 is the strongest individual phenotype-relevant latent direction in the current discovery model.
6. The physiological representation is more stable through time than the phenotype mapping.
7. Simple recalibration explains only part of later temporal drift.
8. Phenotype does not uniquely determine individual physiology.
9. Probabilistic $p(Z \mid Y)$ regions are more appropriate than deterministic $Y \rightarrow Z$ inversion.
10. Conformal reverse regions retain good temporal coverage.
11. Prior physiological state can dramatically reduce reverse uncertainty when temporal continuity is present in simulation.
12. Some component-to-phenotype relationships themselves change with time.
13. The 2021–23 mapping drift is not explained by lack of depressive-phenotype variability.

---

# Remaining Research Frontier

The current NHANES / mathematical branch is sufficiently closed for the next supervisor update.

The next major scientific steps are:

1. **external participant-level validation**
   - transport or rediscover at least one frozen component outside NHANES;

2. **true longitudinal validation**
   - test the proposed state-space formulation on repeated measurements from the same individuals;

3. **causal identification**
   - move from fitted functional sensitivity to interventionally interpretable quantities where suitable data/designs exist;

4. **optional multimodal extension**
   - fundus / retinal physiology after the core framework is stable.

No additional exploratory NHANES branch is required before the current research update.

<a id="log-oct-12"></a>

## Research Log — 12 October 2026
**Scripts 90–94 | Reversible Encoding and Phenotype–Physiology Bridge**

### Objective
Investigate Prof. Saeed's proposed reversible encoding methods as representations for learning a phenotype equation $\hat Y=h(E(Z))$ and potentially constructing a reverse bridge $Y\rightarrow Z$.

Retain the existing seven-component haematological–glycaemic decomposition as the frozen baseline.

### Experimental Setup
- **Dataset:** NHANES-derived Script 73 frozen phenotype-map observations.
- **Training:** 2005–06 (n=1,805).
- **Calibration:** 2007–08 (n=2,340), where applicable.
- **External-cycle tests:** 2009–18 (n=11,002) and 2021–23 (n=2,590).
- **Encoders:** Decimal digit interleaving, Cantor pairing, prime-exponent coding and $2^n(2m+1)$.
- **Models:** Ridge regression, histogram-based gradient boosting (HGB), codebook retrieval and phenotype-conditioned candidate weighting.

### Script 90 — Encoding and Reconstruction
- Tested 4,506 physiological observations at 2, 3 and 4 decimal places.
- Zero failures in recovering quantized components.
- Maximum original-to-reconstructed component error at 3 decimals: 0.0005.
- All 4,506 observations retained distinct codes.
- Among 63 observations with PHQ-9 = 10, all 63 had distinct physiological codes.

**Finding:** Reversible encoding is feasible at specified precision. Equal phenotype scores do not identify unique physiological configurations.

### Script 91 — Direct vs Encoded Reverse Retrieval
2009–18, PHQ-9 total:

| Method | Weighted Z R² |
|---|---:|
| Direct Y→Z ridge | −0.0611 |
| Nearest-Y direct Z | −0.7458 |
| Nearest-Y encoded Z | −0.7458 |

**Finding:** Encoding did not improve nearest-phenotype retrieval.

### Script 92 — Encoded Forward Phenotype Equation
Seven-component results, 2009–18:

| Method | Weighted Y R² |
|---|---:|
| Raw Z + ridge | +0.0154 |
| Decimal interleaving + HGB | −0.0293 |
| Cantor + HGB | −0.0479 |

Cantor codes reached 906 bits; prime-exponent encoding exceeded the configured limit in seven dimensions.

**Finding:** None of the tested encoded representations improved forward phenotype prediction over the raw-Z baseline.

### Script 93 — Structured Digit-Level Learning
Seven-component results, 2009–18:

| Representation | Weighted Y R² |
|---|---:|
| Raw Z | +0.0154 |
| Decimal multiscale | −0.0182 |
| Decimal digit tokens | −0.0293 |
| Cantor complete bytes | −0.0535 |

Reverse Y→Z weighted R²:
- Direct ridge: −0.0611.
- Best reported encoded posterior mean: −0.0642.

Two-component prime-exponent and two-adic representations also showed no improvement.

**Finding:** Explicit digit-level and structured representations did not resolve the weak forward or reverse relationship.

### Script 94 — Multiple Candidate Physiological States
Seven components; five candidates; 24 physiological families.

**2009–18, PHQ-9 total:**

| Method | Weighted Z R² | Top-5 family hit |
|---|---:|---:|
| Direct Y→Z ridge | −0.0611 | N/A |
| Prior-only | −0.0670 | 32.93% |
| Raw-Z forward ridge posterior | −0.0618 | 31.21% |
| Decimal multiscale HGB posterior | −0.0646 | 31.05% |

- Quantized encoding round-trip failures: 0.
- Maximum quantization error: 0.0005.
- Encoded posterior performed worse than prior-only family ranking.
- Forward PHQ-9 R² remained weak (+0.0154 for raw-Z ridge).

**Finding:** Returning multiple candidate configurations did not demonstrate useful improvement from phenotype conditioning.

### Consolidated Conclusions
1. Reversible representations of Z can be constructed and decoded reliably at fixed precision.
2. Encoding does not, by itself, make the many-to-one phenotype relationship invertible.
3. Scripts 90–94 found no predictive improvement over the existing raw-Z baselines.
4. The forward association between physiology and PHQ-9 is weak, limiting the information available for reverse inference.
5. The broader representation-learning hypothesis remains unproven, not disproven.

### Limitations
- Conclusions concern the implemented encoders, models and tested NHANES cycles, not every possible encoding architecture.
- PHQ-9 is not a unique physiological signature.
- NHANES cycle comparisons are not person-level longitudinal observations.
- Reported results come from local terminal outputs; complete generated CSVs and source implementations have not been independently audited in this review.
- No causal inference or clinical diagnostic capability established.

### Next Session — 13 October 2026
**Priority: Diagnose the weak forward phenotype relationship before further encoding experiments.**

1. Audit forward prediction residuals, signal strength and temporal degradation.
2. Determine whether any physiological components contain stable phenotype information beyond the existing baselines.
3. Revisit Prof. Saeed's encoding proposal in light of these constraints.
4. Decide on the next experiment only after reviewing the evidence.

**Session status:** Scripts 90–94 executed locally. No improvement demonstrated. Encoding investigation paused pending forward-model audit.

<a id="log-oct-14"></a>

## 14 October 2026 — Research Log: Scripts 96–100

### Session Objective

Investigate reversible physiological encoding, determine whether phenotype information can recover underlying haematological and glycaemic measurements, and establish explicit regression equations linking physiological decomposition components to depressive phenotypes.

The session subsequently shifted toward regularized regression, temporal coefficient stability, and dynamic multi-equation models.

---

### 1. Script 96 — Reversible Encoding and Cryptanalytic Audit

**Objective:** Investigate whether physiological and phenotype information can be represented through reversible numerical codes and whether frequency-based cryptanalytic methods can improve physiological identification.

**Methods:**
- Tested decimal interleaving, Cantor pairing, prime-exponent encoding and two-adic encoding.
- Applied encoding to subsets of physiological variables (X), decomposition coordinates (Z) and phenotype variables (Y).
- Investigated phenotype-symbol frequencies and cryptanalytic n-gram patterns.
- Compared reverse physiological reconstruction against conventional regression baselines.

**Results:**
- Evaluated 4,349 variable subsets and 17,396 encoder attempts.
- Obtained 12,846 feasible encoding configurations.
- Feasible configurations achieved exact round-trip reconstruction at the selected quantization precision.
- Two-adic encoding was restricted to ordered pairs; several other configurations exceeded practical numerical size limits.
- Frequency-based models yielded small exploratory physiological-pattern signals but did not reliably reconstruct individual physiology.

**Conclusion:** Reversible encoding is mathematically feasible, but coding does not introduce information that is absent from the phenotype. The X-to-Y relationship cannot be inverted merely by changing its numerical representation.

### 2. Script 97 — Identifiability of X from Y

**Objective:** Determine whether seven physiological biomarkers can be encoded into one number and subsequently recovered from phenotype information.

The seven raw physiological variables were Hb, RBC, MCV, RDW, HbA1c, glucose and log-insulin.

**Model:**

$$
X \longleftrightarrow C_X,\qquad
Y\longrightarrow\widehat C_X\longrightarrow\widehat X
$$

**Results:**

- Decimal interleaving and Cantor pairing successfully encoded and decoded the seven-variable X vector and joint X-plus-PHQ-total representation.
- No decoding failures or collisions occurred in the tested feasible configurations.
- Prime-exponent coding exceeded the configured size limit for full-dimensional vectors.
- A unique X-from-Y inverse was not identifiable.

Training-set ambiguity:

| Phenotype representation | Ambiguous observations | Maximum in-sample exact identification |
|---|---:|---:|
| PHQ total | 99.83% | 1.44% |
| Somatic + CogAff | 98.28% | 5.76% |
| Nine PHQ items | 79.11% | 26.26% |

Held-out 2009–18 reconstruction:

| Method | Mean weighted R² |
|---|---:|
| Prior decoded candidate | −0.7612 |
| PHQ-total decoded candidate | −0.8295 |
| Nine-item decoded candidate | −0.8890 |
| Cryptanalysis bigrams | −0.8946 |
| Cryptanalysis trigrams | −0.8875 |

**Interpretation:** Different physiological vectors correspond to identical phenotype observations. Although the complete physiological code is reversible, phenotype observations alone cannot uniquely identify it.

**Decision:** Stop treating exact individual Y-to-X inversion as the primary objective. Shift toward statistical physiological decomposition, conditional associations and interpretable phenotype equations.

---

### 3. Regression Framework and Partial-Derivative Clarification

Revisited Scripts 72–77 and confirmed that the existing phenotype-mapping framework already supports regression and partial-derivative analysis.

The basic model is:

$$
Y_i=\beta_0+\sum_{j=1}^{7}\beta_jZ_{ij}+\gamma^\top C_i+\varepsilon_i
$$

where:
- $Z_1,Z_2$: shared components.
- $Z_3,Z_4$: discordant components.
- $Z_5,Z_6$: A-private components.
- $Z_7$: G-private component.
- $C$: adjustment covariates.

For the linear specification:

$$
\frac{\partial\widehat Y}{\partial Z_j}=\beta_j
$$

**Clarification:** These are fitted regression sensitivities, not a partial differential equation (PDE). A true PDE-based model remains a separate research direction.

Also clarified that R² is not the sole scientific criterion. Physiological contribution estimates, coefficient stability, partial derivatives, uncertainty and independent replication are essential to the decomposition objective.

### 4. Script 98 — Regularized Phenotype Regression

**Objective:** Fit explicit numerical equations using ordinary regression, Ridge, LASSO and Elastic Net, with and without physiological interactions.

**Protocol:**
- Training: NHANES 2005–08.
- Testing: NHANES 2009–18.
- Validation: NHANES 2021–23.
- Five-fold training-only cross-validation.
- Compared raw X, frozen Z, pairwise interactions and lean/full covariate sets.

Matched sample sizes: 3,815 training, 9,893 testing and 2,247 validation observations.

**Cross-validation-selected models:**

| Outcome | Model | Test R² | Validation R² |
|---|---|---:|---:|
| PHQ total | Elastic Net, Z pairwise | 0.0754 | 0.0008 |
| Somatic | Elastic Net, Z pairwise | 0.0736 | 0.0384 |
| CogAff | Ridge, Z main effects | 0.0592 | −0.0352 |

**Concrete seven-component somatic equation (lean Ridge):**

$$
\begin{aligned}
Y_i={}&1.377041
+0.127107Z_{1i}
-0.066859Z_{2i}\\
&-0.092493Z_{3i}
-0.113033Z_{4i}\\
&+0.268620Z_{5i}
+0.035237Z_{6i}\\
&+0.081045Z_{7i}
-0.009094Age_i\\
&+0.015558BMI_i
+0.421778Female_i+\varepsilon_i
\end{aligned}
$$

Performance:
- 2009–18: R² = 0.0436; MAE = 1.54.
- 2021–23: R² = 0.0449; MAE = 1.58.

**Findings:**
- Successfully obtained actual fitted numerical regression equations.
- Regularization and interaction terms provided only limited gains.
- Raw X and frozen Z performed similarly, consistent with the fact that Z is derived from X.
- A-private components exhibited comparatively prominent fitted associations.
- PHQ total and CogAff models showed poor temporal transfer.

**Decision:** Retain the seven-component Ridge equation as a simple, interpretable baseline. Investigate physiological stability rather than relying exclusively on prediction accuracy.

---

### 5. Script 99 — Temporal Coefficient Stability

**Objective:** Assess changes in regression performance, coefficient magnitudes and signs across NHANES cycles.

**Methods:**
- Reproduced the frozen Script 98 regression predictions.
- Evaluated individual NHANES cycles.
- Compared lean and full covariate adjustments.
- Conducted cycle-specific refits for descriptive coefficient-drift analysis only.

**Lean Z-main performance:**

| Outcome | 2009–18 R² | 2021–23 R² |
|---|---:|---:|
| PHQ total | 0.0325 | 0.0054 |
| Somatic | 0.0436 | 0.0449 |
| CogAff | 0.0143 | −0.0238 |

**Coefficient findings:**
- Somatic prediction remained relatively stable across evaluation periods.
- A-private 3 maintained a positive coefficient in the examined somatic refits, although its magnitude decreased.
- G-private 3 also remained positive but comparatively weak in the lean Z-main somatic equation.
- Discordant component 2 exhibited a relatively stable negative coefficient.
- Shared component 1 and A-private 4 exhibited greater instability.
- CogAff showed more pronounced coefficient and prediction instability.

Additional covariates improved performance during 2009–18 but generally worsened transfer to 2021–23 compared with lean Z-main models.

**Conclusion:** Some physiological associations are directionally persistent despite weak individual prediction. Temporal coefficient stability merits direct investigation.

**Limitation:** Later-cycle refits are descriptive, not independent predictive validation, and coefficient sign consistency alone does not establish statistical significance.

---

### 6. Script 100 — Dynamic Physiological Regression

**Objective:** Develop a flexible but interpretable model in which different physiological profiles can have different regression coefficients.

Rather than using one fixed regression equation, multiple Ridge equations are combined through smooth physiological gating.

**Model:**

$$
Y_i=\sum_{k=1}^{K}w_k(Z_i)
\left(\beta_{0k}+\sum_{j=1}^{7}\beta_{jk}Z_{ij}
+\gamma_k^\top C_i\right)+\varepsilon_i
$$

Tested:
- Static Ridge and Elastic Net baselines.
- A-private gating.
- G-private gating.
- Joint A/G gating.
- Unsupervised two-center gating.

All fitting, gating construction and model selection were restricted to the 2005–08 training data.

**Training-CV winners:**
- PHQ total: two-expert G-private gating, Ridge alpha = 100, temperature = 0.75.
- Somatic: two-expert G-private gating, Ridge alpha = 100, temperature = 0.75.
- CogAff: two-expert G-private gating, Ridge alpha = 100, temperature = 1.5.

**Evaluation results:**

| Outcome | Dynamic test R² | Dynamic validation R² |
|---|---:|---:|
| PHQ total | 0.0795 | −0.0070 |
| Somatic | 0.0781 | 0.0345 |
| CogAff | 0.0581 | −0.0355 |

**Comparison with static training-CV winners:**

| Outcome | Static validation R² | Dynamic validation R² |
|---|---:|---:|
| PHQ total | 0.0008 | −0.0070 |
| Somatic | 0.0384 | 0.0345 |
| CogAff | −0.0352 | −0.0355 |

The dynamic models achieved marginally lower training-CV MSE but did not improve validation R².

**Physiological observations:**
- The selected dynamic models used G-private 3 to determine the mixture between two experts.
- The fitted G-private coefficient changed sign between experts for each phenotype.
- A-private coefficients remained positive across the two experts.
- Local partial derivatives now depend on both expert coefficients and changes in the gating function.
- These findings provide exploratory evidence of model-dependent physiological heterogeneity, not proof of distinct biological regimes.

Generated numerical expert equations, gating parameters, dynamic partial derivatives, physiological block contrasts, gate occupancy and prediction metrics.

**Conclusion:** Dynamic multi-equation physiological regression is mathematically and computationally feasible. However, additional model flexibility did not resolve weak phenotype prediction or temporal transfer.

---

### 7. Consolidated Findings

The experiments established the following:

1. **Reversible physiological representation:** Seven physiological variables can be encoded into one exact, decodable numerical representation at fixed precision.

2. **Inverse non-identifiability:** Phenotype scores are insufficient to uniquely recover an individual's full physiological configuration.

3. **Concrete regression equations:** Fitted seven-component phenotype equations now exist, including explicit coefficients, intercepts, covariate terms and residuals.

4. **Physiological sensitivity:** Regression coefficients and partial derivatives provide interpretable conditional statistical associations.

5. **Temporal heterogeneity:** Some physiological associations persist across NHANES cycles, while others exhibit coefficient drift or loss of predictive performance.

6. **Dynamic model feasibility:** Multiple physiological regression equations can be combined through learned, physiology-dependent weights.

7. **Limited generalization improvement:** More complex regression models have not yet produced consistent improvements over static baselines.

### 8. Methodological Limitations

- Results are associative rather than causal.
- NHANES temporal cohorts contain different participants; they do not establish within-person longitudinal changes.
- Reversible numerical encoding does not imply an invertible physiological-to-phenotype relationship.
- Complex survey-design confidence intervals and formal multiplicity adjustments remain incomplete.
- Repeated inspection of the 2009–18 and 2021–23 outcomes makes subsequent comparisons exploratory rather than untouched confirmatory validation.
- Physiological block sensitivities must not be interpreted as direct causal contributions or biological percentages.
- Better predictive accuracy is not equivalent to stronger mechanistic identification.

### 9. Pending Research Directions

1. Quantify uncertainty in the seven regression coefficients and dynamic derivatives.
2. Investigate A-private, G-private, shared and discordant component-specific statistical contributions.
3. Examine whether the apparent G-private sign change between experts persists under resampling and independent replication.
4. Investigate temporal distribution shifts, measurement differences and calibration.
5. Test more informative phenotype definitions, especially symptom-specific and eventual cognitive outcomes.
6. Retain the static seven-component Ridge equation as the interpretability reference and the dynamic mixture as an exploratory alternative.
7. Revisit genuine longitudinal and causal modelling only with suitable data and identification assumptions.

### Final Session Decision

**Scripts 96–100 completed and evaluated.**

The session successfully advanced from reversible physiological coding and failed phenotype-to-physiology inversion to concrete static and dynamic phenotype regression equations.

The principal achievement is the establishment of an explicit, reproducible mathematical relationship between the frozen physiological decomposition coordinates and observed depressive phenotypes.

The principal unresolved problem is not equation construction, but determining which physiological associations are robust, meaningful and generalizable.

**Status:** Session closed — 14 October 2026. Frozen decomposition and earlier experimental assets preserved.

<a id="log-oct-15"></a>

## 2026-10-15 — External Validation and Causal Identification

### Completed
- Scripts 05–06: Frozen NHANES glycemic representation tested in longitudinal MIDUS cohorts.
- Physiological structure showed partial external stability.
- No reliable incremental cognitive prediction over HbA1c alone.
- Script 07: Hematology improved frozen HbA1c prediction across NHANES periods.
- Script 08: Cross-fitted AIPW causal-identification stress test.

### Key Findings
- Hematological variables contain transferable conditional information about HbA1c.
- Low-Hb associations weakened under expanded adjustment.
- Modern 2021–23 estimates were not stable across specifications.
- Causal identification was NOT established.

### Interpretation
Predictive information, physiological decomposition, and causal effects remain distinct.
The hematology–HbA1c measurement-discordance hypothesis warrants further investigation.

### Next Direction
Investigate iron-status measurements, longitudinal glucose reference data,
and intervention-based evidence before developing a correction model.

### Status
Scripts 05–08 complete. No causal or clinical claims established.

<a id="log-oct-19"></a>

# Research Log — 19 October 2026

## Objective

Extend the physiological decomposition framework beyond NHANES depression outcomes by:

1. Testing independent physiological decomposition in US MIDUS and Japanese MIDJA.
2. Validating longitudinal phenotype associations using real repeated measurements.
3. Challenging the assumptions of NHANES longitudinal simulations against observed MIDJA trajectories.
4. Applying the frozen seven-variable A/G decomposition to objective cognitive outcomes in NHANES.

The primary scientific objective remains the statistical decomposition of cognitive and depressive phenotypes into hematological, glycemic, shared and discordant physiological contributions.

---

## 1. Script 09 — Independent MIDUS Glycemic Decomposition

**Script:** `09_midus_independent_decomposition_cesd.py`

### Methodology

- Independently decomposed HbA1c, fasting glucose and log-insulin in MIDUS Core and Refresher.
- No NHANES PCA loadings were reused.
- Evaluated physiological reconstruction, component alignment, CES-D prediction and reverse phenotype mapping.

### Results

| Metric | Result |
|---|---:|
| MIDUS Core participants | 1,219 |
| MIDUS Refresher participants | 846 |
| First-PC alignment | 0.9917 |
| First-two-PC subspace alignment | 0.9945 |
| Core variance retained by first two PCs | 92.2% |
| Refresher variance retained by first two PCs | 90.1% |

**Depression prediction:**

- CES-D total: ΔMSE +0.4876.
- Somatic symptoms: ΔMSE +0.0415.
- Depressive affect: ΔMSE −0.0576.
- Bootstrap intervals included zero.

### Finding

Independently discovered glycemic representations were highly similar across the two US cohorts.

However, stable glycemic structure did not translate into a statistically convincing improvement in depression prediction.

**Conclusion:** Strong structural reproducibility; inconclusive glycemic-to-depression predictive transfer.

---

## 2. Script 10 — Independent MIDJA A/G Decomposition

**Script:** `10_midja_independent_decomposition_cesd.py`

### Methodology

- Used hemoglobin, RBC count, MCV and HbA1c.
- Independently fitted physiological decompositions in MIDJA waves 1 and 2.
- Compared raw and adjusted HbA1c measurements.
- Examined concurrent CES-D associations and longitudinal depression prediction.

### Results

| Metric | Result |
|---|---:|
| MIDJA1 complete participants | 353 |
| MIDJA2 complete participants | 303 |
| Complete longitudinal pairs | 211 |
| First-PC alignment | Approximately 0.97 |
| First-two-PC alignment | Approximately 0.97 |
| Variance retained by three PCs | Approximately 99% |

Concurrent depression prediction did not improve reliably.

**Longitudinal result:** Baseline physiology provided additional predictive information about later CES-D beyond earlier CES-D, age and sex.

| Predictor | ΔMSE, raw HbA1c panel |
|---|---:|
| HbA1c alone | +1.0339 |
| Four raw biomarkers | +1.4985 |
| First two PCs | +0.2485 |
| All four PCs | +1.4165 |

These values came from the initial five-fold participant-held-out evaluation.

### Finding

Physiological structure was reasonably reproducible across the two Japanese waves.

The longitudinal analysis provided a promising initial result, motivating stronger uncertainty and confounder audits.

---

## 3. Script 11 — MIDJA Longitudinal Failure Audit

**Script:** `11_midja_longitudinal_validation_failure_audit.py`

### Methodology

- Repeated five-fold cross-validation across 20 partitions.
- Compared individual biomarkers, hematology, full physiology and reduced components.
- Added BMI, waist circumference, systolic blood pressure, medication count and chronic-condition count.
- Evaluated participant-bootstrap uncertainty and attrition sensitivity.

### Results

Mean ΔMSE against the corresponding nonphysiological baseline:

| Model | Minimal adjustment | Expanded adjustment |
|---|---:|---:|
| Raw four-biomarker panel | +1.8332 | +0.7612 |
| Adjusted four-biomarker panel | +1.9138 | +0.8321 |
| Raw two-PC model | +0.8290 | −0.3397 |
| Adjusted two-PC model | +0.8352 | −0.3343 |

**Uncertainty and attrition:**

- Complete paired sample: 211 participants.
- Follow-up eligibility: 59.8% of baseline-complete participants.
- Attrition-weight effective sample size: approximately 139.
- Descriptive bootstrap intervals crossed zero for the principal predictive improvements.

### Finding

Full physiology generally showed positive average predictive gains, but these decreased after stronger adjustment.

Reduced components did not consistently outperform simpler models.

**Conclusion:** Suggestive longitudinal association, but insufficient evidence for a robust independent predictive advantage.

---

## 4. Script 12 — Real Longitudinal Test of NHANES Simulations

**Script:** `12_midja_observed_longitudinal_simulation_audit.py`

### Objective

Test assumptions from NHANES simulation Scripts 84–85 against real repeated physiological measurements in MIDJA.

### Methodology

- 211 matched participants.
- Median follow-up: 53 months.
- Ten repeated five-fold participant-held-out evaluations.
- Tested previous physiology, current CES-D and changes in CES-D.
- Evaluated physiological persistence and calibrated uncertainty.

### Results

**Observed physiological persistence:**

| Component | Baseline-to-follow-up correlation |
|---|---:|
| PC1 | 0.793 |
| PC2 | 0.628 |
| PC3 | 0.833 |
| PC4 | 0.305 |

**Reverse-bridge results:**

| Experiment | Added predictive gain |
|---|---:|
| Script 84: Previous Z + current CES-D | −0.0060 |
| Script 85: Previous Z + change in CES-D | +0.0032 |

Values use the raw HbA1c panel; adjusted results were similar.

Nominal 90% uncertainty intervals achieved approximately 91% observed coverage.

### Finding

Different physiological components exhibited substantially different degrees of persistence.

Previous physiological measurements were considerably more informative about future physiology than depression measurements.

Adding depression or change in depression produced negligible incremental information.

**Conclusion:** Observed MIDJA trajectories support component-dependent physiological persistence, but do not establish a useful depression-informed reverse bridge.

These tests challenged selected simulation assumptions, not the complete 15-year NHANES synthetic trajectories.

---

## 5. Script 101 — NHANES Objective Cognitive Decomposition

**Script:** `101_nhanes_cognitive_AG_decomposition.py`

### Objective

Apply the previously frozen seven-variable hematological–glycemic representation to genuine cognitive-performance outcomes rather than depressive symptom proxies.

### Methodology

- Training: NHANES 2011–12.
- Evaluation: NHANES 2013–14.
- Adults aged 60 years and older.
- Outcomes: processing speed, verbal fluency, delayed memory and learning.
- Compared covariates, hematology alone, glycemia alone, raw A+G and shared/private Z.
- Calculated predictive A/G allocation and latent-block contributions.

### Results

**Out-of-period incremental predictive improvement:**

| Cognitive outcome | ΔMSE from adding A+G |
|---|---:|
| DSST processing speed | **+14.9078** |
| Animal verbal fluency | −0.0716 |
| CERAD delayed memory | −0.0710 |
| CERAD learning sum | −0.8154 |

Positive ΔMSE indicates improved prediction.

### Principal cognitive result — Processing Speed

- Training participants: 630.
- Held-out participants: 736.
- Covariates-only R²: 0.2986.
- Raw A+G R²: **0.3514**.
- Frozen Z R²: **0.3502**.
- Raw A+G improvement: ΔMSE +14.9078.
- Descriptive 95% bootstrap interval: [+4.7489, +26.0667].

**Predictive A/G allocation:**

| Block | Allocated predictive gain | Share of total gain |
|---|---:|---:|
| Hematology | +12.0920 | 81.1% |
| Glycemia | +2.8158 | 18.9% |

This allocation describes predictive improvement, not the causal proportion of cognitive impairment attributable to anemia or diabetes.

**Latent-component attribution:**

| Z group | Mean absolute predicted DSST deviation |
|---|---:|
| Shared A/G | 2.4786 |
| A-private | 1.7669 |
| Discordant | 1.0002 |
| G-private | 0.6495 |

### Finding

The complete physiological panel improved held-out processing-speed prediction beyond measured covariates.

Both the original biomarker representation and the frozen decomposition achieved comparable results.

No corresponding improvement was established for verbal fluency or memory.

**Conclusion:** First encouraging objective-cognition result for the complete seven-variable A/G framework, with hematology accounting for most of the allocated predictive improvement.

---

## 6. Consolidated Scientific Findings

1. **Physiological reproducibility:** Independently discovered physiological representations showed substantial structural similarity across MIDUS and MIDJA cohorts.

2. **Depression associations:** Earlier NHANES findings remain supported, particularly for hematology-specific and shared A/G components. External depression prediction was weaker and less consistent.

3. **Longitudinal persistence:** MIDJA provided observed evidence that physiological components persist at different strengths over approximately 4.5 years.

4. **Reverse identifiability:** Knowing depression severity or its change provides little additional information for reconstructing physiology once previous physiological measurements are available.

5. **Objective cognition:** NHANES DSST processing speed showed a positive and comparatively convincing physiological predictive contribution.

6. **Domain specificity:** Processing speed, memory and verbal fluency did not respond uniformly to physiological predictors.

7. **Decomposition:** The framework can quantify statistical and predictive contributions associated with hematology, glycemia and their latent components. Causal proportions of individual impairment are not identified.

## 7. Methodological Limitations

- All clinical relationships remain observational and associative.
- MIDUS and MIDJA have reduced biomarker panels and are not exact replications of the full NHANES decomposition.
- NHANES cognitive results involve different participants in 2011–12 and 2013–14, not individual longitudinal decline.
- Complex survey-design inference, assay harmonization, clinical coding and attrition remain validation requirements.
- Bootstrap intervals are descriptive rather than full design-corrected confidence intervals.
- Full-rank physiological transformations preserve information but do not automatically improve predictive performance.
- The reported 81.1%/18.9% DSST allocation is not a causal or biological decomposition.

## 8. Research Direction

**Primary:** Validate statistical decomposition of genuine cognitive phenotypes into A-specific, G-specific, shared and discordant physiological contributions.

**Immediate priorities:**

1. Strengthen the NHANES DSST result using survey-design inference, clinical subgroup analyses and uncertainty propagation.
2. Determine why other cognitive domains do not show comparable associations.
3. Assess stability of physiological contributions across datasets and populations.
4. Retain real longitudinal measurements as validation for time-dependent physiological models.
5. Extend the established tabular methodology toward multimodal cognitive phenotyping with vitals and fundus imaging.

### Final Session Decision

**Scripts 09–12 and 101 completed.**

The session advanced the project from predominantly depression-oriented NHANES analyses toward independent-population validation, observed longitudinal testing and genuine cognitive-phenotype decomposition.

The strongest new outcome-related evidence concerns **processing speed**, where hematological and glycemic measurements jointly improved predictive performance.

The principal remaining challenge is to establish reliable and interpretable cognitive contribution estimates across populations and modalities.

**Status:** Session closed — 19 October 2026. Existing frozen NHANES physiological transformations preserved.---

<a id="log-oct-26"></a>

# Research Log — 26 October 2026

## Goal

Close the exploratory methodological-validation phase before drafting the manuscript. Test whether the full-rank haematology–glycaemia (H/G; formerly A/G) representation is reproducible across independently fitted NHANES cohorts, and benchmark it against PCA, JIVE and AJIVE without claiming superiority from invertibility alone.

## Experiments Completed — Scripts 102–104

### Script 102: Representation benchmark

- Compared raw seven-biomarker physiology, frozen seven-dimensional H/G coordinates, independent CCA and PCA-based representations with matched downstream regression.
- The full seven-dimensional H/G representation and PCA7 were effectively tied in phenotype prediction (PHQ-9 training CV MSE approximately **12.298** for both).
- Conclusion: full-rank coordinate transformations preserve information but do not, by themselves, create predictive information or demonstrate methodological novelty.

### Script 103: JIVE/AJIVE benchmark

- Fit official JIVE and AJIVE implementations alongside PCA and our H/G coordinates; compared rank-matched five-dimensional representations and full seven-dimensional controls.
- Five-dimensional physiology reconstruction: H/G subset approximately **0.80–0.82 R²**, versus approximately **0.97–0.98 R²** for PCA5/JIVE5. Thus our selected five-axis compression is less efficient.
- Seven-dimensional H/G, PCA7 and raw biomarkers showed practically equivalent phenotype prediction. Similar frozen-axis biomarker fingerprints did not establish independent rediscovery.
- Conclusion: predictive or compression superiority is **not supported**; further testing must concern structural reproducibility and interpretability.

### Script 104: Independent representation-validation gate

- Refit the original Script-72 **survey-weighted CCA recipe** independently in four non-overlapping NHANES cohorts (2005–06: **1,705**; 2007–08: **1,800**; 2009–18: **1,800**; 2021–23: **1,800**). Outcome values did not select the physiological transformations.
- Benchmarked independently fitted H/G subspaces against PCA5, JIVE5 and AJIVE5 on the common 2005–06 reference participants; did not score the trivially identical entire invertible seven-dimensional span.
- Leading two cross-block canonical correlations exceeded G-row permutation nulls in each period (**199 permutations; p = 0.005** for each tested leading direction). This supports non-random *statistical* H/G coupling, not causality.
- Independent shared-subspace similarity (2007–08 / 2009–18 / 2021–23): **0.965 / 0.958 / 0.983**. Discordant-subspace similarity: **0.944 / 0.940 / 0.973**.
- H-isolated subspace similarity: **0.978 / 0.920 / 0.925**; G-isolated axis similarity: **0.997 / 0.948 / 0.850**.
- Comparative joint-subspace similarity: JIVE5 **0.544 / 0.748 / 0.756**, AJIVE5 **0.964 / 0.889 / 0.776**. These are descriptive comparisons of *different subspace definitions*, not a formal superiority test.
- Native JIVE score adapters reproduced training scores (R² = 1.000); AJIVE adapter R² ranged from approximately **0.988–0.996**.

## Interpretation and Scientific Claim Boundaries

1. **Supported:** mathematically reversible full-rank H/G coordinates; statistically detectable H/G coupling; encouraging independent statistical subspace rediscovery within NHANES.
2. **Not supported:** general superiority in five-dimensional compression, seven-dimensional prediction, causal attribution, or unique biological source identification.
3. **Open:** physiological anchoring and external expert validation, survey-design-aware uncertainty for rediscovery comparisons, sensitivity to decomposition ranks and cohort selection, true within-person longitudinal validation, and independent seven-biomarker external replication.
4. **Critical qualification:** shared/discordant/isolated groupings are defined through the chosen CCA construction; their names do not independently prove biological mechanisms. NHANES periods involve different participants, and the original frozen Script-72 map was trained using 2005–08 observations.

## Decision / Next Step

**Close the exploratory computational feasibility and robustness phase (Scripts 72–104).** Begin a critical methodological review and research-framework manuscript with the H/G decomposition as an empirical case study. Position the contribution as a transparent protocol for representation fidelity, reproducibility, interpretation and temporal transport—not as a superior predictor or a proven biological decomposition. Reserve further biological/longitudinal tests for explicit subsequent validation gates.

## Artifacts

- `EDA/102_representation_benchmark.py` and `EDA/Results/102*`
- `EDA/103_jive_ajive_benchmark*.py` and `EDA/Results/103*`
- `EDA/104_representation_validation_gate.py` and `EDA/Results/104_representation_validation_gate/`
- Especially `104_readout.md`, `104_independent_rediscovery.csv`, `104_crossblock_permutation.csv`, `104_claim_ledger.csv`, `104_manifest.json`.

**Status:** Exploratory methodological validation closed for manuscript drafting. Biological attribution and clinical utility remain unproven.

---

<a id="log-oct-28"></a>

# Research Log — 28 October 2026

## Goal

Complete the biological-validation and clinical-application audit of the frozen haematological–glycaemic (H/G) decomposition. Determine whether the framework demonstrates physiological relevance, structural reproducibility and practical advantages over established methods. Verify the proposed manuscript contribution against published literature.

## Experiments Completed — Scripts 105–108

### Script 105: Conditional Placebo and Phenotype Transportability

- Tested independently recovered physiological subspaces against sex- and broad-age-conditioned placebo distributions.
- Re-evaluated frozen depressive-phenotype predictions across NHANES periods.
- Used **199 placebo replications**.

**Structural similarity results:**

| Component | 2007–08 | 2009–18 | 2021–23 |
|---|---:|---:|---:|
| Shared2 | 0.966 | 0.967 | 0.959 |
| Discordant2 | 0.944 | 0.949 | 0.942 |
| H-isolated2 | 0.975 | 0.930 | 0.943 |
| G-isolated1 | 0.997 | 0.893 | 0.740 |

- Shared and discordant subspaces consistently exceeded their conditional placebo distributions.
- The latest G-isolated component was less convincing (placebo-tail p = 0.055).

**Frozen PHQ-9 total prediction:**

| Model | 2009–18 R² | 2021–23 R² |
|---|---:|---:|
| Covariates only | 0.0454 | -0.0460 |
| PCA7 | 0.0520 | -0.0120 |
| Frozen H/G Z7 | 0.0523 | -0.0102 |

**Finding:** Physiological structure is substantially reproducible, but phenotype prediction deteriorates across periods. The decomposition does not outperform full-rank PCA.

### Script 106: Survey-Resampled Stability and Ferritin Anchoring

- Conducted approximate PSU-rescaled bootstrap analyses of independently fitted H/G subspaces.
- Tested serum ferritin as an additional physiological marker excluded from the original seven-biomarker decomposition.
- Used female participants aged 20–49 with eligible fasting measurements.

**Independent structural stability:**

- Shared2, 2007–08: **0.966**, interval [0.830, 0.982].
- Shared2, 2021–23: **0.969**, interval [0.825, 0.988].
- Discordant2, 2007–08: **0.946**, interval [0.755, 0.964].
- Discordant2, 2021–23: **0.954**, interval [0.765, 0.975].

**Ferritin prediction — improvement in weighted MSE relative to covariates:**

| Representation | 2007–08 | 2021–23 |
|---|---:|---:|
| Shared2 | +0.1588 | +0.0869 |
| Discordant2 | +0.1597 | +0.0463 |
| H-isolated2 | +0.1067 | +0.0367 |
| Raw seven biomarkers | +0.2865 | -0.0866 |
| PCA2 | +0.2463 | +0.0536 |

- Shared2 retained a positive ferritin association in 2021–23, with descriptive interval [+0.0058, +0.1586].
- Raw biomarkers and other conventional methods were competitive or stronger in earlier data.
- Ferritin provides **partial external-to-representation biological anchoring**, not independent-population validation or unique physiological identification.

**Finding:** The decomposition captures information associated with an independently measured iron-status marker. Clinical or predictive superiority is not established.

### Script 107: Diabetes-Status Sensitivity

- Examined whether diagnosed diabetes explained the deterioration in temporal depressive-phenotype prediction.
- Compared the full population, participants without reported diabetes and a model retrained after excluding reported diabetes.
- Diabetes classification relied on NHANES questionnaire information; type 1 and type 2 diabetes could not be distinguished reliably.

**Frozen Z7 PHQ-9 prediction:**

| Population/model | 2009–18 R² | 2021–23 R² |
|---|---:|---:|
| Full eligible sample | +0.0806 | -0.0056 |
| No reported diabetes | +0.0720 | -0.0156 |
| Retrained excluding reported diabetes | +0.0710 | -0.0252 |

**Finding:** Temporal degradation persists after excluding participants with reported diabetes. Diagnosed diabetes alone does not explain the observed transportability failure.

### Script 108: Clinical Application Benchmark

**Executed locally as:** `EDA/108_clinical_utility_benchmark.py`

**Results directory:** `EDA/Results/109_clinical_utility_benchmark/`

An earlier OGTT-based Script 108 was discontinued after identifying incomplete later-cycle OGTT eligibility/matching. That preliminary attempt produced **no valid application benchmark result**.

The completed application benchmark evaluated:

- PHQ-9 ≥ 10 as a depressive-symptom screening flag, not a clinical diagnosis.
- Covariates, Hb/HbA1c, RawX7, PCA7, FrozenZ7, PCA4, FrozenZ4, JIVE5 and AJIVE5.
- Clinical screening discrimination and calibration.
- Detection of missed elevated-PHQ cases using representation-anomaly and conventional reliability scores.

**Matched samples:**

- Training, 2005–08: **3,815**.
- Testing, 2009–18: **9,893**.
- Validation, 2021–23: **2,247**.

**Clinical screening — AUROC:**

| Model | 2009–18 | 2021–23 |
|---|---:|---:|
| Covariates | 0.7166 | 0.6189 |
| RawX7 | 0.7236 | 0.6169 |
| PCA7 | 0.7236 | 0.6169 |
| FrozenZ7 | 0.7226 | 0.6142 |
| JIVE5 | 0.7234 | 0.6187 |
| AJIVE5 | 0.7194 | 0.6119 |

RawX7 and PCA7 produced effectively identical predictions, consistent with full-rank linear information equivalence.

**Missed-case detection at matched 20% review capacity:**

| Reliability score | 2009–18 | 2021–23 |
|---|---:|---:|
| H/G group anomaly | 30.92% | 24.12% |
| Raw-marker anomaly | 25.02% | 33.79% |
| PCA-axis anomaly | 30.61% | 27.04% |
| Raw Mahalanobis anomaly | 24.04% | 30.45% |

The H/G anomaly score was marginally strongest in 2009–18 but substantially weaker than simpler alternatives in 2021–23.

**Finding:** The current decomposition does not demonstrate consistent superiority in depressive-symptom screening or missed-case detection. The small screening differences are not convincing under descriptive bootstrap uncertainty.

The matched 20% review-capacity analysis is retrospective and does not establish deployable clinical thresholds.

## Literature Novelty Audit

A targeted literature search and closer examination of relevant publications identified important precedents.

| Publication | Established precedent |
|---|---|
| Shu et al. (2020), D-CCA | Mathematical common/distinctive decomposition of paired datasets |
| Stout et al. (2022) | CCA-based physiological and biochemical relationships with psychiatric symptoms |
| Moriarity et al. (2023) | Symptom-specific inflammatory associations replicated across NHANES cohorts |
| Ciulei et al. (2023) | Iron status, ferritin and depressive symptoms in NHANES |
| Rengasamy & Price (2024) | Replicated blood-biomarker associations with depression and individual symptoms |
| Donnelly et al. (2025) | Immunometabolic biomarker signatures associated with affective symptoms |

Five missing literature entries were prepared for manual addition to `PhD_Literature_Library`; Donnelly et al. was already indexed. Workbook changes were not performed during this session.

**Novelty assessment:**

- CCA and shared/distinctive decomposition are established methods.
- Haematological, glycaemic and inflammatory associations with depression are not new individually.
- Symptom-specific biomarker relationships and NHANES replication already have precedents.
- No exact published replication of the complete H/G construction, biological-anchor analysis and structural-versus-phenotype transportability comparison was identified in the targeted search.
- This is a **potentially original empirical combination**, not a verified claim of worldwide methodological priority.

## Interpretation and Scientific Claim Boundaries

1. **Supported:** The seven-marker H/G representation preserves information and exhibits substantial structural reproducibility across independently analysed NHANES periods.
2. **Supported:** Selected physiological components show associations with depressive symptoms and an independently held-out ferritin measurement.
3. **Supported:** Reproducibility of physiological structure does not guarantee stable phenotype associations or clinical predictions.
4. **Not supported:** Superior screening performance, consistently better reliability detection, unique biological source identification or patient-level causal attribution.
5. **Important mathematical qualification:** Full-rank transformations cannot create information absent from the original biomarkers. Component-level interpretation depends on the chosen representation and identification assumptions.
6. **Validation limitation:** NHANES periods are repeated cross-sectional samples; the later periods have been examined repeatedly and cannot be treated as untouched confirmatory holdouts.
7. **Statistical limitation:** Reported bootstrap intervals and conditional-placebo results do not constitute complete complex-survey inference.
8. **Clinical limitation:** PHQ-9 screening and retrospective anomaly detection do not establish diagnosis, intervention benefit or prospective clinical utility.

## Manuscript Positioning and Decision

**Proceed with manuscript development**, consistent with the supervisors' agreement, while maintaining a restricted and evidence-based contribution statement.

**Proposed central contribution:**

> An empirical investigation of shared, discordant and isolated haematological–glycaemic physiological structure, demonstrating substantial representation reproducibility alongside limited and temporally unstable transportability of its depressive-phenotype associations.

The manuscript should foreground:

- Explicit physiological construction and interpretation.
- Independent structural rediscovery across NHANES periods.
- Ferritin-based biological anchoring and sensitivity analysis.
- Temporal instability of depressive-phenotype relationships.
- Direct comparisons against raw biomarkers, PCA, JIVE and AJIVE.
- Transparent reporting of negative clinical-utility findings.

Do not position the framework as a novel CCA algorithm, superior predictor or proven physiological explanation for individual depression.

The present results also establish a useful benchmark and methodological starting point for future multimodal modelling involving blood data, vitals and fundus imagery; **no multimodal application advantage has yet been tested or demonstrated**.

## Artifacts

**New local analysis scripts and outputs:**

- `EDA/105*` — conditional-placebo and frozen-phenotype audit.
- `EDA/106_survey_ferritin_anchor.py` — survey-resampled stability and ferritin validation.
- `EDA/107*` — diabetes-status sensitivity.
- `EDA/108_clinical_utility_benchmark.py` — completed screening and reliability benchmark.
- `EDA/Results/109_clinical_utility_benchmark/109_readout.md`
- `EDA/Results/109_clinical_utility_benchmark/109_application_criteria.csv`
- `EDA/Results/109_clinical_utility_benchmark/109_screening_metrics.csv`
- `EDA/Results/109_clinical_utility_benchmark/109_missed_case_detection.csv`
- `EDA/Results/109_clinical_utility_benchmark/109_paired_bootstrap.csv`
- `EDA/Results/109_clinical_utility_benchmark/109_manifest.json`

**Literature:** Five bibliographic entries prepared for manual library update; six publications identified for close manuscript comparison.

**Repository note:** Scripts 105–108 and their generated results were executed locally; GitHub synchronisation was not verified during this session.

## Final Session Decision

The biological-anchor, clinical-utility and targeted literature-novelty investigations are complete for the present manuscript-planning stage.

The framework has demonstrated **structural reproducibility and partial biological relevance**, but **no consistent incremental clinical utility relative to established baselines**.

The publishable research question remains the distinction between **physiological structure, biological association and clinical transportability**. Manuscript claims must reflect both positive and negative results.

**Status:** Research session closed — 28 October 2026. Manuscript development remains the next agreed research activity.
---

## 5 November 2026 — Benchmark closure and structure-recovery pilot (session paused)

### Completed and interpreted

- User ran scripts 112, 113 and both script114 pilots locally. Source artifacts: `EDA/Results/112_closure/` and `EDA/Results/114_structure_recovery{,_v2}/`.
- 112/113: full-rank Z7, raw markers, PCA7, JIVE7 and corrected AJIVE7 give equivalent weighted OLS predictions (maximum difference approximately 6.25e-13). No added linear information or general predictive superiority demonstrated. Selected Z5 loses to PCA5 in all six later-period phenotype comparisons.
- Full Z7 improves over covariates alone for all three outcomes in 2021–2023. Combined raw H/G improves over H alone for total and somatic outcomes in that period. These are exploratory, unadjusted frozen-model comparisons; they do not establish a decomposition-specific advantage or clinical utility.
- Initial 114 pilot: two replicates per scenario; seven AJIVE failures. Inspection identified duplicate component removal in the installed package and inappropriate treatment of legitimate reduced ranks as failures in the benchmark.
- Revised 114: 5D and 7D requested budgets, component-specific recovery and bootstrap refit stability. Local compatibility correction makes repeated AJIVE removal idempotent; installed package untouched. Actual score dimensions and bootstrap dimensions are reported; reduced-rank AJIVE results must not be treated as equal-budget comparisons. This revision retains the package's existing threshold/break logic, not a newly validated AJIVE implementation.
- Revised pilot recorded zero failures (two replicates per scenario, training n=300, testing n=1000). In the discordant scenario, Z7's two discordance coordinates recover simulated discordance at mean held-out R2=0.9064, with minimum squared subspace-cosine stability=0.9404. Its shared pair recovers shared truth at R2=0.9679 and has essentially no discordance recovery (R2=-0.0107).
- All seven scores recover discordance equally for Z7, PCA7 and JIVE7 (R2=0.9452): an information-preservation control, not superiority. At five scores, discordance recovery is 0.4664 for Z5, 0.0348 for PCA5 and 0.0542 for JIVE5, with poorer overall Z5 refit stability and loss of private information. Preserve those tradeoffs when reporting.

### Interpretation and limits

Candidate value: explicitly separating shared, discordant and domain-specific patterns while retaining full information at 7D. The pilot supports further investigation of component separation, not established superiority, novelty, clinical interpretation or biological identification. Two simulation replicates are insufficient for robust inference; scenarios are deliberately constructed and partially aligned with our representation. The no-sharing scenario fixes HG joint rank at two and therefore does not validate false-positive rank selection. Real-cohort component stability is still outstanding.

### Resume here

1. Agree broader simulation conditions and comparisons before examining further results; include settings favourable to other methods and report rank changes/failures.
2. User runs more replicates under a new run name; retain earlier pilot outputs. Quantify paired uncertainty, component recovery, cross-component mixing and stability at comparable actual dimensions.
3. Assess named-component stability in real cohorts, then connect supported patterns to H–D, G–D and H–G–D questions with multiplicity-aware uncertainty.

Working agreement: local repository only; no ZIPs or unsolicited extra artifacts. User runs all research scripts; assistant edits requested scripts and interprets supplied outputs. No analysis run as part of this log update. No GitHub sync requested or performed. Session stopped at user's request.
---

<a id="log-script-coverage"></a>

## 5 November 2026 — Script coverage backfill and numbering corrections

Read-only audit of the local EDA script inventory against this log, script headers and existing result artifacts. This is retrospective documentation, not a new execution or independent revalidation. Earlier dated entries remain historical records; corrections below take precedence where applicable.

### Previously missing or insufficiently identified work

- **62 — `62_ddx_interaction_confounder_audit.py`:** component–covariate associations, matched explanatory-block attenuation, component-level A/G interactions and RBC/HbA1c coupling. Existing evidence includes `EDA/Results/62_ddx_manifest.json`, `62_matched_block_attenuation.csv`, `62_AG_component_interaction_joint_tests.csv` and `62_measurement_coupling_fingerprint.csv`. These are diagnostic associations, not causal identification.
- **63 — `63_deep_ddx_additive_interaction_and_mechanism.py`:** extends 62 with HRR/TyG interaction scales, coupling drivers, CRP/cotinine attenuation, glycaemic-component decoding and restricted iron-marker analyses in non-anaemic women aged 20–49. Existing evidence: `63_deep_ddx_manifest.json`, `63_HRR_TyG_interaction_scales.csv`, `63_coupling_driver_decomposition.csv`, `63_CRP_cotinine_attenuation.csv` and `63_iron_mechanism_women20_49_nonanaemic.csv`. Subset eligibility prevents treating this as a whole-cohort mechanistic result.
- **64 — `64_pca_to_ica_bidirectional_transfer.py`:** frozen-PCA to ICA mapping, reconstruction, conditioning and source diagnostics. Existing outputs include `64_ica_bidirectional_manifest.json` and `64_ica_reconstruction_roundtrip.csv`. Its raw-data completeness requirement excluded future periods; do not infer temporal validation from this script alone.
- **65 — `65_ica_future_time_travel_audit.py`:** addresses 64's future-period exclusion by testing the frozen PCA–ICA round trip, support shift and independent future rediscovery. Outputs include `65_future_time_travel_manifest.json`, `65_future_ICA_roundtrip.csv` and `65_future_ICA_rediscovery.csv`. Round-trip recovery in PCA space does not restore information already discarded by PCA.
- **66/67 — `66_bidirectional_cycle_consistency.py`:** the on-disk script is numbered 66, while its header and artifacts use 67. Discovery split fits raw-X/frozen-PCA/ICA forward and reverse maps and evaluates cycle errors. Evidence: `67_bidirectional_cycle_manifest.json` and `67_bidirectional_cycle_summary.csv`. This is a naming mismatch, not evidence of a separate missing script67.
- **68 — `68_four_step_bidirectional_validation.py`:** discovery-split four-step forward/reverse composition and reconstruction checks; evidence in `68_four_step_bidirectional_validation_manifest.json` and corresponding summary. The historical variable Y here denotes a physiological latent reference, not the depressive phenotype.
- **69 — `69_temporal_four_step_bidirectional_validation.py`:** restores raw markers into the scaffold and applies discovery-trained maps to later periods; evidence in `69_temporal_four_step_manifest.json`, `69_raw_source_inventory.csv` and temporal availability/summary CSVs. This supplies the temporal extension to the discovery-only cycle checks.
- **70–71:** named source files are `70_jacobian_sensitivity_audit.py` and `71_phenotype_bidirectional_epsilon.py`. They correspond to the previously grouped 25 September Jacobian and actual-phenotype inverse experiments. Existing manifest/summary artifacts distinguish representation reversibility from the poor phenotype-to-physiology inverse.
- **87–89:** previously logged collectively as presentation work. Distinct script89 files are `89_local_math_ui.py` (Tkinter interactive views; no saved output required) and `89_math_story_explainer.py` (HTML story generator; internal header says `89_conference_math_story.py`). These are explanatory interfaces, not independent evidence or a verified usability study. This audit did not launch either interface.
- **`diagnostics.py`:** console audit of the Script72 model-input columns, including whether domain/inclusion flags were incorrectly treated as phenotype scores. It supports the already logged phenotype-mapping correction; no new diagnostic execution is claimed here.
- **`presentation_viz.py`:** literature-landscape presentation utility reading `PhD_Literature_Library.xlsx`; internal title says `90_literature_landscape_v2.py`. It is separate from `90_nhanes_encoding_audit.py`, and its presence is not evidence of a new literature or novelty validation.

### Scripts 110–114 and status corrections

- **110 — `110_evidence_gate.py`:** existing `EDA/Results/110_evidence_gate/110_readout.md` and claim/utility/specificity/design CSVs consolidate outputs from 103, 105, 106 and the 109-prefixed clinical-utility artifacts. No new participant fits or survey estimates. Records weaker Z5 reconstruction/prediction than PCA5, subspace-specific reproducibility and no consistent screening advantage. Different source samples must not be pooled. Its statement that a unified matched survey comparison remains unrun is historical: script112 subsequently supplied paired fixed-model PSU comparisons. Script110's AJIVE-derived evidence inherits the old configuration and must be read alongside the correction in 112/113.
- **111 — `111_matched_psu_benchmark.py`:** implemented generic paired PSU evaluator for supplied frozen prediction/reconstruction tables and a complete design frame; it does not fit models. No `111_paired_psu_comparisons.csv` or other identifiable 111 result artifact was located in this repository audit. **Implementation present; execution/results unverified.** Script112's outputs do not prove that script111 ran.
- **112 — `112_finish_benchmarks.py`:** user-completed matched real-data 5D/7D fitting, corrected AJIVE, affine adapter checks, OLS invariance, reconstruction, phenotype comparisons and paired PSU uncertainty. Evidence in `EDA/Results/112_closure/112_run_manifest.json`, `112_advantage_scorecard.csv` and `112_paired_PSU_comparisons.csv`. See the preceding session entry for results and limits.
- **113 — `113_summarize_and_export.py`:** user-completed validation of result counts, readout, triad evidence and transformation/parameter exports from112. Evidence: `113_READOUT.md`, `113_triad_evidence.csv`, `113_coordinate_domain_support.csv`, `113_transform_metadata.json` and `113_all_representation_maps.npz` in the same results directory. This summarizes/exports evidence; it is not an independent replication.
- **114 — `114_structure_recovery.py`:** user-completed initial and revised two-replicate pilots. Keep `114_structure_recovery/` as the original record and `114_structure_recovery_v2/` as the corrected expanded pilot. The initial AJIVE failures are not methodological losses. Revised output records actual dimensions and zero failures; higher-replicate/broader-condition confirmation and real-cohort stability remain pending.
- **108/109 numbering:** `108_clinical_utility_benchmark.py` writes `109_*` results under `109_clinical_utility_benchmark/`. No standalone `109*.py` exists in the current EDA inventory. References to “Script109” in derivative readouts mean these output artifacts, not a verified separate source script.

### EDA source index

Every current EDA Python file is linked below so grouped historical discussions do not hide individual source files. This index establishes source-file coverage only; it does not assert that every script completed successfully. Results and completion status are governed by the dated entries and qualifications above. Numbering is local to EDA; simulation and external-validation scripts can reuse the same numbers.
- [100_dynamic_physiological_regression.py](../EDA/100_dynamic_physiological_regression.py)
- [101_nhanes_cognitive_AG_decomposition.py](../EDA/101_nhanes_cognitive_AG_decomposition.py)
- [102_representation_benchmark.py](../EDA/102_representation_benchmark.py)
- [103_jive_ajive_benchmark.py](../EDA/103_jive_ajive_benchmark.py)
- [104_representation_validation_gate.py](../EDA/104_representation_validation_gate.py)
- [105_specificity_and_transfer_audit.py](../EDA/105_specificity_and_transfer_audit.py)
- [106_survey_ferritin_anchor.py](../EDA/106_survey_ferritin_anchor.py)
- [107_diabetes_status_sensitivity.py](../EDA/107_diabetes_status_sensitivity.py)
- [108_clinical_utility_benchmark.py](../EDA/108_clinical_utility_benchmark.py)
- [110_evidence_gate.py](../EDA/110_evidence_gate.py)
- [111_matched_psu_benchmark.py](../EDA/111_matched_psu_benchmark.py)
- [112_finish_benchmarks.py](../EDA/112_finish_benchmarks.py)
- [113_summarize_and_export.py](../EDA/113_summarize_and_export.py)
- [114_structure_recovery.py](../EDA/114_structure_recovery.py)
- [58_cohort_phq_eda.py](../EDA/58_cohort_phq_eda.py)
- [59_clinical_overlap_eda.py](../EDA/59_clinical_overlap_eda.py)
- [60_nonanaemic_signal_audit.py](../EDA/60_nonanaemic_signal_audit.py)
- [61_component_decoding.py](../EDA/61_component_decoding.py)
- [62_ddx_interaction_confounder_audit.py](../EDA/62_ddx_interaction_confounder_audit.py)
- [63_deep_ddx_additive_interaction_and_mechanism.py](../EDA/63_deep_ddx_additive_interaction_and_mechanism.py)
- [64_pca_to_ica_bidirectional_transfer.py](../EDA/64_pca_to_ica_bidirectional_transfer.py)
- [65_ica_future_time_travel_audit.py](../EDA/65_ica_future_time_travel_audit.py)
- [66_bidirectional_cycle_consistency.py](../EDA/66_bidirectional_cycle_consistency.py)
- [68_four_step_bidirectional_validation.py](../EDA/68_four_step_bidirectional_validation.py)
- [69_temporal_four_step_bidirectional_validation.py](../EDA/69_temporal_four_step_bidirectional_validation.py)
- [70_jacobian_sensitivity_audit.py](../EDA/70_jacobian_sensitivity_audit.py)
- [71_phenotype_bidirectional_epsilon.py](../EDA/71_phenotype_bidirectional_epsilon.py)
- [72_shared_private_decomposition_and_phenotype.py](../EDA/72_shared_private_decomposition_and_phenotype.py)
- [73_frozen_phenotype_map_time_travel.py](../EDA/73_frozen_phenotype_map_time_travel.py)
- [74_four_way_gradient_audit.py](../EDA/74_four_way_gradient_audit.py)
- [75_phenotype_partial_derivative_audit.py](../EDA/75_phenotype_partial_derivative_audit.py)
- [76_raw_AG_block_partial_derivative_audit.py](../EDA/76_raw_AG_block_partial_derivative_audit.py)
- [77_derivative_uncertainty_and_component_ablation.py](../EDA/77_derivative_uncertainty_and_component_ablation.py)
- [78_Z_to_Y_stability_audit.py](../EDA/78_Z_to_Y_stability_audit.py)
- [79_time_travel_gps_recalibration.py](../EDA/79_time_travel_gps_recalibration.py)
- [80_minimum_residual_augmentation.py](../EDA/80_minimum_residual_augmentation.py)
- [81_multidimensional_Y_bridge.py](../EDA/81_multidimensional_Y_bridge.py)
- [82_conditional_reverse_bridge.py](../EDA/82_conditional_reverse_bridge.py)
- [83_conformal_reverse_bridge.py](../EDA/83_conformal_reverse_bridge.py)
- [84_skip_informed_reverse_bridge_simulation.py](../EDA/84_skip_informed_reverse_bridge_simulation.py)
- [85_delta_state_informed_bridge_simulation.py](../EDA/85_delta_state_informed_bridge_simulation.py)
- [86_MoM_closeout_audits.py](../EDA/86_MoM_closeout_audits.py)
- [87_visualization_closeout.py](../EDA/87_visualization_closeout.py)
- [88_publication_figure_pack.py](../EDA/88_publication_figure_pack.py)
- [89_local_math_ui.py](../EDA/89_local_math_ui.py)
- [89_math_story_explainer.py](../EDA/89_math_story_explainer.py)
- [90_nhanes_encoding_audit.py](../EDA/90_nhanes_encoding_audit.py)
- [91_nhanes_reverse_bridge_audit.py](../EDA/91_nhanes_reverse_bridge_audit.py)
- [92_encoded_phenotype_bridge.py](../EDA/92_encoded_phenotype_bridge.py)
- [93_digit_structured_phenotype_bridge.py](../EDA/93_digit_structured_phenotype_bridge.py)
- [94_multistate_encoded_reverse_bridge.py](../EDA/94_multistate_encoded_reverse_bridge.py)
- [95_physiological_configuration_atlas.py](../EDA/95_physiological_configuration_atlas.py)
- [96_Y_code_cryptanalysis_audit.py](../EDA/96_Y_code_cryptanalysis_audit.py)
- [97_X_code_from_Y_identifiability.py](../EDA/97_X_code_from_Y_identifiability.py)
- [98_regularized_phenotype_equation.py](../EDA/98_regularized_phenotype_equation.py)
- [99_temporal_coefficient_stability.py](../EDA/99_temporal_coefficient_stability.py)
- [diagnostics.py](../EDA/diagnostics.py)
- [presentation_viz.py](../EDA/presentation_viz.py)

Documentation-only update. No analysis scripts executed; no outputs overwritten or GitHub changes made. Session remains stopped.

---

<a id="log-nov-08"></a>

# Research Log — 8 November 2026

## Goal

Prepare manuscript figures showing how the haematological and glycaemic coordinates are constructed, how reliably they recur across NHANES periods, and how their associations with depressive symptoms change over time.

## Script 115 — Manuscript and Supplementary Figures

- **Figures 1–3** trace the observed domain scores into shared and discordant coordinates, compare physiological rediscovery with frozen PHQ-9 prediction, and benchmark prediction at matched five- and seven-dimensional budgets.
- **Figures 4–5** examine ferritin as a physiological anchor and quantify the incremental contribution of each marker domain to depressive-symptom prediction.
- **Supplementary animation S1** follows the same discovery-cohort observations through the frozen coordinate transformation.
- **Supplementary Figure S2** shows haematological and glycaemic profiles at comparable shared scores. The simulation panels report both pilot replicates and show how five-score compression affects recovery of discordant and haematology-specific variation.

## Interpretation and Scientific Claim Boundaries

The NHANES panels describe observed physiological variation. Signal recovery was evaluated against known targets in two simulation replicates and remains exploratory.

## Artifacts

- [Script 115](../EDA/115_paper_figures.py)
- [Manuscript figures and supplementary materials](../EDA/Results/115_paper_figures/revised/)

## Final Session Decision

Shortened the S2 panel headings, aligned the plots and reserved separate space for captions after reviewing the rendered PDF.

**Status:** Session closed — 8 November 2026. The final S2 layout awaits rendering and visual review with `python EDA/115_paper_figures.py --s2-only`.

---

<a id="log-nov-12"></a>

# Research Log — 12 November 2026

## Goal

Assess seven-dimensional component recovery and rank-selection behaviour beyond the two-replicate pilot, including independent negative controls.

## Experiment Completed — Script 116

Reviewed the existing script, protocol, completion record, readout and result tables. The saved run used **50 repetitions in each of five synthetic settings**, with 500 training and 1,500 testing observations per repetition and 199 permutations for the coupling gate. Methods were HG7, PCA7, official JIVE7 and adaptive AJIVE7. Settings were shared low-noise, private-dominant, discordant, one-shared and no-sharing.

All **1,000 distinct scenario–replicate–method evaluations** have all-score records. The failures table is empty. Each evaluation includes an original training fit and a bootstrap refit.

## Principal Results

### Recovery and refit stability

- In the discordant setting, Z's discordance pair recovered the simulated target with mean held-out **R² = 0.9216** across 50 repetitions. Mean refit similarity was **0.9625**.
- The shared pair recovered shared truth with mean **R² = 0.9712** and mean refit similarity **0.9864**.
- Shared-target recovery in the discordant setting favoured HG7 over JIVE7 by **0.2709 R²**, with paired-bootstrap interval for the mean difference **0.2679 to 0.2740**. The difference versus the first two PCA scores was **0.0078**, interval **0.0054 to 0.0102**.
- In the private-dominant setting, shared-target recovery favoured HG7 over the first two PCA scores by **0.9033 R²**, interval **0.8822 to 0.9233**, and over JIVE7 by **0.0399**, interval **0.0353 to 0.0449**.
- Advantages depend on target and setting. H-specific recovery in the shared low-noise setting was slightly lower for HG7 than JIVE7, with mean difference **−0.0000904 R²**.
- All eligible full-rank representations reconstructed the seven measured coordinates at **R² = 1** to reported precision, as expected for invertible affine representations.

### Rank-selection control

The no-sharing condition produced a false declaration of coupling in **1/50 repetitions (2%)**. Its exact binomial 95% interval was approximately **0.05% to 10.65%**. This leaves substantial uncertainty about the population false-positive rate.

In the one-shared condition, the gate selected one shared direction in all 50 repetitions. This is descriptive because the global-independence permutation procedure does not formally calibrate rank-two versus rank-one testing. The gate was evaluated separately from HG7's fixed two-pair representation used for recovery.

### Actual dimensionality and completion-metadata correction

The completion JSON counts each all-score target row as a fit. Its complete_fit_fraction of 3.2 and strict_7d_fit_counts consequently overcount distinct evaluations.

Distinct scenario–replicate–method records in 116_metrics.csv give **250/250 seven-score evaluations each for HG7, PCA7 and JIVE7**, and **50/250 for AJIVE7_adaptive**. The other **200 AJIVE evaluations returned fewer than seven scores** and were excluded from strict 7D comparisons. Rank reduction is distinct from execution failure. The original completion JSON retains its values, with the correction recorded here.

## Interpretation and Scientific Claim Boundaries

The expanded simulation supports target-specific recovery and stability under the stipulated generators. Matching group dimensions does not make the methods' semantic objectives identical. JIVE/AJIVE private groups use the first native scores under the declared truncation rule. PCA uses its first two variance directions. AJIVE comparisons vary in eligible repetitions and condition on retained rank.

The explicit discordance pair is evaluated against known truth. Other methods have no directly corresponding native discordance group. Recovery uses supervised decoders fitted on synthetic training truth. These results strengthen the simulation evidence for separating shared and discordant signals. Human biological identification, clinical usefulness and real-cohort component stability require their own evidence. Previously documented limits on predictive-superiority claims continue to apply.

## Artifacts

- [Script 116](../EDA/116_7d_structural_validation.py)
- [Protocol and results](../EDA/Results/116_7d_structural_validation/)
- 116_summary.csv and 116_paired_group_differences.csv
- 116_rank_gate.csv, 116_gate_summary.json and 116_failures.csv
- 116_group_recovery_7d.svg and 116_null_control.svg

## Final Session Decision

Use the 50-repetition results when describing the expanded simulation. Existing S2 remains a two-replicate pilot illustration until its data source and labels are explicitly updated.

**Status:** Existing results reviewed and logged — 12 November 2026. Completion-metadata overcount documented. No research scripts executed during this review.


---

<a id="log-nov-25"></a>

# Research Log — 25 November 2026

## Goal

Establish comparative biomedical utility, explain temporal prediction deterioration, and consolidate the manuscript evidence.

## Experiments Completed — Scripts 117–119

- **117 — Comparative structural validation:** Pilot completed with 411 fits, including 374 eligible 7D fits. No execution exceptions. Full experiment deferred.
- **118 — Biomedical utility:** Compared HG shared2 against conventional markers, PCA, JIVE, AJIVE and a SYNERGY-VAE-inspired architecture using 999 paired PSU resamples.
- **119 — Temporal drift:** Reproduced Script118 and decomposed prediction deterioration into calibration, residual variation and coordinate-level contributions.

## Principal Results

- HG shared2 outperformed JIVE joint2 in both evaluation periods, with MSE reductions of 0.0607 and 0.0441.
- Calibration accounted for 90.3% and 97.1% of relative raw-marker and VAE deterioration, respectively.
- Discordant and haematology-private coordinates contributed +0.1562 and +0.2124 to the change in raw-marker excess MSE, while shared coordinates contributed −0.0634.
- Full-rank equivalence, reproduction and mathematical identity checks passed.

## Interactive Research Demonstration

Developed `physiodecomp_demo.py`, a Streamlit-based interactive walkthrough using animated, rotatable 3D particle clouds to communicate laboratory integration, phenotype association, physiological decomposition and temporal validation to non-technical audiences.

The demonstration uses simulated display geometry without exposing fitted transformation parameters or participant data. It is a communication tool, not an additional validation experiment.

## Manuscript Development — Scripts 120–121

Consolidated publication figures under a consistent visual design. Revised the manuscript through Methods and Results to incorporate comparative biomedical anchoring and temporal error attribution.

## Interpretation and Scientific Claim Boundaries

The framework demonstrates conditional structural and calibration advantages, not universal predictive superiority. Comparative VAE and AJIVE findings remain mixed. Coordinate-level attribution is algebraic rather than causal.

## Artifacts

- [Script 117 results](../EDA/Results/117_quick_pilot/)
- [Script 118 results](../EDA/Results/118_biomedical_utility/)
- [Script 119 results](../EDA/Results/119_temporal_drift_explanation/)
- [Manuscript figures](../EDA/Results/121_manuscript_figures/)
- `physiodecomp_demo.py`

## Final Session Decision

Freeze experimental development and prioritise manuscript refinement and submission preparation.

**Status:** Experimental phase closed — 25 November 2026.

---

<a id="log-nov-28-final-validation"></a>

# Research Log — 28 November 2026

## Goal

Complete the remaining reviewer-directed validation, resolve outstanding methodological concerns and consolidate HG7 as the central contribution of the JBI manuscript.

## Experiments Completed — Scripts 127–129

- **127 — Reviewer-directed validation:** HGI benchmarking, ferritin assay harmonisation, survey-bootstrap uncertainty estimation and external dataset feasibility assessment.
- **128 — Final comparative validation:** CBC-inclusive controls, empirical D-CCA equivalence and independent NHANES survey-design verification.
- **129 — Reference reconciliation:** Independent reconstruction of the original physiological reference and pregnancy-status sensitivity analysis.

## Principal Results

### Biological Construct Validation

- All 44 primary conditional laboratory associations were reproduced, with 21 remaining significant following Holm correction.
- Discordant coordinates explained 44.36% and 47.61% of residual sTfR variation beyond HGI and covariates in 2007–2008 and 2021–2023, respectively.
- Completed 147 additional CBC-inclusive prediction contrasts.
- Of 16 primary sTfR comparisons, two survived Holm correction: one favouring HG7 and one favouring the comparator.
- Incremental associations beyond HGI and CBC-PC1 remained significant across both evaluation periods, but not beyond HGI and the complete CBC after multiplicity correction.

### Ferritin Assay Harmonisation

- Applied documented CDC assay-conversion equations to historical ferritin concentrations.
- Calibration accounted for 86.9% of the estimated relative prediction-error change after conversion, compared with 90.3% on the original assay scale.
- The recent shared-coordinate prediction advantage became statistically inconclusive following conversion.

### D-CCA Equivalence

- Completed all 600 numerical simulation checks.
- Derived discordant subspace similarity: 1.000.
- Maximum real-data numerical discrepancy: approximately 7.44e-14.

The findings verified the mathematical relationship between HG7 discordance and D-CCA distinctive variates under matched canonical definitions.

### Independent Survey and Reference Audit

| Verification | Result |
|---|---:|
| NHANES cycles audited | 8 |
| Fasting participant records matched | 27,039 |
| Survey-weight discrepancies | 0 |
| Survey-design discrepancies | 0 |
| Independently reconstructed reference | 4,088 |
| Reference participant ID agreement | Exact |
| Maximum reference score discrepancy | 1.78e-15 |
| Maximum canonical correlation discrepancy | 1.03e-15 |
| Minimum refitted subspace similarity | 1.000 |

The initial discrepancy of 418 participants was fully explained by the original numerical survey-weight threshold of 1e-12, rather than unintended participant loss.

No reference reconstruction or downstream pipeline rebuild was required.

### Pregnancy-Status Sensitivity

Excluding participants with indeterminate pregnancy status preserved the principal discordant–sTfR associations across all three evaluated cycles.

| Period | Original partial R² | Strict eligibility |
|---|---:|---:|
| 2005–2006 | 18.65% | 16.70% |
| 2007–2008 | 17.82% | 18.85% |
| 2021–2023 | 21.22% | 21.16% |

- Holm-significant associations decreased from 21 to 20.
- Minimum strict-reference subspace similarity: 0.99927.
- The principal biological findings remained supported, although individual secondary associations demonstrated sensitivity to eligibility.

## Manuscript Development

Completed successive simulated reviewer assessments and incorporated the corresponding experimental evidence into the main manuscript and supplementary material.

Repositioned the manuscript explicitly around HG7:

**HG7: a reversible canonical framework for physiological decomposition in a haematological–glycaemic testbed**

- Retained HG7 as the principal methodological contribution.
- Established laboratory markers and clinical phenotypes as validation instruments rather than independent research objectives.
- Preserved unfavourable comparative findings and methodological limitations.
- Expanded supplementary documentation to 23 tables and 15 figures.
- Losslessly optimised publication figures to reduce LaTeX compilation time.

Both manuscript and supplementary documents compiled successfully.

## Interpretation and Scientific Claim Boundaries

HG7 provides a reversible organisation of physiological measurements into shared, discordant and domain-restricted coordinates.

The accumulated evidence supports selective structural recovery, biological construct relevance, numerical robustness and the distinction between representation stability and predictive transportability.

The framework does not establish universal predictive superiority, novel canonical subspaces, causal biological identification or independent clinical validity.

## Artifacts

- [Script 127](../EDA/127_reviewer_directed_validation.py)
- [Script 128](../EDA/128_final_validation.py)
- [Script 129](../EDA/129_reference_reconciliation.py)
- [Reviewer-directed validation](../EDA/Results/127_reviewer_validation/)
- [Final comparative validation](../EDA/Results/128_final_validation/)
- [Reference reconciliation](../EDA/Results/129_reference_reconciliation/)

## Final Session Decision

Freeze experimental development. Preserve the original methodological direction and prioritise submission preparation.

Remaining tasks:

- Publication-ready repository documentation.
- Versioned computational release and dependency specification.
- Author contributions, funding and competing-interest declarations.
- Final supervisor review and approval.

Independent population validation and complete end-to-end pipeline reproduction remain outstanding.

**Status:** Reviewer-directed experimental validation completed — 28 November 2026. Reference integrity verified. Manuscript and supplementary material consolidated. Submission preparation underway.

<a id="log-dec-07"></a>

# Research Log — 7 December 2026

## Goal

Extend HG7 beyond the original NHANES testbed and investigate whether physiological structures, coordinate interpretations and clinical relationships are conserved across independent datasets.

HG7 Draft 1 was submitted for supervisor review. The original manuscript and experimental pipeline remain frozen.

## Data and Measurement Spaces

Integrated NHANES, KNHANES, MIDUS and MIDJA through compatible physiological measurement panels.

| Panel | Measurements | Datasets |
|---|---|---|
| HG7 | Original seven markers | NHANES |
| HG6 | Excluding RDW | NHANES, KNHANES |
| HG5 | Excluding RDW and insulin | NHANES, KNHANES |
| HG4 | Hb, RBC, MCV, HbA1c | NHANES, KNHANES, MIDJA |
| G3 | HbA1c, FPG, log-insulin | NHANES, KNHANES, MIDUS |

KNHANES 2019–2024 was acquired and audited. Cross-population consensus experiments were restricted to ages 40–74.

## Experiments Completed — External Validation Scripts 13–20

- **13 — KNHANES compatibility audit:** Established physiological measurement coverage across six survey years.
- **14 — Measurement harmonisation:** Identified compatible panels, eligibility requirements and potential assay discrepancies.
- **15 — Cross-population PCA/CCA:** Evaluated structural correspondence against frozen NHANES references.
- **16 — Cross-population consensus:** Established equal-population consensus representations and leave-one-population-out evaluation.
- **17 — Coordinate semantic correspondence:** Investigated coordinate alignment, measurement fingerprints, Jacobian correspondence and biological anchoring.
- **18 — Population deviation geometry:** Quantified distributional displacement through Mahalanobis, Bures–Wasserstein and Gaussian divergence metrics.
- **19 — Nonlinear physiological geometry:** Evaluated conditional nonlinear relationships, Jacobians, Hessians and cross-population generalisation.
- **20 — Clinical correspondence:** Investigated frozen coordinate associations with PHQ-9, CES-D and CRP, including bidirectional PHQ-9 transfer.

## Principal Results

### Cross-Population Structural Conservation

Completed 2,352 structural comparison rows and 314 bootstrap intervals in Script 16, without computational failures.

G3 first-two-PC consensus similarities ranged from **0.9834 to 0.9982** across NHANES, KNHANES and MIDUS.

| Panel | Held-out cohort | Shared similarity | Discordant similarity |
|---|---|---:|---:|
| HG6 | KNHANES 2020 | 0.9142 | 0.8486 |
| HG6 | NHANES 2021–2023 | 0.9491 | 0.8875 |
| HG4 | MIDJA Wave 1 | 0.9317 | 0.8901 |
| HG4 | MIDJA Wave 2 | 0.9402 | 0.8948 |

Leading PCA directions demonstrated greater temporal variability in some NHANES comparisons despite relatively conserved canonical structures.

### Coordinate-Level Correspondence

HG6 glycaemia-restricted coordinates demonstrated matched Jacobian cosines of **0.9603–0.9920** across KNHANES 2019–2021.

HG4 shared and discordant coordinates demonstrated substantial correspondence across the American, Korean and Japanese datasets.

HG5 individual shared and discordant coordinates demonstrated weaker correspondence. Multi-dimensional private axes remained individually non-identifiable.

Structural correspondence does not independently establish biological equivalence.

### Population Deviation Geometry

Completed 324 distance estimates and 194 bootstrap intervals.

Within matched reference spaces, mean displacement generally accounted for more distributional deviation than covariance differences.

Haematology-restricted coordinates accounted for the largest whitened deviation allocations in several HG4 comparisons.

Physiological structural similarity and distributional proximity were therefore treated as distinct properties. Coordinate-level allocations remain basis-dependent.

### Nonlinear Geometry

| Conditional relationship | Jacobian cosine range |
|---|---:|
| G3 internal glycaemic | 0.9377–0.9991 |
| HG6 glycaemic-to-haematological | 0.8419–0.9393 |
| HG6 haematological-to-glycaemic | 0.4192–0.6993 |
| HG4 haematological-to-glycaemic | −0.7393–0.8704 |

Quadratic models did not consistently improve held-out prediction. Hessian correspondence was weaker and more heterogeneous than Jacobian correspondence.

The findings do not support replacing the original linear canonical framework with a universally nonlinear representation.

### Biological Construct Correspondence

The HG4 shared group demonstrated the largest conditional CRP association across all five evaluated NHANES and KNHANES cohorts.

| Cohort | Shared conditional partial R² |
|---|---:|
| NHANES 2005–2008 | 4.14% |
| NHANES 2021–2023 | 3.59% |
| KNHANES 2022 | 2.14% |
| KNHANES 2023 | 1.41% |
| KNHANES 2024 | 1.56% |

The HG6 discordant group demonstrated the largest conditional PHQ-9 association across all three NHANES periods and KNHANES 2020.

These findings provide preliminary external biological and phenotypic correspondence under the specified common coordinate maps.

### Clinical Transportability

NHANES-trained PHQ-9 prediction in KNHANES 2020:

| Panel | MSE improvement over demographic baseline |
|---|---:|
| HG6 | −0.29530 |
| HG5 | −0.41636 |
| HG4 | −0.51827 |
| G3 | +0.25907 |

Conversely, HG6 models trained on KNHANES demonstrated positive predictive gains across all three NHANES evaluation periods.

The asymmetry indicates that physiological correspondence does not necessarily imply clinical transportability.

MIDJA CES-D prediction remained unfavourable, while MIDUS demonstrated modest local predictive gains.

## Emerging Theoretical Direction

The principal research question has expanded from physiological decomposition to the identification of conserved physiological organisation across heterogeneous human populations.

Consider:

$$
X_e=f_e^{-1}(Z_e)
$$

where $e$ denotes the population or observational environment.

Conceptually:

$$
Z_e=Z_{\mathrm{conserved}}+\Delta Z_e
$$

and

$$
Y_e=g_e(Z_e,C_e)+\epsilon_e
$$

The working hypothesis is that physiological organisation may contain conserved statistical relationships, while coordinate distributions and phenotype mappings remain environment-dependent.

The additive conserved/deviation formulation is a proposed theoretical abstraction, not an empirically identified decomposition.

Three distinct forms of invariance must be investigated:

1. Structural invariance.
2. Biological construct invariance.
3. Clinical relationship invariance.

The long-term objective is to establish whether these properties can support a generalisable, reversible and biologically interpretable representation of human physiology.

## Future Experimental Direction

### Methodological and Comparative Validation

- Establish the precise novelty relative to existing physiological representations and population-transfer frameworks.
- Benchmark against D-CCA, JIVE, AJIVE, MOFA, PULSE and conventional clinical models where applicable.
- Investigate common principal components, invariant prediction and alternative domain adaptation methods.
- Establish whether HG representations provide measurable advantages beyond established canonical decompositions.

### Statistical Validation — TVR Recommendations

- Extend evaluation beyond explained variance.
- Incorporate AIC, BIC, likelihood-based comparisons, effect sizes and appropriate nested-model tests.
- Evaluate GLM, GAM, GLMM and GAMM formulations where scientifically justified.
- Implement survey-design-adjusted inference and multiplicity correction.
- Investigate confounder sensitivity and population heterogeneity.
- Strengthen independent theoretical understanding of the underlying mathematical relationships.

### Biological and Causal Validation

- Identify reproducible biological signatures of shared, discordant and private coordinates.
- Investigate why discordant associations persist despite clinical transfer deterioration.
- Separate measurement, calibration, demographic and disease-related sources of population variation.
- Investigate longitudinal coordinate changes and temporal precedence.
- Develop causal identification strategies and prospective mechanistic experiments.
- Extend the framework to independently collected physiological and multimodal data.

## Interpretation and Scientific Claim Boundaries

The present investigation provides preliminary evidence of conserved physiological geometry, selective coordinate correspondence and reproducible biological associations.

Clinical transportability remains heterogeneous.

The results do not establish:

- Universal physiological invariance.
- Causal biological identification.
- Full HG7 external validation.
- Global methodological superiority.
- Clinical readiness.
- Unprecedented methodological novelty.

Measurement harmonisation, survey-design equivalence and confirmatory statistical validation remain outstanding. MIDJA waves contain overlapping participants.

## Artifacts

- [External validation scripts and results](../External_Validation/)
- [Cross-population consensus](../External_Validation/Results/16_cross_population_consensus/)
- [Coordinate correspondence](../External_Validation/Results/17_coordinate_semantic_correspondence/)
- [Population deviation geometry](../External_Validation/Results/18_population_deviation_geometry/)
- [Nonlinear physiological geometry](../External_Validation/Results/19_nonlinear_physiological_geometry/)
- [Clinical correspondence](../External_Validation/Results/20_clinical_invariance/)

From Script 18 onwards, results follow a consolidated three-file structure:

- Readout Markdown.
- Aggregate results archive.
- Versioned provenance manifest.

Participant-level records remain local. Reproduction requires lawful dataset access, documented preprocessing and matching computational dependencies.

## Final Session Decision

Freeze External Validation Scripts 13–20 as the exploratory cross-population baseline.

Preserve HG7 Draft 1 unchanged pending supervisor review.

Establish physiological invariance, population deviation and clinical transportability as the prospective direction of Paper 2.

Prioritise scientific novelty, comparative benchmarking and biological identification over further indiscriminate experimental expansion.

**Status:** Exploratory cross-population investigation completed — 7 December 2026. Preliminary evidence established for Paper 2. Confirmatory validation pending.

---

<a id="log-dec-14-comparative-validation"></a>
Research Log — 14 December 2026
Goal
Consolidate HG7 manuscript preparation and complete bounded comparative validation against recent shared/private decomposition methods, followed by an exploratory assessment of clinical screening utility. Preserve the original HG7 formulation and reserve independent population validation for the next research phase.
Manuscript and Editorial Preparation — Script 130
- Completed 15/15 bibliographic searches, retrieving 425 unique candidate records, including 58 JBI-labelled records and 297 records with abstracts.
- Identified methodological review/benchmark and biomedical representation precedents for the JBI submission.
- Reviewed the distinction between canonical mathematical novelty and biomedical methodological contribution.
- Completed bibliography revisions for Draft 3, preserving all 81 citation keys. Corrected the FiGuRO article-level link and updated the Locatello reference to its published JMLR version.
The literature audit was a bounded candidate search, not a systematic review or proof of editorial acceptance or novelty. The manuscript remains frozen pending supervisor feedback; the new comparative results have not yet been incorporated.
Experiments Completed — Scripts 131–134
- 131 — Bounded comparator validation: Matched structural recovery and biological prediction against FAnchor, FAnchor-Conditional, ProJIVE and full-rank controls. Added original-style recovery probes, normalized chordal distance, CKA, reconstruction gain, survey-adjusted partial R² and calibration.
- 132 — ProJIVE convergence audit: Replaced the initial EM optimisation with direct marginal likelihood optimisation and analytical gradients, using six starts and stationary-point/likelihood checks.
- 133 — FAnchor sensitivity audit: Evaluated widths 32/64, training durations 100/300 epochs and two seeds per setting across eight simulation scenarios, with 12 independent repetitions per scenario.
- 134 — Exploratory clinical utility audit: Evaluated frozen weighted logistic screening models using recorded low ferritin and PHQ-9 ≥ 10 as endpoints. Included discrimination, calibration, operating characteristics and decision-curve net benefit against conventional clinical and representation controls.
Principal Results
Structural Comparative Validation
Comparator	HG7 favoured	Comparator favoured	Inconclusive
FAnchor (131)	26	0	2
FAnchor-Conditional (131)	27	0	1
ProJIVE (132)	16	6	6


Counts refer to Holm-adjusted structural recovery contrasts within their respective testing families, not independent studies or a global ranking. Script 132 supersedes the initial ProJIVE comparison.

The corrected ProJIVE audit achieved stationarity and non-deteriorating likelihood for all 400 simulation fits and the biological reference fit. HG7 recovery scores were reproduced to numerical precision (maximum absolute R² difference 1.11e-16). The adapted ProJIVE solver does not establish global optimality.
FAnchor Architectural Sensitivity
Completed 1,552/1,552 fits, including biological reference fits, without execution failures. Baseline recovery reproduced to numerical precision.
Width	Epochs	HG7 shared recovery R²	FAnchor shared recovery R²
32	100	0.780	0.397
32	300	0.780	0.319
64	100	0.780	0.380
64	300	0.780	0.305


The observed shared-factor recovery advantage persisted across the tested configurations. None of the 224 primary sensitivity contrasts survived Holm correction; with 12 independent repetitions, the minimum attainable adjusted p-value was 0.109375. These results are descriptive sensitivity evidence, not additional statistically confirmed victories.
Biological Prediction
The corrected ProJIVE comparison yielded one significant contrast favouring ProJIVE and 27 inconclusive contrasts. The FAnchor sensitivity analysis yielded four contrasts favouring HG7, 13 favouring FAnchor variants and 431 inconclusive contrasts. These repeated configurations share participants and do not constitute independent biological confirmations.

The apparent Script 131 HG7 victory over the equivalent Raw7 model was attributable to numerical precision (delta MSE approximately 4.02e-16), not meaningful predictive improvement.
Exploratory Clinical Screening Utility
Script 134 v2 completed with zero recorded execution errors. Corrected SAS/XPT decoding of near-zero PHQ item values and resolved the initial FAnchor execution failure. Complete PHQ-9 samples comprised 1,590, 1,952 and 2,118 adults across the three periods; low-ferritin samples comprised 416, 513 and 519 women aged 20–49.

Models were trained on NHANES 2005–2006 and evaluated without refitting in 2007–2008 and 2021–2023.
Method	Ferritin 2007–08 AUROC	Ferritin 2021–23 AUROC	PHQ-9 2007–08 AUROC	PHQ-9 2021–23 AUROC
Covariates	0.547	0.507	0.704	0.636
Hb + RDW	0.877	0.865	0.711	0.634
HG7 full / Raw7	0.876	0.866	0.715	0.636
HG7 shared	0.850	0.814	0.701	0.634
HG7 discordant	0.821	0.824	0.695	0.636
ProJIVE shared	0.868	0.872	0.697	0.638
FAnchor H-private	0.871	0.869	0.698	0.641


For recent low-ferritin screening, HG7 shared achieved a calibration slope of 1.033 and Brier score of 0.0983, compared with 0.528 and 0.1092 for Hb + RDW and 0.653 and 0.1006 for ProJIVE shared. These descriptive calibration differences did not establish clinical superiority.

None of the six prespecified low-ferritin net-benefit comparisons at the illustrative 10% referral threshold survived Holm correction. Full-rank HG7/Raw7 prediction equivalence passed across both endpoints and both evaluation periods (maximum absolute probability difference approximately 2.27e-14).

PHQ-9 discrimination remained modest, with little improvement over demographic covariates. Low ferritin and PHQ-9 thresholds were screening endpoints, not confirmed clinical diagnoses.
Interpretation and Scientific Claim Boundaries
HG7 remains a reversible, physiologically interpretable canonical representation with explicit cross-domain discordance. It demonstrates competitive structural recovery and comparable observed clinical discrimination under the tested conditions, with selective calibration advantages. The principal contribution is the organisation of coupled physiological measurements rather than additional information creation or universal diagnostic improvement.

The experiments do not establish statistical equivalence, global state-of-the-art superiority, causal specificity, clinical net-benefit superiority or independent clinical validity. The D-CCA identity control is algebraic rather than a fresh official replication. ProJIVE is an adapted Python likelihood implementation; FAnchor uses released model code adapted to raw markers, rather than its original embedding task. All NHANES evaluation periods had been examined previously. The screening audit is not an inflammation/assay-harmonised clinical diagnosis study, and its referral thresholds are exploratory.
Artifacts
- [Script 130](../EDA/130_jbi_editorial_literature_audit.py) — [Results](../EDA/Results/130_jbi_editorial_literature_audit/)
- [Script 131](../EDA/131_bounded_comparator_validation.py) — [Results](../EDA/Results/131_bounded_comparator_validation/)
- [Script 132](../EDA/132_projive_convergence_audit.py) — [Results](../EDA/Results/132_projive_convergence_audit/)
- [Script 133](../EDA/133_fanchor_sensitivity_audit.py) — [Results](../EDA/Results/133_fanchor_sensitivity_audit/)
- [Script 134](../EDA/134_clinical_utility_audit.py) — [Final v2 results](../EDA/Results/134_clinical_utility_audit_v2/)
All ten readout/archive hashes for Scripts 130–134 (final versions) were verified against the supplied manifests. Preserve the three-file aggregate result structure and keep participant-level data local.
Final Session Decision
Freeze Scripts 130–134 as the exploratory comparative baseline. No further indiscriminate benchmarking or redesign of HG7 is warranted at this stage. Retain Draft 3 pending supervisor feedback and consider targeted incorporation of the ProJIVE and FAnchor evidence where relevant.

Resume Paper 2 with phenotype availability and harmonisation, cross-population physiological correspondence, physiological encoding and probabilistic inverse inference. Preserve CHARLS as an untouched independent validation population for the planned frozen analysis.

Status: Comparative validation and exploratory screening utility audit completed — 14 December 2026. HG7 unchanged. Clinical decision superiority unestablished. Independent validation pending.

---