# Chromocon — Research status

**Last updated:** 2026-12-17 | **Scope:** post-DAPI research handoff, not a new official scientific contract.

**Read first:** This file is the entry point for a new ChatGPT conversation or agent handoff. Read this file, then the specific pinned contracts or result members required for the current question. Do not load all historical chats, ZIPs, or source trees by default. Scientific changes and production adoption require user approval. Distinguish agent execution status, scientific verdict, and official release status.

## 1. Current state in one minute

- Repository: `Lord-Valeska/chromocon`; default branch `main`; verified remote main HEAD `95682e82ab669b35b3ce7dcbc0f92258bb8667b1` (DAPI official baseline publication). CCMP predecessor `ed2e6cde56d2db9234a409fbe3e6a2b6f09074e6`.
- CCMP is frozen; DAPI observation model is locked but not validated as a reconstruction improvement. DAPI remains mandatory. H-stage research does not change either official release.
- Latest full-cohort reconstruction: **H4AJ Resume**, return commit `1d3f7ad620c325a314dd8e26d412eb10976c7b88` on the original `transfer/h4aj-20261215` branch. `H4AJ_PARTIAL`, `science_status=NOT_DEMONSTRATED`, `official_parity=PASS`, `production_adoption=false`, `P0_UNTESTED=true`, `oracle=false`, `development_validation=true`.
- All 28 cells passed baseline preflight; previous 10-cell prefix recertified, remaining 18 processed, 87 changes committed and frozen before evaluation (133 candidates passed all gates). Official autosomal held-out evaluation has 1,137 loci. H4AJ did not improve spatial reconstruction: Z-aware mean 1.7260433818 → 1.7263883958 μm (gain −0.0003450141 μm). Euclidean mean 1.7802481051 → 1.7805200206 μm.
- **Research decision (2026-12-16).** H3C3 already established widespread first-order mobility and certified finite displacements at the tested sites. The proposed repeat genome-wide H4B1 mobility census is withdrawn. See section 3.1 for the original results and section 5 for the H4AJ audit. The open problems are choosing the correct single-cell conformation from feasible alternatives and achieving broader search coverage. The H4B1 theory review is complete. The H4B2 fixed-candidate experiment is complete. H4B3A theory, literature and synthetic checks reviewed with corrections. H4B3B and the subsequent H4B4 reviews are indexed below.
- **Theory review (2026-12-16).** [H4B1 spatial assignment identifiability](./H4B1/H4B1_Review_CN.md) returned `H4B1_RESEARCH_COMPLETE`. Theory accepted with corrections in §5.1. External population Hi-C generally cannot uniquely assign a locus to a position in one cell. Incremental prediction remains open. No certified PGP1 counterexample, no new empirical verdict. See §5.2 for the experimental follow-up.
- **Fixed-bank experiment (2026-12-16).** [H4B2 independent review](./H4B2/H4B2_Review_CN.md) accepted. `H4B2_COMPLETE` and `NOT_DEMONSTRATED`. Target Z-aware gain −0.14754 μm over 12 sites. Of ten active targets, two improved, seven worsened and one stayed. The other two sites were baseline-blocked. Pause expansion of this selector. No E/M or production adoption authorized.
- **Kernel review (2026-12-16).** [H4B3A](./H4B3A/H4B3A_Review_CN.md) accepted with corrections, §5.3. The effective width for PGP1 remains uncalibrated.
- **Width review (2026-12-17).** [H4B3B R3](./H4B3B/H4B3B_Review_CN.md) execution accepted, §5.4.4. H4B3B_COMPLETE / UNRESOLVED_WITH_AMBIGUITIES. Neither narrow width passed even after enumerating the three ambiguous null choices. End the width scan without selecting a new width.
- **Conditional assignment review (2026-12-17).** [H4B4A](./H4B4A/H4B4A_Review_CN.md) accepted with corrections, §5.5.1. No direct bulk-to-cell assignment. Real incremental spatial information remains open.
- **FIT ranking review (2026-12-17).** [H4B4B FIT distance ranking](./H4B4B/H4B4B_Review_CN.md), §5.6.1. Only 1 Mb trans passed the conditional association test. No demonstrated localization gain.
- **Orientation review (2026-12-17).** [H4B4C four-point orientation](./H4B4C/H4B4C_Review_CN.md), §5.7.1. Execution accepted. Orientation was not demonstrated. The H4B4B distance result remains a separate question.
- **Incremental ranking review (2026-12-17).** [H4B4D incremental trans ranking](./H4B4D/H4B4D_Review_CN.md), §5.8.1. Full pixel ranking fell below the two-endpoint background. The specific contribution of the opposite chromosome remains open.
- **Partner review (2026-12-17).** [H4B4E partner specificity](./H4B4E/H4B4E_Review_CN.md), §5.9.1. General trans propensity ranked distances better than the true partner background. Specific partner identity added no demonstrated gain.
- **Latest review (2026-12-17).** [H4B4F locus-level association](./H4B4F/H4B4F_Review_CN.md), §5.10.1. Higher general trans propensity tended to rank FIT loci closer to other chromosomes. Incremental information beyond Step0 remains open.
- **Active task (2026-12-17).** [H4B4G direction of Step0 distance error](./H4B4G/H4B4G_Coding_Execution_v1.zip), §5.11. One CPU development evaluation authorized only after locking and reproducing predictions. No curve changes or production adoption.

## 2. Frozen foundations and non-negotiable requirements

### Geometry, physical admissibility and evaluation

- Scientific Design v2.0: 28 PGP1 fibroblast cells; 22 diploid autosomes plus single-copy X/Y = 46 continuous cubic B-spline curves per cell. V0≈2 Mb, V1≈1 Mb, V2≈500 kb; retain the frozen Vlocal mapping and full-valid QC homolog labels; no FIT-only re-assignment. FIT uses 6,528 IGS anchors.
- In every H-stage candidate, preserve original CCMP Step0 initialization and per-copy contour lengths (not merely genome-wide sum), both coarse Vlocal and actual full-curve lengths, hard FIT, original N/P/L/F caps, frozen local arc caps and reference banks, and continuous nuclear history envelope with original Bernstein certificate. No reinitialization, resetting the history envelope to newly accepted states, widening tolerances/caps, compensating a hard violation with a soft objective, or replacing a continuous certificate by dense sampling. Contour length is the integral of derivative norm over genomic coordinate, not end-to-end distance.
- CCMP official release remains CLOSED, `em=false`, `authorized_cells=[]`. No E/M or production adoption by implication. P0 remains untested.
- Evaluation finalization: historical `EVALUATION_FINALIZATION_PASS 28 1288 1137 39 0`. Use fixed official QC rows, labels, Z-aware and Euclidean errors, and the 1,137 autosomal held-out loci. Historical 1,176 held-out count from an earlier stage is not the final evaluation denominator. No held-out XYZ for candidate generation, ranking, parameter fitting, stopping, or selection. Freeze before official comparison; label reused evaluation as development validation, not independent test evidence.

### DAPI (locked 2026-12-13; published on main)

Authoritative: `docs/contracts/Chromocon_Official_DAPI_Contract_v1.0.md`, `model/dapi/`, `tests/dapi/`, `research/dapi/contract_v1_evidence/`. Status `LOCKED_BASELINE_NOT_RECONSTRUCTION_VALIDATED`.

- DAPI is a mandatory real 3D observation, not interchangeable with nuclear boundary alone. Current model is a frozen observation baseline; its reconstruction added value is not established. Earlier DAPI optimization and identifiability research was paused because no clear improvement mechanism had been demonstrated. Do not reopen it without a new scientific reason.
- The official FULL discrepancy profiles nonnegative gain and offset on a fixed valid observation domain: D_FULL(C) = min_{a,b≥0} ||a f(C)+b−y||²/(2 n s_y²). This is a dimensionless discrepancy, not a calibrated independent-voxel likelihood. Gain/offset reprofile for each geometry, retain exact-tie rules and the matched forward/adjoint. Emission integrated over genomic mass, not arc length. Frozen raw xy=221.87/2048 μm, z=0.3 μm, optical sigmas xy=0.1762 μm and z=0.4102 μm, unresolved isotropic emission width=0.15 μm (working assumption), original M2 transform, combined C² tapered kernel. No silent calibration, smoothing, or likelihood change.
- Official API `from model.dapi import DAPIObservation`; source independent of old research ZIPs. Keep DAPI evaluation in joint H-stage acceptance. In H4AJ, temporary worsening within a joint transaction is permitted; final transaction must meet its predeclared joint gates. Do not turn temporary permission into a weaker final gate.

### Hi-C scientific boundary

- Population Hi-C is population evidence, not a cell-specific observed contact map. Long-term goal: a proper distribution Q_pop over complete diploid continuous structures conditioned on cell-specific IGS and DAPI. Joint optimization or a justified block-coordinate optimization of one common objective is required for estimating shared Hi-C observation/geometry parameters. NEVER estimate nuisance parameters from unfinished single-cell reconstructions, fit their aggregate to bulk Hi-C, and freeze those fitted parameters for later reconstruction. Independent externally measured calibration is distinct.
- H3 approved direction: Hi-C-guided feasible candidate generation plus an unguided matched control and population-level discrimination. The same Hi-C evidence used for generation and discrimination cannot be counted as independent evidence twice. H4AJ subsequently explores a joint multi-scale structural proposal/refinement transaction; neither H-stage result establishes Q_pop or a final generative model.
- User requires multiscale Hi-C: territory, compartment, TAD/domain structure, insulation, P(s), domain interactions, local contacts—not just total contact frequency or total contact JS. Hi-C should determine coarse genomic identity/spatial attribution, DAPI refine geometry inside the correct region. Conditional block-level JS was the H4AJ design direction. Actual executable definitions are in H4AJ transfer-package mathematics and code; do not substitute this summary for them.

## 3. Chronology after DAPI pause

| Stage | Evidence / status | Consequence |
|---|---|---|
| H2A observation audit (Dec 13) | `H2A_BLOCKED_HISTORY`; one official PGP1 mega hg38 mcool, 9 resolutions, 1 Mb symmetric-upper. | Keep population contact provenance; missing historical evidence is not a scientific negative. |
| H3C2R2 | User approved Hi-C-guided feasible generation and matched unguided control, then population discrimination; CCMP geometry and nuclear constraints strictly inherited. | Candidate generation must stay in the frozen feasible domain. |
| H3C2R2B/B2 (Dec 13–14) | `H3C2R2B_PILOT_PARTIAL`; baseline blocked, no matched cells and no R2C; B2 preflight passed but run stopped at collective import KeyError before 72 proposals. | Infrastructure blockers, not completed scientific experiments. |
| H3C3A–C2A | Outer bounds followed by a numerical survey of 168,980 sites in 28 cells. | First-order mobility is widespread. |
| H3C3C2B | An early attempt lacked the frozen census. The recovered result records `H3C3C2B_COMPLETE`, 66 certified endpoints at five sites. | The earlier input blocker was superseded. Preserve pinned dependencies. |
| H3C3C2C | `H3C3C2C_PARTIAL`. Ten of twelve targets reached 1 μm. Two were baseline-blocked. | Finite, certified endpoints exist at all ten tested sites. |
| H3C3D1–D2C | Candidate discrimination on the frozen C2C set. | No demonstrated reliable recovery of the oracle gains. |
| H4A/H4AJ (Dec 15) | User chose coarse Hi-C genomic attribution followed by DAPI detail refinement and joint final transaction; comprehensive multiscale information mandatory. | Move away from contact-frequency-only search. H4AJ is one joint method, not independently optimizing and summing two unrelated endpoints. |
| H4AJ first execution (Dec 15–16) | `H4AJ_BLOCKED`, first 10 cells completed, 52 candidates / 33 commits reported in prior handoff; stopped at fov016/cell008 baseline P cap. No compare, no held-out XYZ read at that point. | Preserve prefix states and original gates. |
| H4AJ baseline diagnostic | Prior handoff: floating upper excess +3.33e−19, exact rational margin −3.76247e−19; no cap relaxation. | Use exact certificate at disputed boundary, not an increased tolerance. |
| H4AJ Resume (latest) | `ALL_28_BASELINES_AND_10_PREFIX_PASS`, exact P tolerance=0, `PREFIX_10_RECERTIFIED_AND_POPULATION_RESTORED`; population replay errors <9e−16; `H4AJ_FROZEN 87`; final evaluation executed. | Numerical blocker resolved. Latest scientific outcome is not demonstrated, not an incomplete-cohort error. |

### 3.1. H3C3 reachability and candidate discrimination

The [archived results](https://github.com/Lord-Valeska/chromocon/tree/2a9a09323c014e14247ea2f403da80c048e38f2e/transfer) include 11 original result and return packages across ten task IDs. All ZIPs and their SHA-256 files were verified against the uploaded copies. Each ZIP has a sibling SHA-256 file. The C2A archive matches the feature lock and verdict recorded by C2B. It contains the census receipt and summaries. The full 216,954,082-byte census is not bundled.

| Task and original result | Evidence | Interpretation |
|---|---|---|
| [H3C3A](./H3C3A/H3C3A_Result.zip) | Theoretical reachability bounds and proof conditions. | No real-cell test. |
| [H3C3B](./H3C3B/H3C3B_Result.zip) | Outer bounds across 28 cells and 1,288 copies. No candidates generated. | Optimistic pointwise ceilings alone cannot establish attainability. |
| [H3C3C1](./H3C3C1/H3C3C1_Result.zip) | Deformation families and synthetic tests. | Conditions for constructing moves. |
| [H3C3C2A](./H3C3C2A/H3C3C2A_Result.zip) | Numerical tangent checks at 168,980 sites. Pass counts for gap/local, gap/global, window/local, window/global and global/global were 162,851, 165,380, 166,680, 168,980 and 168,980. | First-order feasibility under FIT and length equalities. Finite endpoints still require all physical checks. |
| [H3C3C2B](./H3C3C2B/H3C3C2B_Result.zip) | 192 slots recorded. 66 endpoints certified at five sites. | The eight-cell oracle panel showed essentially zero gain. |
| [H3C3C2C](./H3C3C2C/H3C3C2C_Result.zip) and [candidate restoration](./H3C3C2C/H3C3C2C_Restore_Return.zip) | 288 slots recorded. 178 certified endpoints, including 37 at 1 μm across ten sites. The other two sites had 48 baseline-blocked slots. The restoration receipt reports byte-identical recovery. | All ten tested targets had a certified 1 μm endpoint. Neither continuous deformation paths nor simultaneous genome-wide displacement were certified. |
| [H3C3D1](./H3C3D1/H3C3D1_Return.zip) | 178 candidates and 12 baselines. Mean target Z-aware gain in μm was −0.1724 for real Hi-C, −0.0365 for DAPI, and −0.0240 for random selection. | Added value of Hi-C remained unproven. |
| [H3C3D2A](./H3C3D2A/H3C3D2A_Result.zip) and [H3C3D2B](./H3C3D2B/H3C3D2B_Return.zip) | Theory and a diagnostic comparison of 72 correlated Hi-C scoring variants on 190 states, with ten active cells. | Exploratory evidence only. |
| [H3C3D2C](./H3C3D2C/H3C3D2C_Return.zip) | 64 nulls. Near-cis conditional exact contrast gave a direction score of 0.655 on ten active sites but a target gain of −0.0528 μm over all twelve. All four primary comparisons were `NOT_DEMONSTRATED`. | A directional signal did not establish improved coordinates. |

**Oracle scope.** C2C selected sites using locus identity without held-out XYZ. A retrospective oracle using the true positions improved ten targets, averaging +0.4341 μm across all twelve, including the two blocked targets. The whole-cell oracle averaged +0.01069 μm across the 12-cell autosomal panel and +0.02157 μm on its Q4 panel. These are development diagnostics on a frozen candidate set. They cannot be used for candidate selection, hyperparameter choices or a claim of predictive improvement.

## 4. Latest H4AJ result — direct archive evidence

Source: `H4AJ_Resume_Return.zip`, original branch `transfer/h4aj-20261215`, commit `1d3f7ad620c325a314dd8e26d412eb10976c7b88`. Relevant members inspected: `transport_status.json`, `run.log`, `binding_receipt.json`, `annotation_receipt.json`, `baseline_preflight_receipt.json`, `resume_receipt.json`, `discriminate.log`, `score.log`, `verdict.json`, `cleanup_receipt.json`. The transfer check independently verified the full archive against its GitHub SHA-256 sidecar. These are reported outputs, not a new independent replay of the computations.

- Binding pass, 3,267 pins, physical GPU4 (historical run; future single-GPU jobs prefer GPU7 subject to availability). Annotation: 1,733 blocks at 500 kb, 1,633 at 1 Mb, 696 HIGH and 435 LOW boundaries. hg19-to-hg38 provenance `UNKNOWN`; `technical_split_only=true`, `centromere_claim=false`. Do not reinterpret technical splits as proven TAD/centromere identities. Seed gap quantiles 9,281,649 and 22,600,384 bp.
- Prefix replay (10 cells, 33 commits) restored population state; H totals at k=2 and k=4 went from 0.05874060845 / 0.05874119229 to 0.05873566236 / 0.05873625707 in this replay. These are prefix receipts, not final H4AJ population scores.
- Resume processed remaining 18 cells; freeze: 87 accepted transactions, not 87 independent cells or successful spatial improvements. `official_parity=PASS` validates evaluator parity, not scientific success.

| Held-out panel | n | Z-aware before (μm) | Z-aware after (μm) | Gain before−after (μm) | Reported CI for gain (μm) |
|---|---:|---:|---:|---:|---|
| ALL | 1137 | 1.726043 | 1.726388 | −0.000345 | [−0.001847, 0.000620] |
| Q4 | 284 | 3.157523 | 3.157370 | +0.000153 | [≈0, 0.000458] |
| Q1–Q3 | 853 | 1.145603 | 1.146540 | −0.000937 | [−0.003667, 0.000649] |
| Q1 | 285 | 0.611194 | 0.611145 | +0.000049 | [≈0, 0.000146] |
| Q2 | 284 | 1.096309 | 1.095863 | +0.000445 | [−0.000231, 0.001567] |
| Q3 | 284 | 1.664534 | 1.669190 | −0.004655 | [−0.014945, 0.000754] |

ALL Euclidean: 1.780248 → 1.780520 μm. Tail counts above 3/4/5 μm remained 101/44/23. Report fields `committed_gap_covered=15`, `moved_01=6`, `moved_05=1` in ALL; Q4 has 2/1/0 respectively. Consult `compare.py` for exact count definitions before further interpretation. These data indicate an extremely small spatial effect despite 87 accepted transactions. They do not establish why, or prove that all Hi-C-guided approaches cannot work.

`transport_status.json`: exit 0, status `H4AJ_PARTIAL`; main head and remote main unchanged at `95682e82...`; pre-existing local modification `.cursor/rules/handoff.mdc` preserved before/after with identical diff hash. `cleanup_receipt.json`: deleted 0, retained all historical/current science assets, `CLEANUP_PASS_NO_REDUNDANT_ASSETS`.

## 5. H4AJ audit and next research question

The read-only audit used the [frozen H4AJ packages](https://github.com/Lord-Valeska/chromocon/tree/68730203c917f64e56076e96cee69aefdd0e67c8/transfer/H4AJ). All 1,549 feature-lock hashes and 28 archive hashes matched. Reapplying the logged selection rule recovered all 87 committed winners. Of 28 cells, 26 finished their seed budgets and two reached the deadline. All 28 entered the frozen comparison.

- **Search coverage.** Of 58,362 eligible block opportunities, 336 seeds were selected and 334 reached proposal generation. The 999 attempts yielded 133 certified endpoints and 87 commits. The union of direct target intervals by cell, chromosome and homolog spanned 2.259% of diploid autosomal sequence across attempted moves and 0.328% across commits. Spline effects can extend beyond these intervals.
- **Rejections.** First recorded failures were coarse assignment (400), final block shape (144), nuclear history unresolved or violated (127), N/P/L or local arc (89), construction (81), final DAPI (16), length/FIT (5) and F or replay (4). The 144 shape failures had passed the coarse shape check. Of these, 140 completed three fine steps. The fine step locks centroids. The final shape check tests internal deformation separately.
- **Observed effect.** The 15 covered autosomal loci refer to FIT gaps. Only one lay in a direct committed target interval and none of the 284 Q4 loci did. Eight autosomal loci moved by more than 1e−7 μm, six by at least 0.1 μm and one by at least 0.5 μm. The cell-balanced mean displacement limits the gain from the realized moves to 0.0019905 μm overall and 0.0007126 μm in Q4 by the reverse triangle inequality. These bounds apply only to the observed moves.
- **Discrimination.** Both quadrature orders showed about 0.178% lower population assignment JS. DAPI discrepancy fell in all 28 cells. Neither result established spatial improvement. The H4AJ development targets remain gains of at least 0.1 μm overall and 0.5 μm on Q4, with Q1–Q3 gain at least −0.05 μm.

**H4B1 theory question (completed).** How can multiscale population Hi-C, cell-specific IGS and mandatory DAPI distinguish the correct spatial assignment among physically feasible alternatives? Assess discrimination separately from search coverage. Preserve a matched unguided control, all CCMP constraints and the freeze-before-evaluation rule. Never use held-out locations or XYZ to prioritize search. The review must compare external population evidence with the stronger hypothetical case of an exact 28-cell bulk measurement, derive identifiability conditions and counterexamples, and check the primary literature. No repeat mobility census, new real-data run, E/M, H4B2 implementation or production adoption is authorized.

**Additional retrospective diagnostic.** Joining D2C near-cis conditional exact contrast selections to D1 candidate scores gives the same decomposition at GL2 and GL4. Among ten active sites, three selected moves improved the target, two failed but had a better certified amplitude along that direction, and five failed with no improving certified amplitude on that direction. Including the two blocked baselines, the mean target gain was −0.05277 μm. Retrospective choices between the selected move and baseline, among amplitudes on that axis plus baseline, among directions at that amplitude plus baseline, and among all candidates plus baseline gave +0.17810, +0.22296, +0.31270 and +0.43409 μm respectively. These oracle comparisons overlap. They do not estimate deployable performance or identify a unique cause.

**H4B1 transfer.** [Execution ZIP](./H4B1/H4B1_Research_Execution_v1.zip) · [SHA-256](./H4B1/H4B1_Research_Execution_v1.zip.sha256). Input snapshot `6e1cc1a831b43f6dee12e27e14fa7750fa091ab3`. Digest `2b0ff126c0c1b80e65b467a54816c8d5cfc2303c55df3c1f384477547c2bdd65`. The 12 synthetic checks passed during packaging. Execution commit `21e29e01dfc6f377d8ea248ba93da5ac99b5cc88`.

### 5.1 H4B1 independent review · 2026-12-16

[Original return](./H4B1/H4B1_Research_Return_v1.zip) · [SHA-256](./H4B1/H4B1_Research_Return_v1.zip.sha256) · [Scientific review and corrections](./H4B1/H4B1_Review_CN.md). Return commit [`6204558efe1803f2873d45f472a5af47efde77fa`](https://github.com/Lord-Valeska/chromocon/commit/6204558efe1803f2873d45f472a5af47efde77fa). Path `transfer/H4B1/H4B1_Research_Return_v1.zip`. Receiver-computed digest `b387c74ac3d5ccae8bbc49bde1790b505a9ac2c4e62c356a54153acc1940912e`. Verified 22 inputs, ZIP integrity, 8 internal digests, 12 fixed tests and 46 synthetic assertions. Original archive unchanged. The review supersedes conflicting interpretations in the return.

- **External population (S).** Equal population contact moments and equal imaging laws can give opposite conditional assignments. Independence for a finite bulk sample needs explicit conditional independence given the population and shared nuisance. Paired labelled contacts with a visible anchor can break a marginal mirror ambiguity.
- **Exact cohort proxy (E).** Conditional spline swaps preserve hard anchors, individual lengths, unlabelled emission and full homolog sums in a simplified construction. Active constraints require attainable joint compensation directions. Full CCMP uniqueness and certified nonuniqueness both remain open.
- **Scoring.** H4AJ code confirms homolog summation and conditional normalization by native lag or chromosome pair. A synthetic 2 μm move changed total JS but left conditional assignment JS unchanged. This illustrates information loss. Its contribution to historical results remains unmeasured. Failure of a sufficient separation bound cannot establish ambiguity at an observed sample. Count noise alone cannot bound model error.
- **Decision at H4B1 review.** T6 required revision. H4B2 carries forward the question of whether true multiscale Hi-C improves frozen selection relative to matched nulls and a single-cell scoring control. Trace where discrimination is lost before inspecting XYZ. Keep CCMP, mandatory DAPI, 178 endpoints across ten active sites, both blocked baselines and both denominators. Fixed-set scoring controls do not replace matched unguided generation. Historical development only, `P0_UNTESTED=true`. No new real-data run, E/M, code or production change.

### 5.2 H4B2 fixed-candidate discrimination · reviewed 2026-12-16

[Execution ZIP](./H4B2/H4B2_Coding_Execution_v1.zip) · [SHA-256](./H4B2/H4B2_Coding_Execution_v1.zip.sha256). Input transfer snapshot `e4245f8bbcc8d5bd69e3646e4b78a85a5a201b13`. Package commit [`bd211cf`](https://github.com/Lord-Valeska/chromocon/commit/bd211cf6e78525b7d9df92d4a124775675754a09). Archive digest `2eb3e43941103083e25ff006cc1a4e9276a9a574b549d062fc2a59ae437cff2a`.

- Read-only CPU execution on the pinned data server. Score the unchanged C2C bank against 28-cell CCMP Step0. No new geometry, joint installation, tuning, new held-out data or raw XYZ. Use D1 FULL DAPI scores and H4AJ technical partitions. Offline audit confirmed 178 endpoints plus 12 baselines, 115 DAPI-eligible states including all baselines and 1,867 within-site pairs before gating. Synthetic integration, direct null replay and tamper checks passed. Server results and independent review follow.
- Separate forward differences, aggregation loss, between-group differences and score rankings. Primary selector uses only the original conditional assignment JS with both GL orders improving, under the frozen DAPI window. Compare against keep, DAPI and 199 jointly applied conditional null maps. These nulls preserve exact native lag or chromosome pair, class, support size, technical domain relation and endpoint strength bins. Audit residual marginal drift.
- Freeze all choices before joining the two pinned historical score tables. Primary outcome is per-cell mean target Z-aware gain across 12 sites, with a 10-active-site sensitivity check. Positive development evidence requires both denominators to pass all predeclared checks. Keep `P0_UNTESTED=true`. The following results are historical development diagnostics only.

[Return ZIP](./H4B2/H4B2_Coding_Return_v1.zip) · [SHA-256](./H4B2/H4B2_Coding_Return_v1.zip.sha256) · [Independent review](./H4B2/H4B2_Review_CN.md) · [Return commit 3077eed](https://github.com/Lord-Valeska/chromocon/commit/3077eedab044e033bcd7596ace9f5cab57eecc64). Path `transfer/H4B2/H4B2_Coding_Return_v1.zip`. SHA-256 `e6d7c253069b6ebe64db313c41a5d6a85e21cd442ed8c94e86e47ca4f50657c4`.

- **Execution accepted.** Package, internal manifest and freeze hashes verified. CPU run 624 s, no GPU, unchanged main snapshot. Independently reproduced 2,400 Hi-C choices, 12 DAPI choices, all six paired intervals and compression summaries from the returned data. Historical score replay produced a byte-identical verdict. Raw mcool and server Step0 forward integration were not rerun independently.
- **Scientific verdict NOT_DEMONSTRATED.** For 12 targets, mean Z-aware gains in μm were −0.14754 real, −0.03648 DAPI, −0.16706 matched null. Real minus null +0.01952 [−0.03240, +0.09840]. Real gain on ten active sites −0.17705. Both upper-tail fractions were 0.480. All paired intervals crossed zero. No claim about the full CCMP domain or global absence of Hi-C information.
- **Failure analysis.** Of 178 endpoints, 77 improved target error. DAPI left 52 improving alternatives among 103, then the dual-order test left 16 among 48. The corresponding retrospective best gains with keep allowed were +0.43409, +0.31738 and +0.13787 μm over 12 sites. These are diagnostic ceilings. Both active Q4 targets (05 and 09) lost every improving candidate at the DAPI gate. Site 11 was blocked. No general Q4 inference.
- **Ranking.** Zero conditional numeric ties across 1,867 pairs. GL4 block-to-conditional ordering reversed on 331 of 686 DAPI-eligible pairs. The real winner was the modal matched-null choice at every active site, with 1,766 of 1,990 site-map choices identical. These comparisons are dependent. Nulls test residual correspondence within matched strata only.
- **Earlier proposal, superseded by §5.3.** Consider decomposing the near-cis, far-cis and trans score changes into shared and map-specific contributions on the frozen candidates. Do not adjust weights, DAPI gates or search budgets on these outcomes. This decomposition has no execution approval.

### 5.3 H4B3A effective Hi-C kernel scale · reviewed 2026-12-16

[Research execution ZIP](./H4B3A/H4B3A_Research_Execution_v1.zip) · [SHA-256](./H4B3A/H4B3A_Research_Execution_v1.zip.sha256) · [Package commit bbb6666](https://github.com/Lord-Valeska/chromocon/commit/bbb66663bd0ff4333659444e6b1057ec24771282). Input snapshot `f7a1fbae3846cc8a0b0ef215e9dd07faab6a8552`. Archive SHA-256 `b8f1db4602b4bf9d09437223a8699f980b9d34c8f70c1fdd74de8b2b06eb2790`.

- **Scope at issue.** Examine whether the working Gaussian width of 2 μm has an independent basis for coarse CCMP curves. H3C2R1 used a fixed width for sparse point pairs. H4AJ and H4B2 used a fixed width for integrated predictions. These comparisons leave the effect of varying width on frozen candidate rankings unresolved.
- Trace balanced masses, O/E and conditional normalization separately. Derive the effective kernel under unresolved displacement, including amplitude, anisotropy, averaging and non-identifiable combinations. Compare shapes at matched scale, examine score sensitivity and numerical integration, and audit independent evidence. Require an independent synthetic ranking reversal and control.
- Fresh extraction passed 16 fixed CPU checks. Packaging and rejection paths tested with temporary fixtures. These checks establish no real-data result. Research Agent may use the supplied context, public literature and synthetic examples only. No project data access, GPU, fitting, model changes, candidate selection on real data or held-out evaluation. Keep P0_UNTESTED=true and all CCMP and DAPI requirements.

[Return ZIP](./H4B3A/H4B3A_Research_Return_v1.zip) · [SHA-256](./H4B3A/H4B3A_Research_Return_v1.zip.sha256) · [Independent review](./H4B3A/H4B3A_Review_CN.md) · [Return commit e3f7698](https://github.com/Lord-Valeska/chromocon/commit/e3f7698fd7311128273dbde72da1033339ee1415). Return SHA-256 `3c4907e7e4570d384483a66a1bf32be456b960774aabd60f79007ecdfd6659f8`.

- **H4B3A_RESEARCH_COMPLETE, accepted with corrections.** Verified both archives and manifests. Reproduced the 16 checks and independent toy JSON byte for byte. Recomputed 54 synthetic JS scores (maximum absolute error below 1.7e-16), all winners and 20 ball probabilities. A synthetic ranking reverses between 0.4 and 2 μm. No empirical rank or localization claim.
- A shared Gaussian amplitude cancels under group conditioning. Under isotropic Gaussian relative displacement only the combined width enters the normalized kernel in that model. External imaging cutoffs motivate sensitivity probes, with no physical calibration for PGP1. Finite quadrature differences and limited grid checks do not certify general error bounds. Keep original eligibility thresholds plus numerical uncertainty margins.
- **Decision (2026-12-16).** Approved H4B3B numerical feasibility first, then a no-held-out-XYZ sensitivity diagnostic at fixed global widths 2.00, 0.61 and 0.32 μm. Retain 178 endpoints, 12 baselines, 115 DAPI-eligible states, 28 cells and 199 matched null maps. Compare real–null with null–null agreement. No H4B4 population assignment, E/M or production change authorized.

### 5.4 H4B3B frozen-bank Gaussian width sensitivity · issued 2026-12-16

[Execution ZIP](./H4B3B/H4B3B_Coding_Execution_v1.zip) · [SHA-256](./H4B3B/H4B3B_Coding_Execution_v1.zip.sha256) · [Package commit 2e0fd40](https://github.com/Lord-Valeska/chromocon/commit/2e0fd403f721efd97eb7a13d357b6f74ece483b0). Input transfer snapshot ad758d6f25398dee6b8cbe752ee869ab088121fd. ZIP SHA-256 `4f065f0fb45683b5f5126da827c869e664b33fa257e3bd61ab5b44a5ff3162e2`.

- **Approved scope.** CPU only, up to two threads. Run the packaged code on the original pinned Step0 and mcool inputs. No held-out XYZ or gain tables. Preserve all CCMP and DAPI constraints. Use 178 certified endpoints plus 12 baselines, 115 DAPI-eligible states, 28 cells, three equally weighted domains, and 199 paired conditional null maps.
- Historical 2 μm GL2/GL4 replay must reproduce all 2,400 Hi-C choices, including 1,766/1,990 real–null matches at active sites. Historical null–null agreement is 84.49% at those sites. Compare global widths 2.00, 0.61 and 0.32 μm using the same reference quadrature across scales. Retain the two-order selector in parallel. Carry numerical uncertainty into possible winner sets under the specified floating-point error budget.
- Test the increase in each map’s disagreement with the others relative to 2 μm. Compare the observed increase to paired null increases over ten active sites, retain twelve-site summaries, and correct two one-sided tests by Bonferroni. Any detected sensitivity is conditional on the null design and cannot establish localization gain or a calibrated width. P0_UNTESTED remains true.
- Offline checks passed on a fresh extraction, including frozen-bank validation, synthetic GL64 comparison, matched-null replay, near-ties, packaging and tamper rejection. The v1 launcher path was missed by these tests. See R1 below. No H4B4, E/M, fitted kernel or production change is authorized.

### 5.4.1 H4B3B v1 execution block and R1 repair · 2026-12-16

[Blocked v1 return](./H4B3B/H4B3B_Coding_Return_v1.zip) · [SHA-256](./H4B3B/H4B3B_Coding_Return_v1.zip.sha256) · [Commit 7fca0bb](https://github.com/Lord-Valeska/chromocon/commit/7fca0bb328ef48254bbf70e6bc74247d5f40d63a). Return SHA-256 `698e06293103f053ae0fe04a1ad188095d1633977be9a6e614525f569d5dc500`.

- **H4B3B_BLOCKED / UNRESOLVED.** Verified ZIP, receipt and input manifest. The receipt records FileNotFoundError in study after 560.21 s, no held-out access, no outcome tables, no GPU, unchanged main. Agent reported successful historical replay. No replay.json survived in the archive. No results for the new sensitivity comparison.
- Reproduced the failure with simulated input. The imported study.main path omitted directory creation before writing replay.json. The CLI-only directory initialization now runs inside the shared entrypoint. Fresh-run regression covers replay, three domain outputs, lock, return, collision, tamper and failure after replay. R1 preserves completed replay evidence on a subsequent block. No score, gate, integration rule, data pin or decision changed.
- **R1 superseded after return.** [R1 execution ZIP](./H4B3B/H4B3B_Coding_Execution_R1.zip) · [SHA-256](./H4B3B/H4B3B_Coding_Execution_R1.zip.sha256). ZIP SHA-256 `d51487bf00d67034aeaebdb5aeaec88f3b8e2a08bcb5ef78ec844cd393d5a7ef`. Fresh extraction passed offline, synthetic and runner regression tests. Keep v1 and R1 intact. See §5.4.2. P0_UNTESTED=true.

### 5.4.2 H4B3B R1 range block and R2 coordinate conversion · 2026-12-16

[Blocked R1 return](./H4B3B/H4B3B_Coding_Return_R1.zip) · [SHA-256](./H4B3B/H4B3B_Coding_Return_R1.zip.sha256) · [Commit b3ca8c5](https://github.com/Lord-Valeska/chromocon/commit/b3ca8c592f7347831791d13de14e45008b62e03a). Return SHA-256 `832c26ee089eb1c7964403464f947a96c75d130ed13d353a784cf82189272285`.

- **H4B3B_BLOCKED / UNRESOLVED.** Verified both archives, receipts and replay. All 2,400 historical Hi-C choices match the frozen record, including 1,766/1,990 active-site real–null matches. The receipt reports SPLINE_RANGE in study after 549.14 s, unchanged main, no GPU or outcome data. No new width comparison, p bound or ambiguity count.
- Reproduced the range failure with synthetic clamped curves and the archived validity masks for the same mcool SHA. The historical GL2/GL4 nodes are interior points. Continuous integration also needs valid panel boundaries. At 250 kb, 500 kb and 1 Mb the 0-based first bin is valid on 8, 13 and 16 chromosomes respectively. The official CCMP domain begins at 1 bp.
- **R2 superseded after return.** [R2 execution ZIP](./H4B3B/H4B3B_Coding_Execution_R2.zip) · [SHA-256](./H4B3B/H4B3B_Coding_Execution_R2.zip.sha256). ZIP SHA-256 `b66d865d0a10d105d2cd18af42fa35bc209bdfa34284814b781c3777f54e86f2`. Use [model/hic_contract.py](https://github.com/Lord-Valeska/chromocon/blob/95682e82ab669b35b3ce7dcbc0f92258bb8667b1/model/hic_contract.py#L52-L76) and the [hierarchy domain](https://github.com/Lord-Valeska/chromocon/blob/95682e82ab669b35b3ce7dcbc0f92258bb8667b1/model/hierarchical_spline.py#L161-L165). Map Cooler [a,b) to the spline interval [a+1,min(b+1,L)] for all three widths. Full continuous measure is L−1. Keep raw groups, observation masses and null maps fixed. Check every domain before historical replay. Retain historical GL node parity separately and report any winner changes due to coordinate conversion. No extrapolation or numeric gate relaxation.
- Fresh ZIP passed offline, axis, synthetic GL64 and entrypoint tests. An additional preflight used archived validity masks and synthetic geometry only. R2 server execution stopped at the far-cis preflight. See §5.4.3.

### 5.4.3 H4B3B R2 count block and R3 tiled integration · 2026-12-16

[Blocked R2 return](./H4B3B/H4B3B_Coding_Return_R2.zip) · [SHA-256](./H4B3B/H4B3B_Coding_Return_R2.zip.sha256) · [Commit 4d0edeb](https://github.com/Lord-Valeska/chromocon/commit/4d0edeb9b826e1c49c1a40f68193281a21dbca9a). Return SHA-256 `0680062af528fb719367d12fdf2e4b14a1d13e6e65623efbb55440ebe66e0ffc`.

- **H4B3B_BLOCKED / UNRESOLVED.** Verified both archives, package manifest and receipt. Recorded failure at axis_bp.py line 65 after 20.80 s. No GPU or outcome access reported, main unchanged. Only execution.json and its manifest were returned. The agent reported near 1288/178/1015, then far stopped at PREFLIGHT_COUNT. The exact far maximum and peak bin were not saved. No trans or new scientific result.
- Given near passed, the fixed 28 cells × 46 copies and 178 candidate rows cannot change at the far count check. The only remaining condition is the 1024-node ceiling. Dense local knot insertion can produce this behavior. The identity of the actual limiting interval remains unknown.
- **R3 issued, subsequently reviewed in §5.4.4.** [R3 execution ZIP](./H4B3B/H4B3B_Coding_Execution_R3.zip) · [SHA-256](./H4B3B/H4B3B_Coding_Execution_R3.zip.sha256). ZIP SHA-256 `6c32c594e9eaba1856b9cfd8f36038af3660ed50b5db91d98acd7a9b0782b749`. The 1024 execution limit now applies to each tile axis instead of the full bin. Preserve every node, weight, accumulation order, physical constraint, coordinate rule, error target and decision criterion. Require the nested positive-summation rounding estimate to fit within 2e-12 of the existing 2e-11 budget. Keep separate count gates, print totals before checking, and retain partial axis.json on failure.
- Fresh extraction passed offline, axis, tiled, GL64 and runner tests. Synthetic bins with 3500 nodes on both axes gave byte-identical three-width output to the original R2 C++ summation. In a separate archived-mask test with synthetic dense geometry, R2 failed the far gate while R3 finished all three preflights. These are software tests only. Return `H4B3B_Coding_Return_R3.zip` and its `.zip.sha256` under `transfer/H4B3B/`. No held-out evaluation, H4B4, E/M or production change. P0_UNTESTED=true.

### 5.4.4 H4B3B R3 independent acceptance · 2026-12-17

[R3 return](./H4B3B/H4B3B_Coding_Return_R3.zip) · [SHA-256](./H4B3B/H4B3B_Coding_Return_R3.zip.sha256) · [Return commit 2005ef2](https://github.com/Lord-Valeska/chromocon/commit/2005ef2ef9e05858a9970d43c230cc6e3df4c01d) · [Independent review](./H4B3B/H4B3B_Review_CN.md). Return SHA-256 `475d804ef566617c672ef5e890e89f76b74eecab659d967df81239f0d2ad7594`.

- **H4B3B_COMPLETE / UNRESOLVED_WITH_AMBIGUITIES.** Execution accepted. Checked archive manifests, lock, offline and synthetic tests, preflight counts and 2,400 historical selections. Near, far and trans passed with peak bin sizes 1015, 1106 and 1254. CPU 17,455.49 s. Receipt reports no GPU, held-out or outcome access. The review recomputed rankings, winner sets, discrepancy bounds and decisions from returned scores. Raw mcool and server spline integrals were not rerun.
- On ten active sites, real–null agreement at 2.00 / 0.61 / 0.32 μm was 1760 / 1781 / 1708 out of 1990. Null–null agreement was 84.57 / 96.76 / 84.73%. Adjusted upper p values were 0.18 and 0.84. The 0.61 μm real discrepancy decreased versus 2 μm. The 0.32 μm real discrepancy remained below the mean null discrepancy. All three ambiguous selections were nulls. No admissible resolution in the supplemental enumeration met both directional gates. Retain the registered verdict.
- Real winners changed at 5/10 and 6/10 sites. Null winners also changed frequently. At 0.61 μm site 07 accounted for 187 of 209 real–null differences, with the same direction at different amplitudes. This retrospective observation does not authorize site filtering. End this scan. Retain 2 μm as a historical reference only. No claim of calibrated width, localization improvement or general absence of Hi-C information. P0_UNTESTED=true.

### 5.5 H4B4A conditional assignment from external population Hi-C · approved 2026-12-17

[Research execution ZIP](./H4B4A/H4B4A_Research_Execution_v1.zip) · [SHA-256](./H4B4A/H4B4A_Research_Execution_v1.zip.sha256). Transfer input snapshot `2005ef2ef9e05858a9970d43c230cc6e3df4c01d`. Execution SHA-256 `74036fa5d2db7053b1ba6ce89d872e8854bf496f466ba8395c0d8fe156f06ed0`.

- **Issued to Research Agent, reviewed in §5.5.1.** Separate external population S from exact cohort E. Derive sharp bounds for an imaging stratum's candidate probability, give attainable witnesses, distinguish a majority preference from individual identification, and examine sensitivity to group mass, sampling shift and unknown backgrounds. The prior one-cell replacement with 27 fixed cells is an existing control.
- Require matched information ablations, mirrored counterexamples, abstention, incompatible observations, all 28 background counts, and independent enumeration of 2,197 synthetic worlds across seven scenarios. Identify what independent evidence is available for conditioning. Document missing evidence and stop if assumptions cannot be supported. No synthetic result establishes real PGP1 performance.
- Fresh extraction passed 18 fixed CPU controls. Local test fixtures passed packaging and rejection tests. At issue, no project data, outcome access, GPU, calibration, fitting, E/M, candidate generation, implementation or H4B4B authorized. Keep all CCMP and DAPI requirements. P0_UNTESTED=true. Return only `H4B4A_Research_Return_v1.zip` and its SHA-256 sidecar to `transfer/H4B4A/`.

### 5.5.1 H4B4A independent review · 2026-12-17

[Research return](./H4B4A/H4B4A_Research_Return_v1.zip) · [SHA-256](./H4B4A/H4B4A_Research_Return_v1.zip.sha256) · [Return commit e891214](https://github.com/Lord-Valeska/chromocon/commit/e8912145580d6174d7a798f38926ed98fc08220a) · [Independent review](./H4B4A/H4B4A_Review_CN.md). Return SHA-256 `34ad98ca48b1080d14e57da95866e89e62cf3c278c336e85ac3abd7428e3e037`.

- **H4B4A_RESEARCH_COMPLETE, accepted with corrections.** Reproduced independent JSON and ZIP byte for byte, verified 18 controls, 3,375 projection checks, 28 background contrasts and 2,197 synthetic worlds. The same idealized cohort map admits opposite target decisions when the other 27 cells change. The joint continuous range [13/18, 8/9] concerns a stratum majority, not individual identity.
- **NEED_INDEPENDENT_EVIDENCE.** Adequate independent calibration was not established for real PGP1 assignment. A separate bound on the complementary stratum is sufficient in the positive example but is not universally necessary. In the fixed equal-mass example, y=0.71 implies q≥0.70 even for unconstrained r. That threshold has no empirical calibration. Pause hard single-cell allocation. Association on measured FIT distances remains testable. P0_UNTESTED=true.

### 5.6 H4B4B matched FIT–FIT distance ranking · approved 2026-12-17

[Coding execution ZIP](./H4B4B/H4B4B_Coding_Execution_v1.zip) · [SHA-256](./H4B4B/H4B4B_Coding_Execution_v1.zip.sha256). Input transfer snapshot `e8912145580d6174d7a798f38926ed98fc08220a`. ZIP SHA-256 `d7a159d03f95393d79ce2bb011e6deae87d0c4ef582b3738c3b9641a7e0c4feb`.

- **Prior work check.** H3C2R1 explicitly excluded FIT–FIT pairs. It compared measured and CCMP Gaussian point kernels on HH/HF pairs via conditional JS. H3C3D, H4B2 and H4B3B used candidate banks. No equivalent FIT-only matched distance-rank test found in the reviewed records.
- One CPU-only server diagnostic on 6,528 FIT rows, fixed non-coordinate QC labels and the pinned hg38 mega mcool. Lock support before decoding FIT XYZ. Test same-copy near and far cis plus trans. Separate cross-copy controls. Compare matched pixel pairs under endpoint weight strata, genomic-distance controls and voxel uncertainty. Require cell-balanced positive direction, support, two 999-draw nulls with three-domain correction, deletion and sensitivity checks. Insufficient coverage is a separate result.
- Fresh archive passed offline synthetic tests, mock input replay and tamper rejection. Actual HDF5/Parquet I/O tests run on the server before real data. See §5.6.1 for server results. This is a QC-conditioned development diagnostic without a Gaussian kernel or a fitted curve. No localization claim, real-data training, contact assignment, GPU, held-out access or subsequent task authorized. Return `H4B4B_Coding_Return_v1.zip` and its SHA-256 sidecar to `transfer/H4B4B/`.

### 5.6.1 H4B4B independent acceptance · 2026-12-17

[Coding return](./H4B4B/H4B4B_Coding_Return_v1.zip) · [SHA-256](./H4B4B/H4B4B_Coding_Return_v1.zip.sha256) · [Return commit 406632b](https://github.com/Lord-Valeska/chromocon/commit/406632bbcc4d77fa2e62303a2a32dd0c664e4da9) · [Independent review](./H4B4B/H4B4B_Review_CN.md). ZIP SHA-256 `d93bd18202fd51039aa3b22dc3d1f9e3251afc6f3b150cb51883f143ed5e0ba3`.

- **H4B4B_COMPLETE / POSITIVE_CONDITIONAL_ASSOCIATION**, limited to 1 Mb trans. Verified both archives, support digests and returned arrays. Reproduced all five panel decisions, 9,990 null scores, sensitivity and deletion diagnostics. Server extraction of FIT and mcool was not repeated. CPU 22.05 s, no GPU or outcome access reported, main unchanged.
- Same-copy near had 7 decisive comparisons of 14 and insufficient coverage. Same-copy far had 2,780 of 3,664, S=0.02600 and adjusted p=0.162/0.183. Removing FOV 007 reversed the sign. Trans had 237,558 decisive comparisons of 273,914, S=0.03728, both adjusted p=0.003. Conditional concordance on decisive comparisons was 52.15% with equal cell weights. Positive direction in 27/28 cells and 189/231 chromosome pairs persisted in the pooled score after every single-cell, field or chromosome deletion.
- Shared endpoints occurred in 48.00% of trans comparisons. Apparent stronger concordance at larger contact ratios was post hoc and cannot select a threshold. This QC-conditioned association does not establish individual contact assignment, causal orientation, prediction accuracy or reconstruction gain. P0_UNTESTED=true.

### 5.7 H4B4C trans four-point relative orientation · approved 2026-12-17

[Coding execution ZIP](./H4B4C/H4B4C_Coding_Execution_v1.zip) · [SHA-256](./H4B4C/H4B4C_Coding_Execution_v1.zip.sha256). Input transfer snapshot `406632bbcc4d77fa2e62303a2a32dd0c664e4da9`. ZIP SHA-256 `2830935a4b2f678d9ead1d20f6f5793b73ddade5814a05257c215224a876dc5c`.

- **Completed and reviewed in §5.7.1.** Use only the pinned 1 Mb trans map, FIT and fixed QC identities. Lock four distinct endpoints on two chromosome copies per cell before decoding FIT XYZ. Match within copies, reject pixel reuse across all rectangles, retain shared segment IDs, and apply no post hoc strength filter.
- Compare the log contact cross ratio with the difference in squared distance sums, equal to twice the dot product of two directed FIT chords. This cancels multiplicative endpoint weights and independent translations. Propagate voxel bounds, balance by cell, require two 4,095-draw grouped sign tests and direction stability after cell, field and chromosome deletions. Only conditional orientation association is tested. This reuses H4B4B input data.
- Fresh offline synthetic checks, mock full-row execution, independent score replay and tamper rejection passed. The server run included HDF5/Parquet tests. No GPU, held-out data, outcome tables, reweighting, contact allocation, training or subsequent experiment. Keep all CCMP and DAPI constraints. Return only `H4B4C_Coding_Return_v1.zip` and its SHA-256 sidecar under `transfer/H4B4C/`.

### 5.7.1 H4B4C independent acceptance · 2026-12-17

[Coding return](./H4B4C/H4B4C_Coding_Return_v1.zip) · [SHA-256](./H4B4C/H4B4C_Coding_Return_v1.zip.sha256) · [Return commit 0b4feaa](https://github.com/Lord-Valeska/chromocon/commit/0b4feaa26b71ac0a6cceb69fe945abc5ec42d9fc) · [Independent review](./H4B4C/H4B4C_Review_CN.md). ZIP SHA-256 `5f8e08a4ea3c4f6b2592ed5070e75f0cb2fe3b957f0ae2a2239f4dae911d03ed`.

- **H4B4C_COMPLETE / NOT_DEMONSTRATED.** Verified archives, support, returned arrays, both grouped randomizations and deletion checks. Server receipt reports 11.31 s CPU, zero GPUs, unchanged checkout, no held-out XYZ or reconstruction outcomes. Independent review used returned arrays without repeating raw extraction.
- Of 138,905 proposed rectangles, 41,781 had pixel conflicts. The remaining 97,124 had 37,769 positive, 37,697 negative and 21,658 unresolved rows. Cell-balanced concordance on 75,466 decisive rows was 49.95%. S = −0.001172, center = +0.001495. Grouped p = 0.63086 and 0.60596. Only 12/28 cells and 4/9 fields had positive direction. The exploratory short-span effect reversed after removing field 025.
- On the 136,786 H4B4B comparisons with both pixels represented in C, decisive cell-balanced concordance remained 51.95%. Pixel overlap need not imply identical cells or anchors. The four-point result does not explain the distance association. No orientation constraint or localization gain established. P0_UNTESTED=true.

### 5.8 H4B4D incremental trans distance ranking · approved 2026-12-17

[Coding execution ZIP](./H4B4D/H4B4D_Coding_Execution_v1.zip) · [SHA-256](./H4B4D/H4B4D_Coding_Execution_v1.zip.sha256). Input transfer snapshot `0b4feaa26b71ac0a6cceb69fe945abc5ec42d9fc`. ZIP SHA-256 `aef80f41462dc58c7da1b5fb44c986066383761db0f0313d40b6334b993e922a`.

- **Completed and reviewed in §5.8.1.** Fetch both [B](./H4B4B/H4B4B_Coding_Return_v1.zip) and [C](./H4B4C/H4B4C_Coding_Return_v1.zip) returns with checksums. Replay the B trans scores and check both archives against the pinned native 1 Mb map. Use all 273,914 B comparisons in order with original distance intervals. C provides cross-checks only.
- Fit an additive row and column background to each full-width autosomal chromosome-pair log map, excluding both compared pixels jointly. Keep native balancing weights fixed. Verify residual invariance against raw counts. The primary endpoint is cell-balanced full minus endpoint-only signed ranking score. Report residual, raw, center, shared-bin and rank-reversal diagnostics. Require both full and incremental scores to pass coverage, grouped field and chromosome-pair sign checks and positive direction under every cell, field and chromosome deletion. This is a conditional ranking diagnostic on reused data.
- Direct deleted-pixel least squares, synthetic full-size execution with simulated I/O, historical B replay and tamper rejection passed. The server run included HDF5 and native map checks. No XYZ, outcome tables, GPU, contact assignment, fitting of curves, E/M or production adoption. Return only `H4B4D_Coding_Return_v1.zip` and its SHA-256 sidecar under `transfer/H4B4D/`. P0_UNTESTED=true.

### 5.8.1 H4B4D independent acceptance · 2026-12-17

[Coding return](./H4B4D/H4B4D_Coding_Return_v1.zip) · [SHA-256](./H4B4D/H4B4D_Coding_Return_v1.zip.sha256) · [Return commit fd60d28](https://github.com/Lord-Valeska/chromocon/commit/fd60d28aa21694dce680d76360cce1fd400bfdb6) · [Independent review](./H4B4D/H4B4D_Review_CN.md). ZIP SHA-256 `496db133fc116daef20648f909fa83d293ff6b783dc9d99d589006b39bee2706`.

- **H4B4D_COMPLETE / NOT_DEMONSTRATED.** Verified inputs, output and frozen array digests. Independently solved the simultaneous two-pixel deletion equations and reproduced scoring, direction gates, grouped flips and deletion checks. Native mcool extraction was not repeated. Server receipt reports 13.06 s CPU, no GPU or XYZ access and unchanged checkout.
- Of 273,914 comparisons, 237,558 were decisive. Cell-balanced concordance was 52.15% for full pixels, 53.71% for the additive endpoint background and 49.80% for residuals. Full minus background S was −0.02718, one-sided p=0.99219 by field and 1.00000 by chromosome pair. Of 76,993 decisive reversals, 40,505 favored the background. The increment stayed negative under every cell, field or chromosome deletion.
- The endpoint background retains the identity of the opposite chromosome. General visibility, regional exposure and specific territory association remain distinct possible explanations. No evidence of reconstruction gain or individual contact assignment. P0_UNTESTED=true.

### 5.9 H4B4E partner chromosome specificity · approved 2026-12-17

[Coding execution ZIP](./H4B4E/H4B4E_Coding_Execution_v1.zip) · [SHA-256](./H4B4E/H4B4E_Coding_Execution_v1.zip.sha256). Input transfer snapshot `fd60d28aa21694dce680d76360cce1fd400bfdb6`. ZIP SHA-256 `a55ca240f21fe71458c718c6dcb2e66d257dfee48dca7da51759ce5e3000cec0`.

- **Completed and reviewed in §5.9.1.** Fetch only the [B](./H4B4B/H4B4B_Coding_Return_v1.zip) and [D](./H4B4D/H4B4D_Coding_Return_v1.zip) returns and checksums as scientific inputs. Retain the same 273,914 comparisons, interval bounds and cell weights.
- Primary contrast is D's jointly deleted endpoint ranking minus a general tendency ranking averaged over the 20 other autosomes, omitting the target block. Check false partners matched by valid bin counts and average the signed predictions across all 380 ordered distinct replacements. Require grouped field and chromosome-pair robustness and single-group deletions. Removing each chromosome from reference pools as well as target comparisons must preserve the primary direction for a specificity claim.
- Historical replay, synthetic exclusion, controls, decision branches, full-size synthetic execution, independent field enumeration, readback and tamper checks passed. See §5.9.1 for the return. No GPU, raw maps, XYZ, training, assignment, E/M or production changes. Return only `H4B4E_Coding_Return_v1.zip` and its SHA-256 sidecar under `transfer/H4B4E/`. P0_UNTESTED=true.

### 5.9.1 H4B4E independent acceptance · 2026-12-17

[Coding return](./H4B4E/H4B4E_Coding_Return_v1.zip) · [SHA-256](./H4B4E/H4B4E_Coding_Return_v1.zip.sha256) · [Return commit 6b53980](https://github.com/Lord-Valeska/chromocon/commit/6b5398046e57d174d86aa53d9679fe101d9ee7a2) · [Independent review](./H4B4E/H4B4E_Review_CN.md). ZIP SHA-256 `b895b0f695aa4c830ab0386acb62c20613c7a8ce3e1f96a0f4faba8fd9e9c0cb`.

- **H4B4E_COMPLETE / NOT_DEMONSTRATED.** Verified archives, prediction digests, exact matched controls, all 380 distinct and 20 shared alternative partner combinations, scores, grouped randomizations and deletion diagnostics. Server receipt reports 8.28 s CPU, no GPU or XYZ access, unchanged checkout.
- On 237,558 decisive comparisons of 273,914, cell-balanced concordance was 55.42% for the general tendency over 20 other autosomes, 53.71% for the true partner and 53.72% for matched false partners. True minus general S=−0.02969, both one-sided p=1. The general score was positive in 28/28 cells and 9/9 fields. It exceeded the true partner in 26/28 cells and 9/9 fields, including every deletion of a chromosome from both comparisons and reference pools.
- Averaging, technical visibility and general spatial exposure remain plausible. Do not infer equivalence, a nuclear radial preference, specific territory assignment or a localization gain. P0_UNTESTED=true.

### 5.10 H4B4F locus-level trans propensity and spatial position · approved 2026-12-17

[Coding execution ZIP](./H4B4F/H4B4F_Coding_Execution_v1.zip) · [SHA-256](./H4B4F/H4B4F_Coding_Execution_v1.zip.sha256). Input transfer snapshot `6b5398046e57d174d86aa53d9679fe101d9ee7a2`. ZIP SHA-256 `d8c3f372fe35c72da38b89b83a5ab853365286b4643669c9a03b9f8b98ae1a7f`.

- **Completed and reviewed in §5.10.1.** Fetch the [H4B4D return](./H4B4D/H4B4D_Coding_Return_v1.zip) and checksum. Use its frozen log means, pinned FIT, fixed QC identities and locked nuclear masks. Require the same 2,717 non-overlapping within-copy segments as H4B4C before reading FIT coordinates. No raw Hi-C, held-out XYZ, DAPI intensity, gain tables or curves.
- Compare loci by mean Euclidean distance to other chromosomes' observed FIT representatives. Exchange odd and even autosomes between Hi-C and imaging references, excluding the target chromosome on both sides. Combine folds per comparison, then average within and across cells. Test field sign flips, chromosome-wise circular shifts, deletion stability, raw counts and balancing weight controls. Separately describe FIT reference centroid distance, nuclear radius and depth in the official signed field.
- Local checks passed on the D input, C pairing digest, synthetic nuclear geometry, synthetic 6,528-row pipeline with simulated file readers, null replay and tamper rejection. Real Parquet and TIFF I/O tests are part of the server run. See §5.10.1 for the return. Return only `H4B4F_Coding_Return_v1.zip` and its SHA-256 sidecar under `transfer/H4B4F/`. P0_UNTESTED=true.

### 5.10.1 H4B4F independent acceptance · 2026-12-17

[Coding return](./H4B4F/H4B4F_Coding_Return_v1.zip) · [SHA-256](./H4B4F/H4B4F_Coding_Return_v1.zip.sha256) · [Return commit 9f74e6a](https://github.com/Lord-Valeska/chromocon/commit/9f74e6a376c1c4b005044b8af689c540b05ba7f8) · [Independent review](./H4B4F/H4B4F_Review_CN.md). ZIP SHA-256 `6ebcfd375e80e492ae61b76542eb8c53d24c1f4fe000904825e2beba443118eb`.

- **H4B4F_COMPLETE / POSITIVE_LOCUS_DISTANCE_ASSOCIATION.** Rebuilt pairings, predictions, scores, null distributions and deletions from frozen archives and derived arrays. Server receipt reports 5.19 s CPU, zero GPUs, unchanged checkout and no held-out XYZ or gain table access. Original server FIT coordinates and masks were not independently reread.
- Of 2,717 non-overlapping within-copy pairs, 2,051 contributed nonzero scores. Cell-balanced S=+0.12846 with quantization bounds and +0.14209 at voxel centers. Concordance on resolved comparisons was 58.67% and 59.54% in the two folds. Field flips p=1/512 and chromosome rotations p=1/4096. S was positive in 27/28 cells, 9/9 fields and 16/22 target chromosomes. All single deletions retained positive S. Raw S=+0.09126, close-weight subset +0.12660 and weight-only +0.02569.
- Mean distance and distance to the FIT reference centroid agreed on all 1,936 jointly resolved pairs. Mean distance and nuclear radius disagreed on only 7 of 1,927. These observations do not distinguish mechanisms. Do not sum them as independent evidence. Localization improvement remains untested. P0_UNTESTED=true.

### 5.11 H4B4G direction of frozen Step0 distance error · approved 2026-12-17

[Coding execution ZIP](./H4B4G/H4B4G_Coding_Execution_v1.zip) · [SHA-256](./H4B4G/H4B4G_Coding_Execution_v1.zip.sha256). Input transfer snapshot `9f74e6a376c1c4b005044b8af689c540b05ba7f8`. ZIP SHA-256 `a5b8d0036e58194fbc22a574a507cf2ab880206a48475aa141023ec8c542b834`.

- **Issued to Coding Agent, awaiting return.** Fetch the [H4B4D return](./H4B4D/H4B4D_Coding_Return_v1.zip) and checksum. Keep 1,288 actual Step0 curves and fixed QC identities. At all 1,137 autosomal development loci, contrast the Hi-C rank with the current mean-distance rank against same-copy FIT representatives. Exchange disjoint odd and even chromosomes between contact and geometry references. Include abstentions in the full denominators.
- Freeze references, predictions, eligibility, controls and analysis before held-out access. A separate process must rebuild the plan and check its hashes before one official Step0 evaluation. Retain fresh official files privately under `reports/production_integration/h4b4g_v1_<uuid>/` on the server. No prior outcome tables. The evaluation uses all-data QC labels and a previously used development set.
- Require positive directional score and positive paired gain over a geometry-only return to the middle rank, both field and rotation gates, coverage and robustness as specified in SPEC_CN.md. A positive result would only motivate a separate proposal. No reconstruction, physical constraint changes, P0 test or production adoption.
- Local checks passed on the D archive, synthetic decision branches, synthetic 1,288-curve and 1,137-target replay through the official evaluation function with simulated Parquet I/O, lock checks and tamper rejection. Real data execution is pending. Return only `H4B4G_Coding_Return_v1.zip` and its SHA-256 sidecar under `transfer/H4B4G/`. P0_UNTESTED=true.

## 6. Agent and hardware protocol

- ChatGPT owns scientific design, mathematical formulation, decisions and independent acceptance. Research Agent performs bounded research with self-contained context (historically no repository access or SciPy/Torch runtime); Coding Agent implements a closed specification and reports exact evidence; not open-ended scientific design. Each task requires complete execution package, including precise inputs/version, mathematical definitions, actual code or exact algorithm, parameters, tests, acceptance gates, allowed modifications, prohibitions and return format.
- GPU policy: only physical H100 4,5,6,7; never 0–3. Check actual availability and do not preempt other jobs. Single GPU prefer 7; at most three Chromocon cells concurrently, leave one GPU for GeneCoDy. Historic server 8× H100 80 GB, PyTorch 2.6.0 CUDA 12.4; recheck runtime, do not assume CuPy/cuOpt installed.
- Keep main checkout on `main`, do not switch it to the transfer branch. Preserve existing uncommitted changes. No merging transfer history into main, no force push, no cleanup before verified receipt, no blanket deletion of temporary files/pinned evidence. Formal code/contract publication on main only with separate explicit approval.

## 7. Unified transfer branch protocol

Use branch **`transfer/research-state`** for all task packages, returned results, and updates to `transfer/research_status.md`. Give each task ID its own folder under `transfer/`. Keep the task packages, returns, and checksums together in that folder. Keep this status file directly under `transfer/`. This handoff branch starts from main at `95682e82ab669b35b3ce7dcbc0f92258bb8667b1` and copies the H4AJ files from `1d3f7ad620c325a314dd8e26d412eb10976c7b88`.

Section 3.1 indexes the H3C3 results by task. All three H4AJ stages (initial run, baseline diagnostic, and resume) share [the H4AJ folder](./H4AJ/). Each ZIP has a matching `.sha256` file. The original branch name is historical. The archived files remain available at commit [`b3973db`](https://github.com/Lord-Valeska/chromocon/tree/b3973db2b72b0a0ba3abed15b7644d3197240ebd/transfer).

| Package | SHA-256 verified during transfer |
|---|---|
| [`H4AJ_Transfer.zip`](./H4AJ/H4AJ_Transfer.zip) | `fa98786678725fb87e55b23cfbcbc4785a865c34b04c0e7f8cf27f6f3840002d` |
| [`H4AJ_Return.zip`](./H4AJ/H4AJ_Return.zip) | `d0fb37b43eb22d29a8a18bc078b0c4bc4b75200a013218b3032e991b9fb7d2d7` |
| [`H4AJ_Baseline_Diagnostic_Transfer.zip`](./H4AJ/H4AJ_Baseline_Diagnostic_Transfer.zip) | `f928bc630ee2f1a5d84caad7d242d1495e1cc16a1687f9f92ad003f8c9e17ece` |
| [`H4AJ_Baseline_Diagnostic_Return.zip`](./H4AJ/H4AJ_Baseline_Diagnostic_Return.zip) | `0d8432fa7db66abea1ef551f6d3bef2105bb7412f69f19a240cc629ec3f51ea8` |
| [`H4AJ_Resume_Transfer.zip`](./H4AJ/H4AJ_Resume_Transfer.zip) | `aade648d80cf3a2db7bb7ca408524971dd3cbd25fba3f25486a42217281c312e` |
| [`H4AJ_Resume_Return.zip`](./H4AJ/H4AJ_Resume_Return.zip) | `f410c71219598de2e5474b46770222840d8269118dd7ea952e2428c40d873fb5` |

For future packages, use unique stage+version names (e.g. `transfer/<task_id>/<task_id>_Execution_v1.zip` and `transfer/<task_id>/<task_id>_Return_v1.zip`), SHA-256 sidecar, input commit and concise status. Keep each checksum beside its archive. Record returned commit SHA, exact path, hash, execution and science verdict, scope, and next decision in this state file after acceptance. Do not store raw data, credentials, private sample identifiers, or unrelated user material; repository is public. Respect GitHub file-size and data-use limits; do not assume branch privacy. For large files use an explicitly approved transfer mechanism. Use detached/separate worktree or direct ref-based transfer while the primary checkout stays on main.

## 8. Source pointers and confidence

- [Main frozen commit](https://github.com/Lord-Valeska/chromocon/commit/95682e82ab669b35b3ce7dcbc0f92258bb8667b1)
- [DAPI contract at pinned main](https://github.com/Lord-Valeska/chromocon/blob/95682e82ab669b35b3ce7dcbc0f92258bb8667b1/docs/contracts/Chromocon_Official_DAPI_Contract_v1.0.md)
- [Original H4AJ return commit (historical)](https://github.com/Lord-Valeska/chromocon/commit/1d3f7ad620c325a314dd8e26d412eb10976c7b88)
- [H4AJ result archive](https://github.com/Lord-Valeska/chromocon/blob/68730203c917f64e56076e96cee69aefdd0e67c8/transfer/H4AJ/H4AJ_Resume_Return.zip)
- [H4AJ result SHA-256 sidecar](https://github.com/Lord-Valeska/chromocon/blob/68730203c917f64e56076e96cee69aefdd0e67c8/transfer/H4AJ/H4AJ_Resume_Return.zip.sha256)

This handoff combines the DAPI contract, historical records, H3C3 result packages and the H4AJ code and frozen output audit. It does not claim a complete audit of every historical conversation, old archive, or all 1,561 latest ZIP members; no model re-run, fresh held-out evaluation, or change to scientific contracts was made. If state conflicts with a pinned official contract or actual immutable execution evidence, report the discrepancy; do not silently overwrite history. Update this document as new evidence arrives instead of relying on long chat history.
