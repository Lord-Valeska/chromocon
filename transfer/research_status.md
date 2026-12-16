# Chromocon — RESEARCH_STATE

**Last updated:** 2026-12-16 | **Scope:** post-DAPI research handoff, not a new official scientific contract.

**Read first:** This file is the entry point for a new ChatGPT conversation or agent handoff. Read this file, then the specific pinned contracts or result members required for the current question. Do not load all historical chats, ZIPs, or source trees by default. Scientific changes and production adoption require user approval. Distinguish agent execution status, scientific verdict, and official release status.

## 1. Current state in one minute

- Repository: `Lord-Valeska/chromocon`; default branch `main`; verified remote main HEAD `95682e82ab669b35b3ce7dcbc0f92258bb8667b1` (DAPI official baseline publication). CCMP predecessor `ed2e6cde56d2db9234a409fbe3e6a2b6f09074e6`.
- CCMP is frozen; DAPI observation model is locked but not validated as a reconstruction improvement. DAPI remains mandatory. H-stage research does not change either official release.
- Latest experiment: **H4AJ Resume**, return commit `1d3f7ad620c325a314dd8e26d412eb10976c7b88` on the original `transfer/h4aj-20261215` branch. `H4AJ_PARTIAL`, `science_status=NOT_DEMONSTRATED`, `official_parity=PASS`, `production_adoption=false`, `P0_UNTESTED=true`, `oracle=false`, `development_validation=true`.
- All 28 cells passed baseline preflight; previous 10-cell prefix recertified, remaining 18 processed, 87 transactions accepted and frozen before evaluation. Official autosomal held-out evaluation has 1,137 loci. H4AJ did not improve spatial reconstruction: Z-aware mean 1.7260433818 → 1.7263883958 μm (gain −0.0003450141 μm). Euclidean mean 1.7802481051 → 1.7805200206 μm.
- **Next work:** independently audit H4AJ's frozen transactions, search coverage, population discrimination and feature lock; identify why effective changes at held-out loci were so rare. Do not treat H4AJ as adopted, re-run the already resolved P-cap incident, relax physical caps, or tune against held-out truth. No new algorithm or next numbered execution round is authorized by this handoff alone.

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
| H3C3C2B (Dec 14) | `INPUT_BLOCKED` / `FROZEN_CENSUS_MISSING`: census.csv and 52 shards had been cleaned; contract prohibited reconstruction. | Never delete a pinned dependency or rebuild it without authorization. |
| H4A/H4AJ (Dec 15) | User chose coarse Hi-C genomic attribution followed by DAPI detail refinement and joint final transaction; comprehensive multiscale information mandatory. | Move away from contact-frequency-only search. H4AJ is one joint method, not independently optimizing and summing two unrelated endpoints. |
| H4AJ first execution (Dec 15–16) | `H4AJ_BLOCKED`, first 10 cells completed, 52 candidates / 33 commits reported in prior handoff; stopped at fov016/cell008 baseline P cap. No compare, no held-out XYZ read at that point. | Preserve prefix states and original gates. |
| H4AJ baseline diagnostic | Prior handoff: floating upper excess +3.33e−19, exact rational margin −3.76247e−19; no cap relaxation. | Use exact certificate at disputed boundary, not an increased tolerance. |
| H4AJ Resume (latest) | `ALL_28_BASELINES_AND_10_PREFIX_PASS`, exact P tolerance=0, `PREFIX_10_RECERTIFIED_AND_POPULATION_RESTORED`; population replay errors <9e−16; `H4AJ_FROZEN 87`; final evaluation executed. | Numerical blocker resolved. Latest scientific outcome is not demonstrated, not an incomplete-cohort error. |

H2/H3 rows above summarize historical chat evidence; intermediate H3/H4 contracts and all prior return packages were not exhaustively re-audited. The latest H4AJ status supersedes the earlier chat's pending-resume state. Do not infer unrecorded stage outcomes.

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

## 5. Research continuation — recommended, not yet authorized as an execution package

Start with a read-only evidence audit, not a new search or hyperparameter sweep. Retrieve `H4AJ_Resume_Return.zip` and `H4AJ_Resume_Transfer.zip` from `transfer/H4AJ/` or from `transfer/` at pinned commit `b3973db2b72b0a0ba3abed15b7644d3197240ebd`. Selectively inspect `search_summary.json`, `feature_lock.json`, `cell_status.jsonl`, `seeds.jsonl`, `proposals.jsonl`, `transactions.jsonl`, `commits.jsonl`, `archive.json`, plus `MATHEMATICS_CN.md`, `EXECUTION_CN.md`, `directed.py`, `propose.py`, `reconstruct.py`, `compare.py` and tests. Use exact paths from ZIP index; avoid reading all NPZs and per-proposal logs initially.

Questions to answer without choosing parameters using held-out XYZ:

1. Proposal opportunity: gap/arc coverage, candidate support and actual displacement relative to available degrees of freedom; distinguish lack of opportunities, failed proposals, and accepted but negligible moves.
2. Constraint bottleneck: separate hard FIT, length, nucleus, N/P/L/F, and DAPI final-gate rejections; inspect numerical margins and reason codes without changing thresholds. Do not equate a binding cap with an unjustified cap.
3. Multi-scale Hi-C signal: verify exactly how each structural feature enters candidate generation and discrimination, the scale and support of conditional block-level JS and population aggregation, and whether the objective is sensitive to meaningful genomic relocation rather than only tiny perturbations. Audit annotation provenance and confounds. Do not claim a feature is used merely because its file exists.
4. Joint transaction: inspect coarse attribution versus DAPI refinement, objective changes, rollback/rejection logic and final transaction criteria; test the hypothesis that DAPI refinement undoes coarse relocation using proposal/transaction records (not held-out-guided tuning).
5. Evaluation: independently reconcile frozen candidates, 87 accepted transactions and official 1,137-locus evaluation; quantify available search coverage and compare against predeclared gates. Held-out scores above are retrospective reporting only. No new tuning or candidate selection against these data.

Deliver a closed scientific diagnosis and a proposed next design with mathematical definitions and validation protocol. User approves before a new implementation or scientifically substantive change. If an input is absent, report exact missing evidence and stop rather than improvising a replacement. Do not declare production-ready or launch E/M.

## 6. Agent and hardware protocol

- ChatGPT owns scientific design, mathematical formulation, decisions and independent acceptance. Research Agent performs bounded research with self-contained context (historically no repository access or SciPy/Torch runtime); Coding Agent implements a closed specification and reports exact evidence; not open-ended scientific design. Each task requires complete execution package, including precise inputs/version, mathematical definitions, actual code or exact algorithm, parameters, tests, acceptance gates, allowed modifications, prohibitions and return format.
- GPU policy: only physical H100 4,5,6,7; never 0–3. Check actual availability and do not preempt other jobs. Single GPU prefer 7; at most three Chromocon cells concurrently, leave one GPU for GeneCoDy. Historic server 8× H100 80 GB, PyTorch 2.6.0 CUDA 12.4; recheck runtime, do not assume CuPy/cuOpt installed.
- Keep main checkout on `main`, do not switch it to the transfer branch. Preserve existing uncommitted changes. No merging transfer history into main, no force push, no cleanup before verified receipt, no blanket deletion of temporary files/pinned evidence. Formal code/contract publication on main only with separate explicit approval.

## 7. Unified transfer branch protocol

Use branch **`transfer/research-state`** for all task packages, returned results, and updates to `transfer/research_status.md`. Give each task ID its own folder under `transfer/`. Keep the task packages, returns, and checksums together in that folder. Keep this status file directly under `transfer/`. This handoff branch starts from main at `95682e82ab669b35b3ce7dcbc0f92258bb8667b1` and copies the H4AJ files from `1d3f7ad620c325a314dd8e26d412eb10976c7b88`.

All three H4AJ stages (initial run, baseline diagnostic, and resume) share [the H4AJ folder](./H4AJ/). Each ZIP has a matching `.sha256` file. The original branch name is historical. The archived files remain available at commit [`b3973db`](https://github.com/Lord-Valeska/chromocon/tree/b3973db2b72b0a0ba3abed15b7644d3197240ebd/transfer).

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
- [Latest result archive](https://github.com/Lord-Valeska/chromocon/blob/b3973db2b72b0a0ba3abed15b7644d3197240ebd/transfer/H4AJ_Resume_Return.zip)
- [Latest result SHA-256 sidecar](https://github.com/Lord-Valeska/chromocon/blob/b3973db2b72b0a0ba3abed15b7644d3197240ebd/transfer/H4AJ_Resume_Return.zip.sha256)

This handoff combines targeted post-DAPI conversation/file retrieval, direct reading of main DAPI contract, GitHub ref/commit/diff inventory, and selective decompression of latest ZIP's text receipts and verdict. It does not claim a complete audit of every historical conversation, old archive, or all 1,561 latest ZIP members; no model re-run, fresh held-out evaluation, or change to scientific contracts was made. If state conflicts with a pinned official contract or actual immutable execution evidence, report the discrepancy; do not silently overwrite history. Update this document as new evidence arrives instead of relying on long chat history.
