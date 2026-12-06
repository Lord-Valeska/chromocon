# Chromocon — active maintenance index

2026-12-06. This index is not a scientific contract and grants no run authorization.

- `CCMP_V4_N_PROTECTED_MULTILEVEL_SLP` — accepted initialization of 28 PGP1 cells, 1288 full-domain cubic B-spline curves, 21 certified Vlocal spaces. `STEP0=YES`; `INITIALIZATION_RUN_AUTHORIZATION=CLOSED`.
- `P0_UNTESTED`; `HIERARCHICAL_Q_QB_EM_COMPATIBILITY=BLOCKED`; `EM_AUTHORIZATION=NO`. No current EM implementation or Pre-EM compatibility claim.
- History asset cleanup passed: `POST_CCMP_CLEANUP_PASS 28 1288 648244 45`. Fixed-QC evaluation regression reproduced all three official output files byte for byte. Historical experiments, intermediate trajectories and the external chromocon_history tree were removed. Historical Step0 manifests remain unchanged.

## Normative scope

The three active contracts are in `docs/contracts/`: Dataset, Initialization and Evaluation v1.0. See `registry.json` for actual file hashes and status. `docs/Chromocon_Scientific_Design_v2.0_CN.md` is the approved historical research baseline for goals and restrictions, not a validated new EM model. Its older initialization, labels, evaluation formulas and historical numbers do not override the current contracts. The legacy Pre-EM and Model Implementation Verification contracts are retained byte-identically solely because they are in the validated CCMP release's `fixed_hashes`. They describe superseded objectives/entrypoints; they confer no current execution authorization. Their missing historical scripts are intentional. No new EM mathematical contract is adopted by this maintenance operation. General safeguards: single common objective, data isolation, numerical gates and atomic rollback, no held-out-driven fitting, no sequential Hi-C calibration/freeze from unfinished curves. New research must explicitly establish its own model, objective, owners, observation/coordinate and loading interfaces, evaluation and acceptance gates before implementation.

## Frozen data and coordinates

- `task1_iterative_detour_resplit_v1`, 7704 clean IGS, 6528 FIT, 1176 held-out; 760 QC-excluded. `reports/task1/r5i_new_homolog_filter_step0/data/fit_xyz.parquet` (6c2cae6872325f70a73c3c817e7807ed51901f36777e3da798afaee890a18259). `heldout_xyz.parquet` in the same directory is evaluator-only after lock (94422e66cbf6f3e3917198203be760f63965bde23742e8d9918a06c8c71b6312).
- `data/PGP1_Fibroblast/idr0101/official_clean_qc_homolog_labels.parquet` and `official_paired_manifest_28cells.csv` in that directory. Upstream QC used all valid coordinates prior to split; labels are not parental phase measurements. Do not reassign/delete FIT or infer labels from held-out. This is development validation, not a blind test.
- Raw `M_obs`, computed `M_N`, and `D_obs` are distinct. Physical TIFF axes z,row,col, x→row, y→col, XY=221.87/2048 µm, Z=0.3 µm; 1-based center convention per current Initialization Contract §2. Do not use old display spacing or old registration helpers as an EM coordinate interface. Keep raw IGS, DAPI, mask, Hi-C and data audit evidence. DAPI intensity and matched bulk Hi-C are for later joint modeling, not CCMP optimization.

## Only current production entrypoints (execution remains CLOSED)

- `scripts/chromocon_generate.py`, `scripts/chromocon_initialize.py`, `scripts/chromocon_publish_step0.py`: no new production run, generation or publication without explicit new research authorization.
- `scripts/chromocon_evaluate.py --step0 --output reports/production_integration/<new-directory>`: the sole fixed-QC evaluation entrance. Read held-out only in this independent process after pre-eval lock. Do not overwrite formal outputs. `--output` pending-state mode is not authorized now.
- Registry `states/step0/registry.csv` SHA256 `b64f33a4f034458d6fa0fec68c9781b6a86fed9c38a24d04502f48edfb40bd92`. Read actual knots/coefficients plus Vlocal P/U/C/base knots through registered paths and hash checks. Do not scan historical checkpoints or reinterpret these curves as a posterior.
- `configs/ccmp_dependency_lock.json` (59 entries, SHA256 `7a410a9c4d94d14c75b64f13667d95eb292a777e05a92009e83d8b0fe564f343`), `ccmp_toolchain_lock.json`, `ccmp_production.json` (`release_state=CLOSED`, empty authorized_cells, em=false, bulk=false, new_ess=false). All exact locked bytes remain unchanged, including old-named mathematical helpers. The production contract §9 maps current formulas to source. No fallback or dynamic historical imports.
- `research/polymer/v4/code/ccmp_params_v4_candidate.json`; `research/polymer/fixed_space_certificate/evidence/states/`; `states/r6h/{valid_assets.csv,asset_hashes.csv}`; `states/ccmp_generation/` and frozen generation plan/asset locks. Retain all formal inputs and banks, not disposable caches. Existing accepted assets need no re-generation. Keep source freeze provenance; do not re-sign old manifests.

## Official evaluation baseline

`reports/production_integration/step0_fixed_qc_evaluation/` (unique formal Step0 evaluation). `fixed_qc_homolog_v1`, 1137 autosomal and 39 chrX held-out points, 0 chrY. Cell-balanced autosomal Z-aware 1.726043381792639 µm, Euclidean 1.780248105135978 µm. No mixture NLL, no FIT remapping, no comparison against legacy 718-point denominator. Original pre_eval_lock, summary and heldout_rows are immutable. P0_UNTESTED. Subsequent development comparisons must use identical eligibility and paired row IDs, after freeze; do not use these scores to select candidates inside an experiment.

## Code / maintenance boundary

`model/ccmp/` plus the release-locked source closure is the only validated production model. Reusable standalone geometry, Gaussian, IGS/QC, DAPI and Hi-C helpers retained in `model/` are candidates for independent review, not an approved EM stack. Historical optional imports in locked modules are not permission to invoke old demo/train functions. `analysis/` and `visualization/` are observation diagnostics; older coordinate conventions in them are not authoritative. `tests/test_ccmp_production*.py` are the production numerical gate; `tests/test_hierarchical_multiscale.py`, `tests/test_reference_physics.py`, `tests/test_r4_v12_js_depth.py` are supplemental synthetic mathematical checks, not evidence of EM compatibility. Do not run preserved historical report scripts. All report/research paths not explicitly registered as inputs are evidence only.

`provenance/ccmp/` retains the 45 content-addressed historical contracts, locks and configs and the maintenance record. No dependency on deleted external history. Do not change formal manifests, geometry, generation banks, active contracts or release locks during maintenance. No old EM engine, no new design until the researcher approves it. Read AGENTS.md for execution policy.
