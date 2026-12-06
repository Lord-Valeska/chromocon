# CCMP Polymer Calibration (v1 + v2)

Research package for the Chromocon CCMP initialization: calibration of the effective polymer prior, 500-kb linear density
and A/B-dependent 1-2 Mb folding, built on public IMR90 chromatin-tracing data, with a PGP1f transfer check. Status of
all parameters: `CALIBRATION_PROPOSAL_NOT_FROZEN`. No Chromocon FIT / held-out data were used.

**Read first:**
- `v2/REPORT_CCMP_polymer_calibration_v2.md`: final conclusions, the recommended default model, and its parameters.
- `REPORT_CCMP_AB_compaction_polymer_calibration_v1.md`: v1. Section 8 of the v2 report corrects three mathematical statements in v1, and v2 supersedes v1's recommendations.

## 1. Final recommendation (from v2, unchanged)

| Item | Value |
|---|---|
| Default model | **CCMP-v2-N**: neutral S/M/T Gaussian process; latent log-density field `eta` (AR(1)) scaling the centreline increments; neutral folding rate for every unit; exact hard-FIT conditioning |
| Parameters | `v2/code/ccmp_params_v2.json` (`model`, `default_variant`) |
| Reference implementation | `v2/code/ccmp_v2_model.py` (`default_model(edges)`) |
| 500-kb density (A = B = U) | κ* = 1.08 Mb/µm; 90% band [0.59, 2.26]; 95% band [0.53, 2.63] Mb/µm (noise-free prior); anchored intervals use the conditional band (`conditional_density_band`) |
| 1–2 Mb folding descriptor | log(R/L) on 2-Mb windows. IMR90 A − B difference 0.13–0.22, measured at matched contour length L |
| Optional variant | **CCMP-v2-AB**: the 500-kb A/B profile drives the folding coordinate (w_B = 0.435). It reproduces the population A/B folding statistics. It is **NO-GO as the default**: in the held-out reconstruction it gave no reproducible predictive gain |
| Risk flag | anchor clusters closer than about 250 kb destabilise hard FIT on V2: `V2_RESOLUTION_CONFLICT` (v2 report §5.2) |

## 2. Directory structure (original layout preserved)

```
REPORT_CCMP_AB_compaction_polymer_calibration_v1.md   v1 report
code/          v1 reference model: ccmp_polymer_prior.py, selftest_ccmp_prior.py, ccmp_params_v1.json
scripts/       v1 analysis scripts 01-20 + shared library lib_ccmp.py (also imported by v2)
figures/       v1 figures
results/       v1 results: compartments/*.tsv (IMR90 eigenvectors, hg19), ab/, contour/, su2020/, *.json,
               std/ (only the small Bintu/Wang arrays; large Su arrays excluded, see EXCLUDED_DERIVED_FILES.tsv),
               SHA256_inputs.txt, SHA256_deliverables.txt
v2/REPORT_CCMP_polymer_calibration_v2.md   v2 report (final)
v2/code/       ccmp_v2_model.py (unified model), test_ccmp_v2_model.py (6 tests), ccmp_params_v2.json
v2/scripts/    v2_01 ... v2_14 analysis / calibration / validation scripts
v2/results/    all v2 statistics (JSON), logs, SHA256_deliverables_v2.txt; spline/ arrays excluded (regenerable)
v2/figures/    figA-figD
data/DATA_SOURCES.tsv        every raw input: local path, exact download URL, SHA256, size, description
data/fetch_public_data.sh    downloads all raw inputs into data_raw/ and verifies SHA256
data_raw/      metadata only (Zenodo record, 4DN Nir2018 experiment/imaging-round metadata, Vutara format note)
EXCLUDED_DERIVED_FILES.tsv   large derived arrays not shipped: SHA256, size, regenerating script
requirements.txt
```

## 3. Environment

The work was done on Linux with Python 3.11 and the pinned packages in `requirements.txt`.

```bash
python3.11 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
```

**Paths.** The v2 scripts and the v1 library use the absolute root `/home/user/ab_compaction_calibration`. The v1 scripts use paths relative to the package root and must be run from it. Two ways to run the package unmodified:

```bash
mkdir -p /home/user && ln -s "$(pwd)" /home/user/ab_compaction_calibration   # run from the package root
```

or replace the root string throughout:

```bash
grep -rl /home/user/ab_compaction_calibration scripts code v2 | xargs sed -i "s#/home/user/ab_compaction_calibration#$(pwd)#g"
```

**Threads.** Set `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1` when running several scripts in parallel, especially v2_07 and v2_13. Without it BLAS oversubscription can slow them down 10-50x.

## 4. Using the model (porting into Chromocon)

```python
import sys; sys.path.insert(0, 'v2/code')
import numpy as np
from ccmp_v2_model import default_model, SplineGeometry, conditional_samples, interval_diagnostics, conditional_density_band
edges = 0.5 * np.arange(0, 485)                 # 500-kb V2 knot grid of one copy (Mb); units = knot spans
m = default_model(edges)                        # CCMP-v2-N; default_model(edges, labels, variant='AB') for the option
g_anchor = np.array([12.3, 37.9, 80.1])         # FIT genomic positions (any position, Mb), y_anchor (n,3) in um, nuclear frame
# etas, Xs = conditional_samples(m, g_anchor, y_anchor, np.random.default_rng(0))  # eta | FIT (ESS) then exact X | eta, FIT
# Xs are Greville values; V2 coefficients c = m.Ginv @ X; hierarchical z = inv(H) @ c with the project's c = H z map
```

Mapping onto CCMP:

| Model element | Location | Role in CCMP |
|---|---|---|
| `Cov(X \| eta)` | `V2Model.cov_X` | K_h before mapping. It is PSD for any eta. The territory component is scaled per nuclear axis by `lambda_a / 15.7 um^2` (see the JSON `definitions`) |
| `V2Model.conditional` | — | Implements contract §4.1(2): m_F = m + K Aᵀ S⁺ (y − A m), K_F = K − K Aᵀ S⁺ A K |
| `interval_diagnostics` | — | FIT interval classes: COMPATIBLE / LOCAL_DENSITY_ADAPTATION / FIT_STATISTICAL_ANOMALY / GEOMETRICALLY_INFEASIBLE |
| `conditional_density_band` | — | Per-unit FIT-adapted κ band (Level-2 target) |
| `folding_state_log_bf` | — | Effective folding-state Bayes factor. Never triggered at PGP1f FIT density |

Run the tests and the v1 self-test:

```bash
python v2/code/test_ccmp_v2_model.py
python code/selftest_ccmp_prior.py
```

## 5. Reproduction (all commands from the package root, after section 3)

**Step 1: download the raw inputs.** About 2.2 GB, all public. Hosts used: 4dn-open-data-public S3, zenodo.org, ftp.ebi.ac.uk, s3.us-east-1.wasabisys.com.

```bash
bash data/fetch_public_data.sh
```

Preprocessing is done by the scripts below; there are no manual steps. The only transformations are:
- unit conversion nm → µm;
- per-copy arrays `X[trace, locus, xyz]` (`02*`);
- hg38 → hg19 point liftover with the Ensembl chain (in `lib_ccmp.Chain`);
- locus-level outlier filter `lib_ccmp.clean_traces`.

**Step 2: v1.** Run in order; outputs go to `results/`.

```bash
python scripts/01_imr90_compartments.py data_raw/annotation/gencode.v44lift37.basic.annotation.gtf.gz results/compartments 500000,250000,100000   # remote Hi-C; optional, TSVs shipped
python scripts/02_standardize_traces.py data_raw results/std
python scripts/02b_standardize_su_zenodo.py data_raw/su2020_zenodo results/std
for s in 03a_quick_msd 03b_robust_compare 04_bintu_spline_contour 05_su_mixture_largescale 07_msd_ab_all 08_spline_units_ab 10_noise_and_fiber 12_bond_correlations 13_cross_dataset_region; do python scripts/$s.py; done
python scripts/09b_fit_state_model.py 100       # final v1 GP fit (ell_T = 100 Mb); 09_fit_gp_model.py = superseded first fit
python scripts/11_validate_conditional.py; python scripts/14_gp_spline_simulation.py 1.0 1.0 neutral; python scripts/14_gp_spline_simulation.py 1.05 0.80 warp_recommended
python scripts/15_mixed_interval_test.py; python scripts/16_fit_warp_allpairs.py; python scripts/17_fit_final_model.py; python scripts/18_chord_exceedance.py
python scripts/19_build_params.py; python scripts/20_figures.py
```

Notes on step 2:
- `06_ab_pair_stats.py` is an early variant that was superseded by `07`.
- `08_spline_units_ab.py` takes an optional comma-separated list of dataset names to skip.

**Step 3: v2.** Outputs go to `v2/results/` and `v2/figures/`.

```bash
for d in chr2_250kb chr2p_rep chr21_50kb; do python v2/scripts/v2_01_extract_v2spline.py $d; done   # chr21_50kb also runs the G1 cell-cycle set
python v2/scripts/v2_02_density_analysis.py      # Task 1
python v2/scripts/v2_03_folding_analysis.py      # Task 2
python v2/scripts/v2_05_calibrate.py             # Task 4 calibration (uses v2_04_forward.py); about 25 min
python v2/scripts/v2_04_forward.py              # optional: forward-model baselines (forward_baselines_chr2.json); v2_05 imports it
python v2/scripts/v2_06_nir_pgp1f.py             # PGP1f transfer check (Nir 2018)
python v2/scripts/v2_09_forward_validation.py    # out-of-sample distribution fidelity
python v2/scripts/v2_10_prior_stats.py; python v2/scripts/v2_10b_prior_stats_neutral.py   # v2_10b = v2_10 with all units 'U'
python v2/scripts/v2_08_fit_adaptation.py        # Task 3
for spec in "su2020_IMR90_chr21_50kb 120" "su2020_IMR90_chr21_50kb_cellcycle 120" "su2020_IMR90_chr2p_rep 80"; do python v2/scripts/v2_07_reconstruction.py $spec; done   # Task 5
python v2/scripts/v2_13_anomaly_eval.py; python v2/scripts/v2_14_close_anchor_risk.py
python v2/scripts/v2_11_figures.py; python v2/scripts/v2_12_fig_recon.py
python v2/code/test_ccmp_v2_model.py
```

**Note on `v2/code/ccmp_params_v2.json`.** This file is a shipped deliverable, not the output of one script.
- It was assembled interactively from `v2/results/calibration_chr2.json`, the fitted Task-4 parameters (`mu`, `sigma_e`, `phi`, `sigma_a`, `w_B`, S/M components).
- The territory amplitude was set to 0.5 × v1, from `territory_check.json`.
- `delta_B` was then computed analytically from δ_B = −½·log(v(w_B)/v(1)) (v2 report §4.1).
- The target and validation blocks were added from `prior_stats_v2*.json`, `task1/2/3/5_*.json`, `forward_validation.json` and `nir_pgp1f_robustness.json`.

When re-running, compare against these sources rather than overwriting the JSON. The v1 parameter file `code/ccmp_params_v1.json` is written by `scripts/19_build_params.py`.

`results/contour/gp_spline_sim.json` is from an early run of `14` without arguments. It is kept for reference only; `19` reads the `_neutral` and `_warp_recommended` files.

Random seeds are fixed in every script. Expected outputs and their hashes:
- shipped result files: `v2/results/SHA256_deliverables_v2.txt` and `results/SHA256_deliverables.txt`;
- regenerated large arrays: `EXCLUDED_DERIVED_FILES.tsv`. The SHA256 of regenerated `.npz` files can differ because of zip timestamps; compare their contents instead.

## 6. Data provenance (details: `data/DATA_SOURCES.tsv`)

**Tracing data (IMR90):**
- Su et al. 2020 (Zenodo 10.5281/zenodo.3928890): chr2, chr2p replicate, chr21, chr21 cell-cycle.
- Su et al. 2020 genome-scale DNA-MERFISH (4DN processed files 4DNFIGJT3AN3, 4DNFIXMERLJQ, 4DNFIZ4TAGXZ).
- Bintu et al. 2018 (4DN files 4DNFI11HTWVQ, 4DNFII2E9PV7, 4DNFI9I9Z8FP, 4DNFIORVNYGB).
- Wang et al. 2016 (4DN files for chr20, chr21, chr22, Xa, Xi).

**Hi-C:** IMR90 compartments from Rao et al. 2014 `combined.hic`, read remotely.

**PGP1f transfer check:** Nir et al. 2018 OligoSTORM (4DN 4DNESQN4JCAS). The `time-point` column equals the imaging round; rounds 0-8 are segments CS1-CS9. The mapping is in `data_raw/nir2018_4dn/`.

**Annotation:** Ensembl GRCh38→GRCh37 chain; GENCODE v44 lift37.
