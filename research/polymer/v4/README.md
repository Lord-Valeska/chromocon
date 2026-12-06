# CCMP-v4 — bounded multiscale polymer covariance (targeted repair of the CCMP-v2 long-range diffusion)

This round replaces only the CCMP-v2 random increment scaling X = x₀ + C D_s ΔX0, which makes the MSD grow linearly and without bound. It uses an η-dependent time change of the S and M kernels; the T kernel stays in genomic coordinates.

- The Position–Contrast conditioning and H¹ lifting of v3 are reused unchanged.
- The v2 parameters stay the frozen candidate. The v4 parameters are a research candidate only (`code/ccmp_params_v4_candidate.json`).
- No Chromocon code, FIT or held-out XYZ data were used. No reconstruction or EM was run.

- **Main report:** `final_report.md`. It contains all verdicts; its numbers are generated into `results/report_tables.md`.
- **Derivations:** `MATH_derivations.md`. It covers the legacy diffusion, PSD and variogram bound, translation/anisotropy consistency, the η → warp mapping and the A/B tension.
- **Configuration:** `config_v4.json`.

## Layout

```
v4/
  final_report.md                 report (assembled by scripts/v4_12_assemble_report.py)
  final_report_narrative.md       hand-written part (verdicts, interpretation)
  MATH_derivations.md             derivations
  config_v4.json                  research configuration (data roles, budgets, protocols)
  EXCLUDED_DERIVED_FILES.tsv      large checkpoint files not shipped (SHA256 + regenerating command)
  SHA256_v4.txt                   hashes of every shipped v4 file
  code/ccmp_v4_bounded.py         library: EtaPrior, BoundedModel (cov_X, K_parts, variogram_bound, sampling), LegacyModel
                                  (CCMP-v2 wrapper), BoundedLociGenerator (forward model), CoarseK / LinearConstraintK / SchemeK
                                  (hard FIT, Position-Contrast + v3 lifting, Matheron, ESS), diagnostics (rhat, ess_bulk, ess_tail,
                                  mcse_quantile)
  code/test_ccmp_v4_bounded.py    5 unit tests (PSD + bound under adversarial eta, log-likelihood == brute-force MVN, Matheron moments,
                                  legacy wrapper == CCMP-v2, lifting interface FIT residual)
  code/v4_forward.py              forward measurement model + statistics shared by the scripts (v2 measurement model and V2 spline)
  code/ccmp_params_v4_candidate.json   candidate parameters (does not overwrite v2)
  scripts/v4_01_mapping.py        increment-variance elasticities, naive vs exact eta -> warp response
  scripts/v4_02_mapping_refine.py (kappa_S, kappa_M) grid on the exact spline response; A/B compensation tension
  scripts/v4_03_calibrate.py      minimal recalibration on chr2 (3 stages)
  scripts/v4_04_prior_stats.py    Task A: prior statistics, 8 models x 4 data sets (forward model, 200 chains)
  scripts/v4_05_long_chain.py     Task B: 20-250 Mb chains, adversarial eta, legacy growth, genome-scale shapes
  scripts/v4_06_chr2_exact.py     Task A/B: exact expectations at the real 242-Mb chr2 loci, territory sensitivity
  scripts/v4_07_conditional.py    Task C: conditional generation (7 configurations)
  scripts/v4_08_ess.py            Task D: multi-chain ESS audit
  scripts/v4_09_heldout.py        Task D: held-out XYZ prediction (old vs new), checkpointed
  scripts/run_v4_09.sh            runner for every held-out run (formal budget, Bintu isoz attribution, budget check)
  scripts/v4_10_tables.py         results/report_tables.md
  scripts/v4_11_figures.py        figures/F1-F6
  scripts/v4_12_assemble_report.py final_report.md
  results/                        JSON results and logs
  figures/                        PNG figures
```

## Reproduction

Use the Python 3.11 environment of the v1/v2 package (`../requirements.txt`). Inputs:

- `results/std/*.npz` (v1 `scripts/02*`);
- `v2/results/spline/*.npz` (`v2/scripts/v2_01`);
- `results/su2020/su_mixture_largescale.json` (v1).

Run from the package root, which corresponds to `/home/user/ab_compaction_calibration`; the scripts use that absolute path as `ROOT`, so a symlink works. Seeds are fixed in every script.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
```

```bash
python -I v4/code/test_ccmp_v4_bounded.py
```

```bash
python -I v4/scripts/v4_01_mapping.py && python -I v4/scripts/v4_02_mapping_refine.py && python -I v4/scripts/v4_03_calibrate.py
```

```bash
for d in su2020_IMR90_chr2_250kb su2020_IMR90_chr2p_rep su2020_IMR90_chr21_50kb su2020_IMR90_chr21_50kb_cellcycle; do python -I v4/scripts/v4_04_prior_stats.py $d 200; done
```

```bash
python -I v4/scripts/v4_05_long_chain.py && python -I v4/scripts/v4_06_chr2_exact.py
```

```bash
python -I v4/scripts/v4_07_conditional.py 12 && python -I v4/scripts/v4_08_ess.py
```

```bash
./v4/scripts/run_v4_09.sh
```

```bash
python -I v4/scripts/v4_10_tables.py && python -I v4/scripts/v4_11_figures.py && python -I v4/scripts/v4_12_assemble_report.py
```

The held-out loci for each (data set, trace) are fixed by `v4_09_heldout.anchors()`, which consumes the anchor random-number generator over a canonical per-family list of configurations (`ANCHOR_SEQ`). The environment variable `V4_CFGS` only restricts which configurations a run scores. Every run on the same trace therefore uses identical held-out loci; T13 asserts this.

Runner order (≈ 7 h on 4 cores):
- Bintu A/D;
- Bintu A/D_isoz (attribution check: every z factor = zf);
- chr21 A/D (100 traces);
- G1 A/D (60);
- chr2p A/D (40);
- chr2p A/D_isoz (attribution check);
- chr21 B/E (50; a nested subset of the chr21 traces);
- the budget check (first 16 chr21 traces, 3 configurations, 4 × (600 + 600)).

The checkpoints (`results/*_ckpt.jsonl`) are not shipped; their hashes are in `EXCLUDED_DERIVED_FILES.tsv`, and the summary JSON of every run is shipped.
