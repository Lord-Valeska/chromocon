#!/bin/bash
# Task D held-out runs.  Formal budget: 4 chains x (200 burn + 200 kept, thin 2); OMP_NUM_THREADS=1, 4 worker processes.
# Held-out loci come from v4_09_heldout.anchors() (canonical per-family config sequence), so they are identical in every run
# on the same (data set, trace); V4_CFGS only restricts which configs a run scores.
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
S=v4/scripts/v4_09_heldout.py; L=v4/results
python -I $S bintu2018_IMR90_chr21_28-30Mb 150 A_legacy_N,D_bounded_N 4 200 200 2 > $L/v4_09_bintu.log 2>&1
# attribution check (Bintu z/xy ~ 1): z amplitude factors all = zf
V4_TAG=_isoz python -I $S bintu2018_IMR90_chr21_28-30Mb 150 A_legacy_N,D_bounded_N_isoz 4 200 200 2 > $L/v4_09_bintu_isoz.log 2>&1
python -I $S su2020_IMR90_chr21_50kb 100 A_legacy_N,D_bounded_N 4 200 200 2 > $L/v4_09_chr21_AD.log 2>&1
python -I $S su2020_IMR90_chr21_50kb_cellcycle 60 A_legacy_N,D_bounded_N 4 200 200 2 > $L/v4_09_G1_AD.log 2>&1
python -I $S su2020_IMR90_chr2p_rep 40 A_legacy_N,D_bounded_N 4 200 200 2 > $L/v4_09_chr2p_AD.log 2>&1
# attribution check (chr2p replicate z/xy ~ 0.8-0.9 at 0.25-1 Mb): z amplitude factors all = zf
V4_TAG=_isoz python -I $S su2020_IMR90_chr2p_rep 40 A_legacy_N,D_bounded_N_isoz 4 200 200 2 > $L/v4_09_chr2p_isoz.log 2>&1
python -I $S su2020_IMR90_chr21_50kb 50 B_legacy_AB,E_bounded_AB 4 200 200 2 > $L/v4_09_chr21_BE.log 2>&1
# budget-stability check: first 16 chr21 traces (nested subset), same held-out loci, 3x longer chains
V4_CFGS=orig_r0.2,orig_r1,dense_k2_50kb V4_TAG=_long python -I $S su2020_IMR90_chr21_50kb 16 A_legacy_N,D_bounded_N 4 600 600 2 > $L/v4_09_chr21_long.log 2>&1
