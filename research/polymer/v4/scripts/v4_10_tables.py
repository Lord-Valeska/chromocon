"""Markdown tables for the CCMP-v4 report, generated from v4/results/*.json."""
import os, json
import numpy as np
ROOT = '/home/user/ab_compaction_calibration'
R = f'{ROOT}/v4/results'
out = []
def P(s=''):
    out.append(s)


def f(v, d=3):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return 'NA'
    return f'{v:.{d}f}'


def J(name):
    p = f'{R}/{name}'
    return json.load(open(p)) if os.path.exists(p) else None


# -------------------------------------------------------------- mapping
M1, M2 = J('v4_01_mapping.json'), J('v4_02_mapping_refine.json')
if M1:
    iv = M1['increment_variance_0.5Mb']
    P('### T1  Increment variance at the 500-kb Greville spacing (per axis, a = 1, U meso coordinate)')
    P('| component | V(0.5 Mb) | fraction of saturation 2c | elasticity d log V / d log a |')
    P('|---|---|---|---|')
    for k, v in iv['components'].items():
        P(f"| {k} | {v['V_at_a1']:.4f} | {v['frac_of_saturation']:.4f} | {v['elasticity_at_a1']:.3f} |")
    P(f"Total {iv['total']:.4f}; elasticity of the total for a common warp {iv['elasticity_total_common_warp']:.3f} -> kappa for unit density slope {iv['kappa_common_for_density_slope1']:.2f}; "
      f"naive small-distance mapping kappa = 2/alpha (S {iv['kappa_naive']['S']:.2f}, M {iv['kappa_naive']['M']:.2f}) -> variance-based density slope {iv['density_slope_naive']:.2f}.")
    P()
    P('### T2  Exact V2-spline response to a homogeneous log-density deviation zeta (Monte Carlo, 200-300 chains)')
    P('| mapping | kappa_S | kappa_M | density slope d log L / d zeta | max |log L(z)-log L(0)-z| | folding coupling d log(R/L)_W4 / d zeta |')
    P('|---|---|---|---|---|---|')
    for nm in ['naive_2_over_alpha', 'common_kappa_variance_slope', 'kS=0.0|kM=3.5', 'kS=2.0|kM=3.0', 'kS=3.0|kM=2.5']:
        r = M1['response'][nm]
        P(f"| {nm} | {r['kappa_S']:.2f} | {r['kappa_M']:.2f} | {r['density_slope']:.3f} | {r['max_dev_from_identity']:.3f} | {r['dlogRL_dzeta']:.3f} |")
    if M2:
        b = M2['best']
        P(f"| **selected (fine grid)** | {b['kappa_S']:.2f} | {b['kappa_M']:.2f} | {b['density_slope']:.3f} | {b['max_dev']:.3f} | {b['dlogRL_dzeta']:.3f} |")
    P('| legacy v2 (amplitude scaling, exact) | - | - | 1.000 | 0.000 | ' + f"{M1['response']['legacy_v2']['dlogRL_dzeta']:.3f} |")
    P()
    if M2:
        ab = M2['AB']
        P('### T3  A/B compensation in the time-change family (homogeneous A vs B regions, Greville level)')
        P('| model | B offset | log L_B - log L_A (density) | log(R/L)_A - log(R/L)_B (W4 folding) |')
        P('|---|---|---|---|')
        P(f"| legacy v2-AB | 0.233 | {ab['legacy_v2']['logL_B_minus_A']:+.3f} | {ab['legacy_v2']['logRL_A_minus_B']:.3f} |")
        P(f"| bounded AB, uncompensated | 0 | {ab['bounded_uncompensated']['logL_B_minus_A']:+.3f} | {ab['bounded_uncompensated']['logRL_A_minus_B']:.3f} |")
        c = ab['bounded_compensated']
        P(f"| bounded AB, compensated through the warp | {c['delta_B_prime']:.3f} | {c['logL_B_minus_A']:+.3f} | {c['logRL_A_minus_B']:.3f} (effective M rate B/A {c['effective_M_rate_B_over_A']:.3f}) |")
        P()

# -------------------------------------------------------------- calibration
C = J('v4_03_calibration_chr2.json')
if C:
    p = C['params']
    P('### T4  Candidate parameters (fitted on chr2 = training set only)')
    P('| parameter | CCMP-v2 | CCMP-v4 candidate | status |')
    P('|---|---|---|---|')
    import sys
    sys.path.insert(0, f'{ROOT}/v4/code')
    import v4_forward as F
    P2 = F.P2
    P(f"| S (c, l, alpha) | {tuple(np.round(P2['S'], 4))} | {tuple(np.round(p['S'], 4))} | amplitude x gamma2 (fitted) |")
    P(f"| M (c, l, alpha) | {tuple(np.round(P2['M'], 4))} | {tuple(np.round(p['M'], 4))} | amplitude x gamma2 (fitted) |")
    P(f"| T (c, l, alpha) | {tuple(np.round(P2['T'], 4))} | {tuple(np.round(p['T'], 4))} | c_T refitted (xy MSD 20-80 Mb) |")
    P(f"| w_B, pA (w_U) | {P2['w_B']:.4f}, {P2['pA_unresolved']} | same ({p['wM']['U']:.4f}) | fixed |")
    P(f"| kappa_S, kappa_M | - | {p['kappa_S']}, {p['kappa_M']} | derived (exact spline response) |")
    P(f"| sigma_e, phi, sigma_a | {P2['sigma_e']:.4f}, {P2['phi']:.4f}, {P2['sigma_a']} | {p['sigma_e']:.4f}, {p['phi']:.4f}, {p['sigma_a']} | sigma_e refitted |")
    P(f"| mu, delta_B | {P2['mu']:.4f}, {P2['delta_B']:.4f} | eta0 = 0, delta = 0 (level absorbed in gamma2) | - |")
    P(f"| z anisotropy (S, M, T) chr2 frame | (zf, zf, zf) | (zf, {p['lambda_M_z']:.3f}, {p['lambda_T_z']:.3f}) | fitted on z MSD (z only) |")
    P()
    P('### T5  Calibration fit on chr2 (forward model, 200 chains)')
    P('| target | data | v4 candidate |')
    P('|---|---|---|')
    for k, *_ in C['targets_stage1'] + C['targets_stage2'] + C['targets_stage3']:
        P(f"| {k} | {C['empirical'][k]:.4f} | {C['model'][k]:.4f} |")
    P()

# -------------------------------------------------------------- Task A
order = ['A_legacy_N', 'B_legacy_AB', 'C_legacy_N_fixed', 'C_legacy_AB_fixed', 'D_bounded_N', 'D_bounded_N_fixed', 'E_bounded_AB', 'E_comp_bounded_AB']
short = {'A_legacy_N': 'A', 'B_legacy_AB': 'B', 'C_legacy_N_fixed': 'C_N', 'C_legacy_AB_fixed': 'C_AB', 'D_bounded_N': 'D', 'D_bounded_N_fixed': 'D_fix',
         'E_bounded_AB': 'E', 'E_comp_bounded_AB': 'E_comp', 'D_bounded_N_isoz': 'D_isoz'}
keys = [('rho_median', 3), ('rho_sdlog', 3), ('rho_q05', 3), ('rho_q95', 3), ('rho_q99', 3), ('P_rho_gt2', 4), ('rho_lag1', 3), ('rho_median_A', 3),
        ('rho_median_B', 3), ('logRL_W2_all', 3), ('logRL_W4_all', 3), ('logRL_W4_pureA', 3), ('logRL_W4_pureB', 3), ('logRL_W4_mixed', 3),
        ('dlogRL_W2_A_minus_B', 3), ('dlogRL_W4_A_minus_B', 3), ('corr_logL_logRL_W4', 3), ('MSD_0.5', 3), ('MSD_2.0', 3), ('MSD_4.0', 3), ('MSD_10.0', 3),
        ('C1_0.5', 3), ('msdxyg_10', 3), ('msdxyg_20', 3), ('msdxyg_40', 3), ('msdxyg_80', 3), ('msdxyg_120', 3), ('msdxyg_160', 3), ('msdxyg_200', 3),
        ('msdxyg_235', 3), ('msdzg_20', 3), ('msdzg_80', 3), ('msdzg_160', 3), ('rg2_xy_per_axis', 3), ('ree2_xy_per_axis', 3)]
for nm in ['su2020_IMR90_chr2_250kb', 'su2020_IMR90_chr2p_rep', 'su2020_IMR90_chr21_50kb', 'su2020_IMR90_chr21_50kb_cellcycle']:
    A = J(f'v4_04_prior_{nm}.json')
    if not A:
        continue
    P(f"### T6 [{nm}] ({A['role']}; {A['n_chains']} forward-model chains per model, same seeds)")
    P('| statistic | data | ' + ' | '.join(short[m] for m in order if m in A['models']) + ' |')
    P('|---|---|' + '---|' * len([m for m in order if m in A['models']]))
    for k, d in keys:
        if k not in A['empirical'] and not any(k in A['models'][m] for m in A['models']):
            continue
        P(f"| {k} | {f(A['empirical'].get(k), d)} | " + ' | '.join(f(A['models'][m].get(k), d) for m in order if m in A['models']) + ' |')
    P()

# -------------------------------------------------------------- long chain
LC = J('v4_05_long_chain.json')
if LC:
    P('### T7  Noise-free whole chains (per axis; xy = x axis; z in the chr2 frame; exact covariances over eta draws; contour from sampled chains)')
    P('| model | L (Mb) | MSD 20 | MSD 50 | MSD 100 | MSD 150 | MSD 200 | MSD 240 | Rg^2 xy | R_ee^2 xy | Rg^2 z | contour (um) | contour CV | max variogram xy |')
    P('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
    for r in LC['results']:
        mm = r['msd_xy']
        P(f"| {short.get(r['model'], r['model'])} | {r['L']} | " + ' | '.join(f(mm.get(k), 2) for k in ['20', '50', '100', '150', '200', '240']) +
          f" | {r['rg2_xy']:.2f} | {r['ree2_xy']:.2f} | {r['rg2_z']:.2f} | {r['contour_mean']:.1f} | {r['contour_cv']:.3f} | {r['variogram_max_xy']:.2f} |")
    P()
    sc = LC['sup_check']
    P(f"Variogram supremum (bounded N, 250 Mb, adversarial and prior eta patterns): sup = {sc['sup_over_patterns']:.4f} um^2 <= bound 2 sum c = {sc['bound']:.4f}; "
      f"min eigenvalue of K over patterns {sc['min_eig_K_over_patterns']:.2e}.  Legacy for comparison (MSD at 240 Mb): " +
      '; '.join(f"{k}: {v['msd_240']:.2f} (max {v['max']:.2f})" for k, v in LC['legacy_growth'].items()))
    P()
    # genome-scale shapes
    gs = LC['genomescale_shape']
    rows = []
    for k, v in gs.items():
        s = np.array(v['s']); y = np.array(v['data_shape'])
        for mn in ['A_legacy_N', 'C_legacy_N_fixed', 'D_bounded_N']:
            m = np.array(v[f'{mn}_shape'])
            rows.append((k, mn, float(s[-1]), float(y[-1] - m[-1]), float(np.mean(y[s >= 40] - m[s >= 40])) if (s >= 40).any() else np.nan, v['last_bin_decline']))
    P('### T8  Su 2020 genome-scale (3 data sets x 23 chromosomes): offset-free shape MSD(s) - MSD(3 Mb), data minus model (um^2 per axis)')
    P('| model | median over chromosomes: largest bin | IQR | mean over bins >= 40 Mb (median over chr) | IQR | fraction of chromosomes with a decline in the last bin (data) |')
    P('|---|---|---|---|---|---|')
    for mn in ['A_legacy_N', 'C_legacy_N_fixed', 'D_bounded_N']:
        rr = [r for r in rows if r[1] == mn]
        a = np.array([r[3] for r in rr]); b = np.array([r[4] for r in rr]); b = b[np.isfinite(b)]
        dec = np.mean([r[5] for r in rr])
        P(f"| {short[mn]} | {np.median(a):+.2f} | [{np.percentile(a, 25):+.2f}, {np.percentile(a, 75):+.2f}] | {np.median(b):+.2f} | [{np.percentile(b, 25):+.2f}, {np.percentile(b, 75):+.2f}] | {dec:.2f} |")
    P()

# -------------------------------------------------------------- conditional
CC = J('v4_07_conditional.json')
if CC:
    S = CC['summary']; DB = CC['dist_bins']
    P('### T9  Conditional generation (120-Mb chain, truths from each model\'s own prior, 12 truths; ESS 4 chains x 150+100x2)')
    P('| model | configuration | FIT res | min rel. eig. cond. cov | rho q5 / q50 / q95 | logRL W4 | eta shift unit 120 (anom.) / truth | eta shift far | ' +
      ' | '.join(f'var {a}-{b} Mb' for a, b in zip(DB[:-1], DB[1:])) + ' | ' + ' | '.join(f'cov90 {a}-{b}' for a, b in zip(DB[:-1], DB[1:])) + ' |')
    P('|---|---|---|---|---|---|---|---|' + '---|' * (2 * (len(DB) - 1)))
    for k, o in S.items():
        mn, kind = k.split('|')
        vb = o.get('var_by_dist', [None] * (len(DB) - 1)); cb = o.get('cov90_by_dist', [None] * (len(DB) - 1))
        P(f"| {short[mn]} | {kind} | {o['fit_res_max']:.1e} | {o['min_rel_eig']:.1e} | " + ' / '.join(f'{x:.2f}' for x in o['rho_q']) +
          f" | {o['logRL_W4']:.3f} | {o['eta_shift_unit120']:+.2f} / {o['eta_truth_unit120']:+.2f} | {o['eta_shift_far']:+.2f} | " +
          ' | '.join(f(x, 2) for x in vb) + ' | ' + ' | '.join(f(x, 2) for x in cb) + ' |')
    P()

# -------------------------------------------------------------- ESS
ES = J('v4_08_ess.json')
if ES:
    P('### T10  Multi-chain ESS (4 chains, overdispersed starts, burn 300, kept 2000 [chr21] / 800 [chr2] per chain)')
    P('| problem | model | units | evals/iter | max R-hat | frac R-hat>1.01 | min bulk ESS | min tail ESS | R-hat mean eta | bulk/tail ESS mean eta | R-hat loglik | bulk/tail ESS loglik | bulk ESS/iter | MCSE log kappa q5/q50/q95 |')
    P('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
    for r in ES:
        lab, mn = r['label'].split('|')
        q = r['density_quantile_mcse_log_kappa']
        P(f"| {lab} | {short[mn]} | {r['nu']} | {r['evals_per_iter']:.2f} | {r['rhat_max']:.3f} | {r['frac_rhat_gt_1_01']:.2f} | {r['ess_bulk_min']:.0f} | {r['ess_tail_min']:.0f} | "
          f"{r['rhat_mean_eta']:.3f} | {r['ess_bulk_mean_eta']:.0f}/{r['ess_tail_mean_eta']:.0f} | {r['rhat_loglik']:.3f} | {r['ess_bulk_loglik']:.0f}/{r['ess_tail_loglik']:.0f} | "
          f"{r['ess_bulk_per_iter_median']:.3f} | {q['q5']:.3f}/{q['q50']:.3f}/{q['q95']:.3f} |")
    P()
    P('### T11  Short-budget error vs the long run (rms over units of (posterior-mean error)/posterior sd; 6 replicate runs; iid reference = 1/sqrt(4 kept))')
    buds = list(ES[0]['budgets'])
    P('| problem | model | ' + ' | '.join(buds) + ' |')
    P('|---|---|' + '---|' * len(buds))
    for r in ES:
        lab, mn = r['label'].split('|')
        P(f'| {lab} | {short[mn]} | ' + ' | '.join(f"{r['budgets'][b]['rms_z_unit']:.2f} ({r['budgets'][b]['iid_reference']:.2f})" for b in buds) + ' |')
    P()

# -------------------------------------------------------------- held-out
for fn in sorted(x for x in os.listdir(R) if x.startswith('v4_09_heldout_') and x.endswith('.json')):
    H_ = J(fn)
    meta = H_['_meta']
    P(f"### T12 held-out [{meta['dataset']}] models {meta['models']}, {meta['n_traces']} traces, budget {meta['budget']} ({meta['role']})")
    P('| config | class | model | n | LPD_xy | LPD_3D | RMSE 3D (um) | cov90 xy | cov90 3D | cov50 3D |')
    P('|---|---|---|---|---|---|---|---|---|---|')
    for c, v in H_.items():
        if c.startswith('_'):
            continue
        for k, x in v.items():
            if isinstance(x, dict) and 'lpd_xy' in x:
                cat, mn = k.split('|')
                P(f"| {c} | {cat} | {short.get(mn, mn)} | {x['n']} | {x['lpd_xy']:.3f} | {x['lpd_3d']:.3f} | {x['rmse_3d']:.3f} | {x['cov90_xy']:.3f} | {x['cov90_3d']:.3f} | {x['cov50_3d']:.3f} |")
    P()
    P('| config | class | contrast | mean | 95 % trace-bootstrap CI |')
    P('|---|---|---|---|---|')
    for c, v in H_.items():
        if c.startswith('_'):
            continue
        for k, x in v.items():
            if isinstance(x, dict) and 'ci95' in x:
                cat, what, pair = k.split('|')
                P(f"| {c} | {cat} | {what} {pair} | {x['mean']:+.4f} | [{x['ci95'][0]:+.4f}, {x['ci95'][1]:+.4f}] |")
    P()

# -------------------------------------------------------------- held-out compact summary (D - A, E - B)
hrows = []
for fn in sorted(x for x in os.listdir(R) if x.startswith('v4_09_heldout_') and x.endswith('.json') and '_long' not in x):
    H_ = J(fn); meta = H_['_meta']
    for c, v in H_.items():
        if c.startswith('_'):
            continue
        for m1, m2 in [('D_bounded_N', 'A_legacy_N'), ('E_bounded_AB', 'B_legacy_AB'), ('D_bounded_N_isoz', 'A_legacy_N')]:
            k3, kx, ks = f'all|delta_lpd_3|{m1}-{m2}', f'all|delta_lpd_xy|{m1}-{m2}', f'all|delta_sqerr|{m1}-{m2}'
            if k3 not in v:
                continue
            a, b = v[f'all|{m2}'], v[f'all|{m1}']
            hrows.append((meta['dataset'], c, f'{short[m1]} - {short[m2]}', v['n_traces'], b['n'], v[k3], v[kx], v[ks], a, b))
if hrows:
    P('### T12s  Held-out summary, all held-out loci (external development validation); paired differences with 95 % trace-bootstrap CI')
    P('| data set | config | contrast | traces | loci | dLPD_3D | dLPD_xy | d squared 3D error (um^2) | RMSE 3D old / new | cov90 3D old / new | cov50 3D old / new |')
    P('|---|---|---|---|---|---|---|---|---|---|---|')
    for ds_, c, pr, nt_, nl_, d3, dx, dse, a, b in hrows:
        P(f"| {ds_.replace('su2020_IMR90_', '').replace('bintu2018_IMR90_', 'bintu ')} | {c} | {pr} | {nt_} | {nl_} | {d3['mean']:+.3f} [{d3['ci95'][0]:+.3f}, {d3['ci95'][1]:+.3f}] | "
          f"{dx['mean']:+.3f} [{dx['ci95'][0]:+.3f}, {dx['ci95'][1]:+.3f}] | {dse['mean']:+.4f} [{dse['ci95'][0]:+.4f}, {dse['ci95'][1]:+.4f}] | "
          f"{a['rmse_3d']:.3f} / {b['rmse_3d']:.3f} | {a['cov90_3d']:.3f} / {b['cov90_3d']:.3f} | {a['cov50_3d']:.3f} / {b['cov50_3d']:.3f} |")
    P()

# -------------------------------------------------------------- budget stability of the predictive metrics
def load_ck(fn):
    p = f'{R}/{fn}'
    if not os.path.exists(p):
        return {}
    return {r['trace']: r for r in (json.loads(l) for l in open(p)) if not r.get('skipped') and r.get('cfg')}


base = load_ck('v4_09_su2020_IMR90_chr21_50kb_A_D_ckpt.jsonl')

# cross-run contrasts on the shared traces (held-out loci are identical across runs: asserted)
def cross(S1, m1, S2, m2, c, key, B=1000, seed=3):
    tr = sorted(t for t in set(S1) & set(S2) if c in S1[t]['cfg'] and c in S2[t]['cfg'])
    for t in tr:
        assert S1[t]['cfg'][c]['cat'] == S2[t]['cfg'][c]['cat'], (c, t)
    d = [np.array(S1[t]['cfg'][c]['schemes'][m1][key]) - np.array(S2[t]['cfg'][c]['schemes'][m2][key]) for t in tr]
    rb = np.random.default_rng(seed)
    bs = [np.mean(np.concatenate([d[i] for i in rb.integers(0, len(d), len(d))])) for _ in range(B)]
    return len(tr), np.mean(np.concatenate(d)), np.percentile(bs, [2.5, 97.5])


be = load_ck('v4_09_su2020_IMR90_chr21_50kb_B_E_ckpt.jsonl')
if base and be:
    P('### T12c  A/B label effect within each covariance family (chr21, the 50 B/E traces, identical held-out loci; 95 % trace-bootstrap CI)')
    P('| config | contrast | traces | dLPD_3D | dLPD_xy |')
    P('|---|---|---|---|---|')
    for c in ['orig_r0.2', 'orig_r1', 'dense_k2_50kb', 'dense_k2_100kb', 'dense_k2_200kb', 'dense_k3_50kb']:
        for m1, m2, lab_ in [('E_bounded_AB', 'D_bounded_N', 'E - D (bounded: AB - N)'), ('B_legacy_AB', 'A_legacy_N', 'B - A (legacy: AB - N)')]:
            n_, d3, c3 = cross(be, m1, base, m2, c, 'lpd_3'); _, dx, cx = cross(be, m1, base, m2, c, 'lpd_xy')
            P(f'| {c} | {lab_} | {n_} | {d3:+.3f} [{c3[0]:+.3f}, {c3[1]:+.3f}] | {dx:+.3f} [{cx[0]:+.3f}, {cx[1]:+.3f}] |')
    P()

longs = load_ck('v4_09_su2020_IMR90_chr21_50kb_A_D_long_ckpt.jsonl')
if base and longs:
    P('### T13  Budget stability of the held-out metrics (chr21, first 16 formal traces, identical held-out loci; formal 4 x (200 burn + 200 kept, thin 2) vs long 4 x (600 + 600, thin 2))')
    P('| config | model | traces | loci | mean LPD_3D formal | mean LPD_3D long | mean abs per-trace diff LPD_3D | max abs per-trace diff | RMSE 3D formal / long | (D - A) dLPD_3D formal / long | mean abs per-trace change of (D - A) |')
    P('|---|---|---|---|---|---|---|---|---|---|---|')
    cfgs = [c for c in ['orig_r0.2', 'orig_r1', 'dense_k2_50kb', 'dense_k2_100kb', 'dense_k2_200kb', 'dense_k3_50kb'] if any(c in r['cfg'] for r in longs.values())]
    for c in cfgs:
        pairs = [(base[t], r) for t, r in sorted(longs.items()) if c in r['cfg'] and t in base and c in base[t]['cfg']]
        for b_, r_ in pairs:       # the comparison is only meaningful on identical held-out loci
            assert b_['cfg'][c]['cat'] == r_['cfg'][c]['cat'], (c, b_['trace'])
        if not pairs:
            continue
        dd, tm = {}, {}
        for mn in ['A_legacy_N', 'D_bounded_N']:
            f_ = np.array([np.mean(b_['cfg'][c]['schemes'][mn]['lpd_3']) for b_, _ in pairs]); l_ = np.array([np.mean(r_['cfg'][c]['schemes'][mn]['lpd_3']) for _, r_ in pairs])
            tm[mn] = (f_, l_)
            ef = np.sqrt(np.mean(np.concatenate([np.array(b_['cfg'][c]['schemes'][mn]['err']) ** 2 for b_, _ in pairs])))
            el = np.sqrt(np.mean(np.concatenate([np.array(r_['cfg'][c]['schemes'][mn]['err']) ** 2 for _, r_ in pairs])))
            wf = np.concatenate([b_['cfg'][c]['schemes'][mn]['lpd_3'] for b_, _ in pairs]); wl = np.concatenate([r_['cfg'][c]['schemes'][mn]['lpd_3'] for _, r_ in pairs])
            dd[mn] = (wf, wl)
            last = ' | |'
            if mn == 'D_bounded_N':
                chg = np.mean(np.abs((tm['D_bounded_N'][0] - tm['A_legacy_N'][0]) - (tm['D_bounded_N'][1] - tm['A_legacy_N'][1])))
                last = f" | {np.mean(dd['D_bounded_N'][0] - dd['A_legacy_N'][0]):+.4f} / {np.mean(dd['D_bounded_N'][1] - dd['A_legacy_N'][1]):+.4f} | {chg:.4f} |"
            P(f"| {c} | {short[mn]} | {len(pairs)} | {len(wf)} | {np.mean(wf):.4f} | {np.mean(wl):.4f} | {np.mean(np.abs(f_ - l_)):.4f} | {np.max(np.abs(f_ - l_)):.4f} | {ef:.4f} / {el:.4f}" + last)
    P()

open(f'{R}/report_tables.md', 'w').write('\n'.join(out))
print('\n'.join(out)[:3000])
print('...', len(out), 'lines')
