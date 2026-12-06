"""Figures for the CCMP-v4 report (static PNG, generated from v4/results/*.json).  Fixed colour per model across all figures
(categorical slots validated for CVD separation; marker shape is a secondary encoding; all numbers are also in
results/report_tables.md)."""
import os, json, glob
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker

ROOT = '/home/user/ab_compaction_calibration'
R = f'{ROOT}/v4/results'; FIG = f'{ROOT}/v4/figures'
os.makedirs(FIG, exist_ok=True)
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
COL = {'data': INK, 'D_bounded_N': '#257de0', 'A_legacy_N': '#f47230', 'C_legacy_N_fixed': '#00b894', 'D_bounded_N_fixed': '#00b894',
       'B_legacy_AB': '#f2a600', 'E_bounded_AB': '#ee7fac', 'E_comp_bounded_AB': '#6a4ce2', 'D_bounded_N_isoz': '#008a17'}
MK = {'data': 'o', 'D_bounded_N': 's', 'A_legacy_N': '^', 'C_legacy_N_fixed': 'v', 'D_bounded_N_fixed': 'D', 'B_legacy_AB': '<',
      'E_bounded_AB': '>', 'E_comp_bounded_AB': 'P'}
LAB = {'data': 'data', 'A_legacy_N': 'A legacy v2-N', 'B_legacy_AB': 'B legacy v2-AB', 'C_legacy_N_fixed': 'C legacy-N, eta fixed',
       'D_bounded_N': 'D bounded-N (v4 candidate)', 'E_bounded_AB': 'E bounded-AB', 'E_comp_bounded_AB': 'E_comp bounded-AB compensated',
       'D_bounded_N_fixed': 'D bounded-N, eta fixed'}
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6,
                     'legend.frameon': False, 'lines.linewidth': 2, 'lines.markersize': 5, 'savefig.dpi': 200})


def J(n):
    p = f'{R}/{n}'
    return json.load(open(p)) if os.path.exists(p) else None


def line(ax, x, y, m, ls='-', label=None, **kw):
    ax.plot(x, y, ls, color=COL[m], marker=MK[m], label=LAB[m] if label is None else label, markeredgecolor='white', markeredgewidth=0.8, **kw)


# ---------------------------------------------------------------- F1 long chain: diffusion removed
LC = J('v4_05_long_chain.json')
if LC:
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    ax = axs[0]
    for m in ['A_legacy_N', 'C_legacy_N_fixed', 'B_legacy_AB', 'D_bounded_N', 'E_bounded_AB']:
        r = [x for x in LC['results'] if x['model'] == m and x['L'] == 250]
        if not r:
            continue
        s = sorted(r[0]['msd_xy'], key=float)
        line(ax, [float(k) for k in s], [r[0]['msd_xy'][k] for k in s], m)
    ax.axhline(LC['sup_check']['bound'], color=INK2, ls='--', lw=1)
    ax.text(0.45, LC['sup_check']['bound'] * 1.025, 'eta-independent bound 2*sum(lambda c) = %.2f' % LC['sup_check']['bound'], color=INK2, fontsize=8)
    ax.set_xscale('log'); ax.set_xlabel('genomic separation (Mb)'); ax.set_ylabel('MSD per xy axis (um^2)')
    ax.set_title('250-Mb prior chains (no noise): MSD per axis', loc='left', fontsize=10)
    ax.set_ylim(0, 3.75); ax.legend(fontsize=7.5, loc='center left', bbox_to_anchor=(0.0, 0.62))
    ax = axs[1]
    pats = LC['sup_check']['per_pattern']
    names = [k for k in pats if not k.startswith('prior_draw')]
    vals = [pats[k] if not isinstance(pats[k], dict) else pats[k].get('max_variogram_xy', pats[k].get('max', np.nan)) for k in names]
    y = np.arange(len(names))
    ax.barh(y - 0.2, vals, height=0.38, color=COL['D_bounded_N'], label='bounded: sup variogram (any separation)')
    lg = LC['legacy_growth']
    lmap = {'const+3sd': '+3sd', 'alternating_10Mb': 'alternating'}
    lv = [lg[lmap[k]]['msd_240'] if k in lmap and lmap[k] in lg else np.nan for k in names]
    ax.barh(y + 0.2, lv, height=0.38, color=COL['A_legacy_N'], label='legacy: MSD(240 Mb)')
    ax.axvline(LC['sup_check']['bound'], color=INK2, ls='--', lw=1)
    ax.set_yticks(y); ax.set_yticklabels(names); ax.invert_yaxis(); ax.set_xlabel('um^2 per xy axis')
    ax.set_title('adversarial eta patterns', loc='left', fontsize=10); ax.legend(fontsize=7.5, loc='center right')
    fig.tight_layout(); fig.savefig(f'{FIG}/F1_long_chain_diffusion.png'); plt.close(fig)

# ---------------------------------------------------------------- F2 chr2 exact
CE = J('v4_06_chr2_exact.json')
if CE:
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, comp in zip(axs, ['xy', 'z']):
        for m in ['data', 'A_legacy_N', 'D_bounded_N']:
            d = CE[m]
            ks = sorted([k for k in d if k.startswith(f'msd{comp}g_')], key=lambda k: float(k.split('_')[1]))
            line(ax, [float(k.split('_')[1]) for k in ks], [d[k] for k in ks], m, ls='-' if m != 'data' else ':')
        if comp == 'xy':
            sv = CE['territory_sensitivity']['cT_20-235Mb']
            ss = sorted(sv['msdxyg'], key=float)
            ax.plot([float(s) for s in ss], [sv['msdxyg'][s] for s in ss], '--', color=COL['D_bounded_N'], lw=1.2,
                    label='D with c_T refit on 20-235 Mb (%.2f)' % sv['c_T'])
            ax.axhline(LC['sup_check']['bound'] if LC else np.nan, color=INK2, ls='--', lw=1)
        ax.set_xlabel('genomic separation (Mb)'); ax.set_ylabel(f'MSD per {comp} axis (um^2)')
        ax.set_title(f'chr2 242 Mb (Su 2020, training): exact model expectation, {comp}', loc='left', fontsize=10)
        ax.legend(fontsize=7.5, loc='upper left')
    fig.tight_layout(); fig.savefig(f'{FIG}/F2_chr2_exact_msd.png'); plt.close(fig)

# ---------------------------------------------------------------- F3 genome-scale shapes
if LC:
    GS = LC['genomescale_shape']
    chrs = ['chr1', 'chr2', 'chr3', 'chr4', 'chr5', 'chr7', 'chr12', 'chr19']
    fig, axs = plt.subplots(2, 4, figsize=(12, 5.4), sharey=True)
    for ax, c in zip(axs.ravel(), chrs):
        keys = [k for k in GS if k.endswith('|' + c)]
        for i, k in enumerate(keys):
            v = GS[k]
            ax.plot(v['s'], v['data_shape'], ':', color=INK, marker='o', markersize=3.5, lw=1.2, label='data (3 sets)' if i == 0 else None)
        v = GS[keys[0]]
        for m in ['A_legacy_N', 'D_bounded_N']:
            if f'{m}_shape' in v:
                line(ax, v['s'], v[f'{m}_shape'], m, markersize=3.5)
        ax.set_xscale('log'); ax.set_title(c, loc='left', fontsize=10); ax.set_xlabel('separation (Mb)')
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axs[0, 0].set_ylabel('MSD(s) - MSD(3 Mb), per xy axis (um^2)'); axs[1, 0].set_ylabel('MSD(s) - MSD(3 Mb), per xy axis (um^2)')
    axs[0, 0].legend(fontsize=7.5, loc='upper left')
    fig.suptitle('Su 2020 genome-scale (external development validation): offset-free MSD shape per chromosome', x=0.01, ha='left', fontsize=10)
    fig.tight_layout(); fig.savefig(f'{FIG}/F3_genomescale_shapes.png'); plt.close(fig)

# ---------------------------------------------------------------- F4 density / folding preservation
DS = [('su2020_IMR90_chr2_250kb', 'chr2 (train)'), ('su2020_IMR90_chr2p_rep', 'chr2p'), ('su2020_IMR90_chr21_50kb', 'chr21'),
      ('su2020_IMR90_chr21_50kb_cellcycle', 'chr21 G1')]
PR = {nm: J(f'v4_04_prior_{nm}.json') for nm, _ in DS}
if all(PR.values()):
    stats = [('rho_median', '500-kb density median (um/Mb)'), ('rho_sdlog', 'density sd(log)'), ('rho_q99', 'density q99'),
             ('logRL_W2_all', 'log(R/L) 1 Mb (W2) median'), ('logRL_W4_all', 'log(R/L) 2 Mb (W4) median'),
             ('dlogRL_W4_A_minus_B', 'A - B log(R/L) 2 Mb')]
    ms = ['data', 'A_legacy_N', 'B_legacy_AB', 'D_bounded_N', 'E_bounded_AB', 'E_comp_bounded_AB']
    fig, axs = plt.subplots(2, 3, figsize=(12, 6))
    for ax, (st, ttl) in zip(axs.ravel(), stats):
        for j, m in enumerate(ms):
            xs, ys = [], []
            for i, (nm, _) in enumerate(DS):
                d = PR[nm]['empirical'] if m == 'data' else PR[nm]['models'][m]
                v = d.get(st)
                if isinstance(v, (list, tuple)):
                    v = np.nan
                xs.append(i + (j - 2.5) * 0.12); ys.append(np.nan if v is None else v)
            ax.plot(xs, ys, linestyle='none', marker=MK[m], color=COL[m], markersize=7 if m == 'data' else 6, markeredgecolor='white',
                    markeredgewidth=0.8, label=LAB[m])
        ax.set_xticks(range(len(DS))); ax.set_xticklabels([d for _, d in DS]); ax.set_title(ttl, loc='left', fontsize=10)
    axs[0, 0].legend(fontsize=7.5, loc='best')
    fig.tight_layout(); fig.savefig(f'{FIG}/F4_density_folding.png'); plt.close(fig)

# ---------------------------------------------------------------- F5 conditional variance / coverage vs distance
CC = J('v4_07_conditional.json')
if CC:
    S = CC['summary']; DB = CC['dist_bins']
    mid = [0.5 * (a + b) for a, b in zip(DB[:-1], DB[1:])]
    fig, axs = plt.subplots(2, 3, figsize=(12, 6), sharex=True)
    for j, kind in enumerate(['single', 'long_gap', 'telomere']):
        for m in ['A_legacy_N', 'D_bounded_N']:
            o = S[f'{m}|{kind}']
            line(axs[0, j], mid, [np.nan if v is None else v for v in o['var_by_dist']], m)
            line(axs[1, j], mid, [np.nan if v is None else v for v in o['cov90_by_dist']], m)
        axs[0, j].set_title(f'{kind}: conditional variance per axis', loc='left', fontsize=10)
        axs[1, j].set_title(f'{kind}: 90 % truth coverage (3D)', loc='left', fontsize=10)
        axs[1, j].axhline(0.9, color=INK2, ls='--', lw=1); axs[1, j].set_ylim(0.6, 1.02)
        axs[1, j].set_xlabel('distance to nearest anchor (Mb)'); axs[1, j].set_xscale('log')
    axs[0, 0].set_ylabel('um^2'); axs[1, 0].set_ylabel('coverage'); axs[0, 0].legend(fontsize=7.5)
    fig.suptitle('Task C: 120-Mb chain, truths from each model\'s own prior (12 truths per cell)', x=0.01, ha='left', fontsize=10)
    fig.tight_layout(); fig.savefig(f'{FIG}/F5_conditional_variance.png'); plt.close(fig)

# ---------------------------------------------------------------- F6 held-out paired deltas
HO = sorted(glob.glob(f'{R}/v4_09_heldout_*.json'))
rows = []
for fn in HO:
    H_ = json.load(open(fn)); meta = H_['_meta']
    if 'long' in os.path.basename(fn):
        continue
    dsn = meta['dataset'].replace('su2020_IMR90_', '').replace('bintu2018_IMR90_', 'bintu ').replace('_50kb_cellcycle', ' G1').replace('_50kb', '').replace('_rep', '')
    for c, v in H_.items():
        if c.startswith('_'):
            continue
        for pair in ['D_bounded_N-A_legacy_N', 'E_bounded_AB-B_legacy_AB', 'D_bounded_N_isoz-A_legacy_N']:
            for k in ['lpd_3', 'lpd_xy']:
                x = v.get(f'all|delta_{k}|{pair}')
                if x:
                    rows.append((f'{dsn} | {c}', pair, k, x['mean'], x['ci95'][0], x['ci95'][1]))
if rows:
    pairs = [p_ for p_ in ['D_bounded_N-A_legacy_N', 'D_bounded_N_isoz-A_legacy_N', 'E_bounded_AB-B_legacy_AB'] if p_ in {r[1] for r in rows}]
    fig, axs = plt.subplots(1, 2 * len(pairs), figsize=(6 * len(pairs), 0.32 * len({r[0] for r in rows}) + 1.9), sharey=True, sharex=True)
    axs = np.atleast_1d(axs)
    labels = sorted({r[0] for r in rows}, key=lambda s: s)
    yi = {l: i for i, l in enumerate(labels)}
    for ai, (pair, k) in enumerate([(p, k) for p in pairs for k in ['lpd_3', 'lpd_xy']]):
        ax = axs[ai]
        rr = [r for r in rows if r[1] == pair and r[2] == k]
        m = pair.split('-')[0]
        for r in rr:
            ax.plot([r[4], r[5]], [yi[r[0]]] * 2, color=COL[m], lw=2)
            ax.plot(r[3], yi[r[0]], marker='o', color=COL[m], markeredgecolor='white', markersize=6)
        ax.axvline(0, color=INK2, lw=1)
        ax.set_title(f'{pair.replace("-", " - ")}\n{k.replace("lpd_3", "LPD_3D").replace("lpd_xy", "LPD_xy")} per held-out locus (nats)', loc='left', fontsize=9)
    axs[0].set_yticks(range(len(labels))); axs[0].set_yticklabels(labels, fontsize=7.5); axs[0].invert_yaxis()
    fig.suptitle('Task D held-out XYZ (external development validation): paired difference new - old, mean and 95 % trace-bootstrap CI; > 0 favours the new model',
                 x=0.01, ha='left', fontsize=10)
    fig.tight_layout(); fig.savefig(f'{FIG}/F6_heldout_paired_deltas.png'); plt.close(fig)
print(sorted(os.listdir(FIG)))
