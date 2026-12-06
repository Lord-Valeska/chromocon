import json, numpy as np, glob, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
SER = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4']; MK = ['o', 's', '^', 'D', 'v']; INK = '#0b0b0b'; INK2 = '#52514e'; GRID = '#e4e3df'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6,
                     'axes.spines.top': False, 'axes.spines.right': False, 'lines.linewidth': 2, 'legend.frameon': False, 'figure.facecolor': '#fcfcfb', 'axes.facecolor': '#fcfcfb'})
R = json.load(open('results/ab/msd_by_class.json')); P = json.load(open('results/gp_state_fit_ell3_100.json'))['components']
def V(s, w=1.0): return 2 * sum(P[k]['c_axis'] * (1 - np.exp(-(((w if k == 'N' else 1) * s) / P[k]['ell_Mb']) ** P[k]['alpha'])) for k in ['1', '3', 'N'])
DS = [('su2020_IMR90_chr2_250kb', 'Su2020 chr2 (250 kb)'), ('su2020_IMR90_chr2p_rep', 'Su2020 chr2p rep'), ('su2020_IMR90_chr21_50kb', 'Su2020 chr21 (50 kb)'),
      ('bintu2018_IMR90_chr21_28-30Mb', 'Bintu2018 chr21:28-30 Mb'), ('wang2016_IMR90_chr21', 'Wang2016 chr21 (TADs)')]
# ---------------- Figure 1: MSD scaling + A/B ratio + bond correlation
fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.2))
s = np.logspace(np.log10(0.03), np.log10(150), 200)
for i, (nm, lab) in enumerate(DS):
    d = np.array([(r['s_mean'], 3 * r['clean_vxy']) for r in R[nm] if r['kind'] == 'all' and 'clean_vxy' in r and r['s_mean'] < 150])
    ax[0].plot(d[:, 0], d[:, 1], marker=MK[i], ms=4, lw=1.2, color=SER[i], label=lab)
ax[0].plot(s, 3 * V(s), color=INK, lw=2, ls='--', label='fitted model, noise-free (3·V_xy)')
ax[0].plot(s, 3 * (V(s) + 0.0223), color=INK2, lw=1.2, ls=':', label='model + IMR90 localisation nugget')
ax[0].set(xscale='log', yscale='log', xlabel='genomic distance s (Mb)', ylabel='3D mean-squared distance (µm², xy-isotropised)', title='A  Distance scaling, IMR90 (cleaned traces)')
ax[0].legend(fontsize=7.5, loc='upper left')
for i, (nm, lab) in enumerate([('su2020_IMR90_chr2_250kb', 'chr2'), ('su2020_IMR90_chr2p_rep', 'chr2p rep'), ('su2020_IMR90_chr21_50kb', 'chr21'), ('su2020_IMR90_chr21_50kb_cellcycle', 'chr21 G1')]):
    a = {round(r['s_lo'], 3): r for r in R[nm] if r['kind'] == 'interval' and r['cls'] == 'pureA' and r['n_pairs'] >= 20 and 'clean_vxy' in r}
    b = {round(r['s_lo'], 3): r for r in R[nm] if r['kind'] == 'interval' and r['cls'] == 'pureB' and r['n_pairs'] >= 20 and 'clean_vxy' in r}
    ks = sorted(set(a) & set(b)); ks = [k for k in ks if 0.15 <= a[k]['s_mean'] <= 6.5]
    ax[1].plot([0.5 * (a[k]['s_mean'] + b[k]['s_mean']) for k in ks], [b[k]['clean_vxy'] / a[k]['clean_vxy'] for k in ks], marker=MK[i], ms=5, lw=1.2, color=SER[i], label=lab)
ss = np.logspace(np.log10(0.15), np.log10(6.5), 100)
ax[1].plot(ss, V(ss, 0.80) / V(ss, 1.05), color=INK, ls='--', label='optional warp (w_A=1.05, w_B=0.80)')
ax[1].axhline(1, color=INK2, lw=0.8)
ax[1].set(xscale='log', xlabel='genomic distance s (Mb)', ylabel='MSD(pure B) / MSD(pure A)', title='B  Compartment contrast vs scale', ylim=(0.5, 1.35))
ax[1].set_xticks([0.25, 0.5, 1, 2, 5]); ax[1].set_xticklabels(['0.25', '0.5', '1', '2', '5']); ax[1].minorticks_off()
ax[1].legend(fontsize=7.5, loc='lower left')
Bd = json.load(open('results/bond_correlations.json'))
for i, (nm, lab) in enumerate([('su2020_IMR90_chr2_250kb', 'chr2'), ('su2020_IMR90_chr21_50kb', 'chr21')]):
    for cl, col, ls in [('A', SER[0], '-'), ('B', SER[1], '-')]:
        pts = sorted((float(k.split('|')[2][2:]), v['C1']) for k, v in Bd.items() if k.startswith(nm + '|clean|') and k.endswith('|' + cl))
        pts = np.array(pts); ax[2].plot(pts[:, 0], pts[:, 1], marker=MK[i], ms=5, lw=1.2, color=col, ls=ls if i == 0 else ':', label=f'{lab} {cl}')
DD = np.logspace(np.log10(0.2), np.log10(8), 60); n = 0.0223
ax[2].plot(DD, (3 * V(2 * DD) / (2 * 3 * V(DD)) - 1), color=INK, ls='--', label='model (noise-free)')
ax[2].plot(DD, (3 * V(2 * DD) / 2 - 3 * V(DD) - 3 * n / 2) / (3 * (V(DD) + n)), color=INK2, ls=':', label='model + nugget')
ax[2].axhline(0, color=INK2, lw=0.8); ax[2].set(xscale='log', xlabel='bond spacing D (Mb)', ylabel='adjacent-bond correlation C1(D)', title='C  Bond correlation (0 = ideal chain); model for D>=0.2 Mb')
ax[2].set_ylim(-0.45, 0.05); ax[2].legend(fontsize=7, ncol=3, loc='upper center', bbox_to_anchor=(0.5, -0.17))
fig.tight_layout(); fig.savefig('figures/fig1_scaling_ab_bonds.png', dpi=170, bbox_inches='tight')
# ---------------- Figure 2: scale dependence of contour + V2 kappa distributions + validation
emp = json.load(open('results/contour/spline_units_ab_su2020_IMR90_chr2_250kb.json')) + json.load(open(glob.glob('results/contour/spline_units_ab_bintu*.json')[0]))
simN = json.load(open('results/contour/gp_spline_sim_neutral.json')); bint = json.load(open('results/contour/bintu_spline_contour.json'))
fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.2))
for i, (nm, lab) in enumerate([('su2020_IMR90_chr2_250kb', 'Su chr2'), ('su2020_IMR90_chr2p_rep', 'Su chr2p'), ('su2020_IMR90_chr21_50kb', 'Su chr21'), ('su2020_IMR90_chr21_50kb_cellcycle', 'Su chr21 G1')]):
    for clean, mfc in [(True, SER[i]), (False, 'none')]:
        pts = sorted((r['h'], r['classes']['all']['rho_median']) for r in emp if r['name'] == nm and f'clean={clean}' in r['tag'] and 'all' in r['classes'])
        pts = np.array(pts); ax[0].plot(pts[:, 0], pts[:, 1], marker=MK[i], mfc=mfc, ms=6, lw=1.0, color=SER[i], ls='-' if clean else ':', label=f'{lab} spline ({"clean" if clean else "raw"})')
hm = [0.5, 1.0, 2.0]; ax[0].plot(hm, [simN[f'h={h}|ccmp']['classes']['all']['rho_median'] for h in hm], color=INK, ls='--', marker='x', label='model spline (noise-free, Gaussian)')
po = bint['bintu2018_IMR90_chr21_28-30Mb']['poly']; ax[0].plot([p['s_Mb'] for p in po], [p['mean'] / p['s_Mb'] for p in po], color=SER[4], lw=1.2, label='Bintu polyline E|Δr|/D (raw)')
ax[0].set(xscale='log', yscale='log', xlabel='knot spacing h or sampling D (Mb)', ylabel='effective contour ρ = L/Δg (µm/Mb)', title='D  Resolution dependence of "contour length"')
ax[0].legend(fontsize=6.8, loc='upper right')
# V2 kappa quantile bars
rows = []
for nm, lab in [('su2020_IMR90_chr2_250kb', 'chr2'), ('su2020_IMR90_chr2p_rep', 'chr2p'), ('su2020_IMR90_chr21_50kb', 'chr21'), ('su2020_IMR90_chr21_50kb_cellcycle', 'chr21 G1')]:
    r = [x for x in emp if x['name'] == nm and abs(x['h'] - 0.5) < 0.03 and 'clean=True' in x['tag']][0]
    for cl in ['A', 'B']: rows.append((f'{lab} {cl}', r['classes'][cl]['kappa_q'], SER[0] if cl == 'A' else SER[1]))
for cl in ['A', 'B']: rows.append((f'model {cl}', simN['h=0.5|ccmp']['classes'][cl]['kappa_q'], INK))
for j, (lab, q, col) in enumerate(rows):
    ax[1].plot([q[1], q[7]], [j, j], color=col, lw=2, solid_capstyle='round'); ax[1].plot([q[3], q[5]], [j, j], color=col, lw=6, alpha=0.5, solid_capstyle='butt'); ax[1].plot(q[4], j, 'o', color=col, ms=6, mec='#fcfcfb', mew=1.5)
ax[1].set_yticks(range(len(rows))); ax[1].set_yticklabels([r[0] for r in rows], fontsize=8); ax[1].invert_yaxis()
ax[1].set(xscale='log', xlabel='per-unit κ at V2 (Mb/µm); dot median, thick IQR, thin 5–95%', title='E  V2 (≈0.5 Mb) unit compaction: A vs B')
ax[1].axvline(1.11, color=INK2, lw=1, ls='--'); ax[1].text(1.13, len(rows) - 0.6, 'recommended κ* = 1.11', fontsize=7.5, color=INK2)
V_ = json.load(open('results/validation_conditional_final.json'))
labs = [('su2020_IMR90_chr2_250kb', 'Su chr2'), ('su2020_IMR90_chr21_50kb', 'Su chr21'), ('wang2016_IMR90_chr21', 'Wang chr21'), ('wang2016_IMR90_chr22', 'Wang chr22')]
x = np.arange(len(labs)); wdt = 0.2
for k, (model, col) in enumerate([('neutral', SER[0]), ('warp', SER[2]), ('brownian', SER[1])]):
    y = [V_[f'{nm}|{model}|0.040']['cov90_xy'] for nm, _ in labs]
    ax[2].bar(x + (k - 1) * wdt, y, width=wdt * 0.9, color=col, label={'neutral': 'neutral multiscale GP', 'warp': 'GP + A/B warp', 'brownian': 'ideal (Brownian) chain'}[model])
ax[2].axhline(0.9, color=INK, lw=1, ls='--'); ax[2].set_xticks(x); ax[2].set_xticklabels([l for _, l in labs])
ax[2].set(ylim=(0.6, 1.0), ylabel='coverage of nominal 90% region (xy)', title='F  Held-out loci, anchors 1 per 25 Mb')
for k, (model, col) in enumerate([('neutral', SER[0]), ('warp', SER[2]), ('brownian', SER[1])]):
    for xi, (nm, _) in enumerate(labs):
        ax[2].text(xi + (k - 1) * wdt, 0.61, '%.2f' % V_[f'{nm}|{model}|0.040']['mean_lpd_xy'], rotation=90, fontsize=6.5, ha='center', va='bottom', color='#fcfcfb')
ax[2].legend(fontsize=7.5, loc='upper right'); ax[2].set_xlabel('bar labels: mean log predictive density per locus (xy); higher is better', fontsize=7.5)
fig.tight_layout(); fig.savefig('figures/fig2_contour_kappa_validation.png', dpi=170)
print('ok')
