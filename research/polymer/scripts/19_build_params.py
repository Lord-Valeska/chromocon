"""Assemble the CCMP calibration parameter file (code/ccmp_params_v1.json) from the analysis outputs."""
import json, numpy as np, glob
P = json.load(open('results/gp_state_fit_ell3_100.json'))['components']
fit = json.load(open('results/gp_state_fit_ell3_100.json'))
warp_all = json.load(open('results/warp_allpairs_fit.json'))
simN = json.load(open('results/contour/gp_spline_sim_neutral.json')); simW = json.load(open('results/contour/gp_spline_sim_warp_recommended.json'))
emp = []
for f in ['results/contour/spline_units_ab_su2020_IMR90_chr2_250kb.json'] + sorted(glob.glob('results/contour/spline_units_ab_*.json')):
    for r in json.load(open(f)):
        if r not in emp: emp.append(r)
bond = json.load(open('results/bond_correlations.json')); chord = json.load(open('results/chord_exceedance.json'))
val = json.load(open('results/validation_conditional_final.json')); nf = json.load(open('results/noise_fiber.json'))
def V(s, X):  # per-axis MSD, noise-free, neutral unless X given for meso
    return 2 * sum(P[k]['c_axis'] * (1 - np.exp(-(s / P[k]['ell_Mb']) ** P[k]['alpha'])) for k in ['1', '3', X])
def Vw(s, w): return 2 * sum(P[k]['c_axis'] * (1 - np.exp(-((w if k == 'N' else 1.0) * s / P[k]['ell_Mb']) ** P[k]['alpha'])) for k in ['1', '3', 'N'])
# ---------- empirical V2/V1/V0 summary (cleaned, per-unit), pooled over Su sequential datasets
def emp_tab(h):
    out = {}
    for r in emp:
        if abs(r['h'] - h) / h < 0.05 and 'clean=True' in r['tag'] and 'bintu' not in r['name']:
            out[r['name']] = {cl: dict(kappa_median=v['kappa_median'], kappa_q05=v['kappa_q'][1], kappa_q95=v['kappa_q'][7], kappa_q025=v['kappa_q'][0], kappa_q975=v['kappa_q'][8], logkappa_sd=v['logkappa_sd'], n_units=v['n_units']) for cl, v in r['classes'].items()}
    return out
E = {h: emp_tab(h) for h in [0.5, 1.0, 2.0]}
# non-Gaussian correction: empirical(chr2 clean)/model(imr90-matched) in rho at each h
corr = {}
for h in [0.5, 1.0, 2.0]:
    m = simN[f'h={h}|imr90']['classes']['all']['rho_median']; e = 1 / E[h]['su2020_IMR90_chr2_250kb']['all']['kappa_median']
    corr[h] = e / m
def rec_band(h, cls='all', sim=simN):
    c = sim[f'h={h}|ccmp']['classes'][cls]; f = corr[h]
    kq = np.array(c['kappa_q']) / f   # kappa scales inversely with rho
    # widen log-spread to the pooled empirical sd (empirical sd / model sd)
    sd_emp = np.mean([E[h][k]['all']['logkappa_sd'] for k in E[h]]); sd_mod = c['logkappa_sd']
    med = kq[4]; lk = np.log(kq / med) * (sd_emp / sd_mod)
    q = med * np.exp(lk)
    return dict(kappa_median=float(med), rho_median=float(1 / med), band90=[float(q[1]), float(q[7])], band95=[float(q[0]), float(q[8])],
                logkappa_sd=float(sd_emp), model_logkappa_sd=float(sd_mod), non_gaussian_rho_correction=float(f))
params = {
 'name': 'CCMP effective polymer and compaction calibration', 'version': 'v1-proposal', 'date': '2026-11-24',
 'status': 'CALIBRATION_PROPOSAL_NOT_FROZEN (requires user approval and PGP1f transfer check before use as frozen CCMP input)',
 'reference_cells': 'IMR90 (ATCC CCL-186, human fetal lung fibroblast, 46,XX); public tracing data only; no PGP1f IGS data used',
 'units': {'genomic': 'Mb', 'length': 'um', 'kappa': 'Mb/um', 'rho': 'um/Mb', 'variance': 'um^2 per axis'},
 'spline_convention': 'clamped cubic B-spline, uniform knots h (V2 h~0.5 Mb); calibration curve = interpolation of the chromosome at the Greville abscissae; unit = knot span; kappa_k = Dg_k / int ||Gamma||',
 'gp_model': {
   'form': 'Gamma(g)=mu + Y_S(g) + Y_M(tau(g)) + Y_T(g) [+ u(g) Z]; per-axis independent in the nuclear frame; k_m(d)=c_m exp(-(d/ell_m)^alpha_m)',
   'components': {
     'S_short': dict(c_axis=P['1']['c_axis'], ell_Mb=P['1']['ell_Mb'], alpha=P['1']['alpha'], axes='isotropic', evidence='E (fit to cleaned IMR90 xy variograms)'),
     'M_meso': dict(c_axis=P['N']['c_axis'], ell_Mb=P['N']['ell_Mb'], alpha=P['N']['alpha'], axes='isotropic', warped=True, evidence='E'),
     'T_territory': dict(c_axis_xy_IMR90=P['3']['c_axis'], ell_Mb=P['3']['ell_Mb'], alpha=P['3']['alpha'], axes='nuclear-geometry scaled (see transfer)', evidence='E (ell fixed at 100 Mb; c, alpha fitted)')},
   'reference_fit_rms_log_error': fit['rms_log_resid'],
   'measurement_nugget_per_axis_msd_IMR90': fit['nuggets'],
   'nugget_for_prior': 0.0,
   'translation_variance_tau0_sq_um2': 'large (e.g. 25-100) for FIT-anchored copies (flat translation); 0 + nuclear-support placement for unanchored copies',
   'warp': {'default_neutral': {'A': 1.0, 'B': 1.0, 'N': 1.0},
            'optional_AB': {'A': 1.05, 'B': 0.80, 'N': 1.0, 'evidence': 'E (all-pair fits, Su chr2/chr2p/chr21); weak: no consistent held-out gain',
                            'per_dataset': {k: dict(w_A=v['warp_seg']['w_A'], w_B=v['warp_seg']['w_B'], c_seg=v['warp_seg']['c_seg']) for k, v in warp_all.items()}}},
   'c_seg_polarisation': {'default': 0.0, 'optional': 0.005, 'range': [0.003, 0.014], 'evidence': 'E (weak)'},
 },
 'transfer_to_PGP1f': {
   'local_components': 'S and M used unchanged (assumption A: fibroblast local folding transferable; no PGP1f tracing used)',
   'territory_rule': 'c_T,a = c_T_xy_IMR90 * lambda_a / lambda_ref, a = nuclear principal axes of M_N (second moments of support voxels); lambda_ref = 15.7 um^2',
   'IMR90_nuclear_second_moments_um2': {'major_xy': 25.5, 'minor_xy': 5.8, 'z': 0.42, 'source': 'Su2020 genome-scale loci spread (median over cells)'},
   'IMR90_nuclear_volume_literature_um3': '381 +/- 157 (Sanborn 2015 PNAS)',
   'optional_global_length_scale': '(V_PGP1f / V_IMR90)^(1/3) applied to sqrt(c) of all components -- OFF by default (not validated)'},
 'derived': {}, 'recommended_compaction': {}, 'evidence_legend': {'M': 'direct measurement', 'D': 'theoretical derivation', 'E': 'empirical estimate / fit to data', 'A': 'assumption (unverified)'}}
# derived step statistics (neutral, noise-free, isotropic 3D)
D = {}
for h in [0.5, 1.0, 2.0]:
    v = V(h, 'N'); v2 = V(2 * h, 'N'); rms = np.sqrt(3 * v)
    D[f'{h}Mb'] = dict(msd3d=3 * v, rms_step=float(rms), mean_step_gaussian=float(np.sqrt(8 / (3 * np.pi)) * rms),
                       bond_corr_C1_model=float(v2 / (2 * v) - 1), midpoint_innovation_var_per_axis=float(V(h, 'N') - V(2 * h, 'N') / 4),  # 2*gamma(h)-gamma(2h)/2 with gamma=V/2
                       bond_corr_C1_empirical={k.split('|')[0] + '|' + k.split('|')[3]: round(vv['C1'], 3) for k, vv in bond.items() if f'D={h}' in k and '|clean|' in k})
params['derived']['step_statistics_neutral'] = D
params['derived']['msd3d_neutral_and_optional_warp'] = [dict(s_Mb=s, N=float(3 * V(s, 'N')), A_warp=float(3 * Vw(s, 1.05)), B_warp=float(3 * Vw(s, 0.80))) for s in [0.05, 0.1, 0.25, 0.5, 1, 2, 3, 5, 10, 20, 50, 100]]
params['derived']['empirical_spline_units_clean'] = {str(h): E[h] for h in E}
params['derived']['model_spline_units'] = {k: v['classes'] for k, v in simN.items()}
params['derived']['model_spline_units_optional_warp'] = {k: v['classes'] for k, v in simW.items()}
params['derived']['multi_unit_rho_quantiles_V2_neutral'] = simN['h=0.5|ccmp']['multi_unit']
params['derived']['chord_exceedance'] = chord['exceed']
params['derived']['ideal_chain_grid'] = nf['ideal_chain_grid']
params['recommended_compaction'] = {
  'V2_0.5Mb': {'neutral': rec_band(0.5), 'A': rec_band(0.5), 'B': rec_band(0.5),
               'note': 'A and B share the neutral target and band: IMR90 data show no consistent A/B difference at 0.5 Mb (|diff|<=5%, sign varies by dataset); evidence E'},
  'V1_1Mb_generation_only': {'neutral': rec_band(1.0), 'A_warp': rec_band(1.0, 'A', simW), 'B_warp': rec_band(1.0, 'B', simW)},
  'V0_2Mb_generation_only': {'neutral': rec_band(2.0), 'A_warp': rec_band(2.0, 'A', simW), 'B_warp': rec_band(2.0, 'B', simW),
                             'empirical_B_over_A_rho_ratio_range': [0.82, 0.91]},
  'score_mapping': 'none at V2 (per-unit median log kappa vs eig500 slopes -0.034..+0.022, |r|<=0.29, inconsistent sign)',
  'neutral_fallback': 'use V2 neutral target/band for unresolved bins (identical to A/B at V2)'}
params['validation_conditional'] = val
json.dump(params, open('code/ccmp_params_v1.json', 'w'), indent=1)
for k in ['V2_0.5Mb', 'V1_1Mb_generation_only', 'V0_2Mb_generation_only']:
    for cl, r in params['recommended_compaction'][k].items():
        if isinstance(r, dict): print(k, cl, {kk: (np.round(vv, 3).tolist() if isinstance(vv, (list, float)) else vv) for kk, vv in r.items()})
print(json.dumps(D, indent=0)[:1500])
