"""Task A -- prior statistical preservation on external IMR90 data sets via the v2 forward measurement model.
Models (identical forward model, same seeds and chain count):
  A  legacy CCMP-v2-N (random increment scaling)      B  legacy CCMP-v2-AB
  C  legacy with eta frozen at its mean (N and AB)    -> diffusion-mechanism diagnostic
  D  bounded time-change N (candidate)               E  bounded time-change AB (w_B folding; no density compensation)
  E_comp bounded AB with the B offset that equalises 500-kb density through the warp (shows the A/B tension)
  D_fixed bounded N with eta frozen
Statistics are stratified by the TRUE 500-kb A/B labels of each data set.  chr2 = training set of the v4 recalibration;
chr2p replicate, chr21 50 kb, chr21 G1 = external development validation.
usage: python v4_04_prior_stats.py <dataset> [n_chains]"""
import os, sys, json, time
import numpy as np
ROOT = '/home/user/ab_compaction_calibration'
sys.path.insert(0, f'{ROOT}/v4/code'); sys.path.insert(0, f'{ROOT}/v4/scripts')
import v4_forward as F


def candidate_params():
    return json.load(open(f'{ROOT}/v4/results/v4_03_calibration_chr2.json'))['params']


def comp_offset(p):
    """B offset delta' (in eta units) that equalises the 500-kb unit contour of homogeneous A and B regions (Greville level)."""
    from v4_01_mapping import Geo, edges, nu
    from ccmp_v4_bounded import BoundedModel
    pp = dict(p); pp['sigma_e'] = 0.0; pp['sigma_a'] = 0.0
    def L(lab, d, n=200):
        m = BoundedModel(edges, [lab] * nu, pp)
        X, _ = m.sample_prior(np.random.default_rng(3), n, eta=np.full((n, nu), d))
        return Geo(m).stats(X)[0]
    LA = L('A', 0.0)
    ds_ = np.linspace(0.0, 0.8, 9)
    gap = np.array([np.log(L('B', d) / LA) for d in ds_])
    return float(np.interp(0.0, gap, ds_))


def specs(p, dcomp):
    pc = dict(p); pc['delta'] = {'A': 0.0, 'B': dcomp, 'U': (1 - F.PA) * dcomp}
    return {'A_legacy_N': dict(family='legacy', variant='N'), 'B_legacy_AB': dict(family='legacy', variant='AB'),
            'C_legacy_N_fixed': dict(family='legacy', variant='N', eta_fixed=True), 'C_legacy_AB_fixed': dict(family='legacy', variant='AB', eta_fixed=True),
            'D_bounded_N': dict(family='bounded', variant='N', p=p), 'E_bounded_AB': dict(family='bounded', variant='AB', p=p),
            'E_comp_bounded_AB': dict(family='bounded', variant='AB', p=pc), 'D_bounded_N_fixed': dict(family='bounded', variant='N', p=p, eta_fixed=True)}


if __name__ == '__main__':
    nm = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    t0 = time.time()
    p = candidate_params()
    dcomp = comp_offset(p)
    ds = F.load_dataset(nm)
    out = dict(dataset=nm, n_chains=n, role='training (v4 recalibration)' if nm == 'su2020_IMR90_chr2_250kb' else 'external development validation',
               E_comp_delta_B=dcomp, empirical=F.empirical_full(ds), models={})
    for name, sp in specs(p, dcomp).items():
        t1 = time.time()
        out['models'][name] = F.model_stats(ds, sp, n, seed=2024)
        print(name, '%.0fs' % (time.time() - t1), flush=True)
    json.dump(out, open(f'{ROOT}/v4/results/v4_04_prior_{nm}.json', 'w'), indent=1)
    E = out['empirical']
    keys = ['rho_median', 'rho_sdlog', 'rho_q05', 'rho_q95', 'rho_q99', 'P_rho_gt2', 'rho_lag1', 'rho_median_A', 'rho_median_B', 'logRL_W2_all',
            'logRL_W4_all', 'dlogRL_W4_A_minus_B', 'logRL_W4_mixed', 'corr_logL_logRL_W4', 'MSD_0.5', 'MSD_2.0', 'MSD_10.0', 'msdxy_20', 'msdxy_80',
            'msdxy_160', 'msdxy_240', 'msdz_80', 'rg2_xy_per_axis', 'ree2_xy_per_axis']
    print('%-20s %9s ' % ('stat', 'data') + ' '.join('%11s' % k[:11] for k in out['models']))
    for k in keys:
        if k in E:
            print('%-20s %9.4f ' % (k, E[k]) + ' '.join('%11.4f' % out['models'][m].get(k, np.nan) for m in out['models']))
    print('done %.0fs' % (time.time() - t0))
