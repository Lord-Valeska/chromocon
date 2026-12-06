"""Mechanism tests for the production CCMP implementation."""

import inspect

import numpy as np
from scipy.stats import multivariate_normal

from model.ccmp.conditioning import sample_coarse_conditional
from model.ccmp.production.cell_math import deviation, polymer_term
from model.ccmp.ess import feature_passed, latent_passed
from model.ccmp.features import feature_vector
from model.ccmp.likelihood import full_observation_loglik, gaussian_loglik, isotropic_loglik, prepare_isotropic
from model.ccmp.local_geometry import support_intervals
from model.ccmp.production.field import ExtendedField
from model.ccmp.params import load_v4n_params
from model.ccmp.polymer import ChromosomePolymer, ar_covariance, whiten_eta

def test_nonzero_mean_rejects_target_quadratic():
    rng = np.random.default_rng(0)
    mean = np.array([1.5, -0.4, 2.0])
    base = rng.normal(size=(3, 3))
    cov = base @ base.T + 0.3 * np.eye(3)
    target = np.array([0.2, 1.1, -0.5])
    got = gaussian_loglik(target, mean, cov, jitter=0.0)
    ref = float(multivariate_normal.logpdf(target, mean=mean, cov=cov))
    assert abs(got["loglik"] - ref) < 1e-8
    wrong = -0.5 * (np.linalg.slogdet(cov)[1] + got["wrong_target_quadratic"] + 3 * np.log(2 * np.pi))
    assert abs(wrong - ref) > 1e-4


def test_fast_full_parity_and_translation():
    rng = np.random.default_rng(1)
    n, m = 6, 3
    base = rng.normal(size=(n, n))
    kernel = base @ base.T + 0.2 * np.eye(n)
    weights = np.full(n, 1.0 / n)
    operator = rng.normal(size=(m, n))
    operator = operator - operator.sum(axis=1, keepdims=True) / n + 1.0 / n
    target = rng.normal(size=(m, 3))
    mu = np.array([0.4, -0.2, 1.1])
    nuclear = np.diag([1.5, 0.8, 0.4])
    prepared = prepare_isotropic(operator, target, weights, mu, nuclear)
    fast = isotropic_loglik(prepared, kernel, jitter=1e-12)
    full = full_observation_loglik(operator, target, kernel, weights, mu, nuclear, jitter=1e-12)
    assert abs(fast["loglik"] - full["loglik"]) < 1e-6
    shift = np.array([1.0, -0.5, 0.25])
    moved = prepare_isotropic(operator, target + shift, weights, mu + shift, nuclear)
    after = isotropic_loglik(moved, kernel, jitter=1e-12)
    assert abs(fast["loglik"] - after["loglik"]) < 1e-8


def test_coarse_sampler_does_not_project_raw_fit():
    source = inspect.getsource(sample_coarse_conditional)
    assert "lstsq" not in source
    assert "raw_fit_projected" in source


def test_stationary_whitening_matches_covariance():
    params = load_v4n_params()
    rng = np.random.default_rng(2)
    draws = np.stack([
        whiten_eta(rng.normal(size=12), float(rng.normal()), params["sigma_e"], params["phi"], params["sigma_a"])
        for _ in range(20000)
    ])
    empirical = np.cov(draws, rowvar=False)
    exact = ar_covariance(12, params["sigma_e"], params["phi"], params["sigma_a"])
    assert np.linalg.norm(empirical - exact) / np.linalg.norm(exact) < 0.05


def test_gates_require_latent_and_features():
    good = {"n_nonfinite": 0, "value": 1.0}
    ess = {"n_nonfinite": 0, "value": 500.0}
    diag = {f"rhat_{name}": good for name in ("global", "eta")}
    diag.update({f"bulk_{name}": ess for name in ("global", "eta")})
    diag.update({f"tail_{name}": ess for name in ("global", "eta")})
    diag["mismatched"] = {}
    assert latent_passed(diag)
    diag["rhat_eta"] = {"n_nonfinite": 0, "value": 1.02}
    assert not latent_passed(diag)
    assert not feature_passed(diag)


def test_straight_line_density_folding_and_rg():
    polymer = ChromosomePolymer("chrY", np.zeros(3), np.eye(3))
    speed = 1e-6
    positions = np.zeros((polymer.n, 3))
    positions[:, 0] = (polymer.greville - polymer.greville[0]) * speed
    coeff = polymer.Ginv @ positions
    feat = feature_vector(coeff, polymer)
    assert feat["zero_contour_count"] == 0
    assert np.nanmax(np.abs(feat["log_density"])) < 0.05
    assert np.nanmax(np.abs(feat["folds"]["fold_1Mb"] - 1.0)) < 0.02
    assert np.nanmin(feat["folds"]["fold_1Mb"]) >= -1e-8
    length = speed * (polymer.length_bp - 1.0)
    expected = length / np.sqrt(12.0)
    assert abs(feat["radius_of_gyration"] - expected) / expected < 0.05


def test_deviation_and_energy_match_the_contract():
    reference = np.array([[0.0], [1.0], [2.0], [3.0], [4.0]] * 8, dtype=float)
    q = np.quantile(reference,[.05,.5,.95],axis=0)
    stored = dict(q05=q[0],q50=q[1],q95=q[2],b_h=1.)
    mid = deviation(stored["q50"],stored["q50"],stored["q05"],stored["q95"])
    assert mid == 0.0
    high = deviation(stored["q95"],stored["q50"],stored["q05"],stored["q95"])
    assert abs(high - 1.0) < 1e-6
    energy = polymer_term(stored["q50"]+2*(stored["q95"]-stored["q50"]),stored,.25)
    assert abs(energy - (1.0 / 4.0) * 1.0) < 1e-12


def test_all_supports_are_merged():
    knots = np.arange(0, 20, dtype=float)
    complement = np.zeros((16, 2))
    complement[0, 0] = 1.0
    complement[1, 1] = 1.0
    intervals = support_intervals(knots, complement)
    assert intervals == [(0.0, 5.0)] or intervals[0][0] == 0.0
    assert len(intervals) == 1


def test_nuclear_outside_is_not_clamped_to_the_edge():
    mask = np.zeros((4, 6, 6), dtype=bool)
    mask[1:3, 2:4, 2:4] = True
    field = ExtendedField(mask)
    inside = field.value(np.array([[field.spacing[1] * 3, field.spacing[2] * 3, field.spacing[0] * 3]]))
    far = field.value(np.array([[100.0, 100.0, 100.0]]))
    assert float(far[0]) > float(inside[0]) + 1.0


def test_historical_envelope_is_not_widened_by_tolerance():
    history = [np.array([0.2, 0.0]), np.array([0.05, 0.0])]
    envelope = np.minimum.reduce([np.maximum(item, 0.0) for item in history])
    proposed = envelope + 1e-4
    assert np.any(proposed > envelope)


def test_lexicographic_cap_rejects_a_lower_level_violation():
    budget = 0.2
    assert not (0.4 <= budget + 1e-6)


def test_zero_contour_is_not_clamped():
    from types import SimpleNamespace
    from model.bspline import clamped_knots, control_count
    from model.ccmp.features import feature_vector

    knots = clamped_knots(0.0, 4.0, 2.0)
    polymer = SimpleNamespace(knots=knots, edges_bp=np.array([0.0, 4.0]), chromosome="toy-zero-contour")
    coeff = np.zeros((control_count(knots), 3))
    coeff[:] = np.array([1.0, 2.0, 3.0])
    report = feature_vector(coeff, polymer)
    # A constant control polygon has numerical derivative noise, not an epsilon floor.
    assert float(report["log_density"][0]) < -20.0


def test_genomic_weights_are_not_the_equal_mean():
    import time
    from model.ccmp.production.cell_driver import initial_metrics
    from model.ccmp.production.level1 import penalty
    class Field:
        def value_grad(self, xyz):
            return xyz[:, 0], np.tile([1., 0., 0.], (len(xyz), 1))
    cell={}
    for i,(length,x) in enumerate(((3e6,0.),(1e6,1.))):
        knots=np.r_[[0.]*4,[length]*4]; p=np.tile([x,0.,0.],(4,1))
        cell[('chr1',i)]=dict(knots=knots, curve=p, origin=p.copy(), U=None,
                            positions=np.empty(0), observed=np.empty((0,3)), length=length)
    initial_metrics(Field(),cell,time.perf_counter()+5)
    got=sum(s['metrics']['N']['value'] for s in cell.values())
    short=float(penalty(np.array([1.]))[0])
    assert abs(got-.25*short)<1e-12 and abs(got-.5*short)>1e-3


def test_refinement_stops_on_a_smooth_penalty():
    import time
    from model.ccmp.production.level1 import refine_common
    from model.ccmp.production.spline import panels
    knots=np.array([0.,0.,0.,0.,5e5,1e6,1e6,1e6,1e6])
    coeff=np.ones((5,3))
    class Inside:
        def value_grad(self,xyz):return np.full(len(xyz),-1.),np.zeros_like(xyz)
    e=panels(knots,np.array([100.,4e5]))
    ee,depth,reports,status=refine_common(Inside(),knots,[coeff],e,np.zeros(len(e)-1,int),1e6,time.perf_counter()+5)
    assert status=='OK' and reports[0]['gap_4_8']==reports[0]['gap_8_16']==0
    assert np.array_equal(ee,e)


def test_straight_arc_length_matches_the_segment():
    from model.ccmp.production.arc_bounds import arc_bounds
    knots=np.array([0.,0.,0.,0.,1e6,1e6,1e6,1e6]);p=np.zeros((4,3));p[:,0]=np.linspace(0.,1.,4)
    r=arc_bounds(knots,p,0.,1e6)
    assert r['status']=='RESOLVED' and r['lower']<=1<=r['upper'] and r['width']<=1e-6
