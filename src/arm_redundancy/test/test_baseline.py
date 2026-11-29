import numpy as np

from arm_redundancy import baseline as B
from arm_redundancy.gpis import GPIS


def line(n=101):
    G = np.zeros((n, 7))
    G[:, 0] = np.linspace(0, 1, n)
    return G


def test_true_distance_known():
    q = np.zeros(7)
    q[0], q[1] = 0.5, 0.3
    assert abs(B.true_distance(line(), q)[0] - 0.3) < 1e-12


def test_manifold_coverage_known():
    G = line()
    X = G[G[:, 0] <= 0.5]
    assert abs(B.manifold_coverage(X, G, eps=1e-9) - 51/101) < 1e-12


def test_max_gap_known():
    G = line()
    X = G[[0, -1]]
    assert abs(B.max_gap(X, G) - 0.5) < 1e-12


def test_coverage_volume_ball():
    eps = 0.5
    v_ball = 16*np.pi**3/105*eps**7
    v = B.coverage_volume(np.zeros((1, 7)), np.random.default_rng(0), eps=eps, n_mc=200000)
    assert abs(v - v_ball)/v_ball < 0.05


def test_random_ik_samples(targeted, rng):
    t, _ = targeted
    R, info = B.random_ik_samples(t, rng, n=3, max_tries=300)
    assert info['n'] == len(R)
    assert info['attempts'] >= info['n']
    for q in R:
        assert np.linalg.norm(t.residual(q)) < 1e-6
        assert t.in_limits(q)


def test_distance_rmse_finite(targeted, samples, rng):
    t, q0 = targeted
    G, _ = B.dense_ground_truth(t, q0)
    rmse, bins = B.distance_rmse(GPIS(samples, ell=0.5, sigma=1e-2), G, rng)
    assert np.isfinite(rmse)
    assert len(bins) == 4
