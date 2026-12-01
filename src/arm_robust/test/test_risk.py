import numpy as np

from arm_robust.collision_model import sphere_world
from arm_robust.noise_model import propogate
from arm_robust.risk import box_risk, config_risk, path_risk

LO = np.array([1.0, -1.0, -1.0])
HI = np.array([2.0, 1.0, 1.0])


def test_box_risk_touching_is_half():
    p = np.array([1.0 - 0.1, 0, 0])
    assert abs(box_risk(p, 0.1, 1e-6*np.eye(3), LO, HI) - 0.5) < 1e-12


def test_box_risk_deterministic():
    Z = np.zeros((3, 3))
    assert box_risk(np.zeros(3), 0.1, Z, LO, HI) == 0.0
    assert box_risk(np.array([1.5, 0, 0]), 0.1, Z, LO, HI) == 1.0


def test_box_risk_bounds_monte_carlo(rng):
    p = np.array([0.88, 0.0, 0.0])
    S = np.diag([0.01, 0.02, 0.02])**2
    r = 0.1
    bound = box_risk(p, r, S, LO, HI)
    X = rng.multivariate_normal(p, S, 400000)
    hit = np.all((X > LO - r) & (X < HI + r), axis=1).mean()
    assert 0.01 < bound < 0.1
    assert hit <= bound + 3*np.sqrt(bound/400000)


def test_config_risk_adds_over_boxes(task, spheres, q_ready, noise):
    b1 = (np.array([0.4239, -0.5, 0.0]), np.array([0.6239, 0.5, 1.2]))
    b2 = (np.array([0.3, -0.5, 0.0]), np.array([0.6, 0.5, 1.2]))
    P = noise['P_inf']
    d1 = config_risk(task, spheres, q_ready, P, [b1], 0.002**2*np.eye(3))
    d2 = config_risk(task, spheres, q_ready, P, [b2])
    both = config_risk(task, spheres, q_ready, P, [b1, b2], 0.002**2*np.eye(3))
    assert np.isclose(both, d1 + config_risk(task, spheres, q_ready, P, [b2], 0.002**2*np.eye(3)))
    p, r, _ = sphere_world(task, spheres, q_ready)
    lo, hi = b2
    n_in = np.all((p > lo - r[:, None]) & (p < hi + r[:, None]), axis=1).sum()
    assert abs(d2 - n_in) < 1e-6
    assert config_risk(task, spheres, q_ready, np.zeros((7, 7)), [b1]) == 0.0


def test_path_risk_matches_propagate(task, spheres, q_ready, noise):
    n = noise
    qb = q_ready.copy()
    qb[3] += 0.3
    Q = q_ready + np.linspace(0, 1, 51)[:, None]*(qb - q_ready)
    d, m_end, P_end = path_risk(task, spheres, Q, n['A'], n['c'], n['P_w'],
                                np.zeros(7), np.zeros((7, 7)), [])
    m, P = propogate(n['A'], n['c'], n['P_w'], np.zeros(7), np.zeros((7, 7)), 50)
    assert d.shape == (51,) and np.all(d == 0)
    assert np.allclose(m_end, m[-1]) and np.allclose(P_end, P[-1])
