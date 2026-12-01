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


def _one_sphere(task, spheres_all):
    from arm_robust.collision_model import link_spheres
    h = [s for s in link_spheres() if s[0] == 'fr3_hand'][0]
    return [('fr3_hand', h[1][1:2], h[2][1:2])]


def test_offline_matches_online_for_one_pair_and_is_stricter_for_two(task, spheres, q_ready, noise):
    from arm_robust.risk import offline_feasible
    S1 = _one_sphere(task, spheres)
    p, r, _ = sphere_world(task, S1, q_ready)
    far = (np.array([5.0, 5, 5]), np.array([6.0, 6, 6]))
    P = noise['P_inf']
    for gap in (0.0005, 0.0015, 0.0025):
        lo = np.array([p[0][0] + r[0] + gap, -0.2, 0.3])
        box = (lo, lo + np.array([0.2, 0.4, 0.6]))
        d = config_risk(task, S1, q_ready, P, [box])
        for ps in (0.5, 0.9, 0.99):
            assert offline_feasible(task, S1, q_ready, P, [box], ps) == (d <= 1 - ps)
            if offline_feasible(task, S1, q_ready, P, [box, far], ps):
                assert d <= 1 - ps
    lo = np.array([p[0][0] + r[0] + 0.0005, -0.2, 0.3])
    box = (lo, lo + np.array([0.2, 0.4, 0.6]))
    assert offline_feasible(task, S1, q_ready, P, [box], 0.5)
    assert not offline_feasible(task, S1, q_ready, P, [box, far], 0.5)


def test_offline_deterministic_when_no_uncertainty(task, spheres, q_ready):
    from arm_robust.risk import offline_feasible
    S1 = _one_sphere(task, spheres)
    p, r, _ = sphere_world(task, S1, q_ready)
    Z = np.zeros((7, 7))
    for gap, expected in ((0.001, True), (-0.001, False)):
        lo = np.array([p[0][0] + r[0] + gap, -0.2, 0.3])
        assert offline_feasible(task, S1, q_ready, Z, [(lo, lo + np.array([0.2, 0.4, 0.6]))], 0.99) == expected


def test_path_feasible_offline_returns_propagated_state(task, spheres, q_ready, noise):
    from arm_robust.risk import path_feasible_offline
    n = noise
    qb = q_ready.copy()
    qb[3] += 0.3
    Q = q_ready + np.linspace(0, 1, 31)[:, None]*(qb - q_ready)
    ok, m_end, P_end = path_feasible_offline(task, spheres, Q, n['A'], n['c'], n['P_w'],
                                             np.zeros(7), np.zeros((7, 7)), [], 0.99)
    m, P = propogate(n['A'], n['c'], n['P_w'], np.zeros(7), np.zeros((7, 7)), 30)
    assert ok and np.allclose(m_end, m[-1]) and np.allclose(P_end, P[-1])


def test_per_box_covariance_matches_shared(task, spheres, q_ready, noise):
    from arm_robust.risk import offline_feasible
    lo, hi = np.array([0.4239, -0.5, 0.0]), np.array([0.6239, 0.5, 1.2])
    Pc = 0.002**2*np.eye(3)
    P = noise['P_inf']
    shared = config_risk(task, spheres, q_ready, P, [(lo, hi)], Pc)
    assert np.isclose(config_risk(task, spheres, q_ready, P, [(lo, hi, Pc)]), shared)
    assert np.isclose(config_risk(task, spheres, q_ready, P, [(lo, hi, None)], Pc), shared)
    for ps in (0.5, 0.9):
        assert offline_feasible(task, spheres, q_ready, P, [(lo, hi, Pc)], ps) == \
            offline_feasible(task, spheres, q_ready, P, [(lo, hi)], ps, Pc)


def test_per_box_covariance_only_affects_its_box(task, spheres, q_ready, noise):
    near = (np.array([0.4239, -0.5, 0.0]), np.array([0.6239, 0.5, 1.2]))
    far = (np.array([2.0, 2, 0]), np.array([2.5, 2.5, 0.5]))
    P = noise['P_inf']
    base = config_risk(task, spheres, q_ready, P, [near, far])
    assert np.isclose(config_risk(task, spheres, q_ready, P, [near, far + (0.01**2*np.eye(3),)]), base)
    assert config_risk(task, spheres, q_ready, P, [near + (0.002**2*np.eye(3),), far]) > base
