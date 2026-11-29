import numpy as np

from arm_redundancy.sampler import null_direction, project, traverse


def test_null_direction(rng):
    J = rng.standard_normal((6, 7))
    v, s = null_direction(J)
    assert np.linalg.norm(J @ v) < 1e-10
    assert abs(np.linalg.norm(v) - 1.0) < 1e-12
    v2, _ = null_direction(J, -v)
    assert np.allclose(v2, -v)


def test_project_converges(targeted, rng):
    t, q0 = targeted
    q, it, ok = project(t, q0 + 0.05*rng.standard_normal(7))
    assert ok
    assert np.linalg.norm(t.residual(q)) < 1e-6


def test_project_no_mutation(targeted, rng):
    t, q0 = targeted
    q_in = q0 + 0.05*rng.standard_normal(7)
    q_copy = q_in.copy()
    project(t, q_in)
    assert np.array_equal(q_in, q_copy)


def test_find_seed(targeted):
    t, q0 = targeted
    assert np.linalg.norm(t.residual(q0)) < 1e-6
    assert t.in_limits(q0)


def test_traverse_on_manifold(targeted, samples):
    t, _ = targeted
    for x in samples:
        assert np.linalg.norm(t.residual(x)) < 1e-6
        assert t.in_limits(x)


def test_traverse_spacing(samples):
    d = np.linalg.norm(np.diff(samples, axis=0), axis=1)
    assert d.min() >= 0.5*0.1
    assert d.max() <= 1.1*0.1


def test_traverse_status(targeted):
    t, q0 = targeted
    _, info = traverse(t, q0, beta=0.1)
    assert info['status'] in ('closed', 'arc')
    assert 'max_steps' not in info['end_reasons']


def test_beta_scaling(targeted):
    t, q0 = targeted
    n_fine = traverse(t, q0, beta=0.1)[1]['n']
    n_coarse = traverse(t, q0, beta=0.5)[1]['n']
    assert n_fine > 2*n_coarse


def test_clamped_seed_in_limits(targeted, rng):
    t, _ = targeted
    from arm_redundancy.sampler import gauss_newton_seed
    for _ in range(20):
        q, ok = gauss_newton_seed(t, t.random_q(rng), clamp=True)
        assert t.in_limits(q)
        if ok:
            assert np.linalg.norm(t.residual(q)) < 1e-6
