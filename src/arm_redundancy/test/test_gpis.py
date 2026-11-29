import numpy as np
import pytest

from arm_redundancy.gpis import GPIS


@pytest.fixture(scope='module')
def gp(samples):
    return GPIS(samples, ell=0.5, sigma=1e-2)


def test_phi_on_samples(gp, samples):
    assert gp.phi(samples).min() > 0.99


def test_phi_midpoints(gp, samples):
    mid = 0.5*(samples[1:] + samples[:-1])
    assert gp.phi(mid).min() > 0.99


def test_phi_far(gp, samples):
    assert gp.phi(samples[0] + 2.0)[0] < 1e-6


def test_grad_matches_fd(gp, samples, rng):
    h = 1e-6
    for i in range(5):
        q = samples[rng.integers(len(samples))] + 0.3*rng.standard_normal(7)
        g_fd = np.array([(gp.phi(q + h*e)[0] - gp.phi(q - h*e)[0])/(2*h) for e in np.eye(7)])
        assert np.abs(gp.grad(q) - g_fd).max() < 1e-6


def test_distance(gp, samples, rng):
    assert gp.distance(samples).max() < 0.05
    direction = rng.standard_normal(7)
    direction /= np.linalg.norm(direction)
    Q = samples[len(samples)//2] + np.linspace(0.2, 1.0, 5)[:, None]*direction
    d = gp.distance(Q)
    assert np.all(d >= 0)
    assert np.all(np.diff(d) > 0)


def test_variance(gp, samples):
    v = gp.variance(samples)
    assert np.all(v >= 0) and np.all(v <= 1)
    assert v.max() < 1e-2
    assert gp.variance(samples[0] + 2.0)[0] > 0.99


def test_project_reduces_residual(gp, samples, targeted, rng):
    t, _ = targeted
    q = samples[len(samples)//2] + 0.3*rng.standard_normal(7)
    qp = gp.project(q)
    assert np.linalg.norm(t.residual(qp)) < 0.5*np.linalg.norm(t.residual(q))
