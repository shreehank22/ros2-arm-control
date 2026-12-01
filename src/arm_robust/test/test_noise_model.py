import numpy as np
import pytest

from arm_robust.noise_model import fit_error, propogate, steady_state


def test_logs_shapes(logs):
    assert len(logs) >= 1
    for t, q_des, q_meas in logs:
        assert t.ndim == 1
        assert q_des.shape == q_meas.shape == (len(t), 7)
        assert q_des.dtype == np.float64


def test_model_stable_and_dt(noise):
    a = np.diag(noise['A'])
    assert np.all(np.abs(a) < 1)
    assert abs(noise['dt'] - 0.01) < 1e-6


def test_steady_state_matches_data(logs, noise):
    mean, cov = fit_error(logs)
    assert np.allclose(noise['m_inf'], mean, atol=1e-9)
    assert np.allclose(np.diag(noise['P_inf']), np.diag(cov), rtol=1e-6)


def test_propagate_first_step_and_limit(noise):
    n = noise
    m, P = propogate(n['A'], n['c'], n['P_w'], np.zeros(7), np.zeros((7, 7)), 5000)
    assert m.shape == (5001, 7) and P.shape == (5001, 7, 7)
    assert np.allclose(P[1], n['P_w'])
    assert np.allclose(P[-1], n['P_inf'], rtol=1e-3)
    assert np.allclose(P[-1], P[-1].T)


def test_steady_state_rejects_unstable(noise):
    with pytest.raises(ValueError):
        steady_state(np.eye(7), noise['c'], noise['P_w'])
