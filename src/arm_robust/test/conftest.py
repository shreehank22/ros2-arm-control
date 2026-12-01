from pathlib import Path

import numpy as np
import pytest

from arm_redundancy.task import FR3PoseTask
from arm_robust.collision_model import link_spheres
from arm_robust.noise_model import load_logs, fit_error_model, steady_state

LOG_DIR = Path(__file__).resolve().parents[3] / 'docs' / 'media' / 'fr3_trajectories' / 'logs'
Q_READY = np.array([0, -0.785, 0, -2.356, 0, 1.571, 0.785])


@pytest.fixture(scope='session')
def task():
    return FR3PoseTask()


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture(scope='session')
def spheres():
    return [s for s in link_spheres() if s[0] != 'fr3_link0']


@pytest.fixture(scope='session')
def logs():
    paths = sorted(LOG_DIR.glob('*.csv'))
    if not paths:
        pytest.skip('tracking logs not found in %s' % LOG_DIR)
    return load_logs([str(p) for p in paths])


@pytest.fixture(scope='session')
def noise(logs):
    A, c, P_w, dt = fit_error_model(logs)
    m_inf, P_inf = steady_state(A, c, P_w)
    return {'A': A, 'c': c, 'P_w': P_w, 'dt': dt, 'm_inf': m_inf, 'P_inf': P_inf}


@pytest.fixture
def q_ready():
    return Q_READY.copy()
