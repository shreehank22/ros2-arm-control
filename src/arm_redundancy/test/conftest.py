import numpy as np
import pytest

from arm_redundancy.task import FR3PoseTask
from arm_redundancy.sampler import find_seed, traverse


@pytest.fixture(scope='module')
def task():
    return FR3PoseTask()


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture(scope='module')
def targeted():
    t = FR3PoseTask()
    r = np.random.default_rng(1)
    t.set_target_pose(t.fk(t.random_q(r)))
    return t, find_seed(t, r)


@pytest.fixture(scope='module')
def samples(targeted):
    t, q0 = targeted
    return traverse(t, q0, beta=0.1)[0]
