import numpy as np
import pytest

from arm_robust.cc_rrt import steer, plan
from arm_robust.risk import path_risk

E = np.eye(7)


@pytest.mark.parametrize('dq, max_step, n_rows, end', [
    (0.3*E[3], 0.5, 61, 0.3*E[3]),
    (0.3*E[3], 0.2, 41, 0.2*E[3]),
    (0.1*E[0] + 0.3*E[3], 0.2, 41, (0.2/3)*E[0] + 0.2*E[3]),
    (0*E[0], 0.2, 1, 0*E[0]),
])
def test_steer_cases(q_ready, dq, max_step, n_rows, end):
    Q = steer(q_ready, q_ready + dq, max_step, 0.5, 0.01)
    assert Q.shape == (n_rows, 7)
    assert np.allclose(Q[0], q_ready)
    assert np.allclose(Q[-1] - q_ready, end)


def test_plan_free_space(task, spheres, q_ready, noise):
    n = noise
    goal = q_ready.copy()
    goal[0] = 1.2
    path, info = plan(task, spheres, q_ready, goal, n['A'], n['c'], n['P_w'], n['dt'], [],
                      iters=500, rng=np.random.default_rng(0))
    assert info['ok'] and path is not None
    assert np.allclose(path[0], q_ready)
    assert np.abs(path[-1] - goal).max() < 0.05
    assert all(task.in_limits(q) for q in path)
    steps = [np.abs(path[k+1] - path[k]).max() for k in range(len(path) - 2)]
    assert len(steps) == 0 or max(steps) <= 0.2 + 1e-9
    assert info['goal_tries'] >= 1


def test_plan_without_goal_connect_caps_every_step(task, spheres, q_ready, noise):
    n = noise
    goal = q_ready.copy()
    goal[0] = 1.2
    path, info = plan(task, spheres, q_ready, goal, n['A'], n['c'], n['P_w'], n['dt'], [],
                      iters=500, rng=np.random.default_rng(0), goal_connect=False)
    assert info['ok'] and info['goal_tries'] == 0
    steps = [np.abs(path[k+1] - path[k]).max() for k in range(len(path) - 1)]
    assert max(steps) <= 0.2 + 1e-9


def test_plan_n_near_one_matches_single_nearest(task, spheres, q_ready, noise):
    n = noise
    goal = q_ready.copy()
    goal[0] = 1.2
    post = [(np.array([0.321, 0.204, 0.0]), np.array([0.421, 0.304, 0.45]))]
    path, info = plan(task, spheres, q_ready, goal, n['A'], n['c'], n['P_w'], n['dt'], post,
                      rng=np.random.default_rng(0), n_near=1, goal_connect=False,
                      m0=np.zeros(7), P0=np.zeros((7, 7)))
    assert (info['iters'], info['nodes'], info['rejected'], info['skipped']) == (47, 46, 2, 0)


def test_plan_path_satisfies_chance_constraint(task, spheres, q_ready, noise):
    n = noise
    goal = q_ready.copy()
    goal[0] = 1.2
    post = [(np.array([0.321, 0.204, 0.0]), np.array([0.421, 0.304, 0.45]))]
    Pc = 0.002**2*np.eye(3)
    path, info = plan(task, spheres, q_ready, goal, n['A'], n['c'], n['P_w'], n['dt'], post, Pc,
                      p_safe=0.99, iters=500, rng=np.random.default_rng(0))
    assert info['ok']
    m, P = n['m_inf'], n['P_inf']
    for k in range(len(path) - 1):
        Q = steer(path[k], path[k+1], np.inf, 0.5, n['dt'])
        d, m, P = path_risk(task, spheres, Q, n['A'], n['c'], n['P_w'], m, P, post, Pc)
        assert d.max() <= 0.01
