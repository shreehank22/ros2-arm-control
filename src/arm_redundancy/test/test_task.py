import numpy as np


def fd_jacobian(task, q, h=1e-6):
    return np.column_stack([(task.residual(q + h*e) - task.residual(q - h*e))/(2*h) for e in np.eye(task.nq)])


def test_reduced_model(task):
    assert task.nq == 7
    assert task.model.frames[task.ee_frame_id].name == 'fr3_hand_tcp'


def test_residual_zero_at_target(task, rng):
    for _ in range(10):
        q = task.random_q(rng)
        task.set_target_pose(task.fk(q))
        assert np.linalg.norm(task.residual(q)) < 1e-12


def test_jacobian_matches_fd(task, rng):
    for _ in range(10):
        q = task.random_q(rng)
        task.set_target_pose(task.fk(q))
        q1 = q + 0.3*rng.standard_normal(task.nq)
        assert np.abs(task.jacobian(q1) - fd_jacobian(task, q1)).max() < 1e-6


def test_target_4x4_equals_se3(task, rng):
    q = task.random_q(rng)
    T = task.fk(task.random_q(rng))
    task.set_target_pose(T)
    r_se3 = task.residual(q)
    task.set_target_pose(T.homogeneous)
    assert np.allclose(task.residual(q), r_se3)


def test_in_limits_tol(task):
    q = task.q_hi + 1e-4
    assert not task.in_limits(q)
    assert task.in_limits(q, tol=1e-3)


def test_random_q(task):
    q1 = task.random_q(np.random.default_rng(5))
    q2 = task.random_q(np.random.default_rng(5))
    assert task.in_limits(q1)
    assert np.array_equal(q1, q2)
