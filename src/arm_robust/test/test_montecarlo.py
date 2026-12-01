import numpy as np

from arm_robust.cc_rrt import steer
from arm_robust.collision_model import sphere_world
from arm_robust.montecarlo import sphere_centres, in_collision, mc_collision_rate


def test_centres_match_sphere_world(task, spheres, q_ready):
    p, _, _ = sphere_world(task, spheres, q_ready)
    assert np.allclose(sphere_centres(task, spheres, q_ready), p)


def test_in_collision():
    p = np.array([[0.0, 0.0, 0.0]])
    r = np.array([0.1])
    assert in_collision(p, r, [(np.array([0.05, -1, -1]), np.array([1, 1, 1]))])
    assert not in_collision(p, r, [(np.array([0.15, -1, -1]), np.array([1, 1, 1]))])


def test_clear_path_has_no_collisions(task, spheres, q_ready, noise):
    n = noise
    qb = q_ready.copy()
    qb[0] += 0.2
    far = [(np.array([2.0, 2.0, 0.0]), np.array([2.5, 2.5, 0.5]))]
    res = mc_collision_rate(task, spheres, [q_ready, qb], n['A'], n['c'], n['P_w'], n['dt'],
                            far, 20, np.random.default_rng(0))
    assert res['p_path'] == 0.0 and len(res['p_step']) == len(steer(q_ready, qb, 0.2, 0.5, n['dt']))


def test_path_inside_box_always_collides(task, spheres, q_ready, noise):
    n = noise
    qb = q_ready.copy()
    qb[0] += 0.2
    p, _, _ = sphere_world(task, spheres, q_ready)
    hand = p[-2]
    box = [(hand - 0.01, hand + 0.01)]
    res = mc_collision_rate(task, spheres, [q_ready, qb], n['A'], n['c'], n['P_w'], n['dt'],
                            box, 10, np.random.default_rng(0))
    assert res['p_path'] == 1.0 and res['p_step'][0] == 1.0
