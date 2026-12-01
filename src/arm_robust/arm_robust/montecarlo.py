import numpy as np
import pinocchio as pin
from arm_robust.cc_rrt import steer


def sphere_centres(task, spheres, q):
    pin.forwardKinematics(task.model, task.data, q)
    pin.updateFramePlacements(task.model, task.data)

    P = []
    for name, C, r in spheres:
        f = task.model.getFrameId(name)
        M = task.data.oMf[f]
        P.append(C@M.rotation.T + M.translation)

    return np.vstack(P)


def in_collision(p, r, boxes):
    for lo, hi in boxes:
        inside = np.all((p > lo - r[:, None]) & (p < hi + r[:, None]), axis=1)
        if inside.any():
            return True

    return False


def mc_collision_rate(task, spheres, path, A, c, P_w, dt, boxes, n_runs, rng, max_step=0.2, v_max=0.5):
    Q = [steer(path[0], path[1], max_step, v_max, dt)]
    for k in range(1, len(path) - 1):
        Q.append(steer(path[k], path[k+1], max_step, v_max, dt)[1:])
    Q = np.vstack(Q)

    N = len(Q) - 1
    r = np.concatenate([r for _, _, r in spheres])
    W = rng.multivariate_normal(np.zeros(len(c)), P_w, size=(n_runs, N))

    E = np.zeros((n_runs, len(c)))
    hits = np.zeros((n_runs, N + 1), dtype=bool)
    for k in range(N + 1):
        for j in range(n_runs):
            hits[j, k] = in_collision(sphere_centres(task, spheres, Q[k] + E[j]), r, boxes)
        if k < N:
            E = E@A.T + c + W[:, k]

    return {'p_path': hits.any(axis=1).mean(), 'p_step': hits.mean(axis=0), 'n_runs': n_runs}
