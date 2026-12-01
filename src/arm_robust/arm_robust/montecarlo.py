import numpy as np
import pinocchio as pin
from arm_robust.cc_rrt import steer
from arm_robust.noise_model import steady_state
from arm_robust.risk import box_cov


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
    for box in boxes:
        lo, hi = box[0], box[1]
        inside = np.all((p > lo - r[:, None]) & (p < hi + r[:, None]), axis=1)
        if inside.any():
            return True

    return False


def mc_collision_rate(task, spheres, path, A, c, P_w, dt, boxes, n_runs, rng, max_step=np.inf, v_max=0.5,
                      P_c=None, m0=None, P0=None):
    Q = [steer(path[0], path[1], max_step, v_max, dt)]
    for k in range(1, len(path) - 1):
        Q.append(steer(path[k], path[k+1], max_step, v_max, dt)[1:])
    Q = np.vstack(Q)

    if m0 is None or P0 is None:
        m_inf, P_inf = steady_state(A, c, P_w)
        m0 = m_inf if m0 is None else m0
        P0 = P_inf if P0 is None else P0

    N = len(Q) - 1
    n = len(c)
    r = np.concatenate([r for _, _, r in spheres])
    W = rng.multivariate_normal(np.zeros(n), P_w, size=(n_runs, N))

    run_boxes = [[] for _ in range(n_runs)]
    for box in boxes:
        lo, hi, P_cj = box_cov(box, P_c)
        shift = np.zeros((n_runs, 3)) if P_cj is None else rng.multivariate_normal(np.zeros(3), P_cj, size=n_runs)
        for j in range(n_runs):
            run_boxes[j].append((lo + shift[j], hi + shift[j]))

    E = rng.multivariate_normal(m0, P0, size=n_runs)
    hits = np.zeros((n_runs, N + 1), dtype=bool)
    for k in range(N + 1):
        for j in range(n_runs):
            hits[j, k] = in_collision(sphere_centres(task, spheres, Q[k] + E[j]), r, run_boxes[j])
        if k < N:
            E = E@A.T + c + W[:, k]

    return {'p_path': hits.any(axis=1).mean(), 'p_step': hits.mean(axis=0), 'n_runs': n_runs}
