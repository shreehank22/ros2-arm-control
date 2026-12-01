import time
import numpy as np
from arm_robust.risk import path_risk


def steer(q_from,q_to,max_step,v_max,dt):

    d = q_to - q_from
    if np.abs(d).max() == 0:
        return q_from[None]
    d = d*min(1.0, max_step/np.abs(d).max())

    T = np.max(np.abs(d)/v_max)
    n = max(1, int(np.ceil(T/dt)))

    Q = q_from + np.linspace(0, 1, n+1)[:, None]*d

    return Q

def plan(task,spheres,q_start,q_goal,A,c,P_w,dt,boxes,P_c=None,p_safe=0.99,max_step=0.2,v_max=0.5,goal_bias=0.1,tol=0.05,iters=3000,rng=None):

    if rng is None:
        rng = np.random.default_rng()

    t0 = time.perf_counter()
    Qn = [np.asarray(q_start, dtype=float)]
    M = [np.zeros(len(q_start))]
    Pn = [np.zeros((len(q_start), len(q_start)))]
    parent = [-1]
    rejected = 0

    for it in range(iters):
        q_s = q_goal if rng.random() < goal_bias else task.random_q(rng)

        i = int(np.argmin(np.linalg.norm(np.array(Qn) - q_s, axis=1)))
        Q = steer(Qn[i], q_s, max_step, v_max, dt)

        if len(Q) < 2 or not task.in_limits(Q[-1]):
            continue

        delta, m_new, P_new = path_risk(task, spheres, Q, A, c, P_w, M[i], Pn[i], boxes, P_c)

        if delta.max() > 1 - p_safe:
            rejected += 1
            continue

        Qn.append(Q[-1])
        M.append(m_new)
        Pn.append(P_new)
        parent.append(i)

        if np.abs(Q[-1] - q_goal).max() < tol:
            j = len(Qn) - 1
            idx = [j]
            while parent[j] != -1:
                j = parent[j]
                idx.append(j)
            path = [Qn[j] for j in idx[::-1]]
            info = {'ok': True, 'iters': it + 1, 'nodes': len(Qn), 'rejected': rejected,
                    'time_s': time.perf_counter() - t0, 'P_goal': P_new}
            return path, info

    info = {'ok': False, 'iters': iters, 'nodes': len(Qn), 'rejected': rejected,
            'time_s': time.perf_counter() - t0, 'P_goal': None}
    return None, info



