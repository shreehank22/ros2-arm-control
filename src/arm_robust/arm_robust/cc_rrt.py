import time
import numpy as np
from arm_robust.risk import path_risk, path_feasible_offline
from arm_robust.noise_model import steady_state


def steer(q_from,q_to,max_step,v_max,dt):

    d = q_to - q_from
    if np.abs(d).max() == 0:
        return q_from[None]
    d = d*min(1.0, max_step/np.abs(d).max())

    T = np.max(np.abs(d)/v_max)
    n = max(1, int(np.ceil(T/dt)))

    Q = q_from + np.linspace(0, 1, n+1)[:, None]*d

    return Q

def plan(task,spheres,q_start,q_goal,A,c,P_w,dt,boxes,P_c=None,p_safe=0.99,max_step=0.2,v_max=0.5,goal_bias=0.1,tol=0.05,iters=3000,rng=None,mode='online',n_near=5,m0=None,P0=None,goal_connect=True):

    if rng is None:
        rng = np.random.default_rng()

    if m0 is None or P0 is None:
        m_inf, P_inf = steady_state(A, c, P_w)
        m0 = m_inf if m0 is None else m0
        P0 = P_inf if P0 is None else P0

    t0 = time.perf_counter()
    Qn = [np.asarray(q_start, dtype=float)]
    M = [np.asarray(m0, dtype=float)]
    Pn = [np.asarray(P0, dtype=float)]
    parent = [-1]
    Dmax = [0.0]
    rejected = 0
    skipped = 0
    goal_tries = 0

    def check(Q, i):
        if mode == 'offline':
            ok, m_new, P_new = path_feasible_offline(task, spheres, Q, A, c, P_w, M[i], Pn[i], boxes, p_safe, P_c)
            return ok, 0.0, m_new, P_new
        delta, m_new, P_new = path_risk(task, spheres, Q, A, c, P_w, M[i], Pn[i], boxes, P_c)
        return delta.max() <= 1 - p_safe, delta.max(), m_new, P_new

    def add(q, i, m_new, P_new, d_edge):
        Qn.append(q)
        M.append(m_new)
        Pn.append(P_new)
        parent.append(i)
        Dmax.append(max(Dmax[i], d_edge))

    def done(it):
        j = len(Qn) - 1
        idx = [j]
        while parent[j] != -1:
            j = parent[j]
            idx.append(j)
        path = [Qn[j] for j in idx[::-1]]
        info = {'ok': True, 'iters': it + 1, 'nodes': len(Qn), 'rejected': rejected,
                'skipped': skipped, 'goal_tries': goal_tries, 'time_s': time.perf_counter() - t0,
                'P_goal': Pn[-1], 'Dmax_goal': Dmax[-1]}
        return path, info

    for it in range(iters):
        q_s = q_goal if rng.random() < goal_bias else task.random_q(rng)

        order = np.argsort(np.linalg.norm(np.array(Qn) - q_s, axis=1))[:n_near]

        for i in order:
            if Dmax[i] > 0 and rng.random() < Dmax[i]:
                skipped += 1
                continue

            Q = steer(Qn[i], q_s, max_step, v_max, dt)

            if len(Q) < 2 or not task.in_limits(Q[-1]):
                break

            ok, d_edge, m_new, P_new = check(Q, i)

            if not ok:
                rejected += 1
                continue

            add(Q[-1], i, m_new, P_new, d_edge)

            if np.abs(Q[-1] - q_goal).max() < tol:
                return done(it)

            if goal_connect:
                j = len(Qn) - 1
                Qg = steer(Qn[j], q_goal, np.inf, v_max, dt)
                goal_tries += 1
                if len(Qg) >= 2 and task.in_limits(Qg[-1]):
                    ok_g, d_g, m_g, P_g = check(Qg, j)
                    if ok_g:
                        add(Qg[-1], j, m_g, P_g, d_g)
                        return done(it)

            break

    info = {'ok': False, 'iters': iters, 'nodes': len(Qn), 'rejected': rejected,
            'skipped': skipped, 'goal_tries': goal_tries, 'time_s': time.perf_counter() - t0,
            'P_goal': None, 'Dmax_goal': None}
    return None, info



