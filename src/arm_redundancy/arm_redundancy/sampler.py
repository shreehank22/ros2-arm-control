import time
import numpy as np


def null_direction(J,v_prev=None):

    _,S,Vh = np.linalg.svd(J, full_matrices=True)

    v = Vh[-1,:]

    if v_prev is not None and v@v_prev < 0:
        v = -v

    return v, S[-1]

def project(task,q,eps=1e-6,max_iter= 20):

    q = q.copy()
    for i in range(max_iter):
        r = task.residual(q)

        if np.linalg.norm(r) < eps:
            return q, i, True

        J = task.jacobian(q)

        dq = -np.linalg.pinv(J)@r
        q += dq

    return q, max_iter, np.linalg.norm(task.residual(q)) < eps

def gauss_newton_seed(task, q0, eps=1e-6, max_iter=100, damping = 1e-4, clamp=True):

    q = q0.copy()
    for i in range(max_iter):
        r = task.residual(q)
        J = task.jacobian(q)

        if np.linalg.norm(r) < eps:
            return q, True

        A = J.T@J + damping*np.eye(J.shape[1])
        b = -J.T@r
        dq = np.linalg.solve(A,b)
        q += dq

        if clamp:
            q = np.clip(q, task.q_lo, task.q_hi)

    return q, False

def find_seed(task,rng,tries=50,**kw):

    for i in range(tries):
        q,success = gauss_newton_seed(task, task.random_q(rng), **kw)
        if success and task.in_limits(q):
            return q

    raise RuntimeError('Failed to find a seed in {} tries'.format(tries))

def _walk(task,q_seed,v0,beta,eps,max_steps):

    samples = [q_seed]
    q = q_seed
    v_prev = v0
    proj_iters = 0
    min_sigma = np.inf
    for i in range(max_steps):
        v, s = null_direction(task.jacobian(q), v_prev)
        min_sigma = min(min_sigma, s)

        q_new, it, ok = project(task, q + beta*v, eps)
        proj_iters += it

        if not ok:
            return samples, 'proj_fail', proj_iters, min_sigma

        if not task.in_limits(q_new):
            return samples, 'limit', proj_iters, min_sigma

        if len(samples) > 3 and np.linalg.norm(q_new - q_seed) < beta:
            return samples, 'closed', proj_iters, min_sigma

        samples.append(q_new)
        q = q_new
        v_prev = v

    return samples, 'max_steps', proj_iters, min_sigma

def traverse(task,q_seed,beta=0.5,eps=1e-6,max_steps=2000):

    t0 = time.perf_counter()
    v0, _ = null_direction(task.jacobian(q_seed))

    fwd, end_f, it_f, s_f = _walk(task, q_seed, v0, beta, eps, max_steps)

    if end_f == 'closed':
        samples = fwd
        status = 'closed'
        reasons = [end_f]
        iters = it_f
        min_sigma = s_f
    else:
        bwd, end_b, it_b, s_b = _walk(task, q_seed, -v0, beta, eps, max_steps)
        samples = bwd[::-1] + fwd[1:]
        status = 'arc'
        reasons = [end_f, end_b]
        iters = it_f + it_b
        min_sigma = min(s_f, s_b)

    samples = np.array(samples)
    info = {'status': status, 'end_reasons': reasons, 'n': len(samples),
            'time_ms': 1e3*(time.perf_counter() - t0), 'proj_iters': iters,
            'min_sigma': min_sigma}

    return samples, info

