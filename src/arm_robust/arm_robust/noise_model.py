import csv 
import numpy as np 
import scipy
from scipy.linalg import solve_discrete_lyapunov



def load_logs(paths):
    logs = []
    for path in paths:
        with open(path) as f:
            reader = csv.reader(f)
            header = next(reader)
            rows = list(reader)

        data = np.array(rows, dtype=float)

        des = [header.index('q_des_fr3_joint%d' % j) for j in range(1, 8)]
        meas = [header.index('q_meas_fr3_joint%d' % j) for j in range(1, 8)]

        t = data[:,header.index('t')]
        logs.append((t, data[:, des], data[:, meas]))

    return logs

def fit_error(logs):
    errors = []
    for t, des, meas in logs:
        error = meas - des
        errors.append(error)

    errors = np.concatenate(errors, axis=0)
    mean = np.mean(errors, axis=0)
    cov = np.cov(errors, rowvar=False)

    return mean, cov

def fit_error_model(logs, a_max=0.999):
    E0, E1, dts = [], [], []
    for t, des, meas in logs:
        e = meas - des
        E0.append(e[:-1])
        E1.append(e[1:])
        dts.append(np.diff(t))

    E0 = np.vstack(E0)
    E1 = np.vstack(E1)

    n = E0.shape[1]
    a = np.zeros(n)
    c = np.zeros(n)
    W = np.zeros_like(E1)
    for j in range(n):
        X = np.column_stack([E0[:, j], np.ones(len(E0))])
        (a[j], c[j]), *_ = np.linalg.lstsq(X, E1[:, j], rcond=None)
        a[j] = min(a[j], a_max)
        W[:, j] = E1[:, j] - a[j]*E0[:, j]

    P_w = np.cov(W, rowvar=False)

    mean, cov = fit_error(logs)
    c = (1 - a)*mean
    D = np.sqrt(np.diag(cov)*(1 - a**2)/np.diag(P_w))
    P_w = D[:, None]*P_w*D[None, :]

    dt = float(np.median(np.concatenate(dts)))

    return np.diag(a), c, P_w, dt


def propogate(A,C, P_w, m0, P0, n):
    m0 = np.asarray(m0)
    P0 = np.asarray(P0)
    m = np.zeros((n+1, len(m0)))
    P = np.zeros((n+1, len(m0), len(m0)))

    m[0] = m0
    P[0] = P0

    for k in range(n):
        m[k+1] = A@m[k] + C
        P[k+1] = A@P[k]@A.T + P_w

    return m, P

def steady_state(A,C,P_w):
    n = A.shape[0]

    if not np.abs(np.linalg.eigvals(A)).max() < 1:
        raise ValueError('A is not stable')

    c = np.linalg.solve(np.eye(n) - A, C)
    P = scipy.linalg.solve_discrete_lyapunov(A, P_w)

    return c, P



    