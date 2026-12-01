import numpy as np
import pinocchio as pin
from scipy.special import erf, erfinv
from arm_robust.collision_model import sphere_world
from arm_robust.noise_model import propogate



def box_risk(p, r, Sigma, lo, hi):
    delta = 1.0
    for i in range(3):
        var = max(Sigma[i, i], 1e-18)
        for gap in (hi[i] + r - p[i], p[i] - lo[i] + r):
            prob = 0.5*(1 + erf(gap/np.sqrt(2*var)))
            delta = min(delta, prob)

    return delta

def box_cov(box, P_c):
    if len(box) > 2 and box[2] is not None:
        return box[0], box[1], box[2]
    return box[0], box[1], P_c

def box_arrays(boxes, P_c):
    lo = np.array([b[0] for b in boxes], dtype=float)
    hi = np.array([b[1] for b in boxes], dtype=float)
    pc = np.zeros((len(boxes), 3))
    for n, box in enumerate(boxes):
        P_cj = box_cov(box, P_c)[2]
        if P_cj is not None:
            pc[n] = np.diag(P_cj)
    return lo, hi, pc

def config_risk(task,spheres,q,P,boxes,P_c=None):
    if len(boxes) == 0:
        return 0.0

    p,r,Jp = sphere_world(task,spheres,q)
    lo,hi,pc = box_arrays(boxes, P_c)

    var = np.einsum('sij,jk,sik->si', Jp, P, Jp)
    s = np.sqrt(2*np.maximum(var[:,None,:] + pc[None], 1e-18))
    up = 0.5*(1 + erf((hi[None] + r[:,None,None] - p[:,None,:])/s))
    down = 0.5*(1 + erf((p[:,None,:] - lo[None] + r[:,None,None])/s))

    return float(np.minimum(np.minimum(up, down).min(axis=2), 1.0).sum())

def path_risk(task,spheres,Q,A,c,P_w,m0,P0,boxes,P_c=None):
    
    m, P = propogate(A,c,P_w,m0,P0,len(Q)-1)

    n = len(Q)
    delta = np.zeros(n)

    for k in range(n):
        delta[k] = config_risk(task,spheres,Q[k]+m[k],P[k],boxes,P_c)

    return delta, m[-1], P[-1]

def offline_feasible(task,spheres,q,P,boxes,p_safe,P_c=None):
    if len(boxes) == 0:
        return True

    p,r,Jp = sphere_world(task,spheres,q)
    lo,hi,pc = box_arrays(boxes, P_c)

    B = len(p)*len(boxes)
    gamma = (1 - p_safe)/B
    k = np.sqrt(2)*erfinv(1 - 2*gamma)

    var = np.einsum('sij,jk,sik->si', Jp, P, Jp)
    b_bar = k*np.sqrt(var[:,None,:] + pc[None])
    v_plus = p[:,None,:] - (hi[None] + r[:,None,None])
    v_minus = (lo[None] - r[:,None,None]) - p[:,None,:]
    ok = ((v_plus >= b_bar) | (v_minus >= b_bar)).any(axis=2)

    return bool(ok.all())

def path_feasible_offline(task,spheres,Q,A,c,P_w,m0,P0,boxes,p_safe,P_c=None):

    m, P = propogate(A,c,P_w,m0,P0,len(Q)-1)

    for k in range(len(Q)):
        if not offline_feasible(task,spheres,Q[k]+m[k],P[k],boxes,p_safe,P_c):
            return False, m[-1], P[-1]

    return True, m[-1], P[-1]
