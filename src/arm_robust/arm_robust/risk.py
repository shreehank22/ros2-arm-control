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

def config_risk(task,spheres,q,P,boxes,P_c=None):
    if P_c is None:
        P_c = np.zeros((3,3))

    p,r,Jp = sphere_world(task,spheres,q)

    delta = 0.0

    for i in range(len(p)):

        sum_s = Jp[i]@P@Jp[i].T
        
        for box in boxes:
            lo,hi,P_cj = box_cov(box, P_c)
            delta += box_risk(p[i], r[i], sum_s+P_cj, lo, hi)

    return delta

def path_risk(task,spheres,Q,A,c,P_w,m0,P0,boxes,P_c=None):
    
    if P_c is None:
        P_c = np.zeros((3,3))

    m, P = propogate(A,c,P_w,m0,P0,len(Q)-1)

    n = len(Q)
    delta = np.zeros(n)

    for k in range(n):
        delta[k] = config_risk(task,spheres,Q[k]+m[k],P[k],boxes,P_c)

    return delta, m[-1], P[-1]

def offline_feasible(task,spheres,q,P,boxes,p_safe,P_c=None):

    if P_c is None:
        P_c = np.zeros((3,3))

    p,r,Jp = sphere_world(task,spheres,q)

    B = len(p)*len(boxes)
    if B == 0:
        return True
    gamma = (1 - p_safe)/B
    k = np.sqrt(2)*erfinv(1 - 2*gamma)

    for i in range(len(p)):

        sum_s = Jp[i]@P@Jp[i].T

        for box in boxes:
            lo,hi,P_cj = box_cov(box, P_c)
            ok = False
            for ax in range(3):
                b_bar = k*np.sqrt(sum_s[ax,ax]+P_cj[ax,ax])
                v_plus = p[i][ax] - (hi[ax] + r[i])
                v_minus = (lo[ax] - r[i]) - p[i][ax]
                if v_plus >= b_bar or v_minus >= b_bar:
                    ok = True
                    break
            if not ok:
                return False

    return True

def path_feasible_offline(task,spheres,Q,A,c,P_w,m0,P0,boxes,p_safe,P_c=None):

    m, P = propogate(A,c,P_w,m0,P0,len(Q)-1)

    for k in range(len(Q)):
        if not offline_feasible(task,spheres,Q[k]+m[k],P[k],boxes,p_safe,P_c):
            return False, m[-1], P[-1]

    return True, m[-1], P[-1]
