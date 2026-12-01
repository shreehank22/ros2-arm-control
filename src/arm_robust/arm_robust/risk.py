import numpy as np
import pinocchio as pin
from scipy.special import erf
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

def config_risk(task,spheres,q,P,boxes,P_c=None):
    if P_c is None:
        P_c = np.zeros((3,3))

    p,r,Jp = sphere_world(task,spheres,q)

    delta = 0.0

    for i in range(len(p)):

        sum_s = Jp[i]@P@Jp[i].T+P_c
        
        for lo,hi in boxes:
            delta += box_risk(p[i], r[i], sum_s, lo, hi)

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



    

