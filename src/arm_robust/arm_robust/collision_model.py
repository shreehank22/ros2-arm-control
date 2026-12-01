import os
import numpy as np
from ament_index_python.packages import get_package_share_directory
import pinocchio as pin


def load_stl(path):
    N = int(np.fromfile(path, np.uint32, 1, offset=80)[0])

    if os.path.getsize(path) != 84 + 50*N:
        raise ValueError('%s is not a binary STL' % path)

    rec = np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('attr', '<u2')])
    d = np.fromfile(path, rec, N, offset=84)
    V = np.unique(d['v'].reshape(-1, 3), axis=0)

    return V.astype(float)

def fit_spheres(V,k):

    mu = np.mean(V, axis=0)
    V = V-mu
    U,S,Vh = np.linalg.svd(V, full_matrices=False)

    # project every vector onto the axis 

    u = Vh[0]
    t = V@u
    L = t.max() - t.min()
    h = L/k

    C = []
    A = []
    R = []
    for j in range(k):

        C.append(mu+(t.min()+h*(j+0.5))*u)

        A.append(np.linalg.norm(V[(t>=t.min()+h*j) & ((t<t.min()+h*(j+1)) | (j==k-1))] - (t.min()+h*(j+0.5))*u, axis=1).max()
                 if np.any((t>=t.min()+h*j) & ((t<t.min()+h*(j+1)) | (j==k-1))) else 0)
        
        R.append(np.linalg.norm(V[(t>=t.min()+h*j) & ((t<t.min()+h*(j+1)) | (j==k-1))] - (t.min()+h*(j+0.5))*u, axis=1).mean()
                 if np.any((t>=t.min()+h*j) & ((t<t.min()+h*(j+1)) | (j==k-1))) else 0)

    return np.array(C), np.array(A)

def link_spheres(mesh_dir=None,k=4):
    if mesh_dir is None:
        mesh_dir = os.path.join(get_package_share_directory('arm_sim'), 'meshes')

    links = [('fr3_link%d' % i, 'robots/fr3/collision/link%d.stl' % i) for i in range(8)]
    links.append(('fr3_hand', 'robot_ee/franka_hand_white/collision/hand.stl'))

    spheres = []
    for name, rel in links:
        V = load_stl(os.path.join(mesh_dir, rel))
        C, r = fit_spheres(V, k)
        spheres.append((name, C, r))

    return spheres

def sphere_world(task,spheres,q):
    pin.forwardKinematics(task.model, task.data, q)
    pin.updateFramePlacements(task.model, task.data)

    P = []
    Rad = []
    Jp = []
    for name, C, r in spheres:
        f = task.model.getFrameId(name)
        R = task.data.oMf[f].rotation
        T = task.data.oMf[f].translation
        Jf = pin.computeFrameJacobian(task.model, task.data, q, f, pin.LOCAL_WORLD_ALIGNED)

        for c, rad in zip(C, r):
            Rc = R@c
            P.append(Rc + T)
            Rad.append(rad)
            Jp.append(Jf[:3] - pin.skew(Rc)@Jf[3:])

    return np.array(P), np.array(Rad), np.array(Jp)

