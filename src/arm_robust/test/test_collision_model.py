import os

import numpy as np
import pytest

from ament_index_python.packages import get_package_share_directory
from arm_robust.collision_model import load_stl, fit_spheres, link_spheres, sphere_world

MESH = os.path.join(get_package_share_directory('arm_sim'), 'meshes', 'robots', 'fr3', 'collision')


def test_load_stl_rejects_non_stl(tmp_path):
    p = tmp_path / 'bad.stl'
    p.write_bytes(b'solid ascii\n' + b'x' * 200)
    with pytest.raises(ValueError):
        load_stl(str(p))


@pytest.mark.parametrize('i', range(8))
def test_spheres_cover_every_vertex(i):
    V = load_stl(os.path.join(MESH, 'link%d.stl' % i))
    C, r = fit_spheres(V, 4)
    assert C.shape == (4, 3) and r.shape == (4,)
    gap = (np.linalg.norm(V[:, None] - C[None], axis=2) - r[None]).min(axis=1)
    assert gap.max() <= 1e-12


def test_link_spheres_frames(task):
    S = link_spheres()
    assert len(S) == 9
    assert all(task.model.existFrame(name) for name, _, _ in S)


def test_sphere_jacobian_finite_difference(task, spheres, q_ready):
    p, r, J = sphere_world(task, spheres, q_ready)
    assert p.shape == (len(r), 3) and J.shape == (len(r), 3, 7)
    h = 1e-6
    E = np.eye(7)
    Jn = np.stack([(sphere_world(task, spheres, q_ready + h*E[i])[0]
                    - sphere_world(task, spheres, q_ready - h*E[i])[0]) / (2*h)
                   for i in range(7)], axis=-1)
    assert np.abs(Jn - J).max() < 1e-8
