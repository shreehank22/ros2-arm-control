"""FR3 6-D end-effector pose task: residual r(q) and its Jacobian (Ishigaki et al., Eq. 3, 5)."""

import os

from ament_index_python.packages import get_package_share_directory
import numpy as np
import pinocchio as pin

FINGER_JOINTS = ('fr3_finger_joint1', 'fr3_finger_joint2')


def default_urdf_path():
    """Return the path of the FR3 URDF installed by arm_sim."""
    package_share_directory = get_package_share_directory('arm_sim')
    urdf_path = os.path.join(package_share_directory, 'urdf', 'fr3.urdf')
    return urdf_path


class FR3PoseTask:
    """Task map f(q) = end-effector pose of the FR3 arm, with the fingers locked."""

    def __init__(self, urdf_path=None, ee_frame='fr3_hand_tcp'):
        """Load the URDF and build a 7-joint model with the finger joints locked."""
        self.full_model = pin.buildModelFromUrdf(default_urdf_path() if urdf_path is None else urdf_path)

        finger_ids = [self.full_model.getJointId(name) for name in FINGER_JOINTS]
        self.model = pin.buildReducedModel(self.full_model, finger_ids, pin.neutral(self.full_model))

        self.data = self.model.createData()

        self.ee_frame_id = self.model.getFrameId(ee_frame)
        self.q_lo = self.model.lowerPositionLimit.copy()
        self.q_hi = self.model.upperPositionLimit.copy()
        self.nq = self.model.nq
        self.target_pose = None

    def set_target_pose(self, target_pose):
        """Set the target pose (pin.SE3 or 4x4 homogeneous matrix)."""
        if isinstance(target_pose, pin.SE3):
            self.target_pose = target_pose.copy()

        elif isinstance(target_pose, np.ndarray) and target_pose.shape == (4, 4):
            self.target_pose = pin.SE3(target_pose)

        else:
            raise ValueError('Target pose must be a pin.SE3 or a 4x4 homogeneous matrix.')

    def fk(self, q):
        """Return the end-effector pose in the world frame."""
        pin.forwardKinematics(self.model, self.data, q)
        pin.updateFramePlacement(self.model, self.data, self.ee_frame_id)
        return self.data.oMf[self.ee_frame_id].copy()

    def residual(self, q):
        """Return the pose error r(q) = log6(T*^-1 T(q)) in the end-effector frame (Eq. 3)."""
        err = self.target_pose.actInv(self.fk(q))
        return pin.log6(err).vector.copy()

    def jacobian(self, q):
        """Return the Jacobian of residual(q): Jlog6(err) @ J_local (6 x nq)."""
        err = self.target_pose.actInv(self.fk(q))
        J = pin.computeFrameJacobian(self.model, self.data, q, self.ee_frame_id, pin.LOCAL)
        
        return pin.Jlog6(err)@J

    def in_limits(self, q, tol=0.0):
        
        """Return True if every joint is within its limits (widened by tol)."""
        return bool(np.all(q >= self.q_lo - tol) and np.all(q <= self.q_hi + tol))

    def random_q(self, rng):
        """Return a uniform random configuration inside the joint limits."""
        return rng.uniform(self.q_lo, self.q_hi)
