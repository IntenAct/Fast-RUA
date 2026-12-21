# Adapted from PEAR for Fast-RUA (Apache-2.0).
"""piper station and RUA tool poses and bounded numerical IK."""

import threading
import time
from dataclasses import dataclass

import numpy as np

from ....geometry import angle_between
from ..frames import Frames, finger_flip
from ..layout import LAYOUT
from .collision import URDF


class UnreachablePoseError(ValueError):
    def __init__(self, reason, limits, closest):
        super().__init__(reason)
        self.limits, self.closest = tuple(limits), closest


@dataclass(frozen=True)
class IKResult:
    ok: bool
    q: np.ndarray
    pos_err_m: float
    ori_err_rad: float
    flipped: bool = False
    limits_hit: tuple = ()
    reason: str = ""


class Kinematics:
    """Solve at the TCP using PEAR's bounded multistart search and analytic log Jacobian."""

    MAX_WRIST_CHANGE_RAD = 1.9
    IK_CPU_SLICE_S = 0.005
    CAN_YIELD_S = 0.0005

    def __init__(self, robot_config):
        import pinocchio as pin

        self.robot_config = robot_config
        geometry = robot_config.geometry
        self.model = pin.buildModelFromUrdf(str(URDF))
        if list(self.model.names)[1:] != [f"joint{i}" for i in range(1, 7)] or self.model.nq != 6:
            raise ValueError("Unexpected joints in the piper description")
        self.pin = pin
        self._local = threading.local()
        self.frames = Frames(geometry)
        tool = self.frames.link6_from_tool
        self.tool = pin.SE3(tool[:3, :3], tool[:3, 3])

    def _base(self, arm):
        return np.array([0, (0.5 - LAYOUT.arms.index(arm)) * self.robot_config.geometry.base_spacing_m, 0.0])

    def fk_link6_station(self, arm, q):
        self.local_pose(arm, q)
        pose = self.data.oMi[6].homogeneous.copy()
        pose[:3, 3] += self._base(arm)
        return pose

    def fk_rua_pose(self, arm, q):
        return self.frames.world_from_station @ self.pose(arm, q)

    @property
    def data(self):
        # Camera FK and IK can use the same immutable model with independent scratch space.
        if not hasattr(self._local, "data"):
            self._local.data = self.model.createData()
        return self._local.data

    def local_pose(self, arm: str, arm_positions: np.ndarray) -> np.ndarray:
        """TCP in this arm's base frame. Can be inspected before measuring the other base."""
        q = np.asarray(arm_positions, dtype=float)[:6]
        if arm not in LAYOUT.arms or q.shape != (6,) or not np.isfinite(q).all():
            raise ValueError("Expected six finite piper joint angles")
        self.pin.forwardKinematics(self.model, self.data, q)
        return (self.data.oMi[6] * self.tool).homogeneous

    def pose(self, arm: str, arm_positions: np.ndarray) -> np.ndarray:
        if self.robot_config.geometry.base_spacing_m is None:
            raise ValueError("Measure geometry.base_spacing_m before computing station poses")
        pose = self.local_pose(arm, arm_positions)
        pose[:3, 3] += self._base(arm)
        return pose

    def solve_ik(
        self, arm, q_seed, target_rua_pose, *, allow_finger_flip=False, max_wrist_change_rad=MAX_WRIST_CHANGE_RAD
    ):
        return self.ik_candidates(
            arm, q_seed, target_rua_pose, allow_finger_flip=allow_finger_flip, max_wrist_change_rad=max_wrist_change_rad
        )[0]

    def ik_candidates(
        self, arm, q_seed, target_rua_pose, *, allow_finger_flip=False, max_wrist_change_rad=MAX_WRIST_CHANGE_RAD
    ):
        q = np.asarray(q_seed, float)[:6]
        target = self.frames.station_from_world @ target_rua_pose
        results = []
        for flipped in [False, True] if allow_finger_flip else [False]:
            rotation = target[:3, :3]
            if flipped:
                rotation = finger_flip(rotation)
            limits, reason = (), ""
            try:
                x = self.solve(arm, q, target[:3, 3], rotation, max_wrist_change_rad=max_wrist_change_rad)
            except UnreachablePoseError as error:
                limits, reason, x = error.limits, str(error), error.closest
            pose = self.pose(arm, x)
            results.append(
                IKResult(
                    not reason,
                    x,
                    float(np.linalg.norm(pose[:3, 3] - target[:3, 3])),
                    angle_between(pose[:3, :3], rotation),
                    flipped,
                    limits,
                    reason,
                )
            )
        return sorted(results, key=lambda r: (not r.ok, np.linalg.norm(r.q - q)))

    def jacobian(self, x, rotation):
        # Geometric Jacobian at the fingertip, with the SO(3) log derivative for the orientation residual.
        local = self.pin.computeJointJacobian(self.model, self.data, x, 6)
        self.pin.forwardKinematics(self.model, self.data, x)
        axis = self.data.oMi[6].rotation
        point = 10 * axis @ (local[:3] - self.pin.skew(self.tool.translation) @ local[3:])
        error = axis @ self.tool.rotation @ rotation.T
        angular = self.pin.Jlog3(error) @ error.T @ axis @ local[3:]
        return np.vstack([point, angular, 1.0e-4 * np.eye(6)])

    def solve(self, arm, q, position, rotation, *, max_wrist_change_rad=MAX_WRIST_CHANGE_RAD):
        """Solve from measured joints first. Trust-region regularization limits steps at a singular wrist."""
        from scipy.optimize import least_squares

        geometry = self.robot_config.geometry
        lo, hi = self.robot_config.arms[arm].task_bounds
        # Dense multistart searches compete with both Python CAN decoders.
        # Count planning thread CPU across successive solves, including short ones.
        live = self.robot_config.backend == "socketcan"
        if live and not hasattr(self._local, "yield_at"):
            self._local.yield_at = time.thread_time() + self.IK_CPU_SLICE_S

        def residual(x):
            if live and time.thread_time() >= self._local.yield_at:
                time.sleep(self.CAN_YIELD_S)
                self._local.yield_at = time.thread_time() + self.IK_CPU_SLICE_S
            pose = self.pose(arm, x)
            return np.r_[10 * (pose[:3, 3] - position), self.pin.log3(pose[:3, :3] @ rotation.T), 1.0e-4 * (x - q)]

        def reached(x):
            e = residual(x)
            return (
                np.linalg.norm(e[:3]) <= 10 * geometry.position_residual_m
                and np.linalg.norm(e[3:6]) <= geometry.rotation_residual_rad
            )

        # Prefer exact zero on a return to the folded pose.
        zero = np.zeros(6)
        if reached(zero) and np.max(np.abs(q[3::2])) <= max_wrist_change_rad:
            return zero
        solutions, attempts = [], []
        for seed in (
            q,
            [q[0], 0.55, -0.5, 0, 0.2, 0],
            [q[0], 1.4, -1.3, 0, 0.9, 0],
            [q[0], 1.2, -0.6, 0, -0.7, 0],
        ):
            result = least_squares(
                residual,
                np.clip(seed, lo, hi),
                jac=lambda x: self.jacobian(x, rotation),
                bounds=(lo, hi),
                method="trf",
                max_nfev=60,
                gtol=1e-10,
            )
            x = result.x
            attempts.append(result)
            if np.max(np.abs(x[3::2] - q[3::2])) > max_wrist_change_rad or not reached(x):
                continue
            solutions.append(x)
            if np.max(np.abs(x - q)) < 0.8:
                break
        if solutions:
            return min(solutions, key=lambda x: np.linalg.norm(x - q))

        best = min(attempts, key=lambda result: result.cost)
        limits = [
            f"J{i + 1} {end} limit"
            for end, bound in (("lower", lo), ("upper", hi))
            for i in np.flatnonzero(np.abs(best.x - bound) < 1e-5)
        ]
        if np.max(np.abs(best.x[3::2] - q[3::2])) > max_wrist_change_rad:
            limits.append("J4/J6 step limit")
        reason = "No continuous solution"
        if limits:
            reason += ". Closest strict candidate reached " + ", ".join(limits)
        raise UnreachablePoseError(reason, limits, best.x)
