"""Compile a whole call before streaming any part of it.

The collision checker and the controller sample the same time functions. Grippers
can move independently because PEAR checks the full finger travel envelope.
"""

from __future__ import annotations

import math
from contextlib import nullcontext
from dataclasses import dataclass, replace
from itertools import product

import numpy as np
from scipy.interpolate import BSpline

from ....geometry import angle_between, exp_so3, homogeneous, slerp
from ..config import MotionLimits
from ..frames import finger_flip
from ..joint.trajectory import JointMove
from ..layout import LAYOUT, selected_arms
from .collision import CollisionChecker
from .kinematics import Kinematics


def arm_slice(arm):
    i = 7 * LAYOUT.arms.index(arm)
    return slice(i, i + 6)


@dataclass(frozen=True)
class TimedPath:
    """A Ruckig trajectory or a clamped spline, in seconds."""

    curve: object
    duration: float
    scale: float = 1.0
    stationary: tuple = ()

    def at_time(self, t):
        u = min(max(0.0, t), self.duration) / self.scale
        if isinstance(self.curve, BSpline):
            q, v, a = (self.curve(u, n) / self.scale**n for n in range(3))
            # A spline sum may perturb a constant coordinate by one ulp.
            # Preserve the exact previous command on every untouched axis.
            if self.stationary:
                i = list(self.stationary)
                q[i] = self.curve.c[0, i]
                v[i] = a[i] = 0.0
            return q, v, a
        return tuple(np.asarray(x) / self.scale**n for n, x in enumerate(self.curve.at_time(u)))

    @classmethod
    def line(cls, points, limits, period):
        # Convex combinations stay inside joint bounds. Tripled end controls give
        # zero speed and acceleration. Derivative control points bound each axis
        # across every knot span, including between successive 50 Hz commands.
        c = np.vstack([points[0], points[0], *points, points[-1], points[-1]])
        knots = np.r_[np.zeros(3), np.linspace(0, 1, len(c) - 2), np.ones(3)]
        curve = BSpline(knots, c, 3)
        duration = period
        for n, cap in enumerate(limits.motion_caps(), 1):
            ratio = np.max(np.abs(curve.derivative(n).c) / cap)
            duration = max(duration, float(ratio) ** (1 / n))
        if duration > JointMove.MAX_DURATION_S:
            raise ValueError("Line would exceed 120 s, insert an intermediate pose")
        return cls(curve, duration, duration, tuple(np.flatnonzero(np.all(c == c[0], axis=0))))

    def slower(self, factor):
        factor = max(1.0, factor)
        return replace(self, scale=self.scale * factor, duration=self.duration * factor)


@dataclass(frozen=True)
class MotionPlan:
    start: tuple
    goal: tuple
    paths: tuple[TimedPath, ...]
    kind: str
    step_s: float
    notes: tuple[str, ...] = ()
    flipped: bool = False
    grip_path: TimedPath | None = None
    grip_arm: str | None = None
    wait_s: float = 0.0

    @property
    def duration_s(self):
        return max(
            sum(p.duration for p in self.paths),
            self.grip_path.duration if self.grip_path else 0.0,
            self.wait_s,
        )

    @property
    def estimated_steps(self):
        return math.ceil(self.duration_s / self.step_s - 1e-9)

    def at_time(self, t):
        if t >= self.duration_s:
            return np.asarray(self.goal), np.zeros(14), np.zeros(14)
        remaining = t
        for path in self.paths:
            if remaining <= path.duration:
                result = path.at_time(remaining)
                break
            remaining -= path.duration
        else:
            result = np.array(self.goal, float), np.zeros(14), np.zeros(14)
        if self.grip_arm:
            i = arm_slice(self.grip_arm).stop
            for value, grip in zip(result, self.grip_path.at_time(t)):
                value[i] = grip[i]
        return result


def deviations(points, start, end):
    delta = end - start
    fractions = np.clip((points - start) @ delta / max(float(delta @ delta), 1e-15), 0.0, 1.0)
    off = np.linalg.norm(points - (start + fractions[:, None] * delta), axis=1)
    return float(off.max()), max(0.0, float(min(start[2], end[2]) - points[:, 2].min()))


def arc_pose(start, center, turn):
    """Apply the same world-frame rotation to the grasp point and tool axes."""
    r = exp_so3(turn)
    return homogeneous(r @ start[:3, :3], center + r @ (start[:3, 3] - center))


class Planner:
    def __init__(self, config):
        self.config = config
        self.kin = Kinematics(config)
        self.checker = CollisionChecker(config.geometry)
        self.limits = config.joint_limits()
        self.control = config.control

    def pose(self, arm, positions):
        return self.kin.fk_rua_pose(arm, positions[arm_slice(arm)])

    def _joint(self, start, goal, *, home=False):
        caps = MotionLimits((0.3,) * 7, (0.6,) * 7, (2.0,) * 7) if home else None
        move = JointMove.build(start, goal, self.limits, LAYOUT, caps=caps)
        return TimedPath(move.trajectory, move.duration_s)

    def _line(self, arm, start, target):
        before = self.pose(arm, start)
        a, b = before[:3, 3], target[:3, 3]
        ra, rb = before[:3, :3], target[:3, :3]

        def pose_at(f):
            return homogeneous(slerp(ra, rb, f), a + (b - a) * f)

        return self._spline(arm, start, pose_at, np.linalg.norm(b - a), angle_between(ra, rb), "Line")

    def _spline(self, arm, start, pose_at, distance, angle, label):
        # Smoothstep peak rate is 1.875 times the average.
        count = max(10, math.ceil(1.875 * max(distance / 0.005, angle / math.radians(2))))
        points = [np.array(start, float)]
        sl = arm_slice(arm)
        for s in np.linspace(0, 1, count + 1)[1:]:
            fraction = s**3 * (10 - 15 * s + 6 * s * s)
            pose = pose_at(fraction)
            if pose[2, 3] < self.config.geometry.table_z:
                raise ValueError(f"{label} crosses the table")
            last = points[-1]
            result = self.kin.solve_ik(arm, last[sl], pose)
            if not result.ok:
                raise ValueError(f"{label} stopped at {fraction:.1%} of requested increment: {result.reason}")
            if max(abs(result.q - last[sl])) > 0.35:
                raise ValueError(f"Discontinuous IK branch at {fraction:.1%}, try a waypoint")
            point = last.copy()
            point[sl] = result.q
            points.append(point)
        return TimedPath.line(points, self.limits, self.control.control_period_s)

    def _check(self, path):
        self.checker.check_trajectory(path, self.limits.acceleration)

    def _ik_hint(self, arm, start, target):
        """Probe a smaller increment only after failure. It still needs ordinary path planning."""
        before = self.pose(arm, start)
        for fraction in (0.75, 0.5, 0.25, 0.125):
            xyz = before[:3, 3] + fraction * (target[:3, 3] - before[:3, 3])
            rotation = slerp(before[:3, :3], target[:3, :3], fraction)
            result = self.kin.solve_ik(arm, start[arm_slice(arm)], homogeneous(rotation, xyz))
            if result.ok and np.linalg.norm(result.q - start[arm_slice(arm)]) > 1e-6:
                return f"IK succeeded at {fraction:.1%} of this increment. Preview that shorter path first."
        return "Try a different approach angle or an intermediate pose."

    def _cartesian_path(self, arm, start, target, kind, gentle, fallback, goal_q):
        before = self.pose(arm, start)
        if kind == "line":
            path = self._line(arm, start, target)
        else:
            goal = np.array(start, float)
            goal[arm_slice(arm)] = goal_q
            path = self._joint(start, goal)
        times, points = self._samples(arm, path)
        off, dip = deviations(points, before[:3, 3], target[:3, 3])
        notes = []
        if fallback:
            detail = f"swing deviates {off * 1000:.1f} mm and dips {dip * 1000:.1f} mm"
            if off > 0.03 or dip > 0.01:
                raise ValueError(f"{detail}. Use a waypoint or explicitly request path='swing'.")
            notes.append(f"Auto used swing. {detail}")
        elif kind == "line" and off > 0.005:
            raise ValueError(f"Line deviates {off * 1000:.1f} mm, try an intermediate pose")
        return self._checked_path(path, times, points, gentle=gentle), notes

    def _samples(self, arm, path):
        times = np.linspace(0, path.duration, max(32, math.ceil(path.duration / self.control.control_period_s)) + 1)
        points = np.array([self.pose(arm, path.at_time(t)[0])[:3, 3] for t in times])
        return times, points

    def _checked_path(self, path, times, points, *, gentle=False, requested=None):
        speed = self.control.gentle_speed_m_s if gentle else self.control.default_speed_m_s
        if requested is not None:
            if not math.isfinite(requested) or requested <= 0:
                raise ValueError("Expected a positive speed in m/s")
            speed = min(speed, requested)
        if path.duration > 0:
            peak = np.linalg.norm(np.diff(points, axis=0), axis=-1).max() / times[1]
            path = path.slower(max(float(peak / speed), 2.0 if gentle else 1.0))
        if path.duration > JointMove.MAX_DURATION_S:
            raise ValueError("Trajectory exceeds 120 seconds")
        self._check(path)
        return path

    def plan_arc(self, arm, q_current, center, turn, *, speed=None, grip=None, measured_opening=None):
        start = tuple(LAYOUT.vector(q_current))
        before = self.pose(arm, start)
        angle = float(np.linalg.norm(turn))
        length = float(np.linalg.norm(np.cross(turn, before[:3, 3] - center)))
        if not 0 < angle <= math.pi + 1e-12 or not length <= self.control.default_speed_m_s * JointMove.MAX_DURATION_S:
            raise ValueError("Arc exceeds the angle or distance limit")

        def pose_at(f):
            return arc_pose(before, center, turn * f)

        path = self._spline(arm, start, pose_at, length, angle, "Arc")
        times, points = self._samples(arm, path)
        axis = turn / angle
        offsets = points - center
        axial = offsets @ axis
        radius = np.linalg.norm(np.cross(offsets, axis), axis=1)
        if np.hypot(axial - axial[0], radius - radius[0]).max() > 0.005:
            raise ValueError("Arc deviates by more than 5 mm")
        path = self._checked_path(path, times, points, requested=speed)
        goal = tuple(path.at_time(path.duration)[0])
        plan = MotionPlan(start, goal, (path,), "arc", self.control.step_s)
        return plan if grip is None else self.with_grip(plan, arm, grip, measured_opening)

    def plan_goto(
        self,
        arm,
        q_current,
        target_pose,
        *,
        path="auto",
        grip=None,
        gentle=False,
        contact=False,
        allow_flip=False,
        measured_opening=None,
    ):
        start = tuple(LAYOUT.vector(q_current))
        target = np.asarray(target_pose, float).copy()
        if target.shape != (4, 4) or not np.isfinite(target).all():
            raise ValueError("Expected a finite TCP transform")
        if path not in ("line", "swing", "auto"):
            raise ValueError("path must be line, swing or auto")
        if target[2, 3] < self.config.geometry.table_z:
            raise ValueError("Requested TCP below the table")
        sl = arm_slice(arm)
        result = self.kin.solve_ik(arm, start[sl], target, allow_finger_flip=allow_flip)
        if not result.ok:
            raise ValueError(f"{arm} IK: {result.reason}. {self._ik_hint(arm, start, target)}")
        notes = []
        if result.flipped:
            target[:3, :3] = finger_flip(target[:3, :3])
            notes.append("Used the symmetric 180° finger flip.")
        scope = nullcontext()
        if contact:
            scope = self.checker.contact_context(arm, self.kin.frames.world_to_station_point(target[:3, 3]))
            notes.append("Only finger clearance above the table within 6 cm of the goal may be reduced.")
        with scope:
            kinds = ("line", "swing") if path == "auto" else (path,)
            failures = []
            for kind in kinds:
                try:
                    curve, extra = self._cartesian_path(arm, start, target, kind, gentle, bool(failures), result.q)
                    break
                except ValueError as exc:
                    failures.append(f"{kind}: {exc}")
            else:
                raise ValueError(" / ".join(failures))
        goal = tuple(curve.at_time(curve.duration)[0])
        plan = MotionPlan(start, goal, (curve,), kind, self.control.step_s, tuple(notes + extra), result.flipped)
        return plan if grip is None else self.with_grip(plan, arm, grip, measured_opening)

    def with_grip(self, plan, arm, opening, measured_opening):
        if not 0 <= opening <= 1:
            raise ValueError("Expected opening in 0..1")
        i = arm_slice(arm).stop
        a = list(plan.start)
        if measured_opening is not None:
            a[i] = float(np.clip(measured_opening, 0, 1))
        b = a.copy()
        b[i] = opening
        goal = list(plan.goal)
        goal[i] = opening
        return replace(plan, grip_path=self._joint(a, b), grip_arm=arm, goal=tuple(goal))

    def plan_gripper(self, arm, q_current, opening, measured_opening=None):
        start = tuple(q_current)
        plan = MotionPlan(start, start, (), "gripper", self.control.step_s)
        return self.with_grip(plan, arm, opening, measured_opening)

    def plan_home(self, arm_spec, q_current, target_joints):
        sides = selected_arms("both" if arm_spec in ("all", None) else arm_spec)
        start = LAYOUT.vector(q_current)
        target = LAYOUT.vector(target_joints)
        goal = start.copy()
        low = []
        for side in sides:
            sl = arm_slice(side)
            goal[sl] = target[sl]
            if (
                not np.array_equal(start[sl], goal[sl])
                and self.pose(side, start)[2, 3] < self.config.geometry.table_z + 0.08
            ):
                low.append(side)
        last_error = None
        for lifts in product((0.06, 0.04, 0.02, 0.0), repeat=len(low)):
            paths, notes = [], []
            q = start
            try:
                for arm, lift in zip(low, lifts):
                    if lift:
                        pose = self.pose(arm, q)
                        pose[2, 3] += lift
                        part = self.plan_goto(arm, q, pose, path="line")
                        paths.extend(part.paths)
                        q = part.goal
                        notes.append(f"Raised {arm} by {100 * lift:.0f} cm before home.")
                path = self._joint(q, goal, home=True)
                times, points = self._samples(sides[0], path)
                if len(sides) > 1:
                    points = np.stack([points, self._samples(sides[1], path)[1]], axis=1)
                path = self._checked_path(path, times, points)
                paths.append(path)
                return MotionPlan(tuple(start), tuple(goal), tuple(paths), "home", self.control.step_s, tuple(notes))
            except ValueError as exc:
                last_error = exc
        raise ValueError(f"No complete return path. {last_error}")
