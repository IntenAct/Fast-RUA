"""Use Fast-RUA's grasp-point checks with Piper kinematics and checked paths."""

from __future__ import annotations

import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from ....motion.driver import (
    BLOCK_LAG_M,
    CARRY_HANG_M,
    DROP_READING,
    Driver,
    Stall,
    current,
    first_hit,
    hit_words,
    path_points,
)
from ....robot.host import RobotHost
from .planner import arm_slice


class ArmChain:
    def __init__(self, planner, arm):
        self.arm, self.kin = arm, planner.kin
        self.rig = SimpleNamespace(
            tip_reach=planner.checker.finger_length,
            grasp_reach=planner.config.geometry.tcp_z_offset_m,
        )

    def grasp_pose(self, q):
        return self.kin.fk_rua_pose(self.arm, q)


class MotionWatch:
    """Check the previously sent command against feedback before sending another sample."""

    def __init__(self, host, arm, carry=False, above=-math.inf, *, contact=False):
        self.arm, self.carry, self.above = arm, carry, above
        self.planner, self.contact, self.start = host.planner, contact, host.target
        self.stall = Stall(ArmChain(host.planner, arm), host.target[arm_slice(arm)], host.states[arm].position)
        self.next_step = 1

    def __call__(self, target, states, elapsed):
        if self.contact:
            return ""
        q = states[self.arm].position
        cmd = target[arm_slice(self.arm)]
        # Slip is urgent. Stall's travel thresholds are calibrated per action.
        if self.carry and q[6] <= DROP_READING and self.stall.chain.grasp_pose(cmd)[2, 3] > self.above:
            return "Dropped"
        if elapsed + 1e-9 < self.next_step * self.planner.control.step_s:
            return ""
        self.next_step += 1
        return "Blocked" if self.stall.step(cmd, q) else ""

    def behind(self, target, states):
        cmd = self.planner.pose(self.arm, target)
        pose = self.stall.chain.grasp_pose(states[self.arm].position)
        return np.linalg.norm(cmd[:3, 3] - pose[:3, 3]) > BLOCK_LAG_M

    def check_hold(self, target, goal):
        pose = self.planner.pose(self.arm, goal)
        with self.planner.goto_context(self.arm, self.start, pose, self.contact):
            self.planner.checker.check(target)


def path_note(host, arm, plan, target, goal):
    """Warn about measured objects. These observations never authorize or reject a plan."""
    # RobotHost assumes the fingers close along X at yaw zero. Piper closes along Y.
    solids = [replace(s, heading=s.heading + 90) for s in RobotHost._solids(host)]
    if not solids:
        return None
    picked = {s.id for point, step in host.closes if (s := Driver._picked(point, step, solids))}
    standing = [s for s in current(solids) if s.id not in picked]
    if not standing:
        return None
    hang = None
    if host.holding[arm] and host.caught[arm] is not None:
        point, step = host.caught[arm]
        held = Driver._picked(point, step, solids)
        bottom = (
            held.bottom
            if held
            else max(
                [host.config.geometry.table_z] + [s.top for s in solids if s.over(point) and s.top <= point[2] + 0.01]
            )
        )
        if 0 < point[2] - bottom <= CARRY_HANG_M:
            hang = point[2] - bottom
    state = host.arms[arm]
    span = state["opening"] if state["goal"] > 0.05 else 0.0
    gap = max(span, goal or 0.0) * host.config.arms[arm].gripper_max_m
    # Sample the actual timed curve. path_points fills in gaps between samples.
    count = max(1, math.ceil(plan.duration_s / host.config.control.control_period_s))
    configs = [plan.at_time(t)[0][arm_slice(arm)] for t in np.linspace(0, plan.duration_s, count + 1)]
    points, kinds = path_points(ArmChain(host.planner, arm), configs, gap, hang)
    hit = first_hit(points, kinds, standing, target)
    return f"On the way {hit_words(hit)} and may hit it - lift first, or come from above." if hit else None
