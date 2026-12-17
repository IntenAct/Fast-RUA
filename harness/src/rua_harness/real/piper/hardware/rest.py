# Adapted from PEAR for Fast-RUA (Apache-2.0).
"""One explicitly requested folded-stop recovery, using the process's existing SDK connections."""

import math
import time

import numpy as np

from ..hardware.arm_state import FeedbackError, bounded_hold
from ..layout import BOTH_ARMS, FOLDED_STOP_TOLERANCE_RAD, LAYOUT, selected_arms
from ..motion.collision import ShoulderPitchError

STEP = math.radians(0.1)
J5_INCREMENT = math.radians(0.5)
J5_MAX_CHANGE = math.radians(4)  # Leave headroom inside the existing 5 degree tracking limit.


def folded_sides(positions):
    return {
        k: 0.0 for k, q in positions.items() if q[1] < -FOLDED_STOP_TOLERANCE_RAD or q[2] > FOLDED_STOP_TOLERANCE_RAD
    }


def _adjust_wrist(config, side, goal, checker):
    # Reserve the configured arrival tolerance for an early stop short of the target.
    target = goal[side]
    sign = math.copysign(1, target[4])
    for n in range(1, round(J5_MAX_CHANGE / J5_INCREMENT) + 1):
        change = min(n * J5_INCREMENT, abs(target[4]))
        if change <= config.control.position_tolerance:
            continue
        wrist = target[4] - sign * change
        early = (*target[:4], wrist + sign * config.control.position_tolerance, *target[5:])
        gap = checker.shoulder_pitch_gap(LAYOUT.join(goal | {side: early}), side)
        if math.isfinite(gap) and gap > checker.margin:
            return (*target[:4], wrist, *target[5:])
    raise ShoulderPitchError(
        side,
        f"no recovery target clears the margin with arrival tolerance within {math.degrees(J5_MAX_CHANGE):g}° of J5 adjustment",
    )


def recovery_targets(config, side, positions, checker, *, recovered=()):
    """Plan all selected targets from a single measured pair before any writes."""
    sides = selected_arms(side)
    bounded = bounded_hold(positions, config.joint_limits(), recovery=True)
    folded = {k: v for k, v in folded_sides(positions).items() if k not in recovered}
    for name in sides:
        if name not in folded:
            raise ValueError(f"{name}: no folded-stop recovery required")
    targets = {k: bounded[k] for k in sides}
    adjusted = set()
    while True:
        goal = positions | targets
        try:
            checker.check_rest_endpoint(LAYOUT.join(goal), side, folded, planning=True)
            return targets
        except ShoulderPitchError as error:
            name = error.side
            if name not in sides or name in adjusted or targets[name][4] != positions[name][4]:
                raise
            targets[name] = _adjust_wrist(config, name, goal, checker)
            adjusted.add(name)


def recovery_plan(config, side, positions, checker):
    targets = recovery_targets(config, side, positions, checker)
    return targets if side == BOTH_ARMS else targets[side]


def check_held(hw, states):
    for side in hw.enabled:
        states[side].validate(enabled=True)
        if not states[side].within_hold(hw.last_target[side], hw.config):
            raise FeedbackError(f"{side}: outside recovered hold")


def recover_rest(hw, side, checker, check_owner):
    """Stage the selected arms together, then monitor them until the measured handoff."""
    hw.config.require_commissioned()
    sides = selected_arms(side)
    if hw.enabled.intersection(sides) or hw.pending_enable is not None:
        raise ValueError("Recovery requires unrecovered arms and no pending enable")
    check_owner()
    baseline = hw.read(startup=True)
    positions = {k: s.position for k, s in baseline.items()}
    checker.check_workspace(LAYOUT.join(positions))
    targets = recovery_targets(hw.config, side, positions, checker, recovered=hw.enabled)
    pending = [k for k in sides if not baseline[k].enabled]
    confirmed = set(sides).difference(pending)
    folded = {k: v for k, v in folded_sides(positions).items() if k not in hw.enabled}
    dt = hw.control.control_period_s

    def sample(phase):
        check_owner()
        states = hw.feedback()
        check_held(hw, states)
        for k, state in states.items():
            if k in hw.enabled:
                continue
            if k not in sides:
                state.validate(enabled=baseline[k].enabled)
                if state.mode != baseline[k].mode:
                    raise FeedbackError(f"{k}: other arm changed mode")
                continue
            if phase == "enabling" and k not in confirmed:
                state.validate()  # The six drives and gripper can report on different cycles.
                if state.enabled:
                    confirmed.add(k)
            else:
                state.validate(enabled=k in confirmed)
            if phase not in ("before first write", "changing mode") and state.mode != (1, 1):
                raise FeedbackError(f"{k}: expected CAN/J")
            delta = np.abs(np.subtract(state.position, targets[k]))
            if max(delta[:6]) > math.radians(5) or delta[6] * hw.config.arms[k].gripper_max_m > 0.01:
                raise FeedbackError(f"{k}: recovery tracking error exceeds 5 degrees or 10 mm at the gripper")
        measured = {k: v.position for k, v in states.items()}
        bounded_hold(measured, hw.limits, recovery=True)
        check_owner()
        return states

    sample("before first write")
    commands = {}
    for k in sides:
        cfg = hw.config.arms[k]
        arm = hw.devices[k][0]
        arm._msg_mode.move_spd_rate_ctrl = cfg.joint_speed_percent
        commands[k] = np.subtract(targets[k][:6], cfg.joint_offsets).tolist()
    if pending:
        for k in pending:
            check_owner()
            arm = hw.devices[k][0]
            arm.set_motion_mode(arm.OPTIONS.MOTION_MODE.J)
        deadline = time.monotonic() + 1
        while True:
            states = sample("changing mode")
            if all(states[k].mode == (1, 1) for k in pending):
                break
            if time.monotonic() >= deadline:
                raise TimeoutError("CAN/J request timed out")
            time.sleep(dt)
        for k in pending:
            check_owner()
            hw.devices[k][0].move_j(commands[k])
        sample("before enable")

    # Both buses share one dispatch phase. No per-arm feedback wait between
    # the first and second enable (or target for an already powered arm).
    for k in sides:
        check_owner()
        if k in pending:
            hw.enable_arm(k, group=side)
        else:
            hw.pending_enable = side
            hw.devices[k][0].move_j(commands[k])
    for k in pending:
        check_owner()
        cfg = hw.config.arms[k]
        hw.devices[k][1].move_gripper_m(value=targets[k][6] * cfg.gripper_max_m, force=cfg.gripper_force_n)
    if pending:
        deadline = time.monotonic() + 2
        while len(confirmed) < len(sides):
            sample("enabling")
            if len(confirmed) == len(sides):
                break
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Startup enable not confirmed for {sorted(set(sides) - confirmed)}")
            time.sleep(dt)
        for k in pending:
            check_owner()
            hw.devices[k][0].move_j(commands[k])

    deadline = time.monotonic() + 5
    last = {k: np.array(positions[k][:6]) for k in sides}
    changed = {k: np.full(6, time.monotonic()) for k in sides}
    while time.monotonic() < deadline:
        states = sample("settling")
        now = time.monotonic()
        measured = {k: v.position for k, v in states.items()}
        for k in sides:
            q = np.array(measured[k][:6])
            moved = np.abs(q - last[k]) >= STEP
            last[k][moved], changed[k][moved] = q[moved], now
            if np.any((np.abs(q - targets[k][:6]) > hw.config.control.position_tolerance) & (now - changed[k] > 1)):
                raise FeedbackError(f"{k}: no recovery progress for one second")
        if all(states[k].within_hold(targets[k], hw.config) for k in sides) and not set(sides).intersection(
            folded_sides(measured)
        ):
            checker.check_rest_endpoint(LAYOUT.join(measured), side, folded)
            check_owner()
            hw.last_target.update(targets)
            hw.enabled.update(sides)
            hw.pending_enable = hw.enable_sent = None
            if side == BOTH_ARMS:
                return dict(side=side, before=positions, target=targets, after=measured, phase="complete")
            return dict(
                side=side,
                before=positions[side],
                target=targets[side],
                after=measured[side],
                phase="complete",
            )
        time.sleep(dt)
    raise TimeoutError("Startup recovery did not reach the target")
