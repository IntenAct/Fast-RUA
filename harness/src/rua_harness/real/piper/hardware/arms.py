# Adapted from PEAR for Fast-RUA (Apache-2.0).
"""The episode owns these instances for its lifetime. Only shutdown releases the SDK or CAN locks."""

import threading
import time
from contextlib import ExitStack

import numpy as np

from ..hardware.arm_state import (
    ArmFeedback,
    FeedbackError,
    FeedbackReader,
    WriteBlocked,
    bounded_hold,
)
from ..hardware.qualification import QuietHold
from ..hardware.startup import StartupChecks
from ..hardware.transmit import StrictCanSend
from ..layout import LAYOUT, selected_arms


def _check_command(limits, targets):
    try:
        limits.check_positions(LAYOUT.join(targets), LAYOUT)
    except ValueError as exc:
        raise WriteBlocked(str(exc)) from exc


class SocketCanHardware:
    def __init__(self, control, config):
        self.control, self.config = control, config
        self.allow_motion = False
        self.limits = config.joint_limits()
        self.enabled = set()
        self.pending_enable = None
        self.enable_sent = None
        self.firmware = {}
        self.devices = {}
        self.transmitters = {}
        self.readers = {}
        self.resources = ExitStack()
        self.links = {}
        self.last_target = {}
        self._lock = threading.RLock()

    def connect(self, *, query_firmware=False, allow_motion=False):
        """Default to passive status reception. Only the motion path may enable or control."""
        if self.config.backend != "socketcan":
            raise ValueError("Physical hardware requires a socketcan configuration")
        if allow_motion:
            self.config.require_commissioned()
        self.allow_motion = allow_motion
        with ExitStack() as stack:
            self.links = StartupChecks.reserve(self.config, stack)
            from pyAgxArm import AgxArmFactory, create_agx_arm_config

            for side in LAYOUT.arms:
                cfg = self.config.arms[side]
                # The spelling of firmeware_version is part of the pinned SDK's API.
                spec = create_agx_arm_config(
                    robot="piper", firmeware_version="v188", interface="socketcan", channel=cfg.channel
                )
                arm = AgxArmFactory.create_arm(spec)
                stack.callback(arm.disconnect)
                # set_speed_percent emits an incompatible frame on S-V1.8-8.
                arm._msg_mode.move_spd_rate_ctrl = cfg.joint_speed_percent
                arm.connect()
                self.transmitters[side] = StrictCanSend(arm)
                if not allow_motion:

                    def diagnostics_only(frame):
                        if not query_firmware or frame.arbitration_id != 0x4AF:
                            raise WriteBlocked("CAN transmission disabled for passive diagnostics")

                    self.transmitters[side].guard = diagnostics_only
                arm.set_joint_limits_enabled(True)
                gripper = arm.init_effector(arm.OPTIONS.EFFECTOR.AGX_GRIPPER)
                self.firmware[side] = "unknown"
                if query_firmware or allow_motion:
                    firmware = arm.get_firmware(timeout=2.0, min_interval=0.0)
                    if not firmware or firmware.get("software_version") != cfg.firmware_version:
                        raise RuntimeError(f"{side}: expected {cfg.firmware_version}, got {firmware!r}")
                    self.firmware[side] = firmware["software_version"]
                self.devices[side] = (arm, gripper)
                self.readers[side] = FeedbackReader(arm, gripper, cfg, self.control.state_timeout_s)
            self.resources = stack.pop_all()

    def bus_status(self):
        with self._lock:
            links = self.links
        return {
            side: link | self.transmitters[side].status() | {"firmware": self.firmware[side]}
            for side, link in links.items()
        }

    def feedback(self, *, observe=False):
        with self._lock:
            return {name: self.readers[name].read(observe=observe) for name in LAYOUT.arms}

    def diagnostics(self):
        """A failed side must not hide the other arm's powered state. Never use partial data for control."""
        states, errors = {}, {}
        with self._lock:
            links = self.links
            for side in LAYOUT.arms:
                try:
                    if message := links.get(side, {}).get("error"):
                        raise FeedbackError(message)
                    states[side] = self.readers[side].read(observe=True, allow_teaching=not self.allow_motion)
                except Exception as error:
                    errors[side] = error
        return states, errors

    def read(self, *, startup=False):
        """Only startup may adopt an enabled arm without a held command."""
        for tx in self.transmitters.values():
            if tx.fault:
                raise FeedbackError(tx.fault)
        states = self.feedback()
        for name, state in states.items():
            # FeedbackReader already validated the packet contents.
            state.check_enable(name in self.enabled or (startup and state.enabled))
        return states

    def _stationary(self, states, baseline, *, engaging=None):
        for name, state in states.items():
            if name == engaging or state.enabled:
                # A previously held gripper may be resting on an object.
                target = baseline[name].position if baseline[name].enabled else self.last_target[name]
                if not state.within_hold(target, self.config):
                    raise FeedbackError(f"{name}: outside enable hold tolerance")
                if name == engaging:
                    continue
            else:
                drift = np.abs(np.subtract(state.position, baseline[name].position))
                joint = int(np.argmax(drift[:6]))
                if drift[joint] > np.deg2rad(0.1):
                    raise FeedbackError(
                        f"{name}: motion detected during stationary check: "
                        f"J{joint + 1} drift {np.rad2deg(drift[joint]):.4f} deg > 0.1 deg"
                    )
                if drift[-1] > 0.005:
                    raise FeedbackError(
                        f"{name}: motion detected during stationary check: normalized gripper drift {drift[-1]:.6f} > 0.005"
                    )
            if max(map(abs, state.velocity[:6])) > self.control.velocity_tolerance:
                motor = int(np.argmax(np.abs(state.velocity[:6])))
                raise FeedbackError(
                    f"{name}: motion detected during stationary check: J{motor + 1} speed "
                    f"{abs(state.velocity[motor]):.4f} rad/s > {self.control.velocity_tolerance:g} rad/s"
                )

    def enable_arm(self, side, *, group=None):
        self.pending_enable = group or side
        self.enable_sent = None
        try:
            self.devices[side][0].enable()
        finally:
            self.enable_sent = time.monotonic()

    def enable_uncertain(self):
        """An old disabled packet is not evidence that an interrupted enable had no effect."""
        side = self.pending_enable
        if side is None:
            return False
        sides = selected_arms(side)
        sent = self.enable_sent
        if sent is None:
            return True
        while True:
            states, _ = self.diagnostics()
            if any(k not in states or states[k].powered for k in sides):
                return True
            # Require a complete cycle on every selected bus after the last enable.
            stamp = min(
                states[k].power_stamp if states[k].power_stamp is not None else states[k].oldest_stamp for k in sides
            )
            if stamp >= sent + 0.025:
                return False
            remaining = sent + 0.05 - time.monotonic()
            if remaining <= 0:
                return True
            time.sleep(min(0.005, remaining))

    def _confirm_enable(self, side, baseline, check_owner, checker, sent, *, another_pending):
        # Use a quiet window between enables. Always inspect final motor speed.
        quiet = (
            QuietHold(
                velocity_limit=self.control.velocity_tolerance,
                max_gap_s=self.control.state_timeout_s,
                duration_s=0.15,
                rate_hz=self.control.rate_hz,
            )
            if another_pending
            else None
        )
        deadline = sent + 3
        confirmed = False
        while time.monotonic() < deadline:
            check_owner()
            states = self.feedback()
            for name, state in states.items():
                if name != side:
                    state.validate(enabled=name in self.enabled)
                elif state.mode != (1, 1) or (confirmed and not state.enabled):
                    raise FeedbackError(f"{side}: lost CAN/J or enable during hold confirmation")
            self._stationary(states, baseline, engaging=side)
            self._within_bounds(states)
            checker.check(LAYOUT.join({k: s.position for k, s in states.items()}))
            state = states[side]
            if state.enabled:
                confirmed = True
                if state.oldest_stamp >= sent and (
                    max(map(abs, state.velocity[:6])) <= self.control.velocity_tolerance
                    if quiet is None
                    else quiet.observe(
                        state.sampled_monotonic_s, state.gripper_stamp, state.motor_stamp, state.velocity[:6]
                    )
                ):
                    check_owner()
                    return
            time.sleep(self.control.control_period_s)
        if confirmed and quiet is not None:
            raise FeedbackError(f"{side}: no continuous quiet hold after enable, peak speed {quiet.peak:g} rad/s")
        raise FeedbackError(f"{side}: enable not confirmed with fresh feedback")

    def _within_bounds(self, states):
        return bounded_hold({k: s.position for k, s in states.items()}, self.limits)

    def enable(self, sides, check_owner, checker):
        """Adopt existing CAN/J holds without transmitting, then enable only the missing sides."""
        if not self.allow_motion:
            raise WriteBlocked("Enable requires motion mode")
        self.config.require_commissioned()
        baseline = self.read(startup=True)
        self._stationary(baseline, baseline)
        targets = self._within_bounds(baseline)
        checker.check(LAYOUT.join({k: s.position for k, s in baseline.items()}))
        check_owner()
        for name, state in baseline.items():
            if state.enabled and name not in self.enabled:
                self.last_target[name] = targets[name]
                self.enabled.add(name)
        pending = [name for name in sides if name not in self.enabled]
        if not pending:
            return
        start = time.monotonic()
        samples = {side: set() for side in LAYOUT.arms}
        while True:
            check_owner()
            states = self.read()
            self._stationary(states, baseline)
            for name, state in states.items():
                if state.mode != baseline[name].mode:
                    raise FeedbackError("Control mode changed during qualification")
                samples[name].add(state.sample_id)
            if time.monotonic() - start >= 0.1:
                if any(len(ids) < 3 for ids in samples.values()):
                    raise FeedbackError("Insufficient new samples before enable")
                break
            time.sleep(self.control.control_period_s)
        for side in pending:
            if baseline[side].mode == (0, 0):
                check_owner()
                arm, _ = self.devices[side]
                arm.set_motion_mode(arm.OPTIONS.MOTION_MODE.J)
        deadline = time.monotonic() + 1
        while True:
            check_owner()
            states = self.read()
            self._stationary(states, baseline)
            if all(states[side].mode == (1, 1) for side in pending):
                break
            if time.monotonic() >= deadline:
                raise FeedbackError("CAN/J mode request timed out")
            time.sleep(self.control.control_period_s)
        for side in pending:
            check_owner()
            states = self.read()
            self._stationary(states, baseline)
            commands = self._within_bounds(states)
            checker.check(LAYOUT.join(commands))
            if states[side].mode != (1, 1):
                raise FeedbackError(f"{side}: expected CAN/J before enable")
            target = commands[side]
            arm, gripper = self.devices[side]
            cfg = self.config.arms[side]
            check_owner()
            arm._msg_mode.move_spd_rate_ctrl = cfg.joint_speed_percent
            arm.move_j(np.subtract(target[:6], cfg.joint_offsets).tolist())
            check_owner()
            # The first enabled feedback can arrive after a lost client or a send exception.
            self.enable_arm(side)
            sent = self.enable_sent
            check_owner()
            gripper.move_gripper_m(value=target[6] * cfg.gripper_max_m, force=cfg.gripper_force_n)
            self.last_target[side] = target
            self._confirm_enable(side, baseline, check_owner, checker, sent, another_pending=side != pending[-1])
            self.enabled.add(side)
            self.pending_enable = self.enable_sent = None

    def write(self, targets, sides, states):
        # Use the feedback already collected by this tick. Commands never re-read the pair.
        _check_command(self.limits, targets)
        if not self.allow_motion:
            raise WriteBlocked("Motion disabled")
        now = time.monotonic()
        for side, state in states.items():
            if self.transmitters[side].fault or now - state.oldest_stamp > self.control.state_timeout_s:
                raise WriteBlocked(f"{side}: stale feedback or latched write error")
        for side in sides:
            if not states[side].enabled or side not in self.enabled:
                raise WriteBlocked(f"{side}: unowned or disabled")
        for side in sides:
            arm, gripper = self.devices[side]
            cfg, target = self.config.arms[side], targets[side]
            previous = self.last_target[side]
            if target[:6] != previous[:6]:
                arm._msg_mode.move_spd_rate_ctrl = cfg.joint_speed_percent
                arm.move_j(np.subtract(target[:6], cfg.joint_offsets).tolist())
            # This SDK call enables the effector. Never issue it as a periodic keepalive.
            if round(target[6] * cfg.gripper_max_m * 1e6) != round(previous[6] * cfg.gripper_max_m * 1e6):
                gripper.move_gripper_m(value=target[6] * cfg.gripper_max_m, force=cfg.gripper_force_n)
            self.last_target[side] = target

    def shutdown(self):
        self.resources.close()


class SimulatedHardware:
    """Explicit offline backend with ideal tracking. No SDK, camera or CAN access."""

    def __init__(self, control, config):
        self.control, self.config = control, config
        self.limits = config.joint_limits()
        self.enabled = set()
        self.pending_enable = None
        self.last_target = {}
        self.obstruction = {}  # optional simulated minimum opening by arm
        self.positions = {name: (0.0,) * 6 + (1.0,) for name in LAYOUT.arms}
        self.links = {name: {"channel": a.channel, "state": "SIMULATED"} for name, a in config.arms.items()}
        self.writes = {name: 0 for name in LAYOUT.arms}
        self.link_error = None
        self.connected = False

    def bus_status(self):
        return self.links

    def connect(self):
        self.connected = True

    def read(self, *, startup=False):
        if not self.connected or self.link_error:
            raise FeedbackError(self.link_error or "Simulator closed")
        now = time.monotonic()
        return {
            name: ArmFeedback(
                q,
                (0.0,) * 7,
                now,
                time.monotonic_ns(),
                (0.0,) * 6 + (float(name in self.obstruction and q[-1] <= self.obstruction[name]),),
                now,
                now,
                (1, 1) if name in self.enabled else (0, 0),
                ((64 if name in self.enabled else 0),) * 7,
            )
            for name, q in self.positions.items()
        }

    def feedback(self, *, observe=False):
        return self.read()

    def diagnostics(self):
        try:
            return self.read(), {}
        except FeedbackError as error:
            return {}, dict.fromkeys(LAYOUT.arms, error)

    def enable(self, sides, check_owner, checker):
        self.config.require_commissioned()
        checker.check(LAYOUT.join(self.positions))
        check_owner()
        for name in sides:
            self.last_target.setdefault(name, self.positions[name])
        self.enabled.update(sides)

    def write(self, targets, sides, states):
        _check_command(self.limits, targets)
        for name in sides:
            if name not in self.enabled:
                raise FeedbackError("Disabled simulator")
            goal = self.last_target[name] = targets[name]
            self.positions[name] = (*goal[:6], max(goal[6], self.obstruction.get(name, 0.0)))
            self.writes[name] += 1

    def shutdown(self):
        self.connected = False
