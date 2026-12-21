"""One owner of both arms. Sample previously checked paths, never solve IK here."""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from ....motion.driver import SETTLE_ACTIONS, SETTLE_STILL
from ..hardware.arm_state import WriteBlocked, bounded_hold
from ..layout import LAYOUT
from ..motion.feedback import MotionWatch
from ..motion.planner import MotionPlan, arm_slice
from .stability import SampleWindow
from .trajectory import CommandSample, JointTrajectory


class ControlFault(RuntimeError):
    """Motion is latched off until the operator ends this run."""


class Cancelled(InterruptedError):
    pass


@dataclass
class _Execution:
    plan: MotionPlan
    cancel: threading.Event = field(default_factory=threading.Event)
    watch: MotionWatch | None = None
    done: threading.Event = field(default_factory=threading.Event)
    result: dict = field(default_factory=dict)


class ControlLoop:
    """A synchronous API over one background reader/writer. Closing never disables a drive."""

    def __init__(self, hardware, *, stop_requested=lambda: False):
        self.hw, self.control = hardware, hardware.control
        self.stop_requested = stop_requested
        self.limits = hardware.config.joint_limits()
        self.period = self.control.control_period_s
        self._blocked_gripper_openings = {}
        self._lock = threading.Lock()
        self._closing = threading.Event()
        self._thread = threading.Thread(target=self._run, name="piper-control")
        self._active = None
        self._states = hardware.read()
        self._target = LAYOUT.join(hardware.last_target)
        self.fault = None
        self.write_failed = False
        self.hold_error = None
        self.gripper_in_flight = False
        self.max_cycle_s = 0.0
        self.status = "HOLD"
        self._trajectory = JointTrajectory(self.limits, LAYOUT, self.control)
        self._trajectory.hold(self._target)
        self._check_tracking(self._states, None)

    def start(self):
        self._thread.start()
        return self

    def _raise_fault(self):
        if self.fault is not None:
            raise ControlFault(f"piper stopped. {self.fault}") from self.fault

    def snapshot(self):
        with self._lock:
            self._raise_fault()
            return dict(self._states), self._target

    def execute(self, plan, cancel_event=None, *, watch=None):
        op = _Execution(plan, cancel_event or threading.Event(), watch)
        with self._lock:
            self._raise_fault()
            if self._closing.is_set() or not self._thread.is_alive() or self._active is not None:
                raise ControlFault("Control loop busy or closed")
            if plan.start != self._target:
                raise ValueError("Held command changed while planning")
            if self.stop_requested() or op.cancel.is_set():
                raise Cancelled("Cancelled before motion")
            self._active = op
        try:
            op.done.wait()
        except BaseException:
            op.cancel.set()
            raise
        self._raise_fault()
        if op.result.get("cancelled"):
            raise Cancelled("Operation stopped")
        return op.result

    def hold_wait(self, duration_s, cancel_event=None):
        _, start = self.snapshot()
        return self.execute(MotionPlan(start, start, (), "wait", self.control.step_s, wait_s=duration_s), cancel_event)

    def stop_owned_execution(self):
        with self._lock:
            op = self._active
            if op:
                op.cancel.set()
        if op:
            op.done.wait()
        return {
            "confirmed": self.fault is None and self.status == "HOLD",
            "status": self.status,
            "error": str(self.fault) if self.fault else None,
            "hold_error": self.hold_error,
            "write_failed": self.write_failed,
        }

    def close(self):
        if not self._thread.is_alive():
            return
        self.stop_owned_execution()
        self._closing.set()
        self._thread.join()

    def _send(self, position, states):
        target = tuple(float(x) for x in position)
        if target == self._target:
            return
        targets = LAYOUT.split(target)
        sides = tuple(a for a in LAYOUT.arms if targets[a] != self.hw.last_target[a])
        try:
            self.hw.write(targets, sides, states)
        except WriteBlocked:
            raise
        except Exception:
            self.write_failed = True
            raise
        with self._lock:
            self._target = target

    def _measured_hold(self, states):
        try:
            targets = bounded_hold({a: s.position for a, s in states.items()}, self.limits)
            # Leave a held object's grip command alone.
            for side in LAYOUT.arms:
                targets[side] = (*targets[side][:6], self.hw.last_target[side][6])
            self._send(LAYOUT.join(targets), states)
        except Exception as exc:
            self.hold_error = str(exc)

    def _check_tracking(self, states, op):
        positions = LAYOUT.join({a: s.position for a, s in states.items()})
        self.limits.check_positions(positions, LAYOUT, self.limits.feedback_tolerance)
        error = np.abs(np.subtract(positions, self._target))
        for side, i in zip(LAYOUT.arms, LAYOUT.gripper_indices):
            # Closing on an object is qualified separately, with fresh grip packets.
            if side in self._blocked_gripper_openings or (op and op.plan.grip_arm == side):
                error[i] = 0.0
        indices = np.flatnonzero(error > self.limits.tracking_error)
        if indices.size:
            arm, axis = divmod(int(indices[0]), 7)
            raise ControlFault(f"{LAYOUT.arms[arm]} {LAYOUT.coordinates[axis]} tracking error {error[indices[0]]:.4f}")

    def _tick(self, op):
        self._next += self.period
        now = time.monotonic()
        if self._next <= now:
            self._next = now  # Never catch up by bursting queued targets.
        if self._closing.wait(self._next - now):
            return None
        states = self.hw.read()
        now = time.monotonic()
        elapsed = now - self._last
        self.max_cycle_s = max(self.max_cycle_s, elapsed)
        self._last = now
        with self._lock:
            self._states = states
        try:
            if op and elapsed > self.control.state_timeout_s:
                raise ControlFault(f"Control cycle stalled for {elapsed:.3f} s")
            self._check_tracking(states, op)
        except (ControlFault, ValueError):
            self._measured_hold(states)
            raise
        return states

    def _run(self):
        self._last = self._next = time.monotonic()
        try:
            while not self._closing.is_set():
                with self._lock:
                    op = self._active
                if not op:
                    self._tick(None)
                    continue
                self.status = "RUNNING"
                self.gripper_in_flight = op.plan.grip_arm is not None
                self._execute(op)
                with self._lock:
                    self._active = None
                    self.status = "HOLD"
                    self.gripper_in_flight = bool(op.result.get("cancelled") and op.plan.grip_arm)
                    op.done.set()
        except BaseException as exc:
            with self._lock:
                self.fault, self.status = exc, "FAULT"
                if self._active:
                    self._active.done.set()

    def _quiet(self, state, sent):
        return (
            state.sampled_monotonic_s >= sent
            and (state.motor_stamp is None or state.motor_stamp >= sent)
            and max(abs(v) for v in state.velocity[:6]) <= self.control.velocity_tolerance
        )

    def _settled(self, states, sent, *, except_arm=None):
        return all(
            self._quiet(state, sent)
            and (
                arm == except_arm
                or max(abs(np.subtract(state.position[:6], self._target[arm_slice(arm)])))
                <= self.control.position_tolerance
            )
            for arm, state in states.items()
        )

    def _hold_blocked(self, op, states):
        # Keep the interrupted command as evidence for Move.lag_mm. Rebase
        # only the moving arm, preserving both gripper commands.
        arm = op.watch.arm
        measured = bounded_hold({a: s.position for a, s in states.items()}, self.limits)
        target = list(self._target)
        target[arm_slice(arm)] = measured[arm][:6]
        op.result.setdefault("command", self._target)
        op.watch.check_hold(target, op.plan.goal)
        self._send(target, states)
        self._trajectory.hold(self._target)
        op.result["rebased"] = True

    def _stationary(self, op, states, end, window):
        arm = op.watch.arm
        if not self._settled(states, end, except_arm=arm):
            window.clear()
            return False
        state = states[arm]
        stamp = state.sampled_monotonic_s
        if state.motor_stamp is not None:
            stamp = min(stamp, state.motor_stamp)
        if not window.add(stamp, None, state.position[:6]):
            return False
        if op.watch.contact and stamp - end < SETTLE_ACTIONS * op.plan.step_s:
            return False
        return (
            window.is_complete(window.samples, window.history_s, self.control.rate_hz)
            and np.max(np.ptp([s.value for s in window.samples], axis=0)) < SETTLE_STILL
        )

    def _brake(self, op, states, *, interrupt=False):
        self.status = "STOPPING"
        try:
            self._trajectory.stop(from_standstill=False, braking_caps=self.limits.braking_caps())
        except (ValueError, RuntimeError):
            self._measured_hold(states)
            raise
        while True:
            sample = self._trajectory.advance()
            self._send(sample.position, states)
            self._trajectory.accept(sample)
            sent = time.monotonic()
            states = self._tick(op)
            if sample.is_finished:
                break
        if interrupt:
            return sent
        timeout = time.monotonic() + self.control.settle_timeout_s
        while not self._settled(states, sent):
            if time.monotonic() > timeout:
                raise ControlFault("Stop could not be confirmed")
            states = self._tick(op)
        self._trajectory.hold(self._target)

    def _execute(self, op):
        plan = op.plan
        arm = plan.grip_arm
        start = time.monotonic()
        initial = self._states[arm].position[-1] if arm else None
        window = SampleWindow(self.control, self.control.gripper_contact_confirm_s)
        still = SampleWindow(self.control, 2 * plan.step_s)
        ticks = 0
        end = None
        while True:
            states = self._tick(op)
            if op.cancel.is_set() or self.stop_requested():
                self._brake(op, states)
                op.result["cancelled"] = True
                return
            if ticks and end is None and op.watch and plan.paths:
                halt = op.watch(self._target, states, ticks * self.period)
                if halt:
                    steps = math.ceil(ticks * self.period / plan.step_s - 1e-9)
                    op.result.update(halt=halt, steps=steps, skipped=plan.estimated_steps - steps)
                    if halt == "Blocked":
                        op.result["command"] = self._target
                    # Never continue a stalled trajectory into a stationary obstacle.
                    # For a moving arm use the normal jerk-limited stop first.
                    if halt == "Blocked" and self._quiet(states[op.watch.arm], self._last - self.period):
                        self.status = "STOPPING"
                        self._hold_blocked(op, states)
                        end = time.monotonic()
                    else:
                        end = self._brake(op, states, interrupt=True)
                    continue
            now = time.monotonic()
            if end is None:
                ticks += 1
                t = ticks * self.period
                sample = CommandSample(*plan.at_time(t), t >= plan.duration_s)
                self._send(sample.position, states)
                self._trajectory.accept(sample)
                if sample.is_finished:
                    end = time.monotonic()
                continue
            if now - end > self.control.settle_timeout_s:
                self._measured_hold(states)
                raise ControlFault("Arm or gripper did not settle at the requested endpoint")
            settled = self._settled(states, end)
            if op.watch and plan.paths and (not settled or op.watch.behind(self._target, states)):
                if not op.result.get("rebased") and self._stationary(op, states, end, still):
                    self._hold_blocked(op, states)
                    end = time.monotonic()
                continue
            if not settled or (arm and states[arm].gripper_stamp < end):
                continue
            if arm:
                state = states[arm]
                goal = self._target[arm_slice(arm).stop]
                outcome = self._grip_outcome(
                    arm,
                    initial,
                    goal,
                    state,
                    window,
                    allow_short=op.watch is not None and not op.result.get("opening_blocked"),
                )
                if outcome is None:
                    continue
                if outcome == "opening_blocked":
                    # Stop commanding a jammed release. Confirm the new hold
                    # against a fresh packet before reporting the short opening.
                    target = list(self._target)
                    target[arm_slice(arm).stop] = float(np.clip(state.position[-1], 0, 1))
                    self._send(target, states)
                    self._trajectory.hold(self._target)
                    op.result["opening_blocked"] = True
                    end = time.monotonic()
                    continue
                width = state.position[-1]
                op.result.update(
                    outcome="opening_blocked" if op.result.get("opening_blocked") else outcome,
                    final_opening=width,
                    force_n=state.effort[-1],
                    width_m=width * self.hw.config.arms[arm].gripper_max_m,
                )
                # Commit only after success. Cancellation preserves the previous evidence.
                if outcome == "resistance_detected":
                    self._blocked_gripper_openings[arm] = width
                else:
                    self._blocked_gripper_openings.pop(arm, None)
            self._trajectory.hold(self._target)
            op.result.update(duration_s=now - start, ticks=ticks, kind=plan.kind)
            return

    def _grip_outcome(self, arm, initial, goal, state, window, *, allow_short=False):
        cfg = self.control
        width, tol = state.position[-1], cfg.gripper_tolerance
        if abs(width - goal) <= tol:
            if goal <= 0.05:
                return "closed_without_confirmed_object"
            return "open" if goal == 1 else "reached"
        opening = goal > initial and width < goal - tol
        if not (allow_short and opening) and (goal >= initial or width <= goal + tol):
            return None
        if not window.add(state.gripper_stamp, None, (width, abs(state.velocity[-1]), abs(state.effort[-1]))):
            return None
        if not window.is_complete(window.samples, cfg.gripper_contact_confirm_s, cfg.rate_hz):
            return None
        widths, speeds, forces = np.asarray([s.value for s in window.samples]).T
        if opening:
            if np.ptp(widths) <= tol and max(speeds) <= cfg.velocity_tolerance:
                return "opening_blocked"
            return None
        threshold = cfg.gripper_contact_effort_ratio * self.hw.config.arms[arm].gripper_force_n
        previous = self._blocked_gripper_openings.get(arm)
        if (
            np.ptp(widths) <= tol
            and np.mean(speeds) <= cfg.velocity_tolerance
            and np.mean(forces) >= threshold
            and (
                min(widths) >= 0.95
                or initial - max(widths) > tol
                or (previous is not None and max(abs(widths - previous)) <= tol)
                or (threshold > 0 and min(forces) >= threshold and max(widths) < 1 - tol)
            )
        ):
            return "resistance_detected"
        return None
