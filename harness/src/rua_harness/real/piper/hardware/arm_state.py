# Adapted from PEAR for Fast-RUA (Apache-2.0).
"""Read the pinned SDK's single-frame snapshots. Slow status frames never advance joint or contact windows."""

import math
import time
from dataclasses import dataclass

import numpy as np

from ..joint.arm_state import ArmState
from ..layout import FOLDED_STOP_TOLERANCE_RAD, LAYOUT


def actuator_codes(codes):
    # Bit 7 means homed on the gripper, but stall on the six joint drives.
    if len(codes) != 7:
        raise ActuatorFault("Expected six joint codes and one gripper code")
    return (*codes[:6], codes[6] & ~0x80)


class FeedbackError(RuntimeError):
    pass


class ActuatorFault(FeedbackError):
    """The bus is delivering packets but the controller or a motor reports a bad state."""


class WriteBlocked(FeedbackError):
    """The final feedback check failed before any frame in this command could be sent."""


@dataclass(frozen=True)
class ArmFeedback(ArmState):
    effort: tuple[float, ...] = ()
    gripper_stamp: float = 0
    oldest_stamp: float = 0
    mode: tuple[int, int] = (0, 0)
    codes: tuple[int, ...] = (0,) * 7
    status: tuple[int, int, int] = (0, 0, 0)
    motor_stamp: float | None = None
    power_stamp: float | None = None

    @property
    def enabled(self):
        return self.mode == (1, 1) and actuator_codes(self.codes) == (64,) * 7

    @property
    def powered(self):
        return any(actuator_codes(self.codes))

    @property
    def teaching(self):
        return self.mode[0] == 0x02

    def within_hold(self, target, config):
        delta = np.abs(np.subtract(self.position, target))
        return max(delta[:6]) <= config.control.position_tolerance and delta[6] <= config.control.gripper_tolerance

    def validate(self, *, enabled: bool | None = None, allow_teaching=False):
        self.check(LAYOUT)
        if self.teaching:
            # piper 0x2A1: passive hand guiding may report NORMAL or TEACHING_RECORD.
            # The teach byte can remain STOP_RECORDING while ctrl_mode is still TEACHING_MODE.
            arm_status, error, teach = self.status
            if not allow_teaching or enabled is not None:
                raise ActuatorFault("Teaching mode is read-only. Exit teaching before CAN motion control")
            if arm_status not in (0, 0x0B) or error != 0 or teach not in (0, 1, 2):
                raise ActuatorFault(f"Unexpected teaching state {self.mode}, {self.status}")
        elif self.mode not in ((0, 0), (1, 1)) or self.status not in ((0, 0, 0), (0, 0, 2)):
            raise ActuatorFault(f"Unexpected controller state {self.mode}, {self.status}")
        if any(code not in (0, 64) for code in actuator_codes(self.codes)) or (self.mode == (0, 0) and self.powered):
            raise ActuatorFault(f"Driver or gripper fault {self.codes}")
        self.check_enable(enabled)

    def check_enable(self, enabled):
        if enabled is True and not self.enabled:
            raise FeedbackError(f"Expected healthy enabled CAN/J state, got {self.mode} {self.codes}")
        if enabled is False and self.powered:
            raise FeedbackError("Unexpectedly powered actuators")

    def feedback(self, now):
        return super().feedback(now) | {
            "effort": self.effort,
            "mode": self.mode,
            "codes": self.codes,
            "controller_status": self.status,
            "gripper_age_s": now - self.gripper_stamp,
            "oldest_age_s": now - self.oldest_stamp,
            "motor_age_s": None if self.motor_stamp is None else now - self.motor_stamp,
            "motor_velocity_rad_s": self.velocity[:6] if self.motor_stamp is not None else None,
        }


def packet(frame, *fields):
    if frame is None:
        raise FeedbackError("Missing SDK feedback packet")
    stamp = frame.timestamp
    if stamp is None or not math.isfinite(stamp):
        raise FeedbackError("Invalid SDK feedback timestamp")
    return (stamp, *(getattr(frame.msg, name) for name in fields))


class FeedbackReader:
    PACKETS = (
        "joint_12",
        "joint_34",
        "joint_56",
        *(f"motor_{i}" for i in range(1, 7)),
        *(f"driver_{i}" for i in range(1, 7)),
        "gripper",
        "controller",
    )

    def __init__(self, arm, gripper, config, timeout):
        self.arm, self.gripper, self.config, self.timeout = arm, gripper, config, timeout
        self.previous_grip = None
        self.offset = time.monotonic() - time.time()
        self.last_stamps = None
        self.last_read = None

    def _timestamps(self, stamps, now, offset):
        # Each stream can straddle a wall-clock step independently. Keep the raw
        # stamp and its original anchor separate from the capped monotonic time.
        samples = []
        ages = {}
        for index, (name, raw) in enumerate(zip(self.PACKETS, stamps, strict=True)):
            previous = self.last_stamps[index] if self.last_stamps else None
            anchor = offset
            if previous and raw == previous[0]:
                _, stamp, anchor = previous
            else:
                old_anchor = previous[2] if previous else self.offset
                stepped = anchor != old_anchor
                if stepped and not self._fresh(now - (raw + anchor)):
                    # This frame may have arrived between the last read and the step.
                    if (not previous or raw > previous[0]) and self._fresh(now - (raw + old_anchor)):
                        anchor = old_anchor
                stamp = raw + anchor
                if previous and stamp < previous[1] and self._fresh(now - stamp):
                    if not stepped and raw < previous[0]:
                        raise FeedbackError("Out-of-order SDK feedback")
                    stamp = previous[1]
            if not self._fresh(now - stamp):
                ages[name] = round((now - stamp) * 1000, 2)
            samples.append((raw, min(stamp, now), anchor))
        if ages:
            # A delayed receiver also ages the fast streams. Report their range
            # even when only the slower drive status packets crossed the limit.
            others = [
                (now - stamp) * 1000
                for name, (_, stamp, _) in zip(self.PACKETS, samples, strict=True)
                if name not in ages
            ]
            detail = f"timeout={self.timeout * 1000:g} ms"
            if others:
                detail += f", other packets={min(others):.2f}..{max(others):.2f} ms"
            if self.last_read is not None:
                detail += f", last successful read={(now - self.last_read) * 1000:.2f} ms ago"
            raise FeedbackError(f"{self.config.channel}: Stale or future feedback, packet ages (ms) {ages} ({detail})")
        return samples

    def _fresh(self, age):
        return ArmState.is_fresh(age, self.timeout, slack_s=0.005)

    def read(self, *, observe=False, allow_teaching=False):
        arm = self.arm
        if not arm.is_connected() or arm.has_comm_error():
            raise FeedbackError(f"{self.config.channel}: SDK communication failed")
        pairs = [
            packet(getattr(arm._parser, f"joint_{j}{j + 1}", None), f"joint_{j}", f"joint_{j + 1}") for j in (1, 3, 5)
        ]
        motors = [packet(arm.get_motor_states(i), "velocity", "torque") for i in range(1, 7)]
        drivers = [packet(arm.get_driver_states(i), "foc_status_code") for i in range(1, 7)]
        grip = packet(self.gripper.get_gripper_status(), "mode", "value", "force", "status_code")
        status = packet(arm.get_arm_status(), "ctrl_mode", "mode_feedback", "arm_status", "err_code", "teach_status")
        raw = [part[0] for part in (*pairs, *motors, *drivers, grip, status)]
        wall = time.time()
        now = time.monotonic()
        offset = now - wall
        # Keep a stable anchor for velocity estimates between clock adjustments.
        if abs(offset - self.offset) <= ArmState.CLOCK_SLACK_S:
            offset = self.offset
        samples = self._timestamps(raw, now, offset)
        stamps = [sample[1] for sample in samples]
        grip_stamp = stamps[-2]
        if grip[1] != "width":
            raise ActuatorFault("Expected gripper width in meters")
        opening = grip[2] / self.config.gripper_max_m
        if not -0.01 <= opening <= 1.01 or not math.isfinite(grip[3]):
            raise FeedbackError("Invalid gripper feedback")
        speed = 0.0
        if self.previous_grip:
            stamp, previous, speed = self.previous_grip
            if grip_stamp > stamp:
                speed = (opening - previous) / (grip_stamp - stamp)
        oldest_joint = min(stamps[:3])
        position = np.array([v for pair in pairs for v in pair[1:]]) + self.config.joint_offsets
        state = ArmFeedback(
            position=(*position.tolist(), opening),
            velocity=(*(m[1] for m in motors), speed),
            sampled_monotonic_s=oldest_joint,
            sample_id=int(oldest_joint * 1e9),
            gripper_stamp=grip_stamp,
            oldest_stamp=min(stamps),
            motor_stamp=min(stamps[3:9]),
            power_stamp=min(stamps[9:16]),
            effort=(*(m[2] for m in motors), grip[3]),
            mode=status[1:3],
            status=status[3:],
            codes=(*(d[1] for d in drivers), grip[4]),
        )
        if not np.isfinite(state.effort).all():
            raise FeedbackError("Nonfinite motor effort")
        state.validate(allow_teaching=observe and allow_teaching)
        # A diagnostic read must not consume the controller's
        # clock discontinuity, advance its packet history or change its velocity estimate.
        if not observe:
            self.offset = offset
            self.last_stamps = samples
            self.last_read = now
            self.previous_grip = grip_stamp, opening, speed
        return state


def bounded_hold(positions, limits, *, recovery=False):
    """Project measured positions onto legal hold targets. Never apply this to planned commands."""
    q = np.concatenate([LAYOUT.arm_vector(positions[name]) for name in LAYOUT.arms])
    clipped = np.clip(q, limits.lower_bounds, limits.upper_bounds)
    tolerance = np.full_like(q, limits.feedback_tolerance)
    # Only the J2 lower and J3 upper zero stops have an explicit folded recovery path.
    folded = math.radians(3) if recovery else min(limits.feedback_tolerance, FOLDED_STOP_TOLERANCE_RAD)
    for start in range(0, len(q), LAYOUT.coordinate_count):
        j2, j3, grip = start + 1, start + 2, start + LAYOUT.joint_count
        if q[j2] < 0:
            tolerance[j2] = folded
        if q[j3] > 0:
            tolerance[j3] = folded
        tolerance[grip] = min(limits.feedback_tolerance, 0.01 if recovery else 0.005)
    invalid = np.abs(clipped - q) > tolerance + limits.EPSILON
    if invalid.any():
        failures = []
        for index in np.flatnonzero(invalid):
            arm, joint = divmod(index, LAYOUT.coordinate_count)
            coordinate = f"{LAYOUT.arms[arm]}.{LAYOUT.coordinates[joint]}"
            unit = "rad" if joint < LAYOUT.joint_count else "normalized"
            failures.append(f"{coordinate}={q[index]:.6f} {unit} (bound {clipped[index]:.6f})")
        raise FeedbackError("Measured position too far outside command bounds for a hold: " + ", ".join(failures))
    # The SDK represents the 100 mm stop as 0.09999999999999999 m. Home plans
    # reference exactly 1.0.
    for i in LAYOUT.gripper_indices:
        if abs(clipped[i] - 1.0) <= 1e-12:
            clipped[i] = 1.0
    return LAYOUT.split(clipped.tolist())
