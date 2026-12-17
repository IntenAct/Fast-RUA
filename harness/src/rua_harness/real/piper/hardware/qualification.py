# Adapted from PEAR for Fast-RUA (Apache-2.0).
"""Fresh, quiet observations after an enable. This module cannot command an actuator."""

from math import ceil, isfinite


class QuietHold:
    """One independent interval per arm. A speed excursion invalidates the whole interval.

    Previous position, ownership, mode, actuator health and sample freshness are checked by the
    caller on *every* read. Restarting the observation window never repeats an enable or a target.
    """

    def __init__(self, *, velocity_limit, max_gap_s, duration_s=0.5, rate_hz=50):
        if not all(isfinite(x) and x > 0 for x in (velocity_limit, max_gap_s, duration_s, rate_hz)):
            raise ValueError("Expected positive finite hold thresholds")
        self.velocity_limit = velocity_limit
        self.max_gap_s = max_gap_s
        self.duration_s = duration_s
        self.minimum = max(3, ceil(duration_s * rate_hz * 0.8))
        self.start = self.last = None
        self.samples = self.resets = 0
        self.peak = 0.0

    def observe(self, joint_s, gripper_s, motor_s, speeds):
        """Count an observation only if joints, gripper and drives have all advanced."""
        stamps = (joint_s, gripper_s, motor_s)
        if len(speeds) != 6 or not all(isfinite(v) for v in (*stamps, *speeds)):
            raise ValueError("Expected three finite timestamps and six finite motor speeds")
        if self.last is not None and any(t < u for t, u in zip(stamps, self.last)):
            raise ValueError("Hold feedback timestamps reversed")
        speed = max(map(abs, speeds))
        self.peak = max(self.peak, speed)
        if speed > self.velocity_limit:
            self.resets += 1
            self.last = stamps
            self.start = None
            self.samples = 0
            return False
        if self.last is not None:
            if any(t == u for t, u in zip(stamps, self.last)):
                return False
            if any(t - u > self.max_gap_s for t, u in zip(stamps, self.last)):
                self.resets += 1
                self.start = None
                self.samples = 0
        self.last = stamps
        if self.start is None:
            self.start = stamps
        self.samples += 1
        return self.samples >= self.minimum and all(t - u >= self.duration_s for t, u in zip(stamps, self.start))
