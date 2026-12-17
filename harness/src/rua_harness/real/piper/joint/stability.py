# Adapted from PEAR for Fast-RUA (Apache-2.0).
import math
from collections import deque
from collections.abc import Sequence
from typing import Any, NamedTuple

from ..config import ControlConfig


class WindowSample(NamedTuple):
    """One reading of a sample window."""

    sampled_monotonic_s: float  # the local monotonic time of the reading
    value: Any  # what the window's user keeps of the reading


class SampleWindow:
    """The recent readings of one arm that are new and unbroken: a repeated reading adds nothing, and a gap between
    two starts the window over."""

    MIN_SAMPLES = 3  # the fewest samples a complete window holds
    FRESH_FRACTION = 0.8  # of a window's control periods that must bring a new sample

    def __init__(self, control_config: ControlConfig, history_s: float, *, checks_stamp_order: bool = True) -> None:
        self.control_config = control_config
        self.history_s = history_s  # how far back of the latest sample the window keeps samples
        # whether a reading stamped no later than the last one also starts the window over, as a gap does
        self.checks_stamp_order = checks_stamp_order
        self.samples: deque[WindowSample] = deque()  # the oldest first
        self.last_identity: object = None  # of the reading added last

    def add(self, sampled_monotonic_s: float, sample_id: object, value: Any) -> bool:
        """Adds a reading unless it repeats the one added last, and returns whether it was new."""
        identity = sampled_monotonic_s if sample_id is None else sample_id
        if identity == self.last_identity:
            return False

        samples = self.samples
        if samples and (
            (self.checks_stamp_order and sampled_monotonic_s <= samples[-1].sampled_monotonic_s)
            or sampled_monotonic_s - samples[-1].sampled_monotonic_s > self.control_config.state_timeout_s
        ):
            samples.clear()
        self.last_identity = identity
        samples.append(WindowSample(sampled_monotonic_s, value))
        while len(samples) > 1 and samples[1].sampled_monotonic_s <= sampled_monotonic_s - self.history_s:
            samples.popleft()

        return True

    def clear(self) -> None:
        """Forgets every reading."""
        self.samples.clear()
        self.last_identity = None

    def recent(self, duration_s: float) -> list[WindowSample]:
        """Returns the samples of the last ``duration_s``, with the one before them that starts that span."""
        samples = list(self.samples)
        start_index = 0
        while (
            start_index + 1 < len(samples)
            and samples[start_index + 1].sampled_monotonic_s <= samples[-1].sampled_monotonic_s - duration_s
        ):
            start_index += 1

        return samples[start_index:]

    @classmethod
    def is_complete(cls, samples: Sequence[WindowSample], duration_s: float, rate_hz: float) -> bool:
        """Whether ``samples`` span ``duration_s`` with enough new samples for a control loop of ``rate_hz``."""
        elapsed_s = samples[-1].sampled_monotonic_s - samples[0].sampled_monotonic_s
        min_sample_n = max(cls.MIN_SAMPLES, math.ceil(duration_s * rate_hz * cls.FRESH_FRACTION))

        return elapsed_s >= duration_s and len(samples) >= min_sample_n
