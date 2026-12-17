# Adapted from PEAR for Fast-RUA (Apache-2.0).
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from ruckig import ControlInterface, InputParameter, OutputParameter, Result, Ruckig, Synchronization, Trajectory

from ..config import ControlConfig, MotionLimits
from ..layout import JointLayout
from .limits import JointLimits


@dataclass
class CommandSample:
    """One control period's commanded joint vector and its derivatives."""

    position: Sequence[float] | np.ndarray
    velocity: Sequence[float] | np.ndarray
    acceleration: Sequence[float] | np.ndarray
    is_finished: bool
    requested_target: Sequence[float] | np.ndarray | None = None  # a new held target the sample commits, if any


class JointTrajectory:
    """The online Ruckig state that finite sequences, holds and controlled stops share."""

    CAP_INPUTS = ("max_velocity", "max_acceleration", "max_jerk")  # Ruckig's inputs of the three motion caps

    def __init__(self, limits: JointLimits, layout: JointLayout, control_config: ControlConfig) -> None:
        self.limits, self.layout, self.control_config = limits, layout, control_config
        self.generator = Ruckig(layout.vector_length, control_config.control_period_s)
        self.input = InputParameter(layout.vector_length)
        self.output = OutputParameter(layout.vector_length)
        self.duration_s = 0.0  # of the trajectory last computed

    def hold(self, position: Sequence[float]) -> None:
        """Rests at ``position`` with zero derivatives, within the station's limits."""
        position = [float(value) for value in self.layout.vector(position)]

        self.head_for(position)
        self.input.current_position = position
        self.input.current_velocity = self.input.current_acceleration = [0.0] * self.layout.vector_length

    def head_for(self, target: Sequence[float], motion_caps: Sequence[Sequence[float]] | None = None) -> None:
        """Heads for rest at ``target`` in position mode, within ``motion_caps`` (by default the station's limits)."""
        motion_caps = self.limits.motion_caps() if motion_caps is None else motion_caps
        for name, caps in zip(self.CAP_INPUTS, motion_caps):
            setattr(self.input, name, list(caps))

        self.input.control_interface = ControlInterface.Position
        self.input.target_position = [float(value) for value in target]
        self.input.target_velocity = self.input.target_acceleration = [0.0] * self.layout.vector_length

    def advance(self) -> CommandSample:
        """Returns the sample of the next control period."""
        result = self.generator.update(self.input, self.output)
        if result < 0:
            raise RuntimeError(f"Trajectory update failed: {result}")

        return CommandSample(
            self.output.new_position,
            self.output.new_velocity,
            self.output.new_acceleration,
            result == Result.Finished,
        )

    def accept(self, sample: CommandSample) -> None:
        """Continues from ``sample``, which was sent."""
        self.input.current_position = list(sample.position)
        self.input.current_velocity = list(sample.velocity)
        self.input.current_acceleration = list(sample.acceleration)
        if sample.requested_target is not None:
            self.input.target_position = list(sample.requested_target)

    def stop(self, *, from_standstill: bool, braking_caps: tuple[Sequence[float], Sequence[float]] | None) -> None:
        """Brakes to rest, from standstill if ``from_standstill``, with the acceleration and jerk caps
        ``braking_caps`` if given."""
        zeros = [0.0] * self.layout.vector_length
        if from_standstill:
            self.input.current_velocity = self.input.current_acceleration = zeros
        if braking_caps is not None:
            self.input.max_acceleration, self.input.max_jerk = (list(caps) for caps in braking_caps)
        self.input.control_interface = ControlInterface.Velocity
        self.input.target_velocity = self.input.target_acceleration = zeros

        self.compute_trajectory()

    def compute_trajectory(self) -> None:
        """Computes the trajectory to the input's target, and raises if Ruckig rejects it or it leaves the bounds."""
        trajectory = Trajectory(self.layout.vector_length)
        if self.generator.calculate(self.input, trajectory) < 0:
            raise ValueError("Trajectory rejected")
        self.limits.check_trajectory(trajectory, self.input.current_position)

        self.duration_s = trajectory.duration


@dataclass(frozen=True)
class JointMove:
    """An immutable rest-to-rest move, checked against the station's limits when built."""

    MAX_DURATION_S = 120.0  # longer moves are rejected rather than run

    start: tuple[float, ...]
    goal: tuple[float, ...]
    motion_caps: tuple[tuple[float, ...], ...]  # the velocity, acceleration and jerk caps of the move

    @classmethod
    def build(
        cls,
        start: Sequence[float],
        goal: Sequence[float],
        limits: JointLimits,
        layout: JointLayout,
        *,
        speed_scale: float = 1.0,
        caps: MotionLimits | None = None,
    ) -> JointMove:
        """Returns a checked move from the held command ``start``, which may rest just outside a limit, to
        ``goal``."""
        start, goal = np.asarray(start, dtype=float), np.asarray(goal, dtype=float)
        vector_shape = (layout.vector_length,)
        if start.shape != vector_shape or goal.shape != vector_shape or not np.isfinite([start, goal]).all():
            raise ValueError(f"Expected finite {layout.vector_length}D start and goal")
        limits.check_positions(start, layout, limits.feedback_tolerance)
        limits.check_command(goal, start, layout)

        motion_caps = tuple(tuple(cap_values) for cap_values in limits.motion_caps(speed_scale, caps))
        move = cls(tuple(start), tuple(goal), motion_caps)
        limits.check_trajectory(move.trajectory, start)

        return move

    @cached_property
    def trajectory(self) -> Trajectory:
        """The Ruckig trajectory of this move."""
        vector_length = len(self.start)
        ruckig_input = InputParameter(vector_length)
        ruckig_input.current_position, ruckig_input.target_position = self.start, self.goal
        ruckig_input.max_velocity, ruckig_input.max_acceleration, ruckig_input.max_jerk = self.motion_caps
        # rest-to-rest phase synchronization keeps the joint-space path straight, for several arms at once too
        ruckig_input.synchronization = Synchronization.Phase

        trajectory = Trajectory(vector_length)
        if Ruckig(vector_length).calculate(ruckig_input, trajectory) < 0:
            raise ValueError("Ruckig rejected the joint target")
        if not np.isfinite(trajectory.duration) or trajectory.duration > self.MAX_DURATION_S:
            raise ValueError(f"Joint trajectory exceeds {self.MAX_DURATION_S:g} seconds")

        return trajectory

    @property
    def duration_s(self) -> float:
        """The move's duration."""
        return self.trajectory.duration

    def at_time(self, seconds: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns the position, velocity and acceleration ``seconds`` into the move."""
        if not np.isfinite(seconds):
            raise ValueError("Trajectory time must be finite")

        return tuple(np.asarray(vector) for vector in self.trajectory.at_time(np.clip(seconds, 0, self.duration_s)))
