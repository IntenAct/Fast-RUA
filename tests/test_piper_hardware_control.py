"""Hardware boundary exercised with synthetic clocks, locks and measured feedback."""

import errno
import threading
import time
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from rua_harness.real.piper.config import load_config
from rua_harness.real.piper.hardware.arm_state import (
    ActuatorFault,
    ArmFeedback,
    FeedbackError,
    FeedbackReader,
    WriteBlocked,
    actuator_codes,
    bounded_hold,
)
from rua_harness.real.piper.hardware.arms import SimulatedHardware
from rua_harness.real.piper.hardware.rest import recovery_targets
from rua_harness.real.piper.hardware.startup import StartupChecks
from rua_harness.real.piper.hardware.transmit import StrictCanSend
from rua_harness.real.piper.joint.control_loop import Cancelled, ControlFault, ControlLoop
from rua_harness.real.piper.layout import LAYOUT
from rua_harness.real.piper.motion.planner import Planner


@pytest.fixture
def setup():
    cfg = load_config(mock=True)
    planner = Planner(cfg)
    hw = SimulatedHardware(cfg.control, cfg)
    hw.connect()
    try:
        hw.enable(LAYOUT.arms, lambda: None, planner.checker)
        loop = ControlLoop(hw).start()
        try:
            yield planner, hw, loop
        finally:
            loop.close()
    finally:
        hw.shutdown()


def test_mask_bit_only_on_gripper():
    for code in (128, 192):
        assert actuator_codes((128,) * 6 + (code,)) == (128,) * 6 + (code - 128,)
    with pytest.raises(ActuatorFault):
        actuator_codes([0] * 6)


@pytest.mark.parametrize("status", [(0, 0, 2), (0, 0, 0), (0, 0, 1), (0x0B, 0, 1)])
def test_drag_teaching_feedback_only_valid_for_passive_observation(status):
    state = ArmFeedback((0,) * 7, (0,) * 7, 1.0, mode=(2, 0), status=status, codes=(64,) * 6 + (192,))
    state.validate(allow_teaching=True)
    assert state.teaching and state.powered and not state.enabled
    with pytest.raises(ActuatorFault, match="Teaching mode"):
        state.validate()
    for enabled in (True, False):
        with pytest.raises(ActuatorFault):
            state.validate(allow_teaching=True, enabled=enabled)


@pytest.mark.parametrize(
    "changes",
    [
        {"status": (1, 0, 2)},  # emergency stop
        {"status": (8, 0, 1)},  # overspeed
        {"status": (0, 1, 2)},  # controller fault
        {"status": (0, 0, 3)},  # replay
        {"status": (0x0C, 0, 1)},
        {"status": (0x0D, 0, 2)},
        {"codes": (65,) + (64,) * 6},
        {"mode": (7, 0)},  # offline trajectory
    ],
)
def test_passive_teaching_rejects_faults_and_playback(changes):
    state = ArmFeedback((0,) * 7, (0,) * 7, 1.0, **({"mode": (2, 0)} | changes))
    with pytest.raises(ActuatorFault):
        state.validate(allow_teaching=True)


def test_joint_stop_recovery_is_distinct_from_ordinary_hold():
    c = load_config(mock=True)
    planner = Planner(c)
    raw = {a: (0.0, -0.025, 0.01, 0.0, 0.0, 0.0, 1.0) for a in LAYOUT.arms}
    with pytest.raises(FeedbackError, match="J2"):
        bounded_hold(raw, c.joint_limits())
    target = recovery_targets(c, "both", raw, planner.checker)
    assert all(q[1:3] == (0, 0) for q in target.values())
    raw["left"] = (0.0, -0.08, 0.01, 0.0, 0.0, 0.0, 1.0)
    with pytest.raises(FeedbackError):
        recovery_targets(c, "both", raw, planner.checker)


def test_independent_packet_ages_and_clock_step():
    reader = FeedbackReader(None, None, SimpleNamespace(channel="mock"), 0.1)
    reader.offset = 0.0
    n = len(reader.PACKETS)
    pairs = reader._timestamps([10.003] * n, 10, 0)
    assert pairs[0][1] == 10
    reader.last_stamps = pairs
    # A wall-clock jump separates this sensor from its peers. The old sample
    # cannot acquire a new timestamp merely because the clock was re-anchored.
    result = reader._timestamps([10.003] + [20.02] * (n - 1), 10.02, -10)
    assert result[0] == pairs[0] and result[1][1] == pytest.approx(10.02)
    with pytest.raises(FeedbackError, match="joint_12"):
        reader._timestamps([10.003] + [20.2] * (n - 1), 10.2, -10)
    with pytest.raises(FeedbackError, match="controller"):
        reader._timestamps([10.05] * (n - 1) + [10.06], 10.05, 0)


def test_strict_transmit_latches_first_write_without_retry():
    bus = Mock()
    bus.send.side_effect = OSError(errno.ENOBUFS, "full")
    comm = SimpleNamespace(send_bus=bus, recv_bus=bus)
    arm = Mock()
    arm.get_context.return_value.get_comm.return_value = comm
    tx = StrictCanSend(arm)
    frame = SimpleNamespace(arbitration_id=0x155)
    with pytest.raises(OSError):
        comm.send(frame)
    with pytest.raises(RuntimeError, match="0x155"):
        comm.send(frame)
    assert tx.fault and not tx.counts and bus.send.call_count == 1


def test_station_and_aio_locks_are_exclusive_and_released(tmp_path, monkeypatch):
    import fcntl
    import os

    from rua_harness.real.piper.hardware import startup

    monkeypatch.setattr(startup, "Path", lambda name: tmp_path)
    monkeypatch.setattr(StartupChecks, "verify_sdk_revision", lambda: None)
    monkeypatch.setattr(StartupChecks, "can_links", lambda: {})
    monkeypatch.setattr(StartupChecks, "inspect_bus", lambda arm, links: {})
    monkeypatch.setattr(StartupChecks, "ensure_idle", lambda channels: None)
    config = load_config(mock=True)
    with ExitStack() as held:
        StartupChecks.reserve(config, held)
        for side in LAYOUT.arms:
            for name in (f"piper-station-{os.getuid()}-sim_{side}", f"piper-aio-sim_{side}"):
                with (tmp_path / f"{name}.lock").open() as lock, pytest.raises(BlockingIOError):
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    with ExitStack() as again:
        StartupChecks.reserve(config, again)


def test_cancel_brakes_instead_of_finishing_plan(setup):
    planner, hw, loop = setup
    start = loop.snapshot()[1]
    t = planner.pose("left", start)
    t[2, 3] += 0.06
    plan = planner.plan_goto("left", start, t, path="line")
    event = threading.Event()
    timer = threading.Timer(0.25, event.set)
    timer.start()
    try:
        with pytest.raises(Cancelled):
            loop.execute(plan, event)
    finally:
        timer.join()
    assert loop.stop_owned_execution()["confirmed"] and not hw.writes["right"]
    states, target = loop.snapshot()
    assert target != start and target != plan.goal
    np.testing.assert_allclose(states["left"].position, target[:7])
    assert loop._trajectory.input.current_velocity == [0.0] * 14


@pytest.mark.parametrize(
    "width_m, force_n, expected",
    [
        (0.0009, -0.309, "closed_without_confirmed_object"),
        (0.0005, 0.2, "closed_without_confirmed_object"),
        (0.0001, 0.061, "closed_without_confirmed_object"),
        (0.0001, -0.309, "closed_without_confirmed_object"),
        (0.0009, 0.061, "closed_without_confirmed_object"),
    ],
)
def test_closed_gripper_uses_same_result_for_thin_and_empty(setup, width_m, force_n, expected):
    _, hw, loop = setup
    opening = width_m / hw.config.arms["left"].gripper_max_m
    state = SimpleNamespace(position=(opening,), effort=(force_n,))
    assert loop._grip_outcome("left", 1.0, 0.0, state, None) == expected


def test_resistance_and_cancelled_open_preserve_previous_evidence(setup):
    p, hw, loop = setup
    hw.obstruction["left"] = 0.8
    result = loop.execute(p.plan_gripper("left", loop.snapshot()[1], 0.7))
    assert result["outcome"] == "resistance_detected" and result["width_m"] == pytest.approx(0.08)
    cancel = threading.Event()
    timer = threading.Timer(0.12, cancel.set)
    timer.start()
    try:
        with pytest.raises(Cancelled):
            loop.execute(p.plan_gripper("left", loop.snapshot()[1], 1.0, 0.8), cancel)
    finally:
        timer.join()
    assert loop._blocked_gripper_openings == {"left": 0.8}
    measured = loop.snapshot()[0]["left"].position[-1]
    result = loop.execute(p.plan_gripper("left", loop.snapshot()[1], 1.0, measured))
    assert result["outcome"] == "open" and not loop._blocked_gripper_openings


@pytest.mark.parametrize("error,failed", [(WriteBlocked("stale"), False), (OSError("bus down"), True)])
def test_distinguish_prewrite_and_send_failures(setup, monkeypatch, error, failed):
    p, hw, loop = setup
    write = Mock(side_effect=error)
    monkeypatch.setattr(hw, "write", write)
    with pytest.raises(ControlFault):
        loop.execute(p.plan_gripper("right", loop.snapshot()[1], 0.9))
    assert write.call_count == 1 and loop.write_failed == failed
    assert not loop.stop_owned_execution()["confirmed"]
    with pytest.raises(ControlFault):
        loop.snapshot()


def test_tracking_failure_uses_measured_hold_once(setup):
    _, hw, loop = setup
    hw.positions["right"] = (0.15, *hw.positions["right"][1:])
    deadline = time.monotonic() + 1.0
    while loop.fault is None and time.monotonic() < deadline:
        time.sleep(0.01)
    assert loop.status == "FAULT" and "tracking error" in str(loop.fault)
    assert hw.writes == {"left": 0, "right": 1}
    assert hw.last_target["right"][0] == 0.15
    assert not loop.write_failed and loop.hold_error is None


def test_stale_feedback_never_sends_a_hold(setup):
    _, hw, loop = setup
    hw.link_error = "stale"
    with pytest.raises(ControlFault, match="stale"):
        loop.hold_wait(0.2)
    assert not any(hw.writes.values())


def test_arrival_cannot_use_feedback_before_the_final_command(setup):
    from dataclasses import replace

    _, _, loop = setup
    states, _ = loop.snapshot()
    sent = min(s.sampled_monotonic_s for s in states.values())
    assert loop._settled(states, sent)
    assert not loop._settled(states, sent + 0.01)
    states["right"] = replace(states["right"], motor_stamp=sent - 0.001)
    assert not loop._settled(states, sent)


def test_inflight_enable_needs_fresh_power_feedback(monkeypatch):
    from rua_harness.real.piper.hardware.arms import SocketCanHardware

    cfg = load_config(mock=True)
    hw = SocketCanHardware(cfg.control, cfg)
    hw.pending_enable = "left"
    hw.enable_sent = time.monotonic()
    disabled = SimpleNamespace(powered=False, power_stamp=hw.enable_sent)
    powered = SimpleNamespace(powered=True, power_stamp=hw.enable_sent + 0.025)
    read = Mock(side_effect=[({"left": disabled}, {}), ({"left": powered}, {})])
    monkeypatch.setattr(hw, "diagnostics", read)
    assert hw.enable_uncertain() and read.call_count == 2
    disabled.power_stamp = hw.enable_sent + 0.03
    monkeypatch.setattr(hw, "diagnostics", lambda: ({"left": disabled}, {}))
    assert not hw.enable_uncertain()


def test_feedback_shared_by_validation_and_write(setup, monkeypatch):
    p, hw, loop = setup
    start = loop.snapshot()[1]
    goal = p.pose("left", start)
    goal[2, 3] += 0.02
    plan = p.plan_goto("left", start, goal, grip=0.9)
    read, write = hw.read, hw.write
    latest = None

    def observe():
        nonlocal latest
        latest = read()
        return latest

    def submit(targets, sides, states):
        assert states is latest
        assert sides == ("left",)
        return write(targets, sides, states)

    monkeypatch.setattr(hw, "read", observe)
    monkeypatch.setattr(hw, "write", submit)
    monkeypatch.setattr(p.checker, "check", Mock(side_effect=AssertionError("checked during streaming")))
    assert loop.execute(plan)["outcome"] == "reached"
    assert hw.writes["left"] > 1 and not hw.writes["right"]


def test_partial_reservation_failure_releases_earlier_locks(tmp_path, monkeypatch):
    import fcntl
    import os

    from rua_harness.real.piper.hardware import startup

    cfg = load_config(mock=True)
    monkeypatch.setattr(startup, "Path", lambda _: tmp_path)
    monkeypatch.setattr(StartupChecks, "verify_sdk_revision", lambda: None)
    with (tmp_path / "piper-aio-sim_right.lock").open("w") as occupied:
        fcntl.flock(occupied, fcntl.LOCK_EX)
        with pytest.raises(BlockingIOError), ExitStack() as stack:
            StartupChecks.reserve(cfg, stack)
        for name in (f"piper-station-{os.getuid()}-sim_left", "piper-aio-sim_left"):
            with (tmp_path / f"{name}.lock").open() as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_camera_serial_is_not_the_usb_asic_identity(monkeypatch):
    import sys

    info = SimpleNamespace(serial_number="sn", asic_serial_number="asic", name="name", firmware_version="fw")
    tags = {"sn": "camera-sample", "asic": "usb-sample", "name": "D435", "fw": "test"}
    device = SimpleNamespace(get_info=tags.__getitem__, supports=tags.__contains__)
    rs = SimpleNamespace(camera_info=info, context=lambda: SimpleNamespace(query_devices=lambda: [device]))
    monkeypatch.setitem(sys.modules, "pyrealsense2", rs)
    assert StartupChecks.realsense_devices() == [
        {"serial": "camera-sample", "usb_serial": "usb-sample", "model": "D435", "firmware": "test"}
    ]
