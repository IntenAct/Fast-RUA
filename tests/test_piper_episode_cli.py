"""Public piper contracts, command-line isolation and real subprocess kernel tests."""

import inspect
import json
import os
import pty
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from rua_harness.benches.armhost import ARM_CALLS
from rua_harness.kernel.host import CallFailed
from rua_harness.real.piper import __main__ as cli
from rua_harness.real.piper import session as piper_session
from rua_harness.real.piper.calibration import Board, save_verification
from rua_harness.real.piper.cameras import Frame, SimulatedCameras
from rua_harness.real.piper.config import CONFIG_DIR, load_config
from rua_harness.real.piper.hardware.arms import SimulatedHardware, SocketCanHardware
from rua_harness.real.piper.hardware.startup import StartupChecks
from rua_harness.real.piper.host import PUBLIC, DualArmHost
from rua_harness.real.piper.joint.control_loop import ControlLoop
from rua_harness.real.piper.layout import LAYOUT
from rua_harness.real.piper.motion.planner import Planner
from rua_harness.real.piper.proxy import Robot
from rua_harness.real.piper.session import DualArmEpisode, DualArmSession
from rua_harness.robot.proxy import Robot as DualArmRobot
from rua_harness.robot.results import Thing, ThingList
from rua_harness.runtime.card import system_prompt
from rua_harness.runtime.llm import Gateway, GatewayError, Reply

ROOT = Path(__file__).resolve().parents[1]
SIM = CONFIG_DIR / "piper.simulated.yaml"


def test_public_contract_and_prompt_variants():
    assert set(PUBLIC) == set(ARM_CALLS)
    for name in PUBLIC:
        impl, original = getattr(Robot, name), getattr(DualArmRobot, name, getattr(DualArmHost, name))
        if isinstance(original, property):
            assert isinstance(impl, property)
        else:
            assert inspect.signature(original) == inspect.signature(impl)
    session = DualArmSession(load_config(mock=True), "test")
    assert "robot.find" not in system_prompt("piper", session.prompt_variant())
    session.perception = True
    assert "robot.find" in system_prompt("piper", session.prompt_variant())
    assert "done" in session.tools()[1]["function"]["parameters"]["properties"]["status"]["enum"]


@pytest.mark.parametrize("api, stream", [("openai", False), ("anthropic", True)])
def test_cli_stream_preset_respects_gateway(api, stream, monkeypatch, tmp_path):
    episode = Mock()
    episode.return_value.end = "finish"
    episode.return_value.errors = []
    monkeypatch.setattr(cli, "DualArmEpisode", episode)
    monkeypatch.setenv("RUA_HARNESS_API", api)
    monkeypatch.delenv("RUA_HARNESS_STREAM", raising=False)
    assert cli.main(["--mock", "--task", "test", "--results", str(tmp_path)]) == 0
    assert episode.call_args.args[1].stream is stream


def test_default_check_never_opens_hardware_without_a_site(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(StartupChecks, "verify_sdk_revision", lambda: {"version": "fake"})
    monkeypatch.setattr(StartupChecks, "inventory", lambda: {"can": {}, "usb_cameras": {}})
    monkeypatch.setattr(SocketCanHardware, "connect", Mock(side_effect=AssertionError("physical hardware opened")))
    assert cli.main([]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["motion"] is False and report["motion_blockers"]


@pytest.mark.parametrize(
    "args",
    [
        ["--allow-motion", "--mock", "--task", "x"],
        ["--allow-motion", "--perception-only", "--task", "x"],
        ["--perception-only", "--query-firmware", "--task", "x"],
        ["--perception-only", "--task", "x"],
        ["--allow-motion", "--replay", "test.npz", "--task", "x"],
        ["--home"],
        ["--recover-rest", "both"],
        ["--task", "go"],
        ["--allow", "--task", "x"],
        ["--mock", "--query-firmware", "--task", "x"],
        ["--mock", "--task", "x", "--robot-config", str(CONFIG_DIR / "piper.example.yaml")],
        ["--allow-motion", "--task", "x", "--robot-config", str(SIM)],
    ],
)
def test_modes_cannot_select_wrong_hardware(args, monkeypatch):
    monkeypatch.setattr(SocketCanHardware, "connect", Mock(side_effect=AssertionError("physical hardware opened")))
    with pytest.raises(SystemExit) as caught:
        cli.main(args)
    assert caught.value.code == 2


@pytest.mark.parametrize("replay", [False, True])
def test_perception_only_releases_devices_before_script_and_rejects_motion(monkeypatch, tmp_path, replay):
    config = load_config(mock=True)
    config.backend = "socketcan"
    for side, arm in config.arms.items():
        arm.adapter_serial = side
    positions = {side: (0.0,) * 7 for side in LAYOUT.arms}
    frames = {
        role: Frame(
            np.zeros((480, 640, 3), np.uint8),
            np.full((480, 640), 0.95, np.float32),
            np.array(entry.K),
            1,
            1.0,
            0.001,
        )
        for role, entry in config.cameras.items()
    }
    calls = []

    @contextmanager
    def passive(config, *, motion, query_firmware=False):
        assert not replay and not motion and not query_firmware
        calls.append("connected")
        yield SimpleNamespace(diagnostics=lambda: ({s: SimpleNamespace(position=q) for s, q in positions.items()}, {}))
        calls.append("disconnected")

    def workers(config):
        assert not replay
        return SimpleNamespace(capture=lambda names: frames, close=lambda: calls.append("closed"))

    monkeypatch.setattr(piper_session, "connected", passive)
    monkeypatch.setattr(piper_session, "RealSenseWorkers", workers)
    monkeypatch.setattr(piper_session, "enable", Mock(side_effect=AssertionError("enabled")))
    path = tmp_path / "snapshot.npz" if replay else None
    if replay:
        save_verification(path, config, frames, positions, Board(), 0.0005)
    session = DualArmSession(config, "projection", perception_only=True, replay=path)
    try:
        session.open(SimpleNamespace(sam3_url=""), Mock(), Mock())
        assert calls == ([] if replay else ["connected", "closed", "disconnected"])
        assert session.controller is None and not session.over
        assert session.dispatch("to_world", ("head", (160, 120)), {}).xyz is not None
        for name in ("goto", "arc", "gripper", "home", "wait"):
            with pytest.raises(CallFailed) as exc:
                session.dispatch(name, (), {})
            assert exc.value.kind == "NotExecuted"
        assert session.step == 0
        assert session.report(None)["physical_hardware"] is not replay
    finally:
        session.close()


def test_offline_workspace_and_mock_never_reserve_device_locks(monkeypatch, capsys):
    monkeypatch.setattr(StartupChecks, "reserve", Mock(side_effect=AssertionError("real CAN access")))
    assert cli.main(["--workspace-check", "--robot-config", str(SIM)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["home"] == "ok" and result["left_lift"]["path"] == "line"
    assert result["right_lower"]["path"] == "line"


@pytest.fixture
def host():
    cfg = load_config(mock=True)
    hw = SimulatedHardware(cfg.control, cfg)
    hw.connect()
    planner = Planner(cfg)
    hw.enable(LAYOUT.arms, lambda: None, planner.checker)
    loop = ControlLoop(hw).start()
    cameras = SimulatedCameras(cfg, planner.kin, loop)
    try:
        yield DualArmHost(planner, loop, cameras, "test", step_limit=1)
    finally:
        loop.close()
        hw.shutdown()


def test_dry_run_rejection_budget_and_no_sam3(host):
    move = host.goto("left", by=(0, 0, 0.02), dry_run=True)
    assert move.ok and not move.moved and move.steps > 1
    failure = host.goto("left", by=(0, 0, -1), dry_run=True)
    assert not failure.ok and not failure.moved
    with pytest.raises(CallFailed, match="budget"):
        host.goto("left", by=(0, 0, 0.02))
    with pytest.raises(CallFailed) as rejected:
        host.goto("left", by=(0, 0, -1))
    assert rejected.value.kind == "NotExecuted"
    with pytest.raises(CallFailed, match="sam3-url"):
        host.dispatch("find", ("head", "red object"), {})
    assert host.step == 0 and not any(host.controller.hw.writes.values())
    assert host.wait(1).steps == 1 and host.over


def test_grip_measured_width_and_home_preserves_aperture(host):
    host.step_limit = 100
    host.controller.hw.obstruction["left"] = 0.8
    result = host.gripper("left", "close")
    assert result.holding and result.width_m == pytest.approx(0.08)
    assert host.state().left.holding and host.state().left.goal == 0
    assert host.state().left.holding_known and host.state().left.width_m == pytest.approx(0.08)
    host.home()
    assert host.state().left.gripper == 0.8 and host.state().left.goal == 0
    assert host.gripper("left", "open").holding is False


def test_stuck_fully_open_is_unknown_not_a_grasp(host):
    host.step_limit = 100
    host.controller.hw.obstruction["right"] = 1.0
    result = host.gripper("right", "close")
    assert result.holding is None and result.width_m == pytest.approx(0.1)
    assert host.state().right.holding is None and not host.state().right.holding_known
    assert any("jam" in note for note in result.notes)


def test_thin_grasp_has_native_closed_reading_in_grip_and_status(host):
    host.step_limit = 100
    host.controller.hw.obstruction["left"] = 0.009
    grip = host.gripper("left", "close")
    assert grip.holding is False and grip.width_m == pytest.approx(0.0009)
    assert "closed fully" in str(grip) and "something thin" in str(grip)
    left = host.state().left
    assert left.holding is False and left.holding_known
    assert "closed fully (empty, or something thin)" in str(left)
    assert host.motion_stats["unconfirmed_grasps"] == 1
    assert host.goto("left", (0.32, 0.10, 0.14), pitch=70, yaw=0, path="swing", dry_run=True).ok
    assert host.gripper("left", "open").holding is False
    assert host.state().left.holding is False


def test_unconfirmed_close_records_feedback_without_restricting_motion(host):
    host.step_limit = 100
    grip = host.gripper("left", "close")
    assert grip.holding is False and host.motion_stats["unconfirmed_grasps"] == 1
    assert host.arc("left", [0, 0.309, 0], 5, axis="z", dry_run=True).ok
    target = dict(xyz=(0.32, 0.10, 0.14), pitch=70, yaw=0, path="swing")
    move = host.dispatch("goto", ("left",), target)
    assert move.ok and move.moved and move.path == "swing"
    assert host.state().left.goal == 0
    assert host.gripper("left", "open").holding is False


def test_measure_returns_scene_result_without_planning(host, monkeypatch):
    host.scene = Mock()
    host.scene.things.return_value = []
    paper = Thing(1, "paper", True, (0.3488, -0.007, -0.0068), 0.0005, (0.0646, 0.0485, 0.0145), on_z=-0.014, step=0)
    host.scene.measure.return_value = paper
    host.scene.things.return_value = [paper]
    plan = Mock(side_effect=AssertionError("measurement started a motion plan"))
    monkeypatch.setattr(host.planner, "plan_goto", plan)
    assert host.measure("paper") is paper and not paper.notes
    assert isinstance(host.things(), ThingList) and host.things() == [paper]
    plan.assert_not_called()


def test_measured_obstacle_on_the_way_is_advisory(host):
    target = (0.32, 0.1, 0.14)
    options = dict(pitch=70, yaw=0, path="swing", dry_run=True)
    original = host.goto("left", target, **options)
    assert original.ok
    host.scene = Mock()
    obstacle = Thing(7, "box", True, (0.27, 0.21, 0.2), 0.4, (0.14, 0.12, 0.4), on_z=0, grip_yaw=0, step=0)
    host.scene.things.return_value = [obstacle]
    preview = host.goto("left", target, **options)
    assert preview.ok and preview.at == original.at and preview.steps == original.steps
    assert "Thing#7" in str(preview)
    assert host.step == 0 and not any(host.controller.hw.writes.values())


def test_shared_reading_and_argument_contract(host):
    assert isinstance(host.things(), ThingList)
    assert host.state().left.holding is False
    assert host.state().left.at == tuple(round(float(x), 4) for x in host.pose("left")[:3, 3])
    assert host.task().start["left"][0] == tuple(round(float(x), 3) for x in host.pose("left")[:3, 3])
    px = host.to_pixel((0.32123, 0.04567, 0.03))
    assert px == tuple(round(x, 1) for x in px)
    for pair in ((), 1, ("left",)):
        with pytest.raises(CallFailed) as exc:
            host.dispatch("to_world", ("head", (160, 120)), {"pair": pair})
        assert exc.value.kind == "ValueError"
    with pytest.raises(CallFailed) as exc:
        host.dispatch("gripper", ("left", "foo"), {})
    assert exc.value.kind == "ValueError"
    assert host.dispatch("wait", ("1",), {}).steps == 1


def test_rejected_preview_is_not_executed_or_counted_as_an_attempt(host, monkeypatch):
    plan = Mock(wraps=host.planner.plan_goto)
    monkeypatch.setattr(host.planner, "plan_goto", plan)
    args = ("left", (0.32, 0.1, 0.14))
    options = dict(pitch=90, yaw=0, path="swing")
    preview = host.dispatch("goto", args, dict(options, dry_run=True))
    assert not preview.ok and "J5 upper limit" in preview.notes[0]
    assert any("pitch=70" in hint for hint in preview.alternatives)
    with pytest.raises(CallFailed, match="J5 upper limit") as exc:
        host.dispatch("goto", args, options)
    assert all(hint in exc.value.text for hint in preview.alternatives)
    assert plan.call_count == 2
    assert host.dispatch("goto", args, dict(options, pitch=70, dry_run=True)).ok
    assert host.motion_stats["unreachable_previews"] == host.motion_stats["refused"] == 1
    assert not any(host.controller.hw.writes.values())


def test_repeated_refusals_and_previews_are_recoverable(host):
    args = ("right", (0.33, -0.019, -0.1))
    for pitch in [60, 60, 60, 75, 50, 30]:
        with pytest.raises(CallFailed) as exc:
            host.dispatch("goto", args, {"pitch": pitch})
        assert exc.value.kind == "NotExecuted"
        preview = host.dispatch("goto", args, {"pitch": pitch, "dry_run": True})
        assert not preview.ok and "Same failed preview" not in str(preview)
    assert not host.over and host.step == 0 and not any(host.controller.hw.writes.values())
    assert host.motion_stats["refused"] == host.motion_stats["unreachable_previews"] == 6
    assert host.dispatch("wait", (1,), {}).steps == 1


def test_kernel_can_catch_repeated_not_executed_and_recover(tmp_path):
    script = tmp_path / "repeated.py"
    script.write_text(
        "for _ in range(10):\n"
        '    try: robot.goto("right", (0.33, -0.019, -0.1))\n'
        "    except NotExecuted: pass\n"
        "robot.wait(1)\n"
    )
    out = subprocess.run(command(script, tmp_path), capture_output=True, text=True, env=environment(), timeout=20)
    result = json.loads(next(tmp_path.glob("piper-*/result.json")).read_text())
    assert out.returncode == 0 and result["step"] == 1
    assert result["motion_diagnostics"]["refused"] == 10
    assert not result["errors"] and result["robot_calls"] == {"goto": 10, "wait": 1}


def test_release_preserves_native_tools_outputs_and_explicit_pictures(tmp_path, monkeypatch):
    session = DualArmSession(load_config(mock=True), "put both objects into the box")
    episode = DualArmEpisode(session, cli.EpisodeSettings(api_key_file=""), tmp_path)
    place = ("python", {"code": "robot.gripper('right','close')\nrobot.gripper('right','open')"})
    assign = ("python", {"code": "preview = robot.arc('left', [0, 0.309, 0], 180, dry_run=True)"})
    decisions = [
        [place, assign],
        [("python", {"code": "print(preview)\nrobot.look('head', grid=True)"})],
        [("finish", {"status": "done", "summary": "Checked."}), ("python", {"code": "robot.home()"})],
    ]
    seen = []

    def ask(self, messages, tools, **kwargs):
        session.controller.hw.obstruction["right"] = 0.57
        seen.append(([t["function"]["name"] for t in tools], messages.copy()))
        calls = [{"function": {"name": name, "arguments": args}} for name, args in decisions[len(seen) - 1]]
        return Reply("", calls, "tool_calls", {})

    monkeypatch.setattr(Gateway, "ask", ask)
    episode.run()
    result = json.loads((episode.rec.dir / "result.json").read_text())
    assert result["end"] == "finish" and result["finish"]["status"] == "done" and not result["errors"]
    assert result["success"] is None and result["robot_calls"] == {"gripper": 2, "arc": 1, "look": 1}
    assert result["cells"] == 3
    assert all(tools == ["python", "finish"] for tools, _ in seen)
    assert json.dumps(seen[0][1]).count(session.instruction) == 1
    after_release, preview = seen[1][1][-2:]
    assert after_release["role"] == preview["role"] == "tool"
    assert "finish" not in after_release["content"] and "Grip right" in after_release["content"]
    assert preview["content"].splitlines()[0] == "(no output)" and "reachable" not in preview["content"]
    printed, picture = seen[2][1][-2:]
    assert "NOT reachable" in printed["content"]
    assert picture["role"] == "user" and picture["content"][-1]["type"] == "image_url"
    assert "head (grid)" in picture["content"][-2]["text"]


def test_finish_uses_native_argument_handling_and_stops_following_calls():
    episode = object.__new__(DualArmEpisode)
    episode.finish = None
    episode.session = DualArmSession(load_config(mock=True), "report")
    episode.rec = SimpleNamespace(event=lambda row: None)
    episode.tools = episode.session.tools()

    def submit(name, values):
        return episode._answer_inner({"function": {"name": name, "arguments": json.dumps(values)}})

    assert "Could not read" in submit("finish", [])
    assert episode.finish is None
    submit("finish", {"code": "robot.home()"})
    assert episode.finish == {"status": "", "summary": ""}
    assert "Not run" in submit("python", {"code": "robot.home()"})
    assert [tool["function"]["name"] for tool in episode.tools] == ["python", "finish"]


def test_combined_open_releases_at_start_and_repeated_close_keeps_tracking(host):
    host.step_limit = 100
    host.scene = Mock()
    host.scene.things.return_value = []
    host.controller.hw.obstruction["left"] = 0.4
    assert host.gripper("left", " closed ").holding
    assert host.gripper("left", "shut").holding
    host.scene.grasped.assert_called_once()
    start = host.pose("left")
    move = host.dispatch("goto", ("left",), {"by": (0, 0, 0.04), "grip": "OPENED"})
    assert move.ok and not move.dropped and move.at[2] > start[2, 3] + 0.03
    host.scene.released.assert_called_once()
    np.testing.assert_allclose(host.scene.released.call_args.args[0], start)
    assert host.scene.released.call_args.kwargs == {"hand": "left"}


@pytest.mark.parametrize("contact", [False, True])
def test_slip_during_lift_obeys_contact_and_stops_only_the_motion(host, contact):
    host.step_limit = 100
    host.controller.hw.obstruction["left"] = 0.4
    assert host.gripper("left", "close").holding
    host.controller.hw.obstruction.clear()
    args = {"by": (0, 0, 0.04), "contact": contact}
    if contact:
        move = host.dispatch("goto", ("left",), args)
        assert move.reached and move.dropped and not move.ok and not move.halt
    else:
        host.scene = Mock()
        host.scene.things.return_value = []
        start = host.step
        planned = host.goto("left", **args, dry_run=True)
        with pytest.raises(CallFailed, match="rest of the motion") as exc:
            host.dispatch("goto", ("left",), args)
        assert exc.value.kind == "Dropped" and start < host.step < start + planned.steps
        host.scene.released.assert_called_once()
    assert host.state().left.holding is False
    assert not host.over and host.controller.status == "HOLD"
    assert host.dispatch("wait", (1,), {}).steps == 1


def test_final_descent_reports_slip_without_aborting_touchdown(host, monkeypatch):
    host.step_limit = 100
    host.goto("left", by=(0, 0, 0.04))
    hw = host.controller.hw
    hw.obstruction["left"] = 0.4
    assert host.gripper("left", "close").holding
    write = hw.write
    end_z = host.pose("left")[2, 3] - 0.04

    def touchdown(targets, sides, states):
        if host.planner.kin.fk_rua_pose("left", targets["left"])[2, 3] < end_z + 0.01:
            hw.obstruction.clear()
        write(targets, sides, states)

    monkeypatch.setattr(hw, "write", touchdown)
    move = host.dispatch("goto", ("left",), {"by": (0, 0, -0.04)})
    assert move.reached and move.dropped and not move.ok and not move.halt and not move.skipped


@pytest.mark.parametrize("lag", [8, 10, 15])
def test_open_descent_held_up_warns_and_refuses_once_above_threshold(host, monkeypatch, lag):
    host.step_limit = 100
    host.goto("left", by=(0, 0, 0.04))
    pose = host.pose
    execute = host.controller.execute

    def shifted(arm):
        result = pose(arm)
        result[2, 3] += lag / 1000
        return result

    def run(*args, **kwargs):
        report = execute(*args, **kwargs)
        monkeypatch.setattr(host, "pose", shifted)
        return report

    monkeypatch.setattr(host.controller, "execute", run)
    move = host.dispatch("goto", ("left",), {"by": (0, 0, -0.04)})
    assert move.blocked and not move.halt and move.lag_mm == pytest.approx(lag)
    step = host.step
    if lag > 10:
        with pytest.raises(CallFailed, match="NOT closed") as exc:
            host.dispatch("gripper", ("left", "close"), {})
        assert exc.value.kind == "Blocked" and host.step == step and host.state().left.gripper == 1
    host.controller.hw.obstruction["left"] = 0.4
    grip = host.dispatch("gripper", ("left", "close"), {})
    assert grip.holding and f"{lag} mm short" in str(grip)
    assert host.short["left"] is None


@pytest.mark.parametrize("grip", [None, "close"])
def test_stall_brakes_before_endpoint_and_does_not_cancel_episode(host, monkeypatch, grip):
    host.step_limit = 100
    loop = host.controller
    write = loop.hw.write
    start = loop.hw.positions["left"]
    args = dict(by=(0, 0, 0.03), grip=grip)
    planned = host.goto("left", dry_run=True, **args).steps

    def stalled(targets, sides, states):
        write(targets, sides, states)
        loop.hw.positions["left"] = (*start[:6], loop.hw.positions["left"][-1])

    monkeypatch.setattr(loop.hw, "write", stalled)
    move = host.goto("left", **args)
    assert move.skipped > 0 and move.blocked and move.halt == "Blocked" and not move.ok
    assert move.steps == 4 and move.steps + move.skipped == planned
    assert move.lag_mm > 15 and loop.status == "HOLD" and not host.over
    assert host.target[:6] == start[:6]
    assert host.dispatch("wait", (1,), {}).steps == 1


@pytest.mark.parametrize("contact", [False, True])
def test_static_joint_resistance_rebases_hold_and_allows_recovery(host, monkeypatch, contact):
    host.step_limit = 100
    hw = host.controller.hw
    write = hw.write
    target = host.pose("left")
    target[2, 3] += 0.04
    stop = host.planner.plan_goto("left", host.target, target).goal[2] + 0.03

    def obstructed(targets, sides, states):
        write(targets, sides, states)
        q = list(hw.positions["left"])
        q[2] = max(stop, q[2])
        hw.positions["left"] = tuple(q)

    monkeypatch.setattr(hw, "write", obstructed)
    move = host.dispatch("goto", ("left",), dict(by=(0, 0, 0.04), contact=contact))
    assert move.blocked and not move.halt and 10 < move.lag_mm < 20
    assert not host.over and host.controller.status == "HOLD"
    assert host.target[:6] == hw.positions["left"][:6]
    monkeypatch.setattr(hw, "write", write)
    assert host.goto("left", by=(0, 0, 0.01)).ok


@pytest.mark.parametrize("combined,contact", [(False, False), (True, False), (True, True)])
def test_jammed_release_is_recoverable(host, monkeypatch, combined, contact):
    host.step_limit = 100
    hw = host.controller.hw
    hw.obstruction["left"] = 0.4
    assert host.gripper("left", "close").holding
    hw.obstruction.clear()
    write = hw.write

    def jam(targets, sides, states):
        write(targets, sides, states)
        hw.positions["left"] = (*hw.positions["left"][:6], 0.4)

    monkeypatch.setattr(hw, "write", jam)
    if combined:
        args = ("goto", ("left",), dict(by=(0, 0, 0.02), grip="open", contact=contact))
    else:
        args = ("gripper", ("left", "open"), {})
    if contact:
        result = host.dispatch(*args)
        assert not result.halt and "opened only" in str(result)
    else:
        with pytest.raises(CallFailed, match="opened only") as exc:
            host.dispatch(*args)
        assert exc.value.kind == "Blocked"
    assert not host.over and host.target[6] == 0.4
    monkeypatch.setattr(hw, "write", write)
    assert host.gripper("left", "open").opening == 1


def test_homing_reports_lost_grip(host):
    host.step_limit = 100
    host.goto("left", by=(0, 0, 0.02))
    host.controller.hw.obstruction["left"] = 0.4
    assert host.gripper("left", "close").holding
    host.controller.hw.obstruction.clear()
    result = host.dispatch("home", ("left",), {})
    assert result.dropped and not result.ok and "left" in result.notes[0]


@pytest.mark.parametrize("lag_mm,contact", [(4, False), (7, False), (26, False), (26, True)])
def test_dispatch_measures_lag_from_command_and_halts_on_large_lag(host, monkeypatch, lag_mm, contact):
    host.step_limit = 100
    pose = host.pose
    execute = host.controller.execute

    def shifted(arm):
        result = pose(arm)
        result[0, 3] -= lag_mm / 1000
        return result

    def run(*args, **kwargs):
        report = execute(*args, **kwargs)
        monkeypatch.setattr(host, "pose", shifted)
        return report

    monkeypatch.setattr(host.controller, "execute", run)
    args = {"by": (0, 0, 0.02), "contact": contact}
    if lag_mm > 25 and not contact:
        with pytest.raises(CallFailed, match="BLOCKED") as exc:
            host.dispatch("goto", ("left",), args)
        assert exc.value.kind == "Blocked" and not host.over
    else:
        move = host.dispatch("goto", ("left",), args)
        assert move.lag_mm == pytest.approx(lag_mm)
        assert move.blocked == (lag_mm > 5) and move.ok == (lag_mm <= 5)


def command(script, folder):
    return [
        sys.executable,
        "-m",
        "rua_harness.real.piper",
        "--mock",
        "--no-sam3",
        "--task",
        "test",
        "--script",
        str(script),
        "--results",
        str(folder),
    ]


def environment():
    return {
        **{k: v for k, v in os.environ.items() if not k.startswith("RUA_HARNESS_")},
        "PYTHONPATH": str(ROOT / "harness/src"),
        "OPENBLAS_NUM_THREADS": "1",
    }


def test_mock_script_and_real_kernel(tmp_path):
    out = subprocess.run(
        command(ROOT / "examples/piper/smoke.py", tmp_path),
        capture_output=True,
        text=True,
        env=environment(),
        timeout=40,
    )
    assert out.returncode == 0, out.stdout + out.stderr
    folder = next(tmp_path.glob("piper-*"))
    result = json.loads((folder / "result.json").read_text())
    assert result["success"] is None and result["end"] == "finish" and not result["physical_hardware"]
    assert not result["errors"] and result["robot_calls"]["goto"] == 3 and result["step"] > 0
    assert result["pictures"]["shown"] >= 4
    assert "robot.measure" not in (folder / "prompt.md").read_text()
    cells = [json.loads(line) for line in (folder / "cells.jsonl").read_text().splitlines()]
    assert len(cells) == 3 and not any(row["error"] for row in cells)
    assert "5.0 cm" in cells[-1]["output"]


def test_script_failure_cannot_run_subsequent_motion(tmp_path):
    script = tmp_path / "failed.py"
    script.write_text('robot.find("head","target")\n# %%\nrobot.goto("left",by=(0,0,.02))\n')
    out = subprocess.run(command(script, tmp_path), capture_output=True, text=True, env=environment(), timeout=20)
    result = json.loads(next(tmp_path.glob("piper-*/result.json")).read_text())
    assert out.returncode != 0 and result["cells"] == 1 and result["step"] == 0


@pytest.mark.parametrize("reason", ["q", "ctrl_c"])
def test_terminal_stop_during_motion(tmp_path, reason):
    script = tmp_path / "motion.py"
    script.write_text('robot.goto("left", by=(0,0,.05), gentle=True)\n# %%\nrobot.home()\n')
    master, slave = pty.openpty()
    proc = subprocess.Popen(
        command(script, tmp_path),
        env=environment(),
        stdin=slave,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        deadline = time.monotonic() + 10
        while not list(tmp_path.glob("piper-*/active_cell.json")):
            assert time.monotonic() < deadline and proc.poll() is None
            time.sleep(0.01)
        time.sleep(0.35)
        if reason == "q":
            os.write(master, b"q")
        else:
            proc.send_signal(signal.SIGINT)
        output, _ = proc.communicate(timeout=12)
        assert proc.returncode == 0, output
        result = json.loads(next(tmp_path.glob("piper-*/result.json")).read_text())
        assert result["end"] == "operator_stop" and result["cells"] == 1
        assert result["operator_stop"]["reason"] == reason
        assert result["operator_stop"]["arm"]["confirmed"]
        assert result["operator_stop"]["active_cell"]["status"] == "operator_interrupted"
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        os.close(master)
        os.close(slave)


@pytest.mark.parametrize(
    "options, expected_mode",
    [
        ({}, "--check"),
        (
            {
                "MOCK": "1",
                "TASK": "sim",
                "API_BASE": "http://127.0.0.1:12345/v1",
                "MODEL": "mock",
                "NO_SAM3": "1",
            },
            "--mock",
        ),
        ({"MOCK": "1", "ALLOW_MOTION": "1", "TASK": "invalid"}, None),
        ({"PERCEPTION_ONLY": "1", "ALLOW_MOTION": "1", "TASK": "invalid"}, None),
        ({"PERCEPTION_ONLY": "1", "TASK": "projection", "SCRIPT": "test.py"}, "--perception-only"),
        ({"ALLOW_MOTION": "1", "TASK": "physical"}, "--allow-motion"),
    ],
)
def test_launcher_routes_without_accessing_devices(tmp_path, options, expected_mode):
    # Replace the command itself, so even the physical invocation can only echo its arguments.
    env = {"PATH": os.environ["PATH"], "piper_python": "/bin/echo", "OUT_DIR": str(tmp_path), **options}
    out = subprocess.run(
        ["bash", str(ROOT / "examples/eval/eval_piper_real.sh")],
        env=env,
        capture_output=True,
        text=True,
        timeout=3,
    )
    if expected_mode is None:
        assert out.returncode == 2 and not out.stdout
        return
    assert out.returncode == 0, out.stderr
    assert set(out.stdout.split()) & {"--check", "--mock", "--allow-motion", "--perception-only"} == {expected_mode}
    if expected_mode == "--mock":
        assert "--api-base http://127.0.0.1:12345/v1" in out.stdout
        assert "--no-sam3" in out.stdout and "--model mock" in out.stdout


def test_local_serving_presets_share_ports_and_model(tmp_path):
    env = {
        "PATH": os.environ["PATH"],
        "PYTHON_BIN": "/bin/echo",
        "OUT_DIR": str(tmp_path),
        "VLLM_PORT": "12345",
        "GW_PORT": "12346",
        "MODEL": "piper-fixture",
    }

    def serve(kind, *args):
        return subprocess.check_output(
            ["bash", str(ROOT / f"serving/serve_piper_{kind}.sh"), *args], env=env, text=True, timeout=3
        )

    vllm = serve("vllm", str(tmp_path))
    assert "--served-model-name piper-fixture" in vllm and "--port 12345" in vllm
    assert "--max-model-len 65536" in vllm and "--enforce-eager" in vllm
    assert "--tensor-parallel-size 1" in vllm and "--speculative-config" not in vllm
    assert '"temperature":0.35' in vllm and '"top_p":0.9' in vllm and '"max_new_tokens":8192' in vllm
    env["MAX_MODEL_LEN"] = "16384"
    assert "--max-model-len 16384" in serve("vllm", str(tmp_path))
    gateway = serve("gateway")
    assert "--model piper-fixture" in gateway and "--port 12346" in gateway
    assert "--temperature 0.35" in gateway and "--top-p 0.9" in gateway
    assert "serving/piper_gateway.py" in gateway
    env.update(TEMPERATURE="0.6", TOP_P="0.88", PIPER_ENFORCE_EAGER="0", piper_enforce_eager="1")
    assert "--temperature 0.6" in serve("gateway") and '"top_p":0.88' in serve("vllm", str(tmp_path))
    assert "--enforce-eager" not in serve("vllm", str(tmp_path))
    assert "http://127.0.0.1:12345/v1/chat/completions" in gateway


def test_lost_resistance_updates_depth_scene_without_new_grip_command(host):
    host.scene = Mock()
    host.scene.things.return_value = []
    host.holding["left"] = True
    # A closed jaw no longer stopped on the item that the scene was following.
    q = (0.0,) * 7
    right = host.states["right"]
    host.controller = SimpleNamespace(
        snapshot=lambda: ({"left": SimpleNamespace(position=q), "right": right}, (*q, *right.position))
    )
    assert host.state().left.holding is False
    host.state()
    host.scene.released.assert_called_once()
    assert host.scene.released.call_args.kwargs == {"hand": "left"}


def test_official_axes_arc_depth_and_yaw(host):
    from rua_harness.real.piper.host import closing_yaw

    assert closing_yaw([0, 1]) == 0
    assert closing_yaw([1, 0]) == 90
    state = host.state()
    for arm, sign in [("left", 1), ("right", -1)]:
        assert state[arm].at == pytest.approx([0.198, sign * 0.309, 0.226], abs=0.001)
        assert state[arm].angles == pytest.approx([-5, 0, 0], abs=0.01)
    depth = host.dispatch("depth", ("head",), {})
    assert depth.shape == (240, 320) and depth.dtype == np.float32
    pt = host.to_world("head", (160, 120)).xyz
    assert pt == pytest.approx((0.32, 0, -0.01), abs=0.003)
    assert host.to_world("head", (130, 100)).xyz[0] > pt[0]
    assert host.to_world("head", (130, 100)).xyz[1] > pt[1]
    move = host.arc("left", [0, 0.309, 0], 5, axis="z", dry_run=True)
    assert move.ok and move.at[1] > state.left.at[1] and move.angles[1] == pytest.approx(5, abs=0.05)
    assert host.step == 0 and not any(host.controller.hw.writes.values())
    with pytest.raises(CallFailed):
        host.dispatch("arc", ("right", (0, 0, 0), 181), {})


def test_calibration_and_bounds_required_before_physical_connection(monkeypatch):
    cfg = load_config(mock=True)
    cfg.backend = "socketcan"
    for side, arm in cfg.arms.items():
        arm.adapter_serial = side
    monkeypatch.setattr(StartupChecks, "reserve", Mock(side_effect=AssertionError("physical hardware opened")))
    for status in ["pending_revalidation", "invalid"]:
        cfg.calibration_review = {"status": status}
        with pytest.raises(ValueError, match="calibration_review"):
            SocketCanHardware(cfg.control, cfg).connect(allow_motion=True)
    cfg.calibration_review = {"status": "verified"}
    assert not cfg.motion_blockers()
    cfg.geometry.workspace_bounds_m = None
    with pytest.raises(ValueError, match="workspace_bounds_m"):
        SocketCanHardware(cfg.control, cfg).connect(allow_motion=True)
    cfg.cameras["right_wrist"].K = None
    assert any("right_wrist" in msg for msg in cfg.motion_blockers())


def test_finger_flip_updates_asked_angles_for_followup_move(host):
    host.step_limit = 100
    start = host.goto("left", (0.34, 0.309, 0.06), pitch=90, yaw=0)
    assert start.ok and start.angles[1] == pytest.approx(0.0, abs=1.0)
    flipped = host.goto("left", (0.34, 0.309, 0.06), pitch=90, yaw=180)
    assert flipped.ok and any("flip" in note for note in flipped.notes)
    assert flipped.angles[1] == pytest.approx(0.0, abs=1.0)
    assert flipped.target_angles[1] == 180
    assert host.asked["left"][1] == pytest.approx(0.0, abs=1.0)
    host.controller.hw.obstruction["left"] = 0.4
    assert host.gripper("left", "closed").holding
    carry = host.goto("left", by=(0, 0, 0.01), yaw=180, dry_run=True)
    assert carry.ok and carry.target_angles[1] == pytest.approx(0, abs=1)
    assert "Kept the fingers" in str(carry)
    turn = host.goto("left", by=(0, 0, 0.01), yaw=180, roll=0, dry_run=True)
    assert turn.target_angles[1] == 180
    # Changing only pitch (below flip threshold) must keep the flipped yaw instead of spinning 180 deg.
    followup = host.goto("left", by=(0, 0, 0.02), pitch=80)
    assert followup.ok and followup.angles[0] == pytest.approx(80.0, abs=1.0)
    assert followup.angles[1] == pytest.approx(0.0, abs=1.5)


def test_oriented_handles_rgb_only_frame_without_depth():
    from rua_harness.real.piper.cameras import oriented
    from rua_harness.real.piper.config import CameraEntryConfig

    entry = CameraEntryConfig(role="head", serial="s", rotate_deg=90, crop=[10, 20, 100, 80])
    frame = Frame(
        rgb=np.zeros((480, 640, 3), np.uint8),
        depth=None,
        k=np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]]),
        number=1,
        timestamp_ms=1.0,
        scale=None,
    )
    rgb, depth, k, _ = oriented(frame, entry, np.eye(4))
    assert rgb.shape == (80, 100, 3) and depth is None and k.shape == (3, 3)


def test_prompts_and_proxy_are_backend_agnostic_and_match_signatures():
    for variant in (None, "no_sam3"):
        text = system_prompt("piper", variant)
        assert "<tool_call>" not in text
        assert "continue_task" not in text
        assert "Blocked" in text and "Dropped" in text
        assert "robot.look(cams='head', *" in text
        assert "robot.to_world(cam, xy, *" in text
        assert "pitch 90" in text and "J5" in text
    assert "robot.measure(target, *" in system_prompt("piper", None)
    assert "robot.measure" not in system_prompt("piper", "no_sam3")
    for name in PUBLIC:
        doc = getattr(Robot, name).__doc__ or ""
        assert "0.765" not in doc and "robot's right" not in doc


@pytest.mark.parametrize("gpu_list, expected_sam3, expected_util", [("0\n", "0", "0.65"), ("0\n1\n", "1", "0.85")])
def test_launcher_gpu_plan_handles_single_and_multi_gpu(tmp_path, gpu_list, expected_sam3, expected_util):
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    smi = fake_bin / "nvidia-smi"
    smi.write_text(f"#!/usr/bin/env bash\nprintf {gpu_list!r}\n")
    smi.chmod(0o755)
    env = {"PATH": f"{fake_bin}:{os.environ['PATH']}"}
    out = subprocess.check_output(
        [
            "bash",
            "-c",
            f'source "{ROOT}/examples/eval/_common.sh"; VLLM_GPUS=0; _resolve_eval_gpus; '
            'echo "$VLLM_GPUS $SAM3_GPU $GPU_MEM_UTIL"',
        ],
        env=env,
        text=True,
        timeout=3,
    ).strip()
    assert out == f"0 {expected_sam3} {expected_util}"


def test_context_overflow_uses_native_gateway_error(tmp_path, monkeypatch):
    session = DualArmSession(load_config(mock=True), "observe")
    episode = DualArmEpisode(session, cli.EpisodeSettings(api_key_file=""), tmp_path)
    error = GatewayError("maximum context length", "refused", 400)
    ask = Mock(side_effect=error)
    monkeypatch.setattr(Gateway, "ask", ask)
    episode.run()
    ask.assert_called_once()
    assert episode.end == "gateway_error" and episode.errors == [str(error)]


def test_contact_does_not_mask_hard_tracking_fault(host, monkeypatch):
    from rua_harness.kernel.host import Stop

    host.step_limit = 100
    hw = host.controller.hw
    start = hw.positions["left"]
    write = hw.write

    def frozen(targets, sides, states):
        write(targets, sides, states)
        hw.positions["left"] = start

    monkeypatch.setattr(hw, "write", frozen)
    with pytest.raises(Stop, match="tracking error"):
        host.dispatch("goto", ("left",), dict(by=(0, 0, 0.04), contact=True))
    assert host.ended and host.controller.status == "FAULT"


def test_stall_uses_action_cadence_and_ignores_transient_lag(host):
    from rua_harness.real.piper.motion.feedback import MotionWatch

    watch = MotionWatch(host, "left")
    target = host.pose("left")
    target[2, 3] += 0.03
    plan = host.planner.plan_goto("left", host.target, target)
    for tick in range(1, 40):
        elapsed = tick * 0.02
        q = plan.at_time(elapsed)[0]
        assert not watch(q, host.states, elapsed)
        assert len(watch.stall.travel) == tick // 10
    # Feedback catches up before the next action.
    q = plan.at_time(0.8)[0]
    assert not watch(q, {"left": SimpleNamespace(position=q[:7])}, 0.8)
    assert len(watch.stall.travel) == 4


def test_preview_accepts_near_miss_but_motion_reports_requested_error(host):
    host.step_limit = 100
    preview = host.goto("left", by=(0, 0, -0.03), dry_run=True)
    assert preview.ok and "closest reachable pose" in str(preview)
    result = host.goto("left", by=(0, 0, -0.03))
    assert result.moved and not result.reached and not result.blocked
    assert 5 < result.err_deg <= 8 and result.err_mm <= 20
    np.testing.assert_allclose(result.target, preview.target, atol=0.0001)
