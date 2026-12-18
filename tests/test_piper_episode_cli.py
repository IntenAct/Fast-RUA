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
from rua_harness.kernel.host import CallFailed, Stop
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
from rua_harness.robot.results import Thing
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
    assert "refused" in result["right_lower"]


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
    assert host.released_arms == {"left"}


def test_stuck_fully_open_is_unknown_not_a_grasp(host):
    host.step_limit = 100
    host.controller.hw.obstruction["right"] = 1.0
    result = host.gripper("right", "close")
    assert result.holding is None and result.width_m == pytest.approx(0.1)
    assert host.state().right.holding is None and not host.state().right.holding_known
    assert any("jam" in note for note in result.notes)


def test_possible_thin_grasp_is_unknown_in_grip_and_status(host):
    host.step_limit = 100
    host.controller.hw.obstruction["left"] = 0.009
    grip = host.gripper("left", "close")
    assert grip.holding is None and grip.width_m == pytest.approx(0.0009)
    assert "possible_thin_object" in str(grip) and "jam" not in str(grip)
    left = host.state().left
    assert left.holding is None and not left.holding_known
    assert "holding=None" in str(left) and "holding=None" in str(grip)
    assert host.motion_stats["unconfirmed_grasps"] == 1
    assert host.goto("left", (0.32, 0.10, 0.14), pitch=70, yaw=0, path="swing", dry_run=True).ok
    assert host.gripper("left", "open").holding is False
    assert host.state().left.holding is False
    assert host.released_arms == {"left"}


def test_unconfirmed_close_records_feedback_without_restricting_motion(host):
    host.step_limit = 100
    grip = host.gripper("left", "close")
    assert grip.holding is False and host.motion_stats["unconfirmed_grasps"] == 1
    assert host.arc("left", [0, 0.309, 0], 5, axis="z", dry_run=True).ok
    target = dict(xyz=(0.32, 0.10, 0.14), pitch=70, yaw=0, path="swing")
    move = host.dispatch("goto", ("left",), target)
    assert move.ok and move.moved and move.path == "swing"
    assert host.state().left.goal == 0
    host.gripper("left", "open")
    assert not host.released_arms


def test_low_object_preview_distinguishes_reachable_hover_from_grasp(host):
    # Recorded open hover and first paper measurement from the 20:12 run.
    q = (-1.08289, 2.043414, -1.560115, 0.862402, 1.125563, -1.698188, 1.0)
    right = host.states["right"]
    host.controller = SimpleNamespace(
        snapshot=lambda: ({"left": SimpleNamespace(position=q), "right": right}, (*q, *right.position))
    )
    host.read_state()
    paper = Thing(
        1,
        "paper",
        True,
        center_xyz=(0.3488, -0.007, -0.0068),
        top=0.0005,
        size=(0.0646, 0.0485, 0.0145),
        on_z=-0.014,
        grip_yaw=14,
        step=0,
    )
    host.scene = Mock()
    host.scene.measure.return_value = paper
    host.scene.things.return_value = [paper]
    measured = str(host.measure("paper"))
    assert "top Z=0.0005 m, table Z=-0.0100 m" in measured
    assert "dry_run=True" in measured
    assert not paper.notes
    args = dict(arm="left", xyz=(0.349, -0.007, 0.045), pitch=60, yaw=14, dry_run=True)
    move = host.goto(**args)
    assert move.ok and not move.moved and move.target[2] == 0.045
    assert "above measured top" in str(move) and "pitch=90" in str(move)
    assert "-0.0025" in host.preview_reminder
    descent = host.goto(
        "left", (0.349, -0.007, -0.0025), pitch=90, yaw=14, roll=0, path="line", gentle=True, dry_run=True
    )
    assert descent.ok and host.config.geometry.table_z < descent.at[2] < paper.top
    assert "Hover only" not in str(descent)
    paper.warning = "unreliable surface depth"
    uncertain = str(host.goto(**args))
    assert "Depth uncertain" in uncertain and "robot.goto" not in uncertain
    paper.step = -1
    assert "dry_run=True" not in str(host.measure("paper"))
    assert "Hover only" not in str(host.goto(**args))
    assert host.step == 0


def test_rejected_preview_is_not_executed_or_counted_as_an_attempt(host, monkeypatch):
    plan = Mock(wraps=host.planner.plan_goto)
    monkeypatch.setattr(host.planner, "plan_goto", plan)
    args = ("left", (0.32, 0.1, 0.14))
    options = dict(pitch=90, yaw=0, path="swing")
    preview = host.dispatch("goto", args, dict(options, dry_run=True))
    assert not preview.ok and "J5 upper limit" in preview.notes[0]
    assert any("pitch=70" in hint for hint in preview.alternatives)
    with pytest.raises(CallFailed, match="Already rejected in preview") as exc:
        host.dispatch("goto", args, options)
    assert all(hint in exc.value.text for hint in preview.alternatives)
    assert plan.call_count == 1
    assert host.dispatch("goto", args, dict(options, pitch=70, dry_run=True)).ok
    assert host.motion_stats["unreachable_previews"] == host.motion_stats["refused"] == 1
    assert not any(host.controller.hw.writes.values())


def test_repeated_preview_batches_warn_without_moving_or_stopping(host, monkeypatch):
    host.step_limit = 100
    plan = Mock(wraps=host.planner.plan_goto)
    monkeypatch.setattr(host.planner, "plan_goto", plan)
    for count in range(1, 7):
        for pitch in (90, 85):
            result = host.goto("left", (0.32, 0.1, 0.14), pitch=pitch, yaw=0, path="swing", dry_run=True)
            assert not result.ok and result.alternatives
            if count >= 2:
                assert f"Same failed preview {count} times" in str(result)
            if count >= 5:
                assert "stuck" in str(result)
    assert plan.call_count == 2
    assert not host.over and host.motion_stats["refused"] == 0
    assert host.step == 0 and not any(host.controller.hw.writes.values())
    host.goto("left", by=(0, 0, 0.02), path="line")
    result = host.goto("left", (0.32, 0.1, 0.14), pitch=90, yaw=0, path="swing", dry_run=True)
    assert plan.call_count == 4 and "Same failed preview" not in str(result)


def test_unprinted_preview_feedback_reaches_model_once(host, context_episode, monkeypatch):
    episode = context_episode
    episode.session = SimpleNamespace(host=host, step=0)

    def cell(self, code):
        move = host.arc("left", [0, 0.309, 0], 180, dry_run=True)
        return str(move) if code == "print" else "(no output)"

    monkeypatch.setattr(piper_session.OperatorEpisode, "_cell", cell)
    assert "arc waypoint only" in episode._cell("assign")
    assert "Same failed preview 2 times" in episode._cell("assign")
    assert episode._cell("print").count("Same failed preview 3 times") == 1


@pytest.mark.parametrize("angles", [[60, 60, 60], [60, 75, 60, 75, 60], [30, 40, 50, 60, 70, 80]])
def test_stalled_motions_stop_even_with_observations_and_previews(host, angles):
    args = ("right", (0.33, -0.019, -0.1))
    for pitch in angles[:-1]:
        with pytest.raises(CallFailed):
            host.dispatch("goto", args, {"pitch": pitch})
        host.dispatch("state", (), {})
        assert not host.dispatch("goto", args, {"pitch": pitch, "dry_run": True}).ok
    with pytest.raises(Stop, match="without progress"):
        host.dispatch("goto", args, {"pitch": angles[-1]})
    with pytest.raises(Stop):
        host.dispatch("gripper", ("right", "open"), {})
    assert host.over and host.step == 0 and not any(host.controller.hw.writes.values())
    assert host.motion_stats["refused"] == len(angles)


def test_stalled_script_records_diagnostics_and_stops_kernel(tmp_path):
    script = tmp_path / "repeated.py"
    script.write_text(
        "for _ in range(10):\n"
        '    try: robot.goto("right", (0.389, -0.167, 0.260), pitch=60, yaw=0)\n'
        "    except NotExecuted: pass\n"
        'robot.gripper("left", "close")\n'
    )
    out = subprocess.run(command(script, tmp_path), capture_output=True, text=True, env=environment(), timeout=20)
    result = json.loads(next(tmp_path.glob("piper-*/result.json")).read_text())
    assert out.returncode != 0 and result["step"] == 0
    assert result["motion_diagnostics"]["refused"] == 3
    assert "without progress" in result["motion_diagnostics"]["stop_reason"]
    assert result["errors"] and result["robot_calls"] == {"goto": 3}


def test_release_check_requires_decision_before_another_cell(tmp_path, monkeypatch):
    session = DualArmSession(load_config(mock=True), "put both objects into the box")
    episode = DualArmEpisode(session, cli.EpisodeSettings(api_key_file=""), tmp_path)
    place = ("python", {"code": "robot.gripper('right','close')\nrobot.gripper('right','open')"})
    extra_move = ("python", {"code": "robot.home()"})
    decisions = [
        [place, extra_move],
        [extra_move],
        [("continue_task", {"reason": "The second object is still outside."}), extra_move],
        [place],
        [("finish", {"status": "done", "summary": "Both objects are inside."}), extra_move],
    ]
    seen = []

    def ask(self, messages, tools, **kwargs):
        session.controller.hw.obstruction["right"] = 0.57
        seen.append(([t["function"]["name"] for t in tools], messages[-1]))
        calls = [{"function": {"name": name, "arguments": args}} for name, args in decisions[len(seen) - 1]]
        return Reply("", calls, "tool_calls", {})

    monkeypatch.setattr(Gateway, "ask", ask)
    episode.run()
    result = json.loads((episode.rec.dir / "result.json").read_text())
    assert result["end"] == "finish" and result["finish"]["status"] == "done" and not result["errors"]
    assert result["success"] is None and result["robot_calls"] == {"gripper": 4}
    assert result["cells"] == 2
    for i in (0, 3):
        assert seen[i][0] == ["python", "finish"]
    for i in (1, 2, 4):
        assert seen[i][0] == ["finish", "continue_task"]
    for i in (1, 4):
        message = seen[i][1]
        assert message["role"] == "user" and message["content"][-1]["type"] == "image_url"
        assert "after release" in message["content"][-2]["text"]
    events = [json.loads(line) for line in (episode.rec.dir / "events.jsonl").read_text().splitlines()]
    assert [e["kind"] for e in events if e["kind"].startswith("release_")] == [
        "release_check",
        "release_continue",
        "release_check",
    ]


def test_bad_finish_never_executes_code_and_only_accepts_a_corrected_report():
    episode = object.__new__(DualArmEpisode)
    episode.finish = None
    episode.session = DualArmSession(load_config(mock=True), "report")
    episode.rec = SimpleNamespace(event=lambda row: None)
    episode.tools = episode.session.tools()

    def submit(name, values):
        return episode._answer_inner({"function": {"name": name, "arguments": json.dumps(values)}})

    assert "Motion ended" in submit("finish", {"code": "robot.home()"})
    assert "Motion ended" in submit("python", {"code": "robot.home()"})
    assert [tool["function"]["name"] for tool in episode.tools] == ["finish"]
    assert not episode.finish
    submit("finish", {"status": "done", "summary": "Verified."})
    assert episode.finish == {"status": "done", "summary": "Verified."}


def test_release_check_cannot_resume_with_empty_reason_or_code(context_episode):
    episode = context_episode
    episode.finish = None
    episode._review_turn = episode.turns - 1
    episode._cell = Mock(side_effect=AssertionError("motion during review"))
    for args in ({"reason": " "}, {"reason": "second object", "code": "robot.home()"}):
        fn = {"name": "continue_task", "arguments": json.dumps(args)}
        assert episode._answer_inner({"function": fn}) == piper_session.RELEASE_CHECK
    with pytest.raises(ValueError, match="Invalid release check"):
        episode._answer_inner({"function": {"name": "python", "arguments": '{"code":"robot.home()"}'}})
    episode._cell.assert_not_called()
    assert episode.finish is None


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
    assert '"temperature":0.35' in vllm and '"top_p":0.9' in vllm
    env["MAX_MODEL_LEN"] = "16384"
    assert "--max-model-len 16384" in serve("vllm", str(tmp_path))
    gateway = serve("gateway")
    assert "--model piper-fixture" in gateway and "--port 12346" in gateway
    assert "--temperature 0.35" in gateway and "--top-p 0.9" in gateway
    assert "http://127.0.0.1:12345/v1/chat/completions" in gateway


def test_lost_resistance_updates_depth_scene_without_new_grip_command(host):
    host.scene = Mock()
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
    assert flipped.target_angles[1] == pytest.approx(0.0, abs=1.0)
    assert host.asked["left"][1] == pytest.approx(0.0, abs=1.0)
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
        assert "robot.look(cams='head', *" in text
        assert "robot.to_world(cam, xy, *" in text
        assert "pitch 90" in text and "J5" in text
    assert "robot.measure(target, *" in system_prompt("piper", None)
    assert "robot.measure" not in system_prompt("piper", "no_sam3")
    episode = object.__new__(DualArmEpisode)
    episode._report_attempts = 0
    assert "<tool_call>" not in episode._report_error()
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


@pytest.fixture
def context_episode():
    episode = object.__new__(DualArmEpisode)
    episode.s = cli.EpisodeSettings(api="openai")
    episode.gateway = Mock()
    episode.deadline = time.monotonic() + 60
    episode.tools = [{"type": "function"}]
    episode.turns = 20
    episode.rec = Mock()
    episode.stop = piper_session.TerminalStop()
    return episode


def diagnostic_messages():
    messages = [{"role": "system", "content": "policy"}, {"role": "user", "content": "task"}]
    for i in range(3):
        messages.append({"role": "assistant", "tool_calls": [{"id": str(i)}]})
        text = f"Move right (dry run): NOT reachable target {i}\n  note: " + "IK failed. " * 10
        messages.append({"role": "tool", "tool_call_id": str(i), "content": text + piper_session.FINISH_REMINDER})
    messages.append({"role": "user", "content": [{"type": "image_url", "image_url": {"url": "frame"}}]})
    return messages


def test_context_retry_preserves_actions_latest_feedback_and_records(context_episode):
    episode = context_episode
    messages = diagnostic_messages()
    error = GatewayError("This model's maximum context length is 16384 tokens", "refused", 400)
    episode.gateway.ask.side_effect = [error, "reply", error]
    assert episode._ask_model(messages) == "reply"
    first, second = episode.gateway.ask.call_args_list
    assert first.args[0] == diagnostic_messages() == messages
    compact = second.args[0]
    assert compact[:2] == messages[:2] and compact[-3:] == messages[-3:]
    assert compact[2::2] == messages[2::2]
    assert "IK failed" in compact[3]["content"] and "see #1" in compact[5]["content"]
    assert "NOT reachable target 1" in compact[5]["content"]
    assert compact[5]["tool_call_id"] == "1"
    assert piper_session.FINISH_REMINDER not in compact[3]["content"]
    assert first.args[1] == second.args[1] == episode.tools
    assert first.kwargs["deadline"] == second.kwargs["deadline"] == episode.deadline
    episode.rec.event.assert_called_once_with({"kind": "context_compacted", "turn": 21})
    assert episode.turns == 20
    with pytest.raises(GatewayError):
        episode._ask_model(messages)
    assert episode.gateway.ask.call_count == 3 and episode.gateway.ask.call_args.args[0] == compact


@pytest.mark.parametrize(
    "problem, status, length",
    [
        ("bad model", 400, 8),
        ("maximum context length", 400, 4),
        ("maximum context length", 500, 8),
    ],
)
def test_context_does_not_retry_unrelated_or_unchanged_request(context_episode, problem, status, length):
    episode = context_episode
    episode.gateway.ask.side_effect = GatewayError(problem, "refused", status)
    with pytest.raises(GatewayError):
        episode._ask_model(diagnostic_messages()[:length])
    episode.gateway.ask.assert_called_once()
    episode.rec.event.assert_not_called()


def test_context_retry_respects_operator_stop(context_episode):
    episode = context_episode
    episode.gateway.ask.side_effect = GatewayError("maximum context length", "refused", 400)
    episode.stop.request("stop")
    with pytest.raises(piper_session.OperatorStop):
        episode._ask_model(diagnostic_messages())
    episode.gateway.ask.assert_called_once()
