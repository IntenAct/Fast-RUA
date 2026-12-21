"""Exercise the station offline, including real planning and the normal Python kernel."""

import asyncio
import json
import queue
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
from aiohttp import web

from rua_harness.real.piper import cameras
from rua_harness.real.piper.web import __main__ as launcher
from rua_harness.real.piper.web import robot, server, services, settings


@pytest.fixture
def config(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "CONFIG", tmp_path / "settings.json")
    monkeypatch.setattr(settings, "PRIVATE", tmp_path / "secrets")
    monkeypatch.setattr(settings, "RUNS", tmp_path / "runs")
    return settings.defaults() | {"sam3": False}


def test_private_configuration(config):
    config.update(mode="remote", remote="https://inference.local/v1")
    settings.save(config, "example-secret")
    assert settings.load() == config
    assert "example-secret" not in settings.CONFIG.read_text()
    assert settings.key_path(config).stat().st_mode & 0o077 == 0
    assert settings.episode_options(config)["api_key_file"]
    assert not settings.episode_options(config | {"remote": "https://different.local/v1"})["api_key_file"]


@pytest.mark.parametrize(
    "bad",
    [
        {"gpus": "0,0"},
        {"steps": 0},
        {"mode": "mock"},
        {"vllm_port": 18801},
        {"results": "../outside"},
        {"remote": "file:///tmp/key"},
        {"temperature": float("nan")},
        {"upstream": "http://pw@example.com"},
    ],
)
def test_invalid_settings_do_not_replace_saved(config, bad):
    settings.save(config)
    with pytest.raises(ValueError):
        settings.save(config | bad)
    assert settings.load() == config


def test_services_owned_and_external(config, monkeypatch):
    async def run():
        s = services.Services(None)
        monkeypatch.setattr(services, "probe", AsyncMock(return_value=True))
        await s.run("all", "start", config)
        assert s.state(config)["gateway"]["ready"] and not s.processes
        kill = Mock()
        monkeypatch.setattr(services.os, "killpg", kill)
        await s.run("all", "stop", config)
        assert s.state(config)["vllm"]["ready"]
        kill.assert_not_called()
        s.processes["gateway"] = SimpleNamespace(pid=123, returncode=None, wait=AsyncMock())
        s.running["gateway"] = config.copy()
        s.health["gateway"] = True
        assert s.state(config)["gateway"]["ready"]
        assert s.state(config | {"gateway_port": 22442})["gateway"]["pending"]
        await s.close()
        kill.assert_called_once_with(123, services.signal.SIGTERM)
        assert not s.state(config)["gateway"]["ready"] and s.state(config)["vllm"]["ready"]

    asyncio.run(run())


def test_service_failure(config, monkeypatch):
    s = services.Services(None)
    monkeypatch.setattr(services, "probe", AsyncMock(return_value=False))
    monkeypatch.setattr(services, "port_busy", lambda p: True)
    asyncio.run(s.run("all", "start", config))
    assert "端口" in s.errors["vllm"] and not s.processes and not s.jobs


def test_passwordless_single_page_and_stop(config):
    c = server.Console()
    c.robot = SimpleNamespace(
        heartbeat=SimpleNamespace(value=time.monotonic()), pending="task", cancel=threading.Event()
    )
    c.token = "control"
    r = SimpleNamespace(
        path="/api/service", method="POST", headers={"Origin": "https://station"}, host="station", cookies={}
    )
    r.json = AsyncMock(return_value={})
    with pytest.raises(web.HTTPConflict):
        asyncio.run(c.same_origin(r, c.write))
    r.headers["X-Station"] = "control"
    r.match_info = {"what": "service"}
    assert asyncio.run(c.same_origin(r, c.write)).status == 400
    r.path = "/api/stop"
    r.headers.pop("X-Station")
    assert asyncio.run(c.same_origin(r, c.stop)).status == 200 and c.robot.cancel.is_set()
    r.headers["Origin"] = "https://other"
    with pytest.raises(web.HTTPForbidden):
        asyncio.run(c.same_origin(r, c.stop))


@pytest.fixture
def station():
    st = robot.Station(
        SimpleNamespace(value=time.monotonic()),
        threading.Event(),
        queue.Queue(),
        queue.Queue(),
        SimpleNamespace(value=time.monotonic()),
    )
    st.config = robot.load_config(mock=True)
    st.planner = robot.Planner(st.config)
    st.hw = st.bus.enter_context(robot.connected(st.config))
    st.last_frame = time.monotonic()
    st.cameras = cameras.SimulatedCameras(st.config, st.planner.kin, None)
    st.cameras.check_intrinsics = lambda: None
    st.preview_thread = Mock()
    try:
        yield st
    finally:
        st.release()


def test_no_simulated_site_on_web(station, monkeypatch):
    station.release()
    monkeypatch.setattr(robot, "load_config", lambda: station.config)
    assert "socketcan" in station.execute("connect", {})["error"]


def test_station_direct_home_and_heartbeat(station):
    st = station
    assert not st.execute("enable", {})["error"]
    for side in robot.LAYOUT.arms:
        _, start = st.controller.snapshot()
        st.controller.execute(st.planner.plan_gripper(side, start, 0.9))
    before = st.hw.writes.copy()
    st.heartbeat.value = st.last_frame = time.monotonic()
    assert st.execute("home", {"id": "obsolete"})["error"]
    assert st.hw.writes == before
    result = st.execute("home", {})
    assert not result["error"] and result["report"]["confirmed"]
    plan = st.plan
    for side in robot.LAYOUT.arms:
        arm = plan["arms"][side]["solution"]
        np.testing.assert_allclose(arm["tcp"], st.planner.kin.fk_rua_pose(side, (0,) * 6))
        assert plan["paths"][side][-1] == np.asarray(arm["tcp"])[:3, 3].tolist()
        assert st.hw.writes[side] > before[side]
        assert st.hw.positions[side][-1] == 1.0
    st.heartbeat.value -= 4
    writes = st.hw.writes.copy()
    assert st.execute("home", {})["error"]
    assert st.cancelled() and st.hw.writes == writes


def test_direct_home_checks_path_before_opening_grippers(station, monkeypatch):
    assert not station.execute("enable", {})["error"]
    monkeypatch.setattr(station.planner, "plan_home", Mock(side_effect=ValueError("path blocked")))
    monkeypatch.setattr(station.controller, "execute", Mock())
    assert "path blocked" in station.execute("home", {})["error"]
    station.controller.execute.assert_not_called()
    assert not any(station.hw.writes.values())
    assert station.plan is None


def test_expired_heartbeat_brakes_a_move(station):
    st = station
    assert not st.execute("enable", {})["error"]
    _, start = st.controller.snapshot()
    target = st.planner.pose("left", start)
    target[2, 3] += 0.03
    plan = st.planner.plan_goto("left", start, target)
    t = threading.Timer(0.25, lambda: setattr(st.heartbeat, "value", 0))
    t.start()
    try:
        with pytest.raises(robot.Cancelled):
            st.controller.execute(plan)
    finally:
        t.join()
    assert st.controller.stop_owned_execution()["confirmed"]
    assert st.controller.snapshot()[1] != plan.goal


def test_station_retains_control_across_episodes(station, config, monkeypatch, tmp_path):
    st = station
    assert not st.execute("enable", {})["error"]
    controller = st.controller
    script = tmp_path / "commands.py"
    script.write_text("print(robot.state())\n")
    monkeypatch.setattr(robot, "episode_options", lambda c: settings.episode_options(c) | {"script": str(script)})
    for i in range(2):
        st.last_frame = st.heartbeat.value = time.monotonic()
        out = st.execute("task", dict(task=f"test {i}", config=config))
        assert not out["error"], out
        assert st.controller is controller and controller.snapshot()
        record = server.detail(server.folder(config, st.run), True)
        assert record["end"] == "finish" and record["cells"] and record["images"]
        assert record["instruction"] == f"test {i}"
    assert st.execute("release", {})["error"] == ""
    assert not st.controller and not st.hw and not st.episode


def test_no_startup_endpoint(config):
    c = server.Console()
    c.robot = SimpleNamespace(heartbeat=SimpleNamespace(value=time.monotonic()), pending="")
    c.token = "control"
    r = SimpleNamespace(headers={"X-Station": c.token}, match_info={"what": "startup"}, json=AsyncMock(return_value={}))
    with pytest.raises(web.HTTPNotFound):
        asyncio.run(c.write(r))


@pytest.mark.parametrize("folded", [(), ("left",), ("right",), ("left", "right")])
def test_startup_preflight_before_recovery(station, monkeypatch, folded):
    hw = station.hw
    for side in folded:
        hw.positions[side] = (0, -0.035, 0.03, 0, 0, 0, 0.9)
    expected = "both" if len(folded) == 2 else next(iter(folded), None)
    recovery = Mock(return_value={"phase": "complete", "side": expected})
    monkeypatch.setattr(robot, "recover_rest", recovery)
    plan = station.planner.plan_home

    def checked_home(*args):
        recovery.assert_not_called()
        return plan(*args)

    monkeypatch.setattr(station.planner, "plan_home", checked_home)
    check_owner = Mock()
    robot.startup_recovery(hw, station.planner, check_owner)
    if folded:
        recovery.assert_called_once_with(hw, expected, station.planner.checker, check_owner)
    else:
        recovery.assert_not_called()


def test_rejected_home_prevents_recovery_and_enable(station, monkeypatch):
    hw = station.hw
    hw.positions["left"] = (0, -0.035, 0.03, 0, 0, 0, 0.9)
    monkeypatch.setattr(station, "hw", None)
    monkeypatch.setattr(station, "prepare", Mock())
    monkeypatch.setattr(station, "bus", Mock())
    station.bus.enter_context.return_value = hw
    monkeypatch.setattr(robot, "recover_rest", Mock())
    monkeypatch.setattr(station.planner, "plan_home", Mock(side_effect=ValueError("path blocked")))
    result = station.execute("startup", {})
    assert "path blocked" in result["error"] and "path blocked" in station.fault
    robot.recover_rest.assert_not_called()
    assert not hw.enabled and not any(hw.writes.values())


@pytest.mark.parametrize("reason", ["stop", "timeout"])
def test_startup_cancel_before_connect(station, monkeypatch, reason):
    monkeypatch.setattr(station, "hw", None)
    monkeypatch.setattr(station, "prepare", Mock())
    if reason == "stop":
        station.cancel.set()
    else:
        station.startup_heartbeat.value -= 4
    assert station.execute("startup", {})["error"]
    station.prepare.assert_not_called()


def test_manual_enable_diagnostic(station, monkeypatch):
    monkeypatch.setattr(station.cameras, "check_intrinsics", Mock(side_effect=RuntimeError("left camera failure")))
    result = station.execute("enable", {})
    assert "left camera failure" in station.fault == result["error"]


def test_task_stop_preserves_controller_fault(station, monkeypatch, caplog):
    reason = "fr: Stale or future feedback, packet ages (ms) {'driver_4': 103.61}"
    station.controller = Mock(gripper_in_flight=False)
    station.controller.stop_owned_execution.return_value = dict(confirmed=False, status="FAULT", error=reason)
    monkeypatch.setattr(station, "task", Mock())
    result = station.execute("task", dict(task="test", config={}))
    assert not result["report"]["confirmed"]
    assert reason in station.fault == result["error"]
    assert "停止未确认" in station.fault and reason in caplog.text


def test_preview_reports_folded_joint_angles(station):
    station.hw.positions["left"] = (0, -0.035, 0.03, 0, 0, 0, 0.9)
    assert any("left" in b and "J2 -2.01°" in b for b in station.snapshot()["blockers"])
    assert not station.hw.enabled


@pytest.mark.parametrize("args, auto", [([], True), (["--manual"], False)])
def test_launcher_requires_port_before_start(config, monkeypatch, args, auto):
    monkeypatch.setattr("sys.argv", ["start-piper", *args])
    monkeypatch.setattr(launcher, "PRIVATE", settings.PRIVATE)
    monkeypatch.setattr(launcher.subprocess, "check_output", Mock(return_value=""))
    monkeypatch.setattr(launcher.socket, "create_server", Mock(side_effect=OSError("address in use")))
    monkeypatch.setattr(launcher, "Console", Mock())
    monkeypatch.setattr(launcher.web, "run_app", Mock())
    with pytest.raises(OSError, match="address in use"):
        launcher.main()
    launcher.Console.assert_called_once_with(auto_start=auto)
    launcher.web.run_app.assert_not_called()


def test_last_frame_request_after_release(config):
    c = server.Console()
    c.robot = SimpleNamespace(images={})
    r = SimpleNamespace(match_info={"name": "head"})
    assert asyncio.run(c.camera(r)).status == 204
    r.match_info["name"] = "unknown"
    with pytest.raises(web.HTTPNotFound):
        asyncio.run(c.camera(r))


def test_local_context_budget(config, monkeypatch):
    monkeypatch.delenv("MAX_MODEL_LEN", raising=False)
    default = settings.defaults()
    assert services.command("vllm", default)[1]["MAX_MODEL_LEN"] == "65536"
    options = settings.episode_options(default)
    preset = json.loads((settings.CONFIG_DIR / "piper.settings.example.json").read_text())
    assert not preset["stream"]
    for name, value in {"max_tokens": 8192, "images_max": 20, "images_low": 14}.items():
        assert options[name] == preset[name] == value
    assert (default["temperature"], default["top_p"]) == (0.35, 0.9)
    for name in ("vllm", "gateway"):
        assert services.command(name, default | {"temperature": 1.0}) == services.command(
            name, default | {"temperature": 1}
        )
    assert settings.episode_options(default | {"images": 8})["images_low"] == 8
    monkeypatch.setenv("MAX_MODEL_LEN", "32768")
    assert settings.load()["model_len"] == 32768
    settings.save(config | {"model_len": 16384})
    assert settings.load()["model_len"] == 16384
