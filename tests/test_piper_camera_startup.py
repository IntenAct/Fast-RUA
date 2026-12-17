"""D435 startup and calibration recovery tests with no physical camera or CAN."""

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from rua_harness.real.piper import calibration, cameras
from rua_harness.real.piper.config import CONFIG_DIR, load_config


def _frames(color, depth=None):
    rgb = SimpleNamespace(
        get_frame_number=lambda: color,
        get_data=lambda: np.zeros((480, 640, 3), dtype=np.uint8),
        get_timestamp=lambda: color * 33.33,
    )
    return SimpleNamespace(
        get_color_frame=lambda: rgb,
        get_depth_frame=lambda: None if depth is None else SimpleNamespace(get_frame_number=lambda: depth),
    )


def test_wait_for_both_sensors_and_report_stall():
    queue = iter([_frames(11, 7), _frames(12), _frames(10, 8), _frames(13, 9), None])

    def wait(timeout):
        assert 0 < timeout <= 3000
        frames = next(queue)
        return bool(frames), frames

    pipeline = SimpleNamespace(try_wait_for_frames=wait)
    _, numbers = cameras._next_frames(pipeline, False, (10, 7))
    assert numbers == (13, 9)
    with pytest.raises(TimeoutError, match="RGB-D pair"):
        cameras._next_frames(pipeline, False, numbers)


@pytest.mark.parametrize("rgb_only,reset", [(True, False), (False, False), (True, True)])
def test_worker_handles_capture_timeout_or_parent_reset(monkeypatch, rgb_only, reset):
    events, messages = [], []
    receives = iter(["capture", "exit"])

    def receive():
        if reset:
            raise ConnectionResetError("parent closed during startup")
        return next(receives)

    pipe = SimpleNamespace(send=messages.append, recv=receive, close=lambda: events.append("closed"))
    config = SimpleNamespace(enable_device=events.append, enable_stream=lambda stream, *rest: events.append(stream))
    intr = SimpleNamespace(fx=513, fy=522, ppx=320, ppy=240, coeffs=[0] * 5)
    profile = SimpleNamespace(
        get_device=lambda: SimpleNamespace(
            first_depth_sensor=lambda: SimpleNamespace(get_depth_scale=lambda: 0.001),
            first_color_sensor=lambda: SimpleNamespace(supports=lambda option: False),
        ),
        get_stream=lambda stream: SimpleNamespace(
            as_video_stream_profile=lambda: SimpleNamespace(get_intrinsics=lambda: intr)
        ),
    )
    frames = iter([_frames(i) for i in range(17)])
    pipeline = SimpleNamespace(
        start=lambda cfg: profile,
        stop=lambda: events.append("stopped"),
        try_wait_for_frames=lambda timeout: (True, next(frames)) if rgb_only else (False, None),
    )
    fake_rs = SimpleNamespace(
        stream=SimpleNamespace(color="rgb", depth="depth"),
        format=SimpleNamespace(rgb8=1, z16=2),
        option=SimpleNamespace(enable_auto_exposure=0),
        config=lambda: config,
        pipeline=lambda: pipeline,
        align=lambda stream: object(),
    )
    monkeypatch.setitem(sys.modules, "pyrealsense2", fake_rs)
    monkeypatch.setattr(cameras.signal, "signal", lambda *args: None)
    cameras._worker(pipe, load_config(mock=True).cameras["left_wrist"], rgb_only)
    assert events[-2:] == ["stopped", "closed"]
    if reset:
        assert messages == ["ready"]
    elif rgb_only:
        assert events[:2] == ["mock-left", "rgb"] and "depth" not in events
        assert messages[0] == "ready"
        frame = messages[1]
        assert frame.depth is frame.scale is None
        assert frame.number == 16 and frame.rgb.shape == (480, 640, 3)
        assert frame.k[0, 0] == 513
    else:
        assert "depth" in events
        assert messages == ["warm-up (0/15 frames): no fresh RGB-D pair within 3000 ms"]


@pytest.mark.parametrize("disconnected", [False, True])
def test_missing_device_during_parallel_startup(monkeypatch, disconnected):
    events = []

    def start(cfg):
        raise RuntimeError("No device connected")

    def send(message):
        events.append(message)
        if disconnected:
            raise BrokenPipeError()

    pipe = SimpleNamespace(send=send, close=lambda: events.append("closed"))
    config = SimpleNamespace(enable_device=lambda serial: None, enable_stream=lambda *args: None)
    pipeline = SimpleNamespace(start=start, stop=lambda: events.append("stopped"))
    monkeypatch.setitem(
        sys.modules,
        "pyrealsense2",
        SimpleNamespace(
            config=lambda: config,
            pipeline=lambda: pipeline,
            stream=SimpleNamespace(color=0),
            format=SimpleNamespace(rgb8=0),
        ),
    )
    monkeypatch.setattr(cameras.signal, "signal", lambda *args: None)
    cameras._worker(pipe, load_config(mock=True).cameras["left_wrist"], rgb_only=True)
    assert events[0].startswith("startup: No device connected")
    assert "check-camera --camera left_wrist" in events[0]
    assert events[1:] == ["stopped", "closed"]


def test_parent_reports_worker_reset_by_camera():
    def receive():
        raise ConnectionResetError()

    workers = cameras.RealSenseWorkers({})
    workers.workers["right_wrist"] = (SimpleNamespace(exitcode=1), SimpleNamespace(poll=lambda _: True, recv=receive))
    with pytest.raises(cameras.CameraError, match="right_wrist: worker stopped"):
        workers._receive("right_wrist", 1)


def test_rgb_only_collect_and_offline_head_solve(tmp_path, monkeypatch):
    import cv2

    board = cv2.aruco.CharucoBoard((7, 5), 0.025, 0.018, cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100))
    rgb = np.full((480, 640, 3), 255, np.uint8)
    rgb[140:340, 180:460] = board.generateImage((280, 200))[:, :, None]
    k = np.asarray(load_config(mock=True).cameras["head"].K)

    def workers(selected, *, rgb_only):
        assert rgb_only and list(selected) == ["head"]
        frame = cameras.Frame(rgb, None, k, 5, 42.0, None)
        return SimpleNamespace(capture=lambda names: {"head": frame}, close=lambda: None)

    monkeypatch.setattr(calibration, "RealSenseWorkers", workers)
    monkeypatch.setattr("builtins.input", lambda prompt: "")
    board_pose = tmp_path / "board.json"
    board_pose.write_text(json.dumps(np.eye(4).tolist()))
    args = [
        "--robot-config",
        str(CONFIG_DIR / "piper.simulated.yaml"),
        "--data",
        str(tmp_path),
        "--station-board",
        str(board_pose),
    ]
    assert calibration.main(["collect-head", "--count", "1", "--rgb-only", *args]) == 0
    with np.load(next((tmp_path / "head").glob("*.npz")), allow_pickle=False) as saved:
        assert "head_depth" not in saved and "head_scale" not in saved
        np.testing.assert_array_equal(saved["head_rgb"], rgb)
        assert saved["joints"].shape == (14,)
    output = tmp_path / "cal.json"
    assert calibration.main(["solve-head", "--output", str(output), *args]) == 0
    assert json.loads(output.read_text())["head"]["rms_px"] < 0.2


@pytest.mark.parametrize(
    "args",
    [
        ["verify", "--rgb-only"],
        ["collect-wrist", "--restart"],
        ["solve-head", "--rgb-only"],
        ["check-camera", "--restart"],
    ],
)
def test_invalid_recovery_flags_never_access_devices(args):
    with pytest.raises(SystemExit) as error:
        calibration.main([*args, "--robot-config", str(CONFIG_DIR / "piper.simulated.yaml")])
    assert error.value.code == 2


def test_wrist_timeout_reports_the_failed_camera_without_a_traceback(monkeypatch, capsys, tmp_path):
    def timeout(selected, *, rgb_only):
        (role,) = selected
        raise cameras.CameraError(role, "warm-up (0/15 frames): no fresh RGB-D pair within 3000 ms")

    monkeypatch.setattr(calibration, "RealSenseWorkers", timeout)
    with pytest.raises(SystemExit) as error:
        calibration.main(
            ["collect-wrist", "--robot-config", str(CONFIG_DIR / "piper.simulated.yaml"), "--data", str(tmp_path)]
        )
    message = capsys.readouterr().err
    assert error.value.code == 1 and "Traceback" not in message
    assert "left_wrist: warm-up" in message and "check-camera --camera left_wrist" in message
    assert "--rgb-only" in message and not list(tmp_path.rglob("*.npz"))


def test_hand_guiding_during_exposure_reprompts_for_same_pose(tmp_path, monkeypatch, capsys):
    from unittest.mock import Mock

    cfg = load_config(mock=True)
    frames = {"left_wrist": cameras.Frame(np.zeros((1, 1, 3)), None, np.eye(3), 20, 1.0, None)}
    q = dict.fromkeys(cfg.arms, (0,) * 7)
    capture = Mock(side_effect=[cameras.CaptureMoved("Pose changed"), (frames, q)])
    prompts = []
    monkeypatch.setattr(calibration, "RealSenseWorkers", lambda *a, **kw: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(calibration, "_receive", capture)
    monkeypatch.setattr(calibration, "board_sample", lambda *args: ((range(24), None, None), None, 0.1))
    monkeypatch.setattr("builtins.input", lambda prompt: prompts.append(prompt) or "")
    assert (
        calibration.main(
            [
                "collect-wrist",
                "--count",
                "1",
                "--rgb-only",
                "--robot-config",
                str(CONFIG_DIR / "piper.simulated.yaml"),
                "--data",
                str(tmp_path),
            ]
        )
        == 0
    )
    assert len(prompts) == 2 and prompts[0] == prompts[1]
    assert "No sample saved" in capsys.readouterr().out
    assert len(list(tmp_path.rglob("*.npz"))) == 1


def test_camera_check_never_opens_can_or_automatically_restarts(monkeypatch, capsys):
    cfg = load_config(mock=True)
    cfg.backend = "socketcan"
    monkeypatch.setattr(calibration, "load_config", lambda path: cfg)
    monkeypatch.setattr(calibration, "connected", lambda *_: pytest.fail("must not open CAN"))
    monkeypatch.setattr(calibration, "_restart_camera", lambda *_: pytest.fail("must not perform implicit resets"))

    def workers(selected, *, rgb_only):
        assert list(selected) == ["left_wrist"] and not rgb_only
        numbers = iter([21, 23])

        def capture(names):
            return {n: SimpleNamespace(depth=np.array([[0.5, np.nan]]), number=next(numbers)) for n in names}

        return SimpleNamespace(capture=capture, close=lambda: None)

    monkeypatch.setattr(calibration, "RealSenseWorkers", workers)
    assert calibration.main(["check-camera", "--camera", "left_wrist"]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "camera": "left_wrist",
        "frames": [21, 23],
        "stream": "RGB-D",
        "depth_valid": 0.5,
    }


def test_restart_only_selected_idle_camera(monkeypatch, tmp_path):
    usb = tmp_path / "2-9"
    usb.mkdir()
    (usb / "idVendor").write_text("8086")
    port = usb / "2-9:1.0" / "video4linux" / "video12"
    port.mkdir(parents=True)
    resets = []

    def device(serial):
        props = {"serial": serial, "port": str(port), "name": "RealSense D435"}
        return SimpleNamespace(get_info=props.__getitem__, hardware_reset=lambda: resets.append(serial))

    fake_rs = SimpleNamespace(
        camera_info=SimpleNamespace(serial_number="serial", physical_port="port", name="name"),
        context=lambda: SimpleNamespace(query_devices=lambda: [device("other"), device("mock-left")]),
    )
    monkeypatch.setitem(sys.modules, "pyrealsense2", fake_rs)
    monkeypatch.setattr(calibration.Path, "is_char_device", lambda p: p.name == "video12")
    monkeypatch.setattr(calibration.time, "sleep", lambda seconds: None)
    busy = SimpleNamespace(returncode=0, stdout=b"12345", stderr=b"")
    monkeypatch.setattr(calibration.subprocess, "run", lambda *args, **kw: busy)
    camera = load_config(mock=True).cameras["left_wrist"]
    with pytest.raises(cameras.CameraError, match="in use"):
        calibration._restart_camera(camera)
    assert not resets
    busy.returncode, busy.stdout = 1, b""
    calibration._restart_camera(camera)
    assert resets == ["mock-left"]
