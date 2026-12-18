"""Independent synthetic geometry and an in-process segmentation protocol fixture."""

from dataclasses import replace
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from rua_harness.geometry import angle_between, homogeneous, invert, rot_x, rot_y
from rua_harness.real.piper.calibration import Board, hand_eye, project, solve, unpack, verify_frames
from rua_harness.real.piper.cameras import (
    Frame,
    SimulatedCameras,
    arm_capsules,
    camera_pose,
    oriented,
    resize_rgbd,
    robot_pixels,
    stationary_capture,
)
from rua_harness.real.piper.config import CAMERAS, load_config
from rua_harness.real.piper.hardware.arms import SimulatedHardware
from rua_harness.real.piper.host import DualArmHost, closing_yaw
from rua_harness.real.piper.layout import LAYOUT
from rua_harness.real.piper.motion.kinematics import Kinematics
from rua_harness.real.piper.motion.planner import Planner
from rua_harness.vision.cameras import Camera, check_cam
from rua_harness.vision.rgbd import DepthScene, DepthView, spot
from rua_harness.vision.sam3_client import Segment

K = np.array([[520.0, 0, 319.5], [0, 520.0, 239.5], [0, 0, 1.0]])
POSITIONS = dict.fromkeys(LAYOUT.arms, (0.0,) * 6 + (1.0,))


def test_resize_uses_pixel_centres_and_keeps_nan_and_mask():
    depth = np.ones((480, 640), np.float32)
    depth[21, 31] = np.nan
    image = np.zeros((*depth.shape, 3), np.uint8)
    rgb, z, mask, k = resize_rgbd(image, depth, np.isnan(depth), K)
    assert rgb.shape == (240, 320, 3)
    assert np.isnan(z[10, 15]) and mask[10, 15] and np.sum(mask) == 1
    np.testing.assert_allclose(k, [[260, 0, 159.5], [0, 260, 119.5], [0, 0, 1]])


@pytest.mark.parametrize("turns", [0, 1, 2, 3])
def test_rotation_and_crop_keep_the_same_world_ray(turns):
    entry = replace(load_config(mock=True).cameras["head"], rotate_deg=turns * 90, crop=[2, 3, 450, 450])
    rgb = np.zeros((480, 640, 3), np.uint8)
    depth = np.zeros((480, 640))
    depth[200, 300] = 0.8
    rgb[200, 300, 0] = 255
    k = K.copy()
    k[0, 0] = 532.0
    frame = Frame(rgb, depth, k, 1, 1000.0, 0.001)
    out, z, intr, pose = oriented(frame, entry, np.eye(4))
    row, col = np.argwhere(z > 0.5)[0]
    assert out[row, col, 0] == 255
    p = np.linalg.solve(k, [300, 200, 1]) * 0.8
    np.testing.assert_allclose(Camera.from_cv("head", intr, pose, 450, 450).pixel(p), [col, row], atol=1e-9)


def test_front_object_is_not_masked_and_stationary_capture_rejects_motion():
    cfg = load_config(mock=True)
    kin = Kinematics(cfg)
    caps = arm_capsules(kin, POSITIONS)
    pose = camera_pose(kin, cfg.cameras["head"], POSITIONS)
    from rua_harness.real.piper.cameras import render

    k = np.array([[260.0, 0, 159.5], [0, 260, 119.5], [0, 0, 1.0]])
    _, depth, visible = render(cfg, pose, k, caps)
    robot = robot_pixels(depth, k, pose, caps)
    assert robot.sum() > 100 and np.all(robot[visible])
    depth[robot] -= 0.012
    assert np.all(robot_pixels(depth, k, pose, caps)[robot])
    depth[robot] -= 0.004
    assert not robot_pixels(depth, k, pose, caps)[robot].any()
    moved = POSITIONS | {"right": (0.02, *POSITIONS["right"][1:])}
    samples = iter([POSITIONS, moved, POSITIONS, moved])
    with pytest.raises(RuntimeError, match="changed pose"):
        stationary_capture(SimpleNamespace(capture=lambda names: {}), CAMERAS, lambda: next(samples), kin)


@pytest.mark.parametrize("head,known", [(False, False), (True, False), (True, True)])
def test_hand_eye_and_fixed_board_refinement(head, known):
    # Independently synthesize C<-B = inverse(X) inverse(A) Y.
    rng = np.random.default_rng(11)
    x = homogeneous(rot_y(0.19) @ rot_x(-0.23), [0.03, 0.02, 0.45 if head else 0.06])
    y = homogeneous(rot_y(-0.1), [0.02, 0.04, 0.21])
    xyz = np.array([[u, v, 0.0] for u in np.arange(-3, 4) * 0.025 for v in np.arange(-2, 3) * 0.025])
    positions, observations, references = [], [], []
    for _ in range(16):
        board = unpack(np.r_[rng.uniform(-0.42, 0.42, 3), rng.uniform(-0.06, 0.06, 2), rng.uniform(0.5, 0.78)])
        station_link = x @ board @ invert(y) if head else y @ invert(board) @ invert(x)
        positions.append(invert(station_link) if head else station_link)
        uv = project(board, xyz, K) + rng.normal(0, 0.02, (len(xyz), 2))
        observations.append((xyz, uv, K))
        references.append(x @ board)
    estimated, report = solve(positions, observations, references if known else None)
    assert report["rms_px"] < 0.1
    assert np.linalg.norm(estimated[:3, 3] - x[:3, 3]) < 0.001
    assert np.degrees(angle_between(estimated[:3, :3], x[:3, :3])) < 0.2


def test_fixed_reference_preserves_head_tilt_and_scores_original_wrist_jitter():
    head = homogeneous(rot_y(0.4) @ rot_x(-0.3), [0.1, 0.02, 0.6])
    board = homogeneous(rot_x(-0.6), [-0.25, 0.07, 0.8])
    xyz = np.array([[u, v, 0.0] for u in np.arange(6) * 0.025 for v in np.arange(4) * 0.025])
    observations = [(xyz, project(board, xyz, K), K)] * 4
    references = []
    for shift in (-0.008, 0.008, -0.004, 0.004):
        noisy = board.copy()
        noisy[:3, 3] += [shift, 0, shift]
        references.append(head @ noisy)
    estimate, report = solve([], observations, references, fixed_reference=True, max_rms_px=10)
    np.testing.assert_allclose(estimate, head, atol=1e-7)
    assert report["fixed_board_rms_px"] < 1e-6
    assert report["rms_px"] > 1.5
    with pytest.raises(ValueError, match="Joint reprojection"):
        solve([], observations, references, fixed_reference=True)
    moved = board.copy()
    moved[0, 3] += 0.05
    observations[-1] = (xyz, project(moved, xyz, K), K)
    with pytest.raises(ValueError, match="Keep the board fixed"):
        solve([], observations, references, fixed_reference=True, max_rms_px=10)


def test_hand_eye_rejects_repeated_poses():
    with pytest.raises(ValueError, match="two axes"):
        hand_eye([np.eye(4)] * 10, [np.eye(4)] * 10)


def test_six_corners_on_one_row_cannot_determine_a_board_pose():
    from rua_harness.real.piper.calibration import pnp

    xyz = np.column_stack((np.arange(1, 7) * 0.025, np.full(6, 0.1), np.zeros(6)))
    uv = project(homogeneous(rot_x(0.5), [-0.1, -0.1, 0.35]), xyz, K)
    with pytest.raises(ValueError, match="Collinear"):
        pnp(xyz, uv, K)


def test_joint_fit_failure_preserves_calibration_and_reports_skipped_files(tmp_path, monkeypatch):
    import json

    from rua_harness.real.piper.calibration import main
    from rua_harness.real.piper.config import CONFIG_DIR

    head = tmp_path / "head"
    head.mkdir()
    for i in range(3):
        np.savez(
            head / f"{i}.npz",
            head_rgb=np.array(i),
            head_serial="mock-head",
            head_k=K,
            joints=LAYOUT.join(POSITIONS),
            side="left",
        )

    def detect(self, rgb):
        i = int(rgb)
        x = np.column_stack((np.arange(6), np.zeros(6), np.zeros(6))) * 0.025
        if i:
            x[3:, 1] = 0.025
            x[3:, 0] = x[:3, 0]
        pose = homogeneous(rot_y(0.2), [i * 0.04, 0, 0.5])
        return np.arange(6), x, project(pose, x, K)

    monkeypatch.setattr(Board, "detect", detect)
    known = tmp_path / "station.json"
    known.write_text(json.dumps(np.eye(4).tolist()))
    output = tmp_path / "existing.json"
    output.write_text('{"left_wrist": {}}')
    args = [
        "solve-head",
        "--robot-config",
        str(CONFIG_DIR / "piper.simulated.yaml"),
        "--data",
        str(tmp_path),
        "--station-board",
        str(known),
        "--output",
        str(output),
    ]
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 1 and output.read_text() == '{"left_wrist": {}}'
    report = json.loads((head / "solve.json").read_text())
    assert not report["passed"] and report["rms_px"] > 1.5 and len(report["used"]) == 2
    assert "Collinear" in report["skipped"][0]["reason"]
    assert max(r["pnp_rms_px"] for r in report["used"]) < 0.01
    assert min(r["joint_fit_rms_px"] for r in report["used"]) > 1.5
    assert len(list(head.glob("*.npz"))) == 3
    trial_args = args[:-2] + ["--trial-rms-px"]
    with pytest.raises(SystemExit) as error:
        main([*trial_args, "1.5"])
    assert error.value.code == 1 and not (tmp_path / "trial.json").exists()
    assert main([*trial_args, str(report["rms_px"] + 0.1)]) == 0
    trial = tmp_path / "trial.json"
    saved = json.loads(trial.read_text())["head"]
    assert saved["trial"] and not saved["meets_default_rms"]
    assert saved["rms_px"] == pytest.approx(report["rms_px"])
    assert json.loads((head / "solve-trial.json").read_text())["passed"]
    assert json.loads((head / "solve.json").read_text()) == report
    assert output.read_text() == '{"left_wrist": {}}'
    cfg = load_config(mock=True, calibration_override=trial)
    np.testing.assert_allclose(cfg.cameras["head"].transform, saved["T_station_from_optical"])
    np.testing.assert_allclose(
        cfg.cameras["left_wrist"].transform, load_config(mock=True).cameras["left_wrist"].transform
    )
    (head / "2.npz").rename(tmp_path / "2.npz")
    assert main(args) == 0
    assert json.loads((head / "solve.json").read_text())["passed"]
    assert json.loads(output.read_text())["head"]["samples"] == 1


@pytest.mark.parametrize("limit", ["0", "-1", "nan", "inf"])
def test_trial_requires_a_finite_positive_limit(limit):
    from rua_harness.real.piper.calibration import main

    with pytest.raises(SystemExit) as error:
        main(["solve-wrist", "--trial-rms-px", limit])
    assert error.value.code == 2


def test_verify_charuco_images_and_detect_depth_bias(tmp_path, monkeypatch):
    from rua_harness.real.piper import calibration

    cfg = load_config(mock=True)
    kin = Kinematics(cfg)
    board = Board(square_m=0.04, marker_m=0.028)
    img = cv2.aruco.CharucoBoard((7, 5), 0.04, 0.028, cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100))
    rgb = np.full((480, 640, 3), 255, np.uint8)
    rgb[140:340, 180:460] = img.generateImage((280, 200))[:, :, None]
    z = np.full((480, 640), 0.52, np.float32)
    station_camera = np.array([[0.0, -1, 0, 0.3], [-1, 0, 0, 0], [0, 0, -1, 0.51], [0, 0, 0, 1]])
    for side in LAYOUT.arms:
        transform = invert(kin.fk_link6_station(side, POSITIONS[side])) @ station_camera
        cfg.cameras[side + "_wrist"].T_link6_from_optical = transform.tolist()
    cfg.cameras["head"].T_station_from_optical = station_camera.tolist()
    frames = {name: Frame(rgb, z.copy(), K, 1, 0.0, 0.001) for name in CAMERAS}
    report = verify_frames(cfg, kin, frames, POSITIONS, board, tmp_path)
    assert report["passed"], report
    assert (tmp_path / "verify.json").exists() and (tmp_path / "head.png").exists()
    frames["head"].depth[:, :] += 0.012
    frames["head"].depth[140:340, 180:460] = 0.52
    bad_table = verify_frames(cfg, kin, frames, POSITIONS, board, tmp_path)
    assert not bad_table["passed"] and bad_table["median_errors"]["table_mm"] > 11.0
    frames["head"].depth[:] = 0.52
    frames["left_wrist"].depth += 0.012
    report = verify_frames(cfg, kin, frames, POSITIONS, board, tmp_path)
    assert not report["passed"]
    pair = report["pairs"]["left_wrist_minus_right_wrist"]
    assert pair["pnp_only_mm"] < 1e-6
    assert pair["median_world_xyz_mm"][2] == pytest.approx(-12, abs=0.001)
    snapshot = tmp_path / "frame.npz"
    calibration.save_verification(snapshot, cfg, frames, POSITIONS, board, 0.003)
    monkeypatch.setattr(calibration, "load_config", lambda _: cfg)
    monkeypatch.setattr(calibration, "connected", lambda *_: pytest.fail("Replay must not open CAN"))
    monkeypatch.setattr(calibration, "RealSenseWorkers", lambda *_: pytest.fail("Replay must not open cameras"))
    assert calibration.main(["verify", "--replay", str(snapshot), "--data", str(tmp_path)]) == 1
    replay = tmp_path / "verify/replay/frame/verify.json"
    saved = calibration.json.loads(replay.read_text())
    assert saved["pairs"] == report["pairs"]
    assert saved["median_errors"]["head_plane_mm"] == pytest.approx(3, abs=0.001)
    cfg.cameras["head"].serial = "another-camera"
    with pytest.raises(ValueError, match="serial mismatch"):
        calibration.load_verification(snapshot, cfg)


class RedSegmenter:
    def health(self):
        return {"ok": True}

    def segment(self, image, **kwargs):
        m = (image[:, :, 0] > 200) & (image[:, :, 1] < 100)
        ys, xs = np.nonzero(m)
        if len(xs) == 0:
            return []
        return [Segment(m, 0.98, (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())), int(m.sum()))]

    def close(self):
        pass


def test_point_measurement_skips_table_mask_and_keeps_small_flat_target(monkeypatch):
    cfg = load_config(mock=True)
    planner = Planner(cfg)
    hw = SimulatedHardware(cfg.control, cfg)
    hw.connect()
    controller = SimpleNamespace(snapshot=lambda: (hw.read(), LAYOUT.join(hw.positions)))
    cameras = SimulatedCameras(cfg, planner.kin, controller)
    scene = DepthScene("", cams=["head"], check_cam=check_cam, client=RedSegmenter(), table_z=cfg.geometry.table_z)
    try:
        view = cameras.capture(["head"], 0)["head"]
        scene.bind(lambda cams: {"head": view})
        table = np.zeros_like(view.robot, dtype=bool)
        table[85:155, 45:275] = True
        paper = np.zeros_like(table)
        paper[115:125, 150:170] = True
        segments = [SimpleNamespace(mask=table, score=0.99)]
        monkeypatch.setattr(scene, "segment", lambda *args, **kwargs: segments)
        target = ("head", (160, 120))
        assert not scene.measure(target).found
        assert not scene.things()
        segments.append(SimpleNamespace(mask=paper, score=0.90))
        small = scene.measure(target)
        assert small.found and small.masks["head"].area == paper.sum()
        segments.pop()
        assert not scene.measure(small).found
        assert scene.things() == [small]
    finally:
        scene.close()
        hw.shutdown()


def test_remeasurement_filters_large_occluder_before_merging_wrist_depth(monkeypatch):
    scene = DepthScene("", cams=["head", "left_wrist"], check_cam=check_cam, client=RedSegmenter(), table_z=-0.01)
    pose = homogeneous(np.diag([1, -1, -1]), [0.35, 0, 1])
    k = np.array([[300, 0, 160], [0, 300, 120], [0, 0, 1]])
    paper = np.zeros((240, 320), bool)
    paper[112:129, 150:171] = True
    occluder = np.zeros_like(paper)
    occluder[80:160, 35:285] = True
    views = {}
    for cam in scene.cams:
        camera = Camera.from_cv(cam, k, pose, 320, 240)
        views[cam] = DepthView(
            cam, np.zeros((240, 320, 3), np.uint8), np.ones(paper.shape), camera, np.zeros_like(paper)
        )
    scene.bind(lambda cams: {cam: views[cam] for cam in cams})
    small = SimpleNamespace(mask=paper, score=0.9)
    large = SimpleNamespace(mask=occluder, score=0.99)
    segments = {"head": [small], "left_wrist": [small]}
    monkeypatch.setattr(scene, "segment", lambda view, **kwargs: segments[view.cam])
    try:
        first = scene.measure(("head", (160, 120)), cams=["head"])
        assert first.found and first.top == pytest.approx(0)
        views["head"].depth[:] = 0.8
        segments["head"] = [large]
        segments["left_wrist"] = [large, small]
        updated = scene.measure(first)
        assert updated.found and updated.views == ["left_wrist"]
        assert updated.center == pytest.approx(first.center)
        assert updated.masks["left_wrist"].area == paper.sum()
        segments["left_wrist"] = [large]
        assert not scene.measure(updated).found
        assert scene.things() == [updated]
    finally:
        scene.close()


def test_simulated_depthscene_measurement_round_trip():
    cfg = load_config(mock=True)
    planner = Planner(cfg)
    hw = SimulatedHardware(cfg.control, cfg)
    hw.connect()
    controller = SimpleNamespace(snapshot=lambda: (hw.read(), LAYOUT.join(hw.positions)))
    cameras = SimulatedCameras(cfg, planner.kin, controller)
    scene = DepthScene("", cams=list(CAMERAS), check_cam=check_cam, client=RedSegmenter(), closing_yaw=closing_yaw)
    try:
        host = DualArmHost(planner, controller, cameras, "observe", scene=scene)
        assert set(host.observations) == set(CAMERAS)
        masks = host.find("head", "red cube")
        assert len(masks) == 1
        thing = host.measure(masks[0], cams=["head"])
        assert thing.found and host.things()
        assert "Thing#" in host._contact_note(np.array(thing.center))
        assert not host.goto("left", by=(0, 0, 0.02), contact=True, dry_run=True).ok
        host.step += 1
        with pytest.raises(ValueError, match="Measure"):
            host._contact_note(np.array(thing.center))
        np.testing.assert_allclose(thing.center[:2], [0.36, 0.16], atol=0.005)
        assert thing.top == pytest.approx(0.04, abs=0.002)
        views = host.views(["head"])
        xyz = spot(views, "head", (160, 120)).xyz
        assert xyz[2] == pytest.approx(-0.01)
        np.testing.assert_allclose(host.to_pixel(xyz), [160, 120], atol=0.05)
    finally:
        scene.close()
        hw.shutdown()


def test_wrist_prior_is_diagnostic():
    from rua_harness.real.piper.calibration import compare_wrist_estimate

    pose = homogeneous(rot_y(np.pi / 6), [0.01, 0.02, 0.03])
    prior = {"estimated_rgb_center_in_link6_mm": [10, 20, 40], "rotation": np.eye(3).tolist()}
    errors = compare_wrist_estimate(pose, prior)
    assert errors["center_delta_mm"] == pytest.approx(10)
    assert errors["rotation_delta_deg"] == pytest.approx(30)


@pytest.mark.parametrize("reference", [False, True])
def test_head_offline_cli_and_calibration_persistence(tmp_path, reference):
    import json

    import yaml

    from rua_harness.real.piper.calibration import main
    from rua_harness.real.piper.config import CONFIG_DIR

    raw = yaml.safe_load((CONFIG_DIR / "piper.simulated.yaml").read_text())
    path = tmp_path / "site.yaml"
    cfg = load_config(mock=True)
    kin = Kinematics(cfg)
    station_camera = np.array([[0.0, -1, 0, 0.3], [-1, 0, 0, 0], [0, 0, -1, 0.51], [0, 0, 0, 1]])
    raw["cameras"][0] = {"role": "head", "serial": "mock-head", "calibration_file": "local/cal.json"}
    link = kin.fk_link6_station("left", POSITIONS["left"])
    raw["cameras"][1]["T_link6_from_optical"] = (invert(link) @ station_camera).tolist()
    path.write_text(yaml.safe_dump(raw))
    assert len(load_config(path).calibration_blockers()) == 1
    board = cv2.aruco.CharucoBoard((7, 5), 0.04, 0.028, cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100))
    rgb = np.full((480, 640, 3), 255, np.uint8)
    rgb[140:340, 180:460] = board.generateImage((280, 200))[:, :, None]
    (tmp_path / "head").mkdir()
    np.savez(
        tmp_path / "head/1.npz",
        joints=LAYOUT.join(POSITIONS),
        side="left",
        head_serial="mock-head",
        head_k=K,
        head_rgb=rgb,
        left_wrist_serial="mock-left",
        left_wrist_k=K,
        left_wrist_rgb=rgb,
    )
    known = tmp_path / "station-board.json"
    known.write_text(json.dumps((station_camera @ homogeneous(np.eye(3), [-0.14, -0.1, 0.52])).tolist()))
    method = ["--reference-wrist", "left"] if reference else ["--station-board", str(known)]
    assert (
        main(
            [
                "solve-head",
                "--robot-config",
                str(path),
                "--data",
                str(tmp_path),
                "--square-m",
                ".04",
                "--marker-m",
                ".028",
                *method,
            ]
        )
        == 0
    )
    solved = load_config(path)
    assert not solved.calibration_blockers()
    np.testing.assert_allclose(solved.cameras["head"].transform, station_camera, atol=0.003)
    assert json.loads((tmp_path / "local/cal.json").read_text())["head"]["samples"] == 1


def test_synthetic_rotated_crop_camera_geometry():
    cfg = load_config(mock=True)
    entry = cfg.cameras["head"] = replace(cfg.cameras["head"], rotate_deg=90, crop=[30, 60, 400, 460])
    kin = Kinematics(cfg)
    states = {arm: SimpleNamespace(position=q) for arm, q in POSITIONS.items()}
    camera = SimulatedCameras(cfg, kin, SimpleNamespace(snapshot=lambda: (states, None)))
    view = camera.capture(["head"], 3)["head"]
    point = np.array([0.32, 0.0, -0.01])
    ray = camera_pose(kin, entry, POSITIONS)
    world_pixel = Camera.from_cv("head", K, ray, 640, 480).pixel(point)
    x, y = world_pixel
    expected = [((479 - y) - 30 + 0.5) * 320 / 400 - 0.5, (x - 60 + 0.5) * 240 / 460 - 0.5]
    np.testing.assert_allclose(view.camera.pixel(point), expected)
    assert view.step == 3 and view.image.shape == (240, 320, 3)


def test_sam3_fixture_through_persistent_kernel_and_prompt(tmp_path, monkeypatch):
    import json

    from rua_harness.real.piper import __main__ as cli
    from rua_harness.vision import rgbd

    monkeypatch.setattr(rgbd, "Sam3Client", lambda url: RedSegmenter())
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "1")
    script = tmp_path / "measure.py"
    script.write_text(
        'masks = robot.find("head","red cube")\n'
        "assert len(masks) == 1\n"
        'robot.look("head", masks=masks)\n'
        "# %%\n"
        'thing = robot.measure(masks[0], cams=["head"])\n'
        "print(thing)\n"
        "assert thing.found and len(robot.things) == 1\n"
        "assert abs(thing.top - .04) < .002\n"
        'robot.look("head", masks=thing, marks=[thing.center])\n'
    )
    code = cli.main(
        [
            "--mock",
            "--sam3-url",
            "http://fixture.invalid",
            "--script",
            str(script),
            "--task",
            "Measure red cube",
            "--results",
            str(tmp_path),
        ]
    )
    folder = next(tmp_path.glob("piper-*"))
    result = json.loads((folder / "result.json").read_text())
    assert code == 0 and result["end"] == "finish", (folder / "cells.jsonl").read_text()
    assert "robot.find" in (folder / "prompt.md").read_text()
    assert result["step"] == 0 and result["robot_calls"]["find"] == result["robot_calls"]["measure"] == 1
    assert result["pictures"]["shown"] == 5


def test_rgb_preview_before_calibration_and_runtime_intrinsics(tmp_path, monkeypatch):
    from rua_harness.real.piper import cameras

    cfg = load_config(mock=True)
    kin = Kinematics(cfg)
    rgb = np.full((480, 640, 3), 30, np.uint8)
    z = np.full((480, 640), 0.8, np.float32)
    frame = Frame(rgb, z, K, 1, 1.0, 0.001)
    workers = SimpleNamespace(capture=lambda names: {name: frame for name in names}, close=lambda: None)
    monkeypatch.setattr(cameras, "RealSenseWorkers", lambda cfg: workers)
    states = {arm: SimpleNamespace(position=q) for arm, q in POSITIONS.items()}
    control = SimpleNamespace(snapshot=lambda: (states, None))
    rig = cameras.CalibratedCameras(cfg, kin, control)
    cfg.cameras["left_wrist"].T_link6_from_optical = None
    views = rig.capture(CAMERAS, 4)
    assert isinstance(views["left_wrist"], cameras.Preview)
    assert views["left_wrist"].image.shape == (240, 320, 3)
    assert views["head"].step == 4 and views["right_wrist"].frame_id == "right_wrist-1"
    cfg.cameras["head"].K = (K + np.diag([1.0, 0, 0])).tolist()
    with pytest.raises(RuntimeError, match="intrinsics"):
        rig.capture(["head"], 4)
    rig.close()
