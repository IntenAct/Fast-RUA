"""Residual lens model and joint geometry, without camera or CAN devices."""

from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from rua_harness.geometry import apply, homogeneous, invert, rot_x, rot_y
from rua_harness.real.piper.calibration import Board
from rua_harness.real.piper.cameras import Frame, rectify
from rua_harness.real.piper.config import CAMERAS, load_config
from rua_harness.real.piper.joint_calibration import (
    HEAD,
    LEFT,
    RIGHT,
    SHARED,
    View,
    flat_board,
    joint_fit,
    lens_fit,
    main,
    rays,
    table_samples,
)

K = np.array([[600.0, 0, 320], [0, 600.0, 240], [0, 0, 1.0]])


def test_residual_rectification_preserves_rgb_depth_correspondence():
    entry = load_config(mock=True).cameras[HEAD]
    grid = np.tile(np.arange(640, dtype=np.float32), (480, 1))
    frame = Frame(np.dstack([grid] * 3), grid, K, 123, 0.0, 0.001)
    assert rectify(frame, entry) is frame
    corrected = rectify(frame, replace(entry, focal_scale=1.01, radial_k1=0.1))
    raw = np.array([[25.0, 145.0], [415.0, 315.0]])
    expected = (rays(raw, corrected.k, 0.1) @ corrected.k.T)[:, :2]
    assert corrected.k[0, 0] == pytest.approx(606.0)
    for (u, _), (x, y) in zip(raw, np.rint(expected).astype(int), strict=True):
        assert abs(corrected.rgb[y, x, 0] - u) < 0.7
        assert abs(corrected.depth[y, x] - u) <= 1.0
    assert np.isnan(corrected.depth[0, 0])
    assert frame.k[0, 0] == 600 and np.isfinite(frame.depth).all()


def _view(group, role, link, pose, scale=1.0, k1=0.0):
    xyz = np.array([[u, v, 0] for u in np.arange(1, 7) * 0.025 for v in np.arange(1, 5) * 0.025])
    optical = apply(pose, xyz)
    k = K.copy()
    k[:2, :2] *= scale
    uv, _ = cv2.projectPoints(optical, np.zeros(3), np.zeros(3), k, np.array([k1, 0.0, 0.0, 0.0, 0.0]))
    grid = np.mgrid[80:420:30, 50:600:30].reshape(2, -1).T[:, ::-1]
    table_z = (pose[:3, 2] @ pose[:3, 3]) / (rays(grid, k, k1) @ pose[:3, 2])
    return View(Path("frame"), group, role, link, K, xyz, uv.reshape(-1, 2), optical[:, 2], grid, table_z, pose)


def test_lens_fit_recovers_effective_focal_length_and_distortion():
    views = []
    for i in range(10):
        pose = homogeneous(rot_x(-0.6), [-0.34 + i * 0.05, 0.02, 0.73])
        views.append(_view(HEAD if i < 5 else SHARED, HEAD, np.eye(4), pose, 1.01, 0.08))
    scale, k1 = lens_fit(views, HEAD)
    assert scale == pytest.approx(1.01, abs=0.001)
    assert k1 == pytest.approx(0.08, abs=0.01)


def test_joint_geometry_keeps_distinct_board_placements_and_recovers_head_height():
    head = flat_board(0, [0.0, 0.0], 0.6)
    priors = {HEAD: head.copy(), LEFT: np.eye(4), RIGHT: np.eye(4)}
    priors[HEAD][2, 3] += 0.018
    views = []
    for i, group in enumerate([HEAD, LEFT, RIGHT, SHARED]):
        station_board = flat_board(0.1 * i, [-0.18 + 0.05 * i, 0.08], 0.0)
        roles = {HEAD: (HEAD, LEFT), LEFT: (LEFT,), RIGHT: (RIGHT,), SHARED: CAMERAS}[group]
        for role in roles:
            for j in range(4):
                link = np.eye(4) if role == HEAD else head @ homogeneous(rot_y(0.04 * j), [0.02 * j, 0, 0.04 * j])
                camera = head if role == HEAD else link
                views.append(_view(group, role, link, invert(camera) @ station_board))
    output, _ = joint_fit(views, priors, dict.fromkeys(CAMERAS, (1.0, 0.0)), Board(), 0.0, 0.0)
    np.testing.assert_allclose(output[HEAD], head, atol=0.0005)
    for side in (LEFT, RIGHT):
        np.testing.assert_allclose(output[side], np.eye(4), atol=0.0005)


def test_no_table_is_not_a_valid_plane():
    uv, depth = table_samples(np.zeros((40, 60, 3), np.uint8), np.full((40, 60), np.nan), K, np.eye(4), 0.0)
    assert len(uv) == len(depth) == 0


def test_holdout_must_not_be_used_for_training(tmp_path):
    with pytest.raises(SystemExit) as error:
        main(
            [
                "--data",
                str(tmp_path),
                "--priors",
                str(tmp_path),
                "--board-height-m",
                "0.0005",
                "--snapshots",
                "a",
                "b",
                "c",
                "--holdout",
                "./c",
            ]
        )
    assert error.value.code == 2


def test_wrist_tilt_only_changes_optical_rotation_and_clamps_angles():
    from rua_harness.real.piper.cameras import wrist_transform

    entry = load_config(mock=True).cameras[LEFT]
    nominal = np.asarray(entry.transform)
    tilt = {"range_rad": [[-0.5, -0.3], [0.6, 0.7]], "slopes": [[0.01, 0.02], [0.02, -0.02]]}
    adjusted = replace(entry, wrist_tilt=tilt)
    q = (0.0, 0.0, 0.0, 0.0, 1.1, -1.0, 0.0)
    result = wrist_transform(adjusted, q)
    expected = nominal[:3, :3] @ cv2.Rodrigues(np.array([0.0, 0.018, 0.0]))[0]
    np.testing.assert_allclose(result[:3, :3], expected, atol=1e-9)
    np.testing.assert_allclose(result[:3, 3], nominal[:3, 3])
    np.testing.assert_allclose(wrist_transform(entry, q), nominal)
    with pytest.raises(ValueError, match="tilt"):
        replace(load_config(mock=True).cameras[HEAD], wrist_tilt=tilt)
