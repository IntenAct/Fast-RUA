"""piper configuration, frame directions and numerical IK. No devices."""

import json
from dataclasses import replace

import numpy as np
import pytest
import yaml

from rua_harness.benches.pose import angles_of, rotation_of
from rua_harness.geometry import homogeneous, rot_y, rot_z
from rua_harness.real.piper.config import CONFIG_DIR, CanArmConfig, GeometryConfig, load_config
from rua_harness.real.piper.frames import Frames, finger_flip
from rua_harness.real.piper.motion.kinematics import Kinematics


def test_site_templates_and_calibration_are_separate(tmp_path):
    # Resolve the template's relative calibration path away from the operator's site files.
    template = tmp_path / "piper.example.yaml"
    template.write_bytes((CONFIG_DIR / template.name).read_bytes())
    real = load_config(template)
    assert real.motion_blockers() and len(real.calibration_blockers()) == 3
    assert not load_config(mock=True).motion_blockers()
    data = yaml.safe_load((CONFIG_DIR / "piper.simulated.yaml").read_text())
    head = data["cameras"][0]
    head["calibration_file"] = "cal.json"
    saved = {key: head.pop(key) for key in ("K", "T_station_from_optical")}
    (tmp_path / "site.json").write_text(json.dumps(data))
    assert len(load_config(tmp_path / "site.json").calibration_blockers()) == 1
    (tmp_path / "cal.json").write_text(json.dumps({"head": saved}))
    assert not load_config(tmp_path / "site.json").calibration_blockers()
    (tmp_path / "cal.json").write_text(json.dumps({"head": dict(saved, serial="a different camera")}))
    with pytest.raises(ValueError, match="serial"):
        load_config(tmp_path / "site.json")


@pytest.mark.parametrize(
    "values",
    [
        {"channel": "fl", "adapter_serial": 1234},
        {"channel": "../fl"},
        {"channel": "fl", "joint_offsets": [0.1] * 6},
        {"channel": "fl", "limits": {"velocity": [1, 2]}},
        {"channel": "fl", "firmware_version": "unknown"},
    ],
)
def test_invalid_arm_configuration(values):
    with pytest.raises(ValueError):
        CanArmConfig(**values)


def test_nonzero_origin_and_mount_round_trip():
    g = GeometryConfig(
        base_spacing_m=0.618,
        workspace_z_min_m=-0.01,
        origin_offset_m=[0.4, 0.2, 0.3],
        flange_roll_offset_rad=0.2,
    )
    frames = Frames(g)
    assert g.table_z == pytest.approx(0.29)
    np.testing.assert_allclose(frames.station_to_world_point([0, 0.309, 0]), [0.4, 0.509, 0.3])
    np.testing.assert_allclose(frames.world_to_station_point([1.4, 0.2, 0.3]), [1, 0, 0], atol=1e-12)
    np.testing.assert_allclose(frames.link6_from_tool[:3, :3], rot_z(0.2) @ rot_y(-np.pi / 2))
    flange = homogeneous(rot_y(0.8), [0.3, -0.4, 0.7])
    rua = frames.station_link6_to_rua_pose(flange)
    np.testing.assert_allclose(frames.rua_pose_to_station_link6(rua), flange, atol=1e-12)
    np.testing.assert_allclose(frames.camera_station_to_world(flange), frames.world_from_station @ flange)


@pytest.mark.parametrize("side,y", [("left", 0.309), ("right", -0.309)])
def test_zero_is_minus_five_and_tcp_applied_once(side, y):
    k = Kinematics(load_config(mock=True))
    tcp = k.fk_rua_pose(side, np.zeros(6))
    assert tcp[1, 3] == pytest.approx(y)
    assert tcp[0, 3] == pytest.approx(0.198, abs=0.001)
    assert angles_of(tcp[:3, :3]) == (-5.0, 0.0, 0.0)
    flange = k.fk_link6_station(side, np.zeros(6))
    np.testing.assert_allclose(k.frames.station_link6_to_rua_pose(flange), tcp, atol=1e-12)
    assert np.linalg.norm(k.frames.world_to_station_point(tcp[:3, 3]) - flange[:3, 3]) == pytest.approx(0.1425)
    np.testing.assert_allclose(rotation_of(90, 0, 0)[:, 0], [0, 0, -1], atol=1e-12)


def test_log_jacobian_including_nonstandard_mount():
    c = load_config(mock=True)
    c.geometry = replace(c.geometry, flange_roll_offset_rad=0.17, tcp_z_offset_m=0.13)
    k = Kinematics(c)
    q = np.array([0.2, 1.0, -1.4, 0.3, 0.4, -0.4])
    rotation = k.pose("left", q)[:3, :3] @ rot_y(0.38)

    def residual(x):
        pose = k.pose("left", x)
        return np.r_[10 * pose[:3, 3], k.pin.log3(pose[:3, :3] @ rotation.T), 1.0e-4 * (x - q)]

    jac = np.column_stack([(residual(q + d) - residual(q - d)) / 2e-6 for d in 1.0e-6 * np.eye(6)])
    np.testing.assert_allclose(k.jacobian(q, rotation), jac, atol=1e-7, rtol=0)


def test_symmetric_solution_and_specific_limit_failure():
    k = Kinematics(load_config(mock=True))
    q = np.array([0.0, 1.85, -1.2, 0.0, 1.01, 0.0])
    t = k.fk_rua_pose("left", q)
    t[:3, :3] = finger_flip(t[:3, :3])
    result = k.solve_ik("left", q, t, allow_finger_flip=True)
    assert result.ok and result.flipped
    np.testing.assert_allclose(result.q, q, atol=1e-6)
    t = k.fk_rua_pose("right", np.zeros(6))
    t[0, 3] += 0.03
    result = k.solve_ik("right", np.zeros(6), t)
    assert not result.ok and "J3 upper limit" in result.limits_hit


def test_official_tool_orientation():
    np.testing.assert_allclose(rotation_of(0, 0, 0), np.eye(3))
    np.testing.assert_allclose(rotation_of(90, 0, 0)[:, 1], [0, 1, 0], atol=1e-12)
    np.testing.assert_allclose(rotation_of(90, 90, 0)[:, 1], [-1, 0, 0], atol=1e-12)
    np.testing.assert_allclose(rotation_of(0, 90, 0)[:, 0], [0, 1, 0], atol=1e-12)


@pytest.mark.parametrize("bounds", [[[0, 1]], [[1, 0], [0, 1], [0, 1]], [[0, 1], [0, np.nan], [0, 1]]])
def test_invalid_tcp_workspace(bounds):
    with pytest.raises(ValueError, match="workspace_bounds_m"):
        GeometryConfig(workspace_bounds_m=bounds)
