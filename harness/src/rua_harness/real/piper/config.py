"""Site geometry and hardware settings. No SDK imports or access to devices."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from .joint.limits import JointLimits
from .layout import LAYOUT

CONFIG_DIR = Path(__file__).resolve().parents[4] / "config"
CAMERAS = ("head", "left_wrist", "right_wrist")
LOWER = (-2.6179938, 0, -2.9670597, -1.7453292, -1.221730, -2.0943951, 0)
UPPER = (2.6179938, 3.1415926, 0, 1.7453292, 1.221730, 2.0943951, 1)


def _vector(values, length, name):
    if len(values) != length or any(type(x) not in (int, float) or not math.isfinite(x) for x in values):
        raise ValueError(f"{name} requires {length} finite numbers")
    return np.asarray(values, dtype=float)


@dataclass
class MotionLimits:
    velocity: tuple = (1, 1, 1, 0.85, 0.85, 0.85, 0.6)
    acceleration: tuple = (2, 2, 2, 2.5, 2.5, 2.5, 1.5)
    jerk: tuple = (10, 10, 10, 12, 12, 12, 6)

    def __post_init__(self):
        for key in JointLimits.CAP_NAMES:
            if np.any(_vector(getattr(self, key), 7, key) <= 0):
                raise ValueError(f"Nonpositive {key}")


@dataclass
class ArmLimits(MotionLimits):
    lower_bounds: tuple = LOWER
    upper_bounds: tuple = UPPER
    tracking_error: tuple = (0.12, 0.12, 0.12, 0.22, 0.22, 0.22, 0.20)


@dataclass
class CanArmConfig:
    channel: str
    adapter_serial: str | None = None
    adapter_bus_info: str | None = None
    firmware_version: str = "S-V1.8-8"
    joint_speed_percent: int = 100
    joint_offsets: tuple = (0,) * 6
    gripper_max_m: float = 0.10
    gripper_force_n: float = 1.0
    limits: ArmLimits = field(default_factory=ArmLimits)

    def __post_init__(self):
        if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,14}", self.channel):
            raise ValueError("Invalid CAN channel")
        if self.adapter_serial is not None and (
            not isinstance(self.adapter_serial, str) or not self.adapter_serial.strip()
        ):
            raise ValueError("Use a quoted adapter_serial or null")
        if self.firmware_version != "S-V1.8-8":
            raise ValueError("Only S-V1.8-8 firmware is supported")
        if self.adapter_bus_info and not re.fullmatch(r"\d+-\d+(?:\.\d+)*:\d+\.\d+", self.adapter_bus_info):
            raise ValueError("Expected USB bus-info with interface suffix")
        if type(self.joint_speed_percent) is not int or not 1 <= self.joint_speed_percent <= 100:
            raise ValueError("Expected integer speed percent 1..100")
        if not 0 < self.gripper_max_m <= 0.1 or not 0.5 <= self.gripper_force_n <= 3:
            raise ValueError("Invalid gripper width or force")
        offsets = _vector(self.joint_offsets, 6, "joint_offsets")
        if np.any(np.abs(offsets) > 0.2):
            raise ValueError("Joint offsets exceed 0.2 rad")
        if isinstance(self.limits, dict):
            self.limits = ArmLimits(**self.limits)
        if np.any(_vector(self.limits.tracking_error, 7, "tracking_error") <= 0):
            raise ValueError("Nonpositive tracking tolerance")
        lo = _vector(self.limits.lower_bounds, 7, "lower_bounds")
        hi = _vector(self.limits.upper_bounds, 7, "upper_bounds")
        delta = np.r_[offsets, 0]
        if (
            np.any(lo < LOWER + np.maximum(delta, 0))
            or np.any(hi > UPPER + np.minimum(delta, 0))
            or np.any(lo >= hi)
            or np.any(lo > 0)
            or np.any(hi < 0)
            or hi[-1] != 1
        ):
            raise ValueError("Bounds must respect both SDK and URDF limits and include zero and full gripper travel")

    @property
    def has_identity(self):
        return bool((self.adapter_serial or "").strip() or self.adapter_bus_info)

    @property
    def task_bounds(self):
        return np.array(self.limits.lower_bounds[:6], float), np.array(self.limits.upper_bounds[:6], float)


@dataclass
class GeometryConfig:
    base_spacing_m: float | None = None
    workspace_z_min_m: float | None = None
    workspace_bounds_m: list | None = None  # World TCP limits, [[x_min,x_max], [y_min,y_max], [z_min,z_max]].
    tcp_z_offset_m: float = 0.1425
    flange_roll_offset_rad: float = 0.0
    origin_offset_m: tuple = (0.0, 0.0, 0.0)
    collision_margin_m: float = 0.002
    position_residual_m: float = 0.0005
    rotation_residual_rad: float = 0.005
    wrist_boxes: dict = field(default_factory=dict)
    obstacles: list = field(default_factory=list)

    def __post_init__(self):
        _vector(self.origin_offset_m, 3, "origin_offset_m")
        if self.base_spacing_m is not None and not 0 < self.base_spacing_m < 2:
            raise ValueError("Invalid base spacing")
        if self.workspace_z_min_m is not None and not math.isfinite(self.workspace_z_min_m):
            raise ValueError("Invalid table height")
        if self.workspace_bounds_m is not None:
            bounds = np.asarray(self.workspace_bounds_m)
            if (
                bounds.shape != (3, 2)
                or bounds.dtype.kind not in "iuf"
                or not np.isfinite(bounds).all()
                or np.any(bounds[:, 1] - bounds[:, 0] <= self.collision_margin_m)
            ):
                raise ValueError("workspace_bounds_m requires three increasing [min, max] pairs in metres")
        if (
            not 0 < self.tcp_z_offset_m <= 0.3
            or not math.isfinite(self.flange_roll_offset_rad)
            or not 0.001 <= self.collision_margin_m < math.inf
            or not 0 < self.position_residual_m <= 0.003
            or not 0 < self.rotation_residual_rad <= 0.02
        ):
            raise ValueError("Invalid tool, collision margin or IK tolerance")
        if set(self.wrist_boxes) - set(LAYOUT.arms):
            raise ValueError("Invalid wrist box side")
        for box in [*self.wrist_boxes.values(), *self.obstacles]:
            if min(_vector(box, 6, "collision box")[3:]) <= 0:
                raise ValueError("Collision box sizes must be positive")

    def require_geometry(self):
        if self.base_spacing_m is None or self.workspace_z_min_m is None:
            raise ValueError("Measure base_spacing_m and workspace_z_min_m first")

    @property
    def table_z(self):
        return self.workspace_z_min_m + self.origin_offset_m[2]


@dataclass
class ControlConfig:
    rate_hz: float = 50.0
    state_timeout_s: float = 0.1
    position_tolerance: float = 0.02
    feedback_position_tolerance: float = 0.02
    gripper_tolerance: float = 0.015
    velocity_tolerance: float = 0.06
    gripper_contact_confirm_s: float = 0.25
    gripper_contact_effort_ratio: float = 0.0
    settle_timeout_s: float = 3.0
    default_speed_m_s: float = 0.08
    gentle_speed_m_s: float = 0.06
    step_s: float = 0.2

    def __post_init__(self):
        for key, value in vars(self).items():
            if key == "gripper_contact_effort_ratio":
                if not 0 <= value <= 1:
                    raise ValueError("Expected a contact ratio in 0..1")
            elif not 0 < value < math.inf:
                raise ValueError(f"Invalid {key}")
        if not self.gentle_speed_m_s <= self.default_speed_m_s <= 0.15 or self.rate_hz > 100:
            raise ValueError("Invalid speed or control frequency")

    @property
    def control_period_s(self):
        return 1 / self.rate_hz


@dataclass
class CameraEntryConfig:
    role: str
    serial: str
    fps: int = 30
    width: int = 640
    height: int = 480
    rotate_deg: int = 0
    crop: list | None = None
    exposure: float | None = None
    gain: float | None = None
    K: list | None = None
    T_station_from_optical: list | None = None
    T_link6_from_optical: list | None = None
    calibration_file: str | None = None
    focal_scale: float = 1.0
    radial_k1: float = 0.0
    wrist_tilt: dict | None = None

    @property
    def transform_key(self):
        return "T_station_from_optical" if self.role == "head" else "T_link6_from_optical"

    @property
    def transform(self):
        return getattr(self, self.transform_key)

    def __post_init__(self):
        if self.role not in CAMERAS or not isinstance(self.serial, str) or not self.serial.strip():
            raise ValueError("Expected a camera role and quoted serial")
        if not 0.95 <= self.focal_scale <= 1.05 or not -0.2 <= self.radial_k1 <= 0.2:
            raise ValueError("Invalid residual RGB-D lens correction")
        if self.wrist_tilt is not None:
            model = self.wrist_tilt
            limits = np.asarray(model["range_rad"], float)
            slopes = np.asarray(model["slopes"], float)
            if (
                self.role == "head"
                or limits.shape != (2, 2)
                or slopes.shape != (2, 2)
                or not np.isfinite([limits, slopes]).all()
                or (limits[0] > limits[1]).any()
                or np.max(np.abs(slopes)) > 0.1
            ):
                raise ValueError("Invalid wrist camera tilt model")
        if self.rotate_deg not in (0, 90, 180, 270) or (self.width, self.height, self.fps) != (640, 480, 30):
            raise ValueError("Use 640x480 at 30 FPS and a multiple of 90 degrees")
        if self.crop is not None:
            x, y, w, h = self.crop
            width, height = (480, 640) if self.rotate_deg % 180 else (640, 480)
            if not (all(type(v) is int for v in self.crop) and 0 <= x < x + w <= width and 0 <= y < y + h <= height):
                raise ValueError("Expected crop [x,y,width,height] within the rotated image")
        if self.exposure is not None and not 0 < self.exposure < math.inf:
            raise ValueError("Invalid exposure")
        if self.gain is not None and (self.exposure is None or not 0 <= self.gain < math.inf):
            raise ValueError("Gain requires manual exposure")
        if self.K is not None:
            k = np.asarray(self.K, float)
            if (
                k.shape != (3, 3)
                or not np.isfinite(k).all()
                or min(k[0, 0], k[1, 1]) <= 0
                or not np.allclose(k[2], [0, 0, 1])
                or k[0, 1] != 0
                or k[1, 0] != 0
            ):
                raise ValueError("Invalid camera intrinsics")
        if (self.T_link6_from_optical if self.role == "head" else self.T_station_from_optical) is not None:
            raise ValueError(f"{self.role} expects {self.transform_key}")
        if self.transform is not None:
            t = np.asarray(self.transform, float)
            if (
                t.shape != (4, 4)
                or not np.isfinite(t).all()
                or not np.allclose(t[3], [0, 0, 0, 1])
                or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-5)
                or not np.isclose(np.linalg.det(t[:3, :3]), 1)
            ):
                raise ValueError(f"Invalid {self.transform_key}")


@dataclass
class SiteConfig:
    arms: dict[str, CanArmConfig]
    geometry: GeometryConfig
    cameras: dict[str, CameraEntryConfig]
    control: ControlConfig = field(default_factory=ControlConfig)
    backend: str = "socketcan"
    simulated_objects: list = field(default_factory=list)
    calibration_review: dict = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.calibration_review, dict):
            raise ValueError("calibration_review must contain a status field")
        if self.backend not in ("socketcan", "simulated") or set(self.arms) != set(LAYOUT.arms):
            raise ValueError("Expected left and right arms and socketcan or simulated backend")
        for key in ("channel", "adapter_serial", "adapter_bus_info"):
            left, right = [getattr(self.arms[k], key) for k in LAYOUT.arms]
            if left and left == right:
                raise ValueError(f"Duplicate {key}")
        if len({c.serial for c in self.cameras.values()}) != len(self.cameras):
            raise ValueError("Duplicate camera serial")

    def joint_limits(self):
        vectors = {
            name: tuple(v for side in LAYOUT.arms for v in getattr(self.arms[side].limits, name))
            for name in ("lower_bounds", "upper_bounds", "velocity", "acceleration", "jerk", "tracking_error")
        }
        return JointLimits(
            **vectors,
            stop_acceleration=vectors["acceleration"],
            stop_jerk=vectors["jerk"],
            feedback_tolerance=self.control.feedback_position_tolerance,
        )

    def site_blockers(self):
        reasons = []
        if self.backend == "socketcan":
            for side, arm in self.arms.items():
                if not arm.has_identity:
                    reasons.append(f"arms.{side} requires adapter_serial or adapter_bus_info")
        try:
            self.geometry.require_geometry()
        except ValueError as exc:
            reasons.append(str(exc))
        return reasons

    def motion_blockers(self):
        reasons = self.site_blockers()
        if self.backend == "socketcan":
            reasons.extend(self.calibration_blockers())
            if self.calibration_review.get("status") != "verified":
                reasons.append("Review camera and TCP alignment before setting calibration_review.status to verified")
            if self.geometry.workspace_bounds_m is None:
                reasons.append("Measure geometry.workspace_bounds_m in world XYZ before motion")
        return reasons

    def require_commissioned(self):
        if errors := self.motion_blockers():
            raise ValueError(", ".join(errors))

    def calibration_blockers(self):
        return [
            f"{name}: missing intrinsics or extrinsics"
            for name in CAMERAS
            if (c := self.cameras.get(name)) is None or c.K is None or c.transform is None
        ]


def load_config(path=None, *, mock=False, calibration_override=None):
    path = Path(path or CONFIG_DIR / ("piper.simulated.yaml" if mock else "piper.local.yaml"))
    raw = yaml.safe_load(path.read_text())
    overrides = json.loads(calibration_override.read_text()) if calibration_override else {}
    cameras = {}
    for entry in raw.pop("cameras", []):
        role = entry["role"]
        if role in cameras:
            raise ValueError(f"Duplicate camera role {role}")
        saved = overrides.get(role)
        if saved is None and (file := entry.get("calibration_file")):
            file = path.parent / file
            if file.exists():
                saved = json.loads(file.read_text()).get(role)
        if saved:
            if saved.get("serial", entry["serial"]) != entry["serial"]:
                raise ValueError(f"Calibration serial mismatch for {role}")
            tf = "T_station_from_optical" if role == "head" else "T_link6_from_optical"
            entry = dict(
                entry,
                K=saved["K"],
                focal_scale=saved.get("focal_scale", 1.0),
                radial_k1=saved.get("radial_k1", 0.0),
                wrist_tilt=saved.get("wrist_tilt"),
                **{tf: saved[tf]},
            )
        cameras[role] = CameraEntryConfig(**entry)
    return SiteConfig(
        arms={name: CanArmConfig(**arm) for name, arm in raw.pop("arms").items()},
        geometry=GeometryConfig(**raw.pop("geometry")),
        cameras=cameras,
        control=ControlConfig(**raw.pop("control", {})),
        **raw,
    )
