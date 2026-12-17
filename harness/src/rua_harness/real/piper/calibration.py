"""Camera diagnostics, passive collection, offline hand-eye solving and RGB-D verification."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from contextlib import closing
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from ...geometry import angle_between, apply, homogeneous, invert
from .cameras import (
    CameraError,
    CaptureMoved,
    Frame,
    RealSenseWorkers,
    arm_capsules,
    camera_pose,
    rectify,
    robot_pixels,
    stationary_capture,
    wrist_transform,
)
from .config import CAMERAS, CONFIG_DIR, GeometryConfig, load_config
from .layout import LAYOUT
from .motion.kinematics import Kinematics
from .session import connected

JOINT_RMS_LIMIT_PX = 1.5


@dataclass(frozen=True)
class Board:
    cols: int = 7
    rows: int = 5
    square_m: float = 0.025
    marker_m: float = 0.018
    kind: str = "charuco"

    def __post_init__(self):
        if min(self.cols, self.rows) < 2 or not 0 < self.square_m < np.inf:
            raise ValueError("Expected board dimensions and a positive square size")
        if self.kind == "charuco" and not 0 < self.marker_m < self.square_m:
            raise ValueError("ChArUco markers must fit inside a square")

    def detect(self, rgb):
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        size = self.cols, self.rows
        if self.kind == "charuco":
            dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100)
            board = cv2.aruco.CharucoBoard(size, self.square_m, self.marker_m, dictionary)
            detector = cv2.aruco.CharucoDetector(board)
            uv, ids, _, _ = detector.detectBoard(gray)
            if ids is None or len(ids) < 6:
                large = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
                uv, ids, _, _ = detector.detectBoard(large)
                if ids is not None and len(ids) >= 6:
                    # Refine on the original sensor grid. Scaling never creates new corner IDs.
                    uv = cv2.cornerSubPix(
                        gray,
                        (uv + 0.5) / 2 - 0.5,
                        (3, 3),
                        (-1, -1),
                        (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.01),
                    )
            if ids is None or len(ids) < 6:
                raise ValueError("Show at least six ChArUco corners")
            ids = ids.ravel()
            points = board.getChessboardCorners()[ids]
        else:
            found, uv = cv2.findChessboardCornersSB(gray, size)
            if not found:
                raise ValueError("Complete checkerboard not detected")
            ids = np.arange(self.cols * self.rows)
            points = np.zeros((len(ids), 3))
            points[:, :2] = np.mgrid[: self.cols, : self.rows].T.reshape(-1, 2) * self.square_m
        return ids, np.asarray(points, float), np.asarray(uv, float).reshape(-1, 2)


def pack(t):
    return np.r_[Rotation.from_matrix(t[:3, :3]).as_rotvec(), t[:3, 3]]


def unpack(v):
    return homogeneous(Rotation.from_rotvec(v[:3]).as_matrix(), v[3:])


def mean_pose(poses):
    p = np.asarray(poses)
    return homogeneous(Rotation.from_matrix(p[:, :3, :3]).mean().as_matrix(), np.mean(p[:, :3, 3], axis=0))


def pnp(xyz, uv, k):
    # Six detected corners can all belong to the same row of a cropped ChArUco board.
    if np.linalg.matrix_rank(xyz - xyz.mean(axis=0), tol=1e-7) < 2:
        raise ValueError("Collinear corners. Show more rows and columns of the board")
    for method in (cv2.SOLVEPNP_ITERATIVE, cv2.SOLVEPNP_IPPE):
        try:
            ok, r, t = cv2.solvePnP(xyz, uv, k, None, flags=method)
            if not ok or not np.isfinite([r, t]).all():
                continue
            r, t = cv2.solvePnPRefineLM(xyz, uv, k, None, r, t)
            pose = homogeneous(cv2.Rodrigues(r)[0], t.ravel())
        except cv2.error:
            continue
        if np.isfinite(pose).all() and np.all(apply(pose, xyz)[:, 2] > 0):
            return pose
    raise ValueError("Cannot recover a board pose in front of the camera. Show more of the board")


def project(pose, xyz, k):
    pixels = apply(pose, xyz) @ k.T
    return pixels[:, :2] / pixels[:, 2, None]


def board_sample(board, rgb, k):
    _, xyz, uv = board.detect(rgb)
    pose = pnp(xyz, uv, k)
    err = project(pose, xyz, k) - uv
    rms = float(np.sqrt(np.mean(np.sum(err**2, axis=1))))
    if not rms < 1.5:
        raise ValueError(f"Unreliable board detection (single-frame RMS {rms:.2f} px)")
    return (xyz, uv, k), pose, rms


def hand_eye(poses, boards):
    """Solve A_i X B_i = constant. Invert station-from-link poses for an external camera."""
    if len(poses) < 3 or len(poses) != len(boards):
        raise ValueError("At least three paired poses are required")
    axes = np.array([pack(invert(poses[0]) @ p)[:3] for p in poses[1:]])
    if np.linalg.matrix_rank(axes, tol=1e-4) < 2:
        raise ValueError("Collect poses varying rotation about at least two axes")
    a, b = np.asarray(poses), np.asarray(boards)
    attempts = {}
    for name in ("TSAI", "PARK", "DANIILIDIS"):
        try:
            r, t = cv2.calibrateHandEye(
                list(a[:, :3, :3]),
                list(a[:, :3, 3]),
                list(b[:, :3, :3]),
                list(b[:, :3, 3]),
                method=getattr(cv2, "CALIB_HAND_EYE_" + name),
            )
            if not np.isfinite(t).all() or not np.isfinite(r).all() or np.linalg.det(r) <= 0:
                continue
            x = homogeneous(r, t.ravel())
            constant = a @ x @ b
            y = mean_pose(constant)
            score = float(np.mean(np.linalg.norm(constant - y, axis=(1, 2))))
            attempts[name] = (score, x, y)
        except cv2.error:
            continue
    if not attempts:
        raise ValueError("No hand-eye solution. Collect more diverse poses")
    _, x, y = min(attempts.values(), key=lambda v: v[0])
    return x, y, {key: value[0] for key, value in attempts.items()}


def solve(
    poses,
    observations,
    known_boards=None,
    *,
    boards=None,
    diagnostics=None,
    max_rms_px=JOINT_RMS_LIMIT_PX,
    fixed_reference=False,
):
    """Refine camera X and, when unknown, board mount Y against all original pixels."""
    if boards is None:
        boards = [pnp(*obs) for obs in observations]
    fit_boards = known_boards
    if fixed_reference:
        # A stationary board has one station pose. Fitting the camera against
        # wrist pose jitter can tilt it to hide the jitter along the optical axis.
        fit_boards = [mean_pose(known_boards)] * len(boards)
    if known_boards is None:
        x, y, methods = hand_eye(poses, boards)
        initial = np.r_[pack(x), pack(y)]
    else:
        x = mean_pose([a @ invert(b) for a, b in zip(fit_boards, boards, strict=True)])
        initial, methods = pack(x), {}

    def camera_poses(params, references):
        optical_from_x = invert(unpack(params[:6]))
        if references is None:
            y = unpack(params[6:])
            return [optical_from_x @ invert(a) @ y for a in poses]
        return [optical_from_x @ known for known in references]

    def residual(params):
        transforms = camera_poses(params, fit_boards)
        return np.concatenate(
            [(project(t, xyz, k) - uv).ravel() for t, (xyz, uv, k) in zip(transforms, observations, strict=True)]
        )

    fit = least_squares(residual, initial, method="lm")
    if not fit.success:
        raise ValueError(f"Joint optimization failed: {fit.message}")
    # Score every original wrist estimate, even when the fit used their mean.
    fitted = camera_poses(fit.x, known_boards)
    if any(not np.all(apply(t, obs[0])[:, 2] > 0) for t, obs in zip(fitted, observations, strict=True)):
        raise ValueError("Joint fit placed board corners behind a camera")
    errors = [project(t, xyz, k) - uv for t, (xyz, uv, k) in zip(fitted, observations, strict=True)]
    rms = float(np.sqrt(np.mean(np.sum(np.concatenate(errors) ** 2, axis=1))))
    report = {"rms_px": rms, "samples": len(boards), "method_residuals": methods}
    if fixed_reference:
        report["fixed_board_rms_px"] = float(np.sqrt(np.mean(np.sum(fit.fun.reshape(-1, 2) ** 2, axis=1))))
    if diagnostics is not None:
        diagnostics.update(report)
        for row, error in zip(diagnostics["used"], errors, strict=True):
            row["joint_fit_rms_px"] = float(np.sqrt(np.mean(np.sum(error**2, axis=1))))
    if fixed_reference and not report["fixed_board_rms_px"] < JOINT_RMS_LIMIT_PX:
        raise ValueError("Head camera sees inconsistent board poses. Keep the board fixed for --reference-wrist")
    if not rms < max_rms_px:
        raise ValueError(
            f"Joint reprojection RMS {rms:.3f} px (required < {max_rms_px:g} px). "
            "Check camera mount, board stability and joint samples"
        )
    return unpack(fit.x[:6]), report


def _restart_camera(camera):
    """Explicit recovery only. Never reset a hub, a busy camera or an unverified device."""
    import pyrealsense2 as rs

    context = rs.context()
    for dev in context.query_devices():
        if dev.get_info(rs.camera_info.serial_number) == camera.serial:
            break
    else:
        raise CameraError(camera.role, "configured RealSense not found")
    if dev.get_info(rs.camera_info.name) != "RealSense D435":
        raise CameraError(camera.role, "only D435 restart is supported")
    port = Path(dev.get_info(rs.camera_info.physical_port))
    usb = next((p for p in port.parents if (p / "idVendor").exists()), None)
    nodes = [Path("/dev") / n.name for n in usb.glob("*/video4linux/video*")] if usb else []
    if not nodes or not all(p.is_char_device() for p in nodes):
        raise CameraError(camera.role, "cannot identify video nodes, refusing restart")
    users = subprocess.run(["fuser", *nodes], capture_output=True, timeout=3)
    if users.returncode != 1 or users.stdout or users.stderr:
        raise CameraError(camera.role, "camera in use or ownership unclear, refusing restart")
    print(f"Restarting only {camera.role}. Waiting for USB re-enumeration...", flush=True)
    dev.hardware_reset()
    time.sleep(3.5)


def check_camera(camera, *, restart, rgb_only):
    """Test one camera without connecting to the arms or recording images."""
    if restart:
        _restart_camera(camera)
    role = camera.role
    with closing(RealSenseWorkers({role: camera}, rgb_only=rgb_only)) as workers:
        first = workers.capture([role])[role]
        last = workers.capture([role])[role]
    report = {"camera": role, "frames": [first.number, last.number], "stream": "RGB" if rgb_only else "RGB-D"}
    if last.depth is not None:
        report["depth_valid"] = float(np.isfinite(last.depth).mean())
    print(json.dumps(report, indent=2))


def _receive(hw, kin, workers, names):
    def positions():
        states, errors = hw.diagnostics()
        if errors:
            raise RuntimeError(f"No joint feedback: {errors}")
        return {name: state.position for name, state in states.items()}

    return stationary_capture(workers, names, positions, kin)


def collect(config, kin, role, args, board):
    names = [role]
    if args.reference_wrist:
        names.append(args.reference_wrist + "_wrist")
    folder = args.data / role
    folder.mkdir(parents=True, exist_ok=True)
    cameras = {name: config.cameras[name] for name in names}
    if args.rgb_only:
        print("RGB-only collection. No depth will be saved. Verification still requires all RGB-D streams.")
    with connected(config) as hw, closing(RealSenseWorkers(cameras, rgb_only=args.rgb_only)) as workers:
        print("Read-only calibration. Hand guiding is supported. Keep both arms still while capturing.")
        saved = 0
        while saved < args.count:
            if input(f"Pose {saved + 1}/{args.count}. Enter to capture, q to finish > ").strip().lower() == "q":
                break
            try:
                frames, q = _receive(hw, kin, workers, names)
            except CaptureMoved as exc:
                print(f"{exc}. No sample saved. Hold still and retry this pose.")
                continue
            data = {"joints": LAYOUT.join(q), "side": args.side}
            try:
                for name, frame in frames.items():
                    (xyz, _, _), _, rms = board_sample(board, frame.rgb, frame.k)
                    print(f"{name} detected {len(xyz)} corners, PnP RMS {rms:.2f} px")
                    data.update({f"{name}_{k}": v for k, v in vars(frame).items() if v is not None})
                    data[name + "_serial"] = cameras[name].serial
            except ValueError as exc:
                print(f"{name}: {exc}. No sample saved. Retry this pose.")
                continue
            file = folder / f"{time.time_ns()}.npz"
            np.savez_compressed(file, **data)
            print(file)
            saved += 1


def compare_wrist_estimate(transform, prior):
    """Report the difference from a rough commissioning estimate without using it as a calibration."""
    center = np.asarray(prior["estimated_rgb_center_in_link6_mm"], float)
    rotation = np.asarray(prior["rotation"], float)
    return {
        "center_delta_mm": float(np.linalg.norm(transform[:3, 3] * 1000 - center)),
        "rotation_delta_deg": float(np.degrees(angle_between(transform[:3, :3], rotation))),
    }


def solve_folder(config, kin, role, args, board):
    poses, observations, boards, known = [], [], [], []
    entry = config.cameras[role]
    folder = args.data / role
    files = sorted(folder.glob("*.npz"))
    if not files:
        raise ValueError(f"No saved frames under {folder}")
    diagnostics = {"role": role, "total": len(files), "used": [], "skipped": [], "passed": False}
    limit = args.trial_rms_px if args.trial else JOINT_RMS_LIMIT_PX
    diagnostics.update(trial=args.trial, max_joint_rms_px=limit)
    log = folder / ("solve-trial.json" if args.trial else "solve.json")
    ref = args.reference_wrist + "_wrist" if args.reference_wrist else None
    if args.station_board:
        station_board = np.asarray(json.loads(args.station_board.read_text()), float)
        if (
            station_board.shape != (4, 4)
            or not np.allclose(station_board[3], [0, 0, 0, 1])
            or not np.isfinite(station_board).all()
            or not np.allclose(station_board[:3, :3].T @ station_board[:3, :3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(station_board[:3, :3]), 1)
        ):
            raise ValueError("Expected a rigid station-from-board transform")
    for file in files:
        with np.load(file, allow_pickle=False) as frame:
            if str(frame[role + "_serial"]) != entry.serial or str(frame["side"]) != args.side:
                raise ValueError(f"Camera or side changed at {file}")
            q = LAYOUT.split(frame["joints"])
            k = frame[role + "_k"]
            if observations and not np.allclose(k, observations[0][2], atol=0.5, rtol=0):
                raise ValueError("Intrinsics changed during collection")
            if ref:
                c = config.cameras[ref]
                if (
                    c.transform is None
                    or c.K is None
                    or str(frame[ref + "_serial"]) != c.serial
                    or not np.allclose(frame[ref + "_k"], c.K, atol=0.5, rtol=0)
                ):
                    raise ValueError("Calibrate the reference wrist first")
            # Only skip invalid visual observations. Keep identity and intrinsics mismatches fatal.
            camera = role
            try:
                obs, optical_board, rms = board_sample(board, frame[role + "_rgb"], k)
                if ref:
                    camera = ref
                    raw = Frame(frame[ref + "_rgb"], None, frame[ref + "_k"], 0, 0, None)
                    corrected = rectify(raw, c)
                    _, ref_board, _ = board_sample(board, corrected.rgb, corrected.k)
            except ValueError as exc:
                diagnostics["skipped"].append({"file": file.name, "camera": camera, "reason": str(exc)})
                print(f"Skipped {file.name} ({camera}): {exc}", flush=True)
                continue
            diagnostics["used"].append({"file": file.name, "corners": len(obs[0]), "pnp_rms_px": rms})
            observations.append(obs)
            boards.append(optical_board)
            station_from_link = kin.fk_link6_station(args.side, q[args.side])
            poses.append(invert(station_from_link) if role == "head" else station_from_link)
            if ref:
                ref_q = q[args.reference_wrist]
                known.append(kin.fk_link6_station(args.reference_wrist, ref_q) @ wrist_transform(c, ref_q) @ ref_board)
            elif args.station_board:
                known.append(station_board)
    try:
        if not observations:
            raise ValueError(f"No usable board observations under {folder}")
        transform, report = solve(
            poses,
            observations,
            known or None,
            boards=boards,
            diagnostics=diagnostics,
            max_rms_px=limit,
            fixed_reference=ref is not None,
        )
        diagnostics["passed"] = True
        if args.trial:
            report.update(trial=True, max_joint_rms_px=limit, meets_default_rms=report["rms_px"] < JOINT_RMS_LIMIT_PX)
            diagnostics["meets_default_rms"] = report["meets_default_rms"]
    except ValueError as exc:
        diagnostics["error"] = str(exc)
        raise ValueError(f"{exc}. Calibration unchanged. See {log}") from exc
    finally:
        log.write_text(json.dumps(diagnostics, indent=2, allow_nan=False) + "\n")
        print(f"Used {len(observations)}/{len(files)} samples. Diagnostics: {log}", flush=True)
    if role != "head":
        prior = args.wrist_estimates or args.robot_config.parent / "wrist-optical-estimates.json"
        if args.wrist_estimates or prior.is_file():
            report["diagnostic_prior"] = compare_wrist_estimate(transform, json.loads(prior.read_text())[args.side])
    output = args.output or args.robot_config.parent / (entry.calibration_file or "piper.calibration.local.json")
    saved = json.loads(output.read_text()) if output.exists() else {}
    saved[role] = {
        "serial": entry.serial,
        "K": observations[0][2].tolist(),
        entry.transform_key: transform.tolist(),
        **report,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(".json.tmp")
    temp.write_text(json.dumps(saved, indent=2, allow_nan=False) + "\n")
    temp.replace(output)
    print(output, role, report)


def table_error_mm(frame, pose, optical_board, board, mask, table_z):
    """Use the exposed tabletop around the board, independent of the printed surface height."""
    y, x = np.mgrid[0 : frame.depth.shape[0] : 4, 0 : frame.depth.shape[1] : 4]
    z = frame.depth[y, x]
    valid = np.isfinite(z) & (z > 0) & ~mask[y, x]
    pixels = np.column_stack([x[valid], y[valid], np.ones(valid.sum())])
    optical = pixels @ np.linalg.inv(frame.k).T * z[valid, None]
    xy = apply(invert(optical_board), optical)[:, :2]
    lower = -board.square_m if board.kind == "chessboard" else 0.0
    upper = np.array([board.cols, board.rows]) * board.square_m
    distance = np.max(np.maximum(lower - xy, xy - upper), axis=1)
    ring = optical[(distance >= 0.025) & (distance <= 0.08)]
    if len(ring) < 20:
        raise ValueError("Show a clear band of tabletop around the board in the head camera")
    heights = apply(pose, ring)[:, 2]
    return float(np.median(abs(heights - table_z)) * 1000)


def save_verification(path, config, frames, positions, board, board_height_m):
    """Preserve the raw observations so changing a transform doesn't require another exposure."""
    data = {"joints": LAYOUT.join(positions), "board": json.dumps(vars(board)), "board_height_m": board_height_m}
    for role, frame in frames.items():
        data[role + "_serial"] = config.cameras[role].serial
        data.update({f"{role}_{key}": value for key, value in vars(frame).items() if value is not None})
    np.savez_compressed(path, **data)


def load_verification(path, config):
    frames = {}
    with np.load(path, allow_pickle=False) as data:
        for role in CAMERAS:
            if str(data[role + "_serial"]) != config.cameras[role].serial:
                raise ValueError(f"{role}: verification camera serial mismatch")
            frames[role] = Frame(**{key: data[f"{role}_{key}"] for key in Frame.__annotations__})
        board = Board(**json.loads(str(data["board"])))
        return frames, LAYOUT.split(data["joints"]), board, float(data["board_height_m"])


def verify_frames(config, kin, frames, positions, board, folder, board_height_m=0.0):
    """Compare independent metric depth, PnP and common world-space board corners."""
    folder.mkdir(parents=True, exist_ok=True)
    points, pnp_points, errors, pairs = {}, {}, {}, {}
    capsules = arm_capsules(kin, positions)
    for role, frame in frames.items():
        entry = config.cameras[role]
        if not np.allclose(entry.K, frame.k, atol=0.5, rtol=0):
            raise ValueError(f"{role}: intrinsics changed")
        try:
            # Detect once on the raw frame so competing solutions use identical corner IDs.
            ids, xyz, raw_uv = board.detect(frame.rgb)
            raw_depth = frame.depth
            frame = rectify(frame, entry)
            uv = raw_uv
            if entry.radial_k1:
                uv = cv2.undistortPoints(
                    raw_uv[:, None], frame.k, np.array([entry.radial_k1, 0.0, 0.0, 0.0, 0.0]), P=frame.k
                ).reshape(-1, 2)
            optical_board = pnp(xyz, uv, frame.k)
        except ValueError as exc:
            raise ValueError(f"{role}: {exc}") from exc
        pose = camera_pose(kin, entry, positions)
        optical = apply(optical_board, xyz)
        projected = project(optical_board, xyz, frame.k)
        overlay = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR)
        mask = robot_pixels(frame.depth, frame.k, pose, capsules)
        overlay[mask] = 0.55 * overlay[mask] + np.array([100, 60, 0])
        if role == "head":
            errors["table_mm"] = table_error_mm(frame, pose, optical_board, board, mask, config.geometry.table_z)
        measured = {}
        depth_errors = []
        for i, raw, pix, p, pred in zip(ids, raw_uv, uv, optical, projected, strict=True):
            x, y = np.rint(raw).astype(int)
            patch = raw_depth[max(0, y - 2) : y + 3, max(0, x - 2) : x + 3]
            valid = patch[np.isfinite(patch) & (patch > 0)]
            if not len(valid):
                continue
            z = float(np.median(valid))
            depth_errors.append(abs(z - p[2]))
            measured[int(i)] = apply(pose, np.linalg.solve(frame.k, [*pix, 1.0]) * z)
            cv2.circle(overlay, tuple(np.rint(pix).astype(int)), 4, (0, 255, 0), 1)
            cv2.drawMarker(overlay, tuple(np.rint(pred).astype(int)), (255, 80, 100), markerSize=4)
        if len(measured) < 4:
            raise ValueError(f"{role}: insufficient valid corner depths")
        points[role] = measured
        pnp_points[role] = {int(i): p for i, p in zip(ids, apply(pose, optical), strict=True)}
        world = np.array(list(measured.values()))
        errors[f"{role}_depth_mm"] = float(1000 * np.median(depth_errors))
        errors[f"{role}_plane_mm"] = float(
            1000 * np.median(abs(world[:, 2] - config.geometry.table_z - board_height_m))
        )
        for side, q in positions.items():
            local = apply(invert(pose), kin.fk_rua_pose(side, q)[:3, 3])
            if local[2] > 0.001:
                px = tuple(np.rint((frame.k @ local)[:2] / local[2]).astype(int))
                cv2.drawMarker(overlay, px, (0, 100, 255), markerSize=20, thickness=2)
        if not cv2.imwrite(str(folder / f"{role}.png"), overlay):
            raise OSError(f"Could not write {role} verification overlay")
    for a, b in combinations(points, 2):
        shared = points[a].keys() & points[b].keys()
        if len(shared) < 4:
            raise ValueError(f"{a}/{b}: show at least four common corners")
        delta = np.array([points[a][i] - points[b][i] for i in shared]) * 1000
        rgb_delta = np.array([pnp_points[a][i] - pnp_points[b][i] for i in shared]) * 1000
        errors[f"{a}_{b}_mm"] = float(np.median(np.linalg.norm(delta, axis=1)))
        pairs[f"{a}_minus_{b}"] = {
            "common_corners": len(shared),
            "median_world_xyz_mm": np.median(delta, axis=0).tolist(),
            "pnp_only_mm": float(np.median(np.linalg.norm(rgb_delta, axis=1))),
        }
    report = {"passed": all(value < 5 for value in errors.values()), "median_errors": errors, "pairs": pairs}
    (folder / "verify.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def measure_envelope(args):
    raw = yaml.safe_load(args.robot_config.read_text())
    geom = raw["geometry"]
    geom["wrist_boxes"] = {name: (np.asarray(getattr(args, name)) / 1000).tolist() for name in LAYOUT.arms}
    geom["obstacles"] = (np.asarray(args.obstacle) / 1000).tolist()
    GeometryConfig(**geom)
    path = args.output or args.robot_config
    temp = path.with_suffix(".yaml.tmp")
    temp.write_text(yaml.safe_dump(raw, sort_keys=False))
    try:
        from .__main__ import workspace_check

        report = workspace_check(load_config(temp))
        print(json.dumps(report, indent=2))
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "command",
        choices=(
            "check-camera",
            "collect-wrist",
            "solve-wrist",
            "collect-head",
            "solve-head",
            "verify",
            "measure-envelope",
        ),
    )
    parser.add_argument("--camera", choices=CAMERAS, help="Camera role for check-camera")
    parser.add_argument(
        "--restart", action="store_true", help="Restart only the specified idle D435 before check-camera"
    )
    parser.add_argument("--rgb-only", action="store_true", help="Use color only for collection or check-camera")
    parser.add_argument("--robot-config", type=Path, default=CONFIG_DIR / "piper.local.yaml")
    parser.add_argument("--data", type=Path, default=Path("runs/piper-calibration"))
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--trial-rms-px", type=float, help="Solve with a trial joint RMS limit and save only to DATA/trial.json"
    )
    parser.add_argument("--trial", action="store_true", help="Verify using DATA/trial.json where available")
    parser.add_argument("--replay", type=Path, help="Verify a saved RGB-D and joint snapshot offline")
    parser.add_argument("--side", choices=LAYOUT.arms, default="left")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--reference-wrist", choices=LAYOUT.arms)
    mode.add_argument("--station-board", type=Path, help="Known station-from-board 4x4 JSON matrix")
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--board", choices=("charuco", "chessboard"), default="charuco")
    parser.add_argument("--cols", type=int, default=7)
    parser.add_argument("--rows", type=int, default=5)
    parser.add_argument("--square-m", type=float, default=0.025)
    parser.add_argument("--marker-m", type=float, default=0.018)
    parser.add_argument("--board-height-m", type=float, default=0.0)
    parser.add_argument("--wrist-estimates", type=Path, help="Optional diagnostic wrist-optical-estimates.json")
    for key in ("left", "right", "obstacle"):
        parser.add_argument("--" + key, nargs=6, type=float, action="append" if key == "obstacle" else "store")
    args = parser.parse_args(argv)
    if args.replay and args.command != "verify":
        parser.error("--replay is only available with verify")
    if args.trial and args.command != "verify":
        parser.error("--trial is for verify. Use --trial-rms-px for a trial solve")
    if args.trial_rms_px is not None:
        if not args.command.startswith("solve") or not 0 < args.trial_rms_px < np.inf:
            parser.error("--trial-rms-px requires a solve command and a finite positive limit")
        if args.output:
            parser.error("Trial solves always write DATA/trial.json. Omit --output")
        args.trial = True
        args.output = args.data / "trial.json"
    if args.command != "check-camera" and (args.camera or args.restart):
        parser.error("--camera and --restart are only available with check-camera")
    if args.rgb_only and args.command not in ("check-camera", "collect-wrist", "collect-head"):
        parser.error("--rgb-only is only for collection and check-camera. Verification requires RGB-D")
    if args.command == "measure-envelope":
        if not (args.left and args.right and args.obstacle):
            parser.error("Supply --left, --right and one or more --obstacle boxes in mm")
        measure_envelope(args)
        return 0
    if (args.reference_wrist or args.station_board) and not args.command.endswith("head"):
        parser.error("Reference options apply to head calibration only")
    if args.trial:
        trial = args.data / "trial.json"
        if args.command == "verify" and not trial.is_file():
            parser.error(f"No trial calibration at {trial}")
        override = trial if trial.is_file() and (args.reference_wrist or args.command == "verify") else None
        config = load_config(args.robot_config, calibration_override=override)
        print(f"Trial calibration only: {trial}. Site calibration unchanged.")
    else:
        config = load_config(args.robot_config)
    if args.command == "check-camera":
        if config.backend != "socketcan" or args.camera not in config.cameras:
            parser.error("check-camera requires a physical site and a configured --camera role")
        try:
            check_camera(config.cameras[args.camera], restart=args.restart, rgb_only=args.rgb_only)
        except (RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
            parser.exit(1, f"Camera check failed: {exc}\n")
        return 0
    kin = Kinematics(config)
    board = Board(args.cols, args.rows, args.square_m, args.marker_m, args.board)
    role = args.side + "_wrist" if args.command.endswith("wrist") else "head"
    if args.command.startswith("solve"):
        try:
            solve_folder(config, kin, role, args, board)
        except ValueError as exc:
            parser.exit(1, f"Calibration failed: {exc}\n")
    elif args.command.startswith("collect"):
        try:
            collect(config, kin, role, args, board)
        except CameraError as exc:
            hint = "" if args.rgb_only else " If only depth fails, retry collection with --rgb-only."
            parser.exit(1, f"{exc}\nTest the affected camera with check-camera --camera {exc.role}.{hint}\n")
    else:
        if blockers := config.calibration_blockers():
            parser.error(", ".join(blockers))
        folder = args.data / ("verify-trial" if args.trial else "verify")
        if args.replay:
            frames, positions, board, height = load_verification(args.replay, config)
            folder = folder / "replay" / args.replay.stem
        else:
            with connected(config) as hw, closing(RealSenseWorkers(config.cameras)) as workers:
                frames, positions = _receive(hw, kin, workers, CAMERAS)
            height = args.board_height_m
            folder.mkdir(parents=True, exist_ok=True)
            snapshot = folder / f"{time.time_ns()}.npz"
            save_verification(snapshot, config, frames, positions, board, height)
            print(f"Verification snapshot: {snapshot}")
        try:
            report = verify_frames(config, kin, frames, positions, board, folder, height)
        except ValueError as exc:
            parser.exit(1, f"Verification failed: {exc}\n")
        print(json.dumps(report, indent=2))
        return int(not report["passed"])
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (CameraError, BlockingIOError) as exc:
        raise SystemExit(str(exc)) from None
