"""Offline joint fit for the piper green tabletop station, using saved RGB-D observations only."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from ...geometry import apply, homogeneous, rot_z
from .calibration import Board, load_verification, mean_pose, pack, pnp, unpack, verify_frames
from .config import CAMERAS, CONFIG_DIR, load_config
from .layout import LAYOUT
from .motion.kinematics import Kinematics

HEAD, LEFT, RIGHT = CAMERAS
SHARED = "shared"
GROUPS = (*CAMERAS, SHARED)
FLAT = (HEAD, SHARED)


@dataclass
class View:
    file: Path
    group: str
    role: str
    link: np.ndarray
    k: np.ndarray
    xyz: np.ndarray
    uv: np.ndarray
    z: np.ndarray
    table_pixels: np.ndarray
    table_depth: np.ndarray
    optical_board: np.ndarray
    wrist_angles: tuple = (0.0, 0.0)


def load_priors(folder):
    head = json.loads((folder / "head-estimate.json").read_text())
    wrists = json.loads((folder / "wrist-optical-estimates.json").read_text())
    result = {HEAD: homogeneous(np.array(head["rotation"]), np.array(head["origin_mm"]) / 1000)}
    for side in LAYOUT.arms:
        row = wrists[side]
        result[side + "_wrist"] = homogeneous(
            np.array(row["rotation"]), np.array(row["estimated_rgb_center_in_link6_mm"]) / 1000
        )
    return result


def table_samples(rgb, depth, k, pose, table_z):
    """Select green surface pixels near the nominal table and reject plane outliers."""
    red, green, blue = rgb.astype(np.int16).transpose(2, 0, 1)
    y, x = np.nonzero((green - red > 24) & (green - blue > -22) & np.isfinite(depth) & (depth > 0))
    uv = np.column_stack([x[::10], y[::10]])
    z = depth[y[::10], x[::10]]
    if len(z) < 80:
        return uv[:0], z[:0]
    points = rays(uv, k, 0) * z[:, None]
    keep = np.abs(apply(pose, points)[:, 2] - table_z) < 0.08
    for _ in range(6):
        if keep.sum() < 80:
            return uv[:0], z[:0]
        pts = points[keep]
        normal = np.linalg.eigh(np.cov(pts.T))[1][:, 0]
        keep = np.abs((points - pts.mean(axis=0)) @ normal) < 0.009
    stride = max(1, int(keep.sum()) // 300)
    return uv[keep][::stride], z[keep][::stride]


def rays(uv, k, k1):
    xy = cv2.undistortPoints(np.asarray(uv, float)[:, None], k, np.array([k1, 0.0, 0.0, 0.0, 0.0]))
    return np.column_stack([xy.reshape(-1, 2), np.ones(len(uv))])


def read_views(config, kin, priors, root, snapshots, board, height):
    views = []
    for group in GROUPS:
        files = snapshots if group == SHARED else sorted((root / group).glob("*.npz"))
        if not files:
            raise ValueError(f"No samples for {group}")
        for file in files:
            with np.load(file, allow_pickle=False) as data:
                if group == SHARED:
                    if Board(**json.loads(str(data["board"]))) != board or not np.isclose(
                        data["board_height_m"], height
                    ):
                        raise ValueError(f"Board geometry changed at {file}")
                    roles = CAMERAS
                elif group == HEAD:
                    roles = (HEAD, LEFT)
                else:
                    roles = (group,)
                q = LAYOUT.split(data["joints"])
                for role in roles:
                    entry = config.cameras[role]
                    if str(data[role + "_serial"]) != entry.serial:
                        raise ValueError(f"{file}: {role} serial mismatch")
                    k = data[role + "_k"]
                    if not np.allclose(k, entry.K, atol=0.5, rtol=0):
                        raise ValueError(f"{file}: {role} intrinsics changed")
                    rgb, depth = data[role + "_rgb"], data[role + "_depth"]
                    _, xyz, uv = board.detect(rgb)
                    optical_board = pnp(xyz, uv, k)
                    z = []
                    for x, y in np.rint(uv).astype(int):
                        patch = depth[max(0, y - 2) : y + 3, max(0, x - 2) : x + 3]
                        good = patch[np.isfinite(patch) & (patch > 0)]
                        z.append(np.median(good) if good.size else np.nan)
                    if np.isfinite(z).sum() < 4:
                        raise ValueError(f"{file}: {role} lacks valid corner depths")
                    link = np.eye(4)
                    angles = (0.0, 0.0)
                    if role != HEAD:
                        side = role.removesuffix("_wrist")
                        link = kin.fk_link6_station(side, q[side])
                        angles = q[side][4:6]
                    table_uv, table_z = table_samples(
                        rgb, depth, k, link @ priors[role], config.geometry.workspace_z_min_m
                    )
                    views.append(
                        View(file, group, role, link, k, xyz, uv, np.array(z), table_uv, table_z, optical_board, angles)
                    )
    return views


def lens_fit(views, role):
    """Estimate effective focal scale and first radial term on aligned color pixels."""
    samples = [v for v in views if v.role == role and (role == HEAD or v.group != SHARED)]
    counts = Counter(v.group for v in samples)

    def residual(params):
        scale, k1 = params
        # Give the two head board placements equal influence despite repeated captures.
        result = [np.array([(scale - 1) * 500, k1 * 100])]
        for v in samples:
            k = v.k.copy()
            k[:2, :2] *= scale
            uv = (rays(v.uv, k, k1) @ k.T)[:, :2].copy()
            predicted = apply(pnp(v.xyz, uv, k), v.xyz)[:, 2]
            valid = np.isfinite(v.z)
            weight = np.sqrt(len(samples) / (len(counts) * counts[v.group])) if role == HEAD else 1.0
            result.append((predicted[valid] - v.z[valid]) * 1000 * weight)
        return np.concatenate(result)

    fit = least_squares(residual, [1.0, 0.0], bounds=([0.95, -0.2], [1.05, 0.2]), loss="soft_l1", f_scale=2)
    if not fit.success or fit.active_mask.any():
        raise ValueError(f"{role}: lens fit failed or reached parameter bounds")
    return fit.x


def flat_board(yaw, xy, z):
    return homogeneous(rot_z(yaw) @ np.diag([1.0, -1.0, -1.0]), [*xy, z])


def transform_batch(poses, xyz):
    return np.einsum("nij,nj->ni", poses[:, :3, :3], xyz) + poses[:, :3, 3]


def joint_fit(views, priors, lens, board, table_z, height, *, fit_tilt=False):
    """Fit link6-to-camera and station-to-head transforms plus one board pose per placement."""
    center = np.array([board.cols, board.rows, 0]) * board.square_m / 2
    initial = [np.zeros(6 * len(CAMERAS))]
    for group in GROUPS:
        estimate = mean_pose([v.link @ priors[v.role] @ v.optical_board for v in views if v.group == group])
        xyz = apply(estimate, center)
        if group in FLAT:
            initial.append(np.r_[np.arctan2(estimate[1, 0], estimate[0, 0]), xyz[:2]])
        else:
            initial.append(np.r_[pack(estimate)[:3], xyz])

    def decode(params):
        cameras = {r: priors[r] @ unpack(delta) for r, delta in zip(CAMERAS, params[:18].reshape(-1, 6), strict=True)}
        boards = []
        i = 18
        for group in GROUPS:
            if group in FLAT:
                boards.append(flat_board(params[i], params[i + 1 : i + 3], table_z + height))
                i += 3
            else:
                boards.append(unpack(params[i : i + 6]))
                i += 6
        return cameras, np.array(boards)

    base_params = np.concatenate(initial)
    initial = np.r_[base_params, np.zeros(8)] if fit_tilt else base_params
    angles = np.asarray([v.wrist_angles for v in views])
    links = np.array([v.link for v in views])
    camera_index = np.array([CAMERAS.index(v.role) for v in views])
    board_index = np.array([GROUPS.index(v.group) for v in views])
    optical, local, indices, weights = [], [], [], []
    planes, centers, normals, plane_weights = [], [], [], []
    # Emphasize the simultaneous tabletop views. The other sets constrain hand-eye
    # rotation, but have larger lever arms and repeated views of a single placement.
    influence = {SHARED: 1.0, HEAD: 0.25, LEFT: 0.1, RIGHT: 0.1}
    for i, v in enumerate(views):
        scale, k1 = lens[v.role]
        k = v.k.copy()
        k[:2, :2] *= scale
        valid = np.isfinite(v.z)
        optical.extend(rays(v.uv[valid], k, k1) * v.z[valid, None])
        local.extend(v.xyz[valid] - center)
        indices.extend([i] * valid.sum())
        weights.extend([influence[v.group] / np.sqrt(valid.sum())] * valid.sum())
        if len(v.table_depth) >= 80:
            points = rays(v.table_pixels, k, k1) * v.table_depth[:, None]
            centroid = points.mean(axis=0)
            normal = np.linalg.eigh(np.cov(points.T))[1][:, 0]
            centers.append(centroid)
            normals.append(normal if normal @ centroid > 0 else -normal)
            planes.append(i)
            plane_weights.append(0.3 * influence[v.group])
    if {views[i].role for i in planes} != set(CAMERAS):
        raise ValueError("Need green tabletop depth from all three cameras")
    optical, local, indices, weights = map(np.array, (optical, local, indices, weights))
    centers, normals, plane_weights = map(np.array, (centers, normals, plane_weights))
    # Soft installation priors, with more freedom for the head camera position.
    sigmas = np.array([[0.02] * 3 + [0.008] * 3, [0.02] * 3 + [0.001] * 3, [0.02] * 3 + [0.001] * 3])

    def residual(params):
        cameras, boards = decode(params)
        poses = links @ np.array(list(cameras.values()))[camera_index]
        if fit_tilt:
            # Per wrist, two small optical rotations linear in the two measured angles.
            # FK and the motion controller always use the original joint measurements.
            for index, slopes in enumerate(params[-8:].reshape(2, 2, 2), 1):
                mask = camera_index == index
                tilt_xy = angles[mask] @ slopes
                rotation = Rotation.from_rotvec(np.column_stack([tilt_xy, np.zeros(len(tilt_xy))])).as_matrix()
                poses[mask, :3, :3] = poses[mask, :3, :3] @ rotation
        predicted = transform_batch(poses[indices], optical)
        target = transform_batch(boards[board_index[indices]], local)
        z = transform_batch(poses[planes], centers)[:, 2] - table_z
        tilt = np.einsum("nij,nj->ni", poses[planes, :3, :3], normals)[:, :2]
        return np.concatenate(
            [
                ((predicted - target) * 1000 * weights[:, None]).ravel(),
                1000 * z * plane_weights,
                (150 * tilt * plane_weights[:, None]).ravel(),
                0.75 * params[:18] / sigmas.ravel(),
                params[len(base_params) :] / 0.01,
            ]
        )

    fit = least_squares(residual, initial, loss="soft_l1", f_scale=2.0, ftol=1e-7)
    if not fit.success:
        raise ValueError(f"Joint optimization failed: {fit.message}")
    models = {}
    if fit_tilt:
        for role, slopes in zip((LEFT, RIGHT), fit.x[-8:].reshape(2, 2, 2), strict=True):
            sample = angles[camera_index == CAMERAS.index(role)]
            models[role] = {"slopes": slopes.tolist(), "range_rad": [sample.min(0).tolist(), sample.max(0).tolist()]}
    return decode(fit.x)[0], models


def candidate(config, views, priors, board, height, *, fit_tilt=True):
    lens = {role: lens_fit(views, role) for role in CAMERAS}
    transforms, models = joint_fit(
        views, priors, lens, board, config.geometry.workspace_z_min_m, height, fit_tilt=fit_tilt
    )
    return {
        role: {
            "trial": True,
            "serial": entry.serial,
            "K": entry.K,
            "focal_scale": float(lens[role][0]),
            "radial_k1": float(lens[role][1]),
            "wrist_tilt": models.get(role),
            entry.transform_key: transforms[role].tolist(),
        }
        for role, entry in config.cameras.items()
    }


def write_json(path, data):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--robot-config", type=Path, default=CONFIG_DIR / "piper.local.yaml")
    parser.add_argument("--priors", type=Path, required=True, help="PEAR commissioning directory")
    parser.add_argument("--board-height-m", type=float, required=True)
    parser.add_argument(
        "--snapshots", nargs="+", required=True, type=Path, help="Simultaneous snapshots of one fixed board"
    )
    parser.add_argument("--holdout", type=Path, nargs="*", default=[])
    parser.add_argument("--rigid", action="store_true", help="Fit constant transforms without wrist tilt correction")
    args = parser.parse_args(argv)
    root = args.data
    snapshots = [s.resolve() for s in args.snapshots]
    if (
        len(set(snapshots)) != len(snapshots)
        or len(snapshots) < 3
        or any(f.resolve() in snapshots for f in args.holdout)
    ):
        parser.error("Supply at least three distinct snapshots and keep holdouts separate")
    config = load_config(args.robot_config, calibration_override=root / "trial.json")
    kin = Kinematics(config)
    board = Board()
    priors = load_priors(args.priors)
    views = read_views(config, kin, priors, root, snapshots, board, args.board_height_m)
    out = root / ("joint-rigid" if args.rigid else "joint")
    out.mkdir(exist_ok=True)

    def evaluate(solution, file, split):
        entries = {
            r: replace(config.cameras[r], **{k: v for k, v in values.items() if k != "trial"})
            for r, values in solution.items()
        }
        site = replace(config, cameras=entries)
        frames, q, b, _ = load_verification(file, site)
        # An older replay can contain an assumed board thickness. Use the supplied measurement.
        return verify_frames(site, kin, frames, q, b, out / split / file.stem, args.board_height_m)

    solution = candidate(config, views, priors, board, args.board_height_m, fit_tilt=not args.rigid)
    results = {"board_height_m": args.board_height_m, "fit": {}, "leave_one_out": {}, "holdout": {}}
    for file in snapshots:
        results["fit"][file.name] = evaluate(solution, file, "fit")
        other = [v for v in views if v.file != file]
        cv = candidate(config, other, priors, board, args.board_height_m, fit_tilt=not args.rigid)
        results["leave_one_out"][file.name] = evaluate(cv, file, "leave_one_out")
    for file in args.holdout:
        results["holdout"][file.name] = evaluate(solution, file, "holdout")
    write_json(out / "trial.json", solution)
    write_json(out / "report.json", results)
    for split in ("fit", "leave_one_out", "holdout"):
        for name, report in results[split].items():
            print(split, name, report["passed"], {k: round(v, 2) for k, v in report["median_errors"].items()})
    print("Trial only. Site calibration unchanged.", out / "trial.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
