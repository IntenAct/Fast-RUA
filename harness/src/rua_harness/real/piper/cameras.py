"""Synchronized, rectified RGB-D frames in the native and model pixel grids."""

from __future__ import annotations

import multiprocessing as mp
import signal
import time
import traceback
from contextlib import suppress
from dataclasses import dataclass, replace
from functools import lru_cache

import cv2
import numpy as np

from ...geometry import apply, homogeneous, invert, rot_z
from ...vision.cameras import Camera
from ...vision.rgbd import DepthView
from .capsules import Capsule, capsule_hit, capsule_window, pixel_rays
from .layout import LAYOUT
from .motion.collision import LINK_BOXES


@dataclass
class Frame:
    rgb: np.ndarray
    depth: np.ndarray | None
    k: np.ndarray
    number: int
    timestamp_ms: float
    scale: float | None


@dataclass
class Preview:
    """RGB-only access when the local file does not yet have extrinsics."""

    image: np.ndarray


class CameraError(RuntimeError):
    """An identified camera could not produce a usable frame."""

    def __init__(self, role, message):
        self.role = role
        super().__init__(f"{role}: {message}")


def _next_frames(pipeline, rgb_only, previous=None):
    """A new RGB frame alone does not imply a new depth exposure."""
    deadline = time.monotonic() + 3
    while (remaining := deadline - time.monotonic()) > 0:
        ready, frames = pipeline.try_wait_for_frames(max(1, int(remaining * 1000)))
        if not ready:
            break
        color = frames.get_color_frame()
        if not color or (previous and color.get_frame_number() <= previous[0]):
            continue
        if rgb_only:
            return frames, (color.get_frame_number(), None)
        depth = frames.get_depth_frame()
        if depth and (not previous or depth.get_frame_number() > previous[1]):
            return frames, (color.get_frame_number(), depth.get_frame_number())
    stream = "RGB" if rgb_only else "RGB-D pair"
    raise TimeoutError(f"no fresh {stream} within 3000 ms")


def _worker(pipe, camera, rgb_only=False):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    pipeline = None
    phase = "startup"
    try:
        import pyrealsense2 as rs

        cfg = rs.config()
        cfg.enable_device(camera.serial)
        cfg.enable_stream(rs.stream.color, camera.width, camera.height, rs.format.rgb8, camera.fps)
        if not rgb_only:
            cfg.enable_stream(rs.stream.depth, camera.width, camera.height, rs.format.z16, camera.fps)
        pipeline = rs.pipeline()
        profile = pipeline.start(cfg)
        device = profile.get_device()
        scale = None if rgb_only else device.first_depth_sensor().get_depth_scale()
        color = device.first_color_sensor()
        if camera.exposure is not None:
            color.set_option(rs.option.enable_auto_exposure, 0)
            color.set_option(rs.option.exposure, camera.exposure)
            if camera.gain is not None:
                color.set_option(rs.option.gain, camera.gain)
        elif color.supports(rs.option.enable_auto_exposure):
            color.set_option(rs.option.enable_auto_exposure, 1)
        intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        k = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]], float)
        maps = None
        if np.any(intr.coeffs):
            if intr.model not in (rs.distortion.brown_conrady, rs.distortion.modified_brown_conrady):
                raise RuntimeError(f"Unsupported nonzero color distortion {intr.model}")
            maps = cv2.initUndistortRectifyMap(
                k, np.asarray(intr.coeffs), None, k, (intr.width, intr.height), cv2.CV_32FC1
            )
        align = None if rgb_only else rs.align(rs.stream.color)
        previous = None
        for i in range(15):
            phase = f"warm-up ({i}/15 frames)"
            _, previous = _next_frames(pipeline, rgb_only, previous)
        pipe.send("ready")
        phase = "capture"
        while pipe.recv() == "capture":
            # Discard the queued frameset, then require both sensors to advance.
            _, previous = _next_frames(pipeline, rgb_only, previous)
            frames, previous = _next_frames(pipeline, rgb_only, previous)
            depth = None
            if align is not None:
                frames = align.process(frames)
                z = frames.get_depth_frame()
                if not z:
                    raise RuntimeError("Missing aligned depth")
                depth = np.asanyarray(z.get_data()).astype(np.float32) * scale
                depth[depth <= 0] = np.nan
            color = frames.get_color_frame()
            rgb = np.asanyarray(color.get_data()).copy()
            if maps is not None:
                rgb = cv2.remap(rgb, *maps, cv2.INTER_LINEAR)
                if depth is not None:
                    depth = cv2.remap(depth, *maps, cv2.INTER_NEAREST, borderValue=float("nan"))
            pipe.send(Frame(rgb, depth, k, color.get_frame_number(), color.get_timestamp(), scale))
    except (EOFError, ConnectionError):
        # The parent can close this pipe while aborting another camera's startup.
        pass
    except Exception as exc:
        message = f"{phase}: {exc}" if isinstance(exc, (TimeoutError, RuntimeError)) else traceback.format_exc()
        if phase == "startup" and "No device connected" in message:
            message += (
                ". Check the configured camera serial and USB cable, then retry check-camera --camera " + camera.role
            )
        # The parent may have gone away between the SDK error and our reply.
        with suppress(ConnectionError, EOFError):
            pipe.send(message)
    finally:
        if pipeline is not None:
            try:
                pipeline.stop()
            except RuntimeError:
                pass
        pipe.close()


class RealSenseWorkers:
    def __init__(self, cameras, *, rgb_only=False):
        self.workers, self.last = {}, {}
        ctx = mp.get_context("spawn")  # never fork a process holding SDK threads or CAN locks
        try:
            for role, camera in cameras.items():
                parent, child = ctx.Pipe()
                proc = ctx.Process(target=_worker, args=(child, camera, rgb_only), name=f"piper-{role}", daemon=True)
                proc.start()
                child.close()
                self.workers[role] = (proc, parent)
            for name in self.workers:
                self._receive(name, 15, starting=True)
        except BaseException:
            self.close()
            raise

    def _receive(self, name, timeout, starting=False):
        proc, pipe = self.workers[name]
        try:
            if not pipe.poll(timeout):
                raise CameraError(name, f"worker did not respond, exit={proc.exitcode}")
            value = pipe.recv()
        except (EOFError, ConnectionError) as exc:
            raise CameraError(name, f"worker stopped, exit={proc.exitcode}") from exc
        if starting and value == "ready":
            return
        if not isinstance(value, Frame):
            raise CameraError(name, value)
        if value.number <= self.last.get(name, -1):
            raise CameraError(name, f"repeated frame {value.number}")
        self.last[name] = value.number
        return value

    def capture(self, names):
        for name in names:
            try:
                self.workers[name][1].send("capture")
            except ConnectionError as exc:
                raise CameraError(name, "capture worker disconnected") from exc
        return {name: self._receive(name, 8) for name in names}

    def close(self):
        for _, pipe in self.workers.values():
            pipe.close()
        for proc, _ in self.workers.values():
            proc.join(2)
            if proc.is_alive():
                proc.terminate()
                proc.join(2)
            if proc.is_alive():
                proc.kill()
                proc.join()
        self.workers.clear()


def _resized_k(k, sx, sy):
    return np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]]) @ k


def resize_rgbd(rgb, depth, mask, k, size=(320, 240)):
    """Scale pinhole pixels about their centers. Keep depth and mask on the same source pixel."""
    h, w = depth.shape
    if rgb.shape != (h, w, 3) or mask.shape != (h, w):
        raise ValueError("RGB, depth and robot mask must share a pixel grid")
    width, height = size
    sx, sy = width / w, height / h
    # OpenCV's legacy INTER_NEAREST picks the top left of a 2x2 block.
    # Index the inverse pixel-center transform instead, also for odd crops.
    src = np.ix_(((np.arange(height) + 0.5) / sy).astype(int), ((np.arange(width) + 0.5) / sx).astype(int))
    z = depth[src].astype(np.float32)
    z[~np.isfinite(z) | (z <= 0)] = np.nan
    image = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA if max(sx, sy) <= 1 else cv2.INTER_LINEAR)
    return image, z, mask[src].astype(bool), _resized_k(k, sx, sy)


@lru_cache(maxsize=6)
def _lens_maps(width, height, intrinsics, k1):
    k = np.reshape(intrinsics, (3, 3))
    return cv2.initUndistortRectifyMap(k, np.array([k1, 0.0, 0.0, 0.0, 0.0]), None, k, (width, height), cv2.CV_32FC1)


def rectify(frame, entry):
    """Apply the residual lens calibration after SDK alignment, before rotation or resizing."""
    if entry.focal_scale == 1 and entry.radial_k1 == 0:
        return frame
    k = np.array(frame.k, float)
    k[:2, :2] *= entry.focal_scale
    if not entry.radial_k1:
        return replace(frame, k=k)
    h, w = frame.rgb.shape[:2]
    maps = _lens_maps(w, h, tuple(k.ravel()), entry.radial_k1)
    rgb = cv2.remap(frame.rgb, *maps, cv2.INTER_LINEAR)
    depth = None if frame.depth is None else cv2.remap(frame.depth, *maps, cv2.INTER_NEAREST, borderValue=float("nan"))
    return replace(frame, k=k, rgb=rgb, depth=depth)


def _oriented_geometry(k, entry, world_from_optical):
    k, pose = np.array(k, float), world_from_optical.copy()
    w, h = entry.width, entry.height
    for _ in range(entry.rotate_deg // 90):
        k = np.array([[k[1, 1], 0, h - 1 - k[1, 2]], [0, k[0, 0], k[0, 2]], [0, 0, 1]])
        pose[:3, :3] = pose[:3, :3] @ rot_z(-np.pi / 2)
        w, h = h, w
    if entry.crop:
        x, y, w, h = entry.crop
        k[:2, 2] -= (x, y)
    return k, pose, w, h


def oriented(frame, entry, world_from_optical):
    """Apply clockwise quarter turns and a post-rotation crop to both images and rays."""
    k, pose, w, h = _oriented_geometry(frame.k, entry, world_from_optical)
    turns = -(entry.rotate_deg // 90)
    rgb = np.rot90(frame.rgb, turns)
    depth = None if frame.depth is None else np.rot90(frame.depth, turns)
    if entry.crop:
        x, y = entry.crop[:2]
        rgb = rgb[y : y + h, x : x + w]
        if depth is not None:
            depth = depth[y : y + h, x : x + w]
    return rgb, depth, k, pose


def wrist_transform(entry, q):
    """Apply only the fitted optical tilt, bounded to the observed J5/J6 range."""
    transform = np.array(entry.transform, float)
    if entry.wrist_tilt is not None:
        model = entry.wrist_tilt
        joints = np.clip(q[4:6], *model["range_rad"])
        tilt = joints @ np.asarray(model["slopes"])
        transform[:3, :3] = transform[:3, :3] @ cv2.Rodrigues(np.r_[tilt, 0.0])[0]
    return transform


def camera_pose(kin, entry, positions):
    transform = np.asarray(entry.transform, float)
    if entry.role != "head":
        side = entry.role.split("_")[0]
        transform = kin.fk_link6_station(side, positions[side]) @ wrist_transform(entry, positions[side])
    return kin.frames.camera_station_to_world(transform)


def arm_capsules(kin, positions):
    """Visual centerlines in world coordinates. Use actual pad spacing, not the full swept box."""
    geometry = kin.robot_config.geometry
    capsules = {}
    for side, q in positions.items():
        group = capsules[side] = []
        flange = kin.fk_link6_station(side, q)
        base = kin._base(side)

        def add(t, a, b, radius, group=group):
            a, b = apply(kin.frames.world_from_station @ t, np.array([a, b]))
            group.append(dict(a=a, b=b, radius_m=float(radius)))

        for _, link, lower, upper in LINK_BOXES:
            t = np.eye(4) if link == 0 else kin.data.oMi[link].homogeneous.copy()
            t[:3, 3] += base
            a = (np.asarray(lower) + upper) * 0.0005
            extent = (np.asarray(upper) - lower) * 0.0005
            dim = int(np.argmax(extent))
            radius = np.median(extent)
            b = a.copy()
            a[dim] -= extent[dim] - radius
            b[dim] += extent[dim] - radius
            add(t, a, b, radius)
        mount = flange @ homogeneous(rot_z(geometry.flange_roll_offset_rad), np.zeros(3))
        add(mount, [-0.005, -0.05, 0.037], [-0.005, 0.05, 0.037], 0.033)
        half = np.clip(q[6], 0, 1) * kin.robot_config.arms[side].gripper_max_m / 2
        for y in (-half - 0.008, half + 0.008):
            add(mount, [0, y, 0.069], [0, y, geometry.tcp_z_offset_m - 0.009], 0.010)
    return capsules


class CaptureMoved(RuntimeError):
    """The arm poses bracketing a capture were inconsistent."""


def stationary_capture(workers, names, read, kin):
    """Bracket new exposures by measured poses. Reject frames acquired during motion."""
    for _ in range(2):
        a = read()
        frames = workers.capture(names)
        b = read()
        if all(
            max(abs(np.subtract(a[s][:6], b[s][:6]))) <= 0.003
            and np.linalg.norm(kin.fk_rua_pose(s, a[s])[:3, 3] - kin.fk_rua_pose(s, b[s])[:3, 3]) <= 0.0005
            for s in LAYOUT.arms
        ):
            return frames, b
    raise CaptureMoved("Arms changed pose during camera capture")


class CalibratedCameras:
    def __init__(self, config, kin, control):
        self.config, self.kin, self.control = config, kin, control
        self.workers = RealSenseWorkers(config.cameras)

    def check_intrinsics(self):
        for name, frame in self.workers.capture(self.config.cameras).items():
            check_intrinsics(name, frame, self.config.cameras[name])

    def _positions(self):
        states, _ = self.control.snapshot()
        return {k: state.position for k, state in states.items()}

    def capture(self, names, step):
        frames, q = stationary_capture(self.workers, names, self._positions, self.kin)
        return calibrated_views(self.config, self.kin, frames, q, step)

    def close(self):
        self.workers.close()


def check_intrinsics(name, frame, entry):
    if not np.allclose(frame.k, entry.K, atol=0.5, rtol=0):
        raise RuntimeError(f"{name}: color intrinsics differ from calibration")


def calibrated_views(config, kin, frames, q, step):
    """Build identical model views for live capture and recorded RGB-D frames."""
    caps = arm_capsules(kin, q)
    views = {}
    for name, frame in frames.items():
        entry = config.cameras[name]
        if entry.K is None or entry.transform is None:
            rgb, _, _, _ = oriented(frame, entry, np.eye(4))
            views[name] = Preview(cv2.resize(rgb, (320, 240), interpolation=cv2.INTER_AREA))
            continue
        check_intrinsics(name, frame, entry)
        rgb, depth, k, pose = oriented(rectify(frame, entry), entry, camera_pose(kin, entry, q))
        mask = robot_pixels(depth, k, pose, caps)
        rgb, depth, mask, k = resize_rgbd(rgb, depth, mask, k)
        views[name] = DepthView(
            name,
            rgb,
            depth,
            Camera.from_cv(name, k, pose, 320, 240),
            mask,
            step=step,
            frame_id=f"{name}-{frame.number}",
        )
    return views


def _arm_surface(k, pose, capsules, rays, width, height, rgb=None):
    """Closest arm surface along each pixel ray, expressed as optical depth in metres."""
    inverse = invert(pose)
    surface = np.full(len(rays), np.inf)
    for group in capsules.values():
        for data in group:
            cap = Capsule(data["a"], data["b"], data["radius_m"])
            indices = capsule_window(cap, k, inverse, width, height)
            if indices is None:
                continue
            origin = np.broadcast_to(pose[:3, 3], (len(indices), 3))
            distance, normal, hits = capsule_hit(origin, rays[indices], cap)
            near = hits & (distance < surface[indices])
            surface[indices[near]] = distance[near]
            if rgb is not None:
                rgb[indices[near]] = (140 + 80 * normal[near, 2, None]).astype(np.uint8)
    return surface


def robot_pixels(depth, k, pose, capsules):
    """Keep occluding objects in the scene when they are in front of an arm."""
    height, width = depth.shape
    rays = pixel_rays(k, width, height) @ pose[:3, :3].T
    expected = _arm_surface(k, pose, capsules, rays, width, height).reshape(depth.shape)
    valid = np.isfinite(depth) & np.isfinite(expected)
    valid[valid] = np.abs(depth[valid] - expected[valid]) <= 0.015
    return valid


def render(config, pose, k, capsules, width=320, height=240):
    """Synthetic pinhole scene. Intersect metric rays with the plane, boxes and moving arms."""
    rays = pixel_rays(k, width, height) @ pose[:3, :3].T
    origin = pose[:3, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (config.geometry.table_z - origin[2]) / rays[:, 2]
    z[(z <= 0) | (z > 3)] = np.inf
    rgb = np.full((len(z), 3), [185, 164, 140], np.uint8)
    rgb[~np.isfinite(z)] = (76, 83, 92)
    for obj in config.simulated_objects:
        center, half = np.asarray(obj["center"]), np.asarray(obj["size"]) / 2
        inv = 1 / np.where(np.abs(rays) < 1e-12, 1e-12, rays)
        a, b = (center - half - origin) * inv, (center + half - origin) * inv
        near, far = np.minimum(a, b).max(axis=1), np.maximum(a, b).min(axis=1)
        hit = (near > 0) & (near <= far) & (near < z)
        z[hit], rgb[hit] = near[hit], obj["rgb"]
    shading = np.zeros_like(rgb)
    surface = _arm_surface(k, pose, capsules, rays, width, height, shading)
    mask = surface < z
    z[mask], rgb[mask] = surface[mask], shading[mask]
    z[~np.isfinite(z)] = np.nan
    return (
        rgb.reshape(height, width, 3),
        z.reshape(height, width).astype(np.float32),
        mask.reshape(height, width),
    )


class SimulatedCameras:
    def __init__(self, config, kin, control):
        self.config, self.kin, self.control = config, kin, control
        self.number = 0

    def capture(self, names, step):
        self.number += 1
        states, _ = self.control.snapshot()
        q = {k: state.position for k, state in states.items()}
        caps = arm_capsules(self.kin, q)
        views = {}
        for name in names:
            entry = self.config.cameras[name]
            pose = camera_pose(self.kin, entry, q)
            k, pose, w, h = _oriented_geometry(entry.K, entry, pose)
            k = _resized_k(k, 320 / w, 240 / h)
            rgb, depth, mask = render(self.config, pose, k, caps)
            views[name] = DepthView(
                name,
                rgb,
                depth,
                Camera.from_cv(name, k, pose, 320, 240),
                mask,
                step=step,
                frame_id=f"{name}-{self.number}",
            )
        return views

    def close(self):
        pass
