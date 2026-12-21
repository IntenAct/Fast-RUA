# Adapted from PEAR for Fast-RUA (Apache-2.0).
"""Conservative oriented boxes and time subdivision for the two arms in the shared base frame."""

import json
import time
from contextlib import contextmanager
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np

from ..config import GeometryConfig
from ..joint.trajectory import JointMove
from ..layout import LAYOUT, selected_arms

# Minimum requested TCP height. Allow a micron of IK rounding only when
# checking solved geometry, never when validating the requested height.
MIN_GRASP_HEIGHT_M = 0.001
IK_ROUNDING_M = 1e-6

URDF = Path(__file__).parents[1] / "description/piper_bimanual_tcp.urdf"

# Local mesh bounds, rounded outward to millimeters. Separate housings on the folded wrist.
LINK_BOXES = (
    ("base", 0, (-59, -41, 0), (41, 41, 86)),
    ("shoulder", 1, (-36, -37, -43), (36, 41, 30)),
    ("upper", 2, (-32, -65, -49), (317, 32, 49)),
    ("forearm", 3, (-57, -215, -40), (30, 30, 41)),
    ("wrist", 4, (-33, -29, -36), (30, 33, 29)),
    ("pitch", 5, (-30, -90, -33), (30, 24, 29)),
    ("flange", 6, (-29, -29, -4), (29, 29, 11)),
)
# Links sharing a housing or directly connected have overlapping enclosing boxes.
ADJACENT = {(0, 1), (0, 2), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 6)}


class CollisionError(ValueError):
    pass


class FingerTableError(CollisionError):
    """Only the specified fingertips conflict with the table clearance."""

    def __init__(self, side):
        self.side = side
        super().__init__(f"Insufficient clearance between {side}.fingers and site.table")


class ShoulderPitchError(CollisionError):
    """Only this pair can trigger a different folded recovery target."""

    def __init__(self, side, detail):
        self.side = side
        super().__init__(f"Insufficient clearance between {side}.shoulder and {side}.pitch ({detail})")


@lru_cache(maxsize=1)
def _link_hulls():
    """Outer hulls in the link frames, shared read-only between collision checks."""
    import coal

    result = {}
    for name, parts in json.loads(URDF.with_name("clearance.json").read_text()).items():
        result[name] = []
        for part in parts:
            points = coal.StdVec_Vec3s()
            for vertex in np.asarray(part) / 1000:
                points.append(vertex)
            result[name].append(coal.Convex.convexHull(points, True, "Qt"))
    return result


class CollisionChecker:
    def __init__(self, geometry: GeometryConfig):
        import coal
        import pinocchio as pin

        geometry.require_geometry()
        self.pin = pin
        self.model, self.boxes = pin.Model(), pin.GeometryModel()
        self.margin = geometry.collision_margin_m
        self.table = geometry.workspace_z_min_m
        self.tcp_z = geometry.tcp_z_offset_m
        self.bounds = None
        if geometry.workspace_bounds_m is not None:
            # FK below is in station axes. Inset by the subdivision displacement bound
            # so the TCP remains inside the box between checked poses as well.
            self.bounds = (
                np.array(geometry.workspace_bounds_m, float)
                - np.asarray(geometry.origin_offset_m)[:, None]
                + np.array([0.5, -0.5]) * self.margin
            )
        self._contact = None
        self._grasps = {}
        source = pin.buildModelFromUrdf(str(URDF))
        labels = []

        def add(side, name, link, parent, center, size, rotation=None):
            if rotation is None:
                rotation = np.eye(3)
            labels.append((side, link))
            if name == "pitch":
                # The square corners of an AABB would collide with the forearm for a normal top grasp.
                # All link5 vertices satisfy |x| + 0.75*y <= 30 mm. Inflate the beveled prism.
                r = self.margin / 2
                points = coal.StdVec_Vec3s()
                for sign in (-1, 1):
                    for z in (-0.033 - r, 0.029 + r):
                        for x, y in ((0.030 + r, -0.090 - r), (0.030 + r, r), (0.012 + r, 0.024 + r)):
                            points.append(np.array([sign * x, y, z]))
                shape = coal.Convex.convexHull(points, True, "Qt")
                center = np.zeros(3)
            else:
                shape = coal.Box(*(np.array(size) + self.margin))
            self.boxes.addGeometryObject(
                pin.GeometryObject(f"{side}.{name}", parent, pin.SE3(rotation, np.asarray(center, dtype=float)), shape)
            )

        # Mount rotation is about the flange Z axis, including the camera bracket.
        mount = pin.rpy.rpyToMatrix(0.0, 0.0, geometry.flange_roll_offset_rad)
        self.mount = mount
        self.hulls = _link_hulls()
        length = max(geometry.tcp_z_offset_m, 0.1425)
        max_radius = length + 0.1
        self.flanges = {}
        for i, side in enumerate(LAYOUT.arms):
            base = np.array([0.0, geometry.base_spacing_m * (0.5 - i), 0.0])
            joints = [0]
            for j in range(1, 7):
                placement = source.jointPlacements[j].copy()
                if j == 1:
                    placement.translation += base
                joints.append(self.model.addJoint(joints[-1], source.joints[j], placement, f"{side}.J{j}"))
            self.flanges[side] = joints[6]
            for name, link, lo, hi in LINK_BOXES:
                center = (np.array(lo) + hi) * 0.0005
                add(
                    side,
                    name,
                    link,
                    joints[link],
                    center if link else center + base,
                    (np.array(hi) - lo) * 0.001,
                )
            add(
                side,
                "gripper",
                6,
                joints[6],
                mount @ np.array([-0.005, 0, 0.037]),
                [0.077, 0.166, 0.066],
                mount,
            )
            # The entire open-to-closed envelope protects every intermediate finger position.
            add(
                side,
                "fingers",
                6,
                joints[6],
                [0, 0, (length + 0.065) / 2],
                [0.057, 0.154, length - 0.065],
                mount,
            )
            if side not in geometry.wrist_boxes:
                continue  # Only the optional camera assembly is omitted. All arm and finger geometry remains.
            camera = np.array(geometry.wrist_boxes[side])
            add(side, "camera", 6, joints[6], mount @ camera[:3], camera[3:], mount)
            max_radius = max(max_radius, np.linalg.norm(np.abs(camera[:3]) + camera[3:] / 2))
        # Upper bound on the distance of a point on any downstream box to each joint axis.
        self.finger_length = length
        self.radii = np.array([0.64, 0.64, 0.35, 0.1, 0.1, 0]) + max_radius
        add("site", "table", -1, 0, [0, 0, geometry.workspace_z_min_m - 5], [20.0, 20.0, 10.0])
        for index, box in enumerate(geometry.obstacles):
            add("site", f"obstacle{index}", -2, 0, box[:3], box[3:])
        for first, second in combinations(range(len(labels)), 2):
            a, j = labels[first]
            b, k = labels[second]
            if a == b and (a == "site" or (j, k) in ADJACENT):
                continue
            if k == -1 and j == 0:
                continue  # bases are bolted to the table
            self.boxes.addCollisionPair(pin.CollisionPair(first, second))
        self.data, self.box_data = self.model.createData(), pin.GeometryData(self.boxes)

    @contextmanager
    def contact_context(self, arm, target_station_xyz, radius_m=0.06):
        """Relax only the selected fingertip's table *padding* near its goal."""
        previous = self._contact
        self._contact = (arm, np.asarray(target_station_xyz), radius_m)
        try:
            yield
        finally:
            self._contact = previous

    @contextmanager
    def grasp_context(self, anchors):
        """Allow an upright grasp, its lift and the stationary hand during a paired grasp."""
        previous = self._grasps
        self._grasps = anchors
        try:
            yield
        finally:
            self._grasps = previous

    def _touches_padding(self, first, second):
        if not first.name.endswith(".fingers") or second.name != "site.table":
            return False
        side = first.name.split(".")[0]
        flange = self.data.oMi[first.parentJoint]
        tcp = flange.translation + flange.rotation[:, 2] * self.tcp_z
        # Test the uninflated finger envelope against the actual table plane.
        box = flange * first.placement
        half = np.array([0.057, 0.154, self.finger_length - 0.065]) / 2
        gap = box.translation[2] - np.abs(box.rotation[2]) @ half - self.table
        if self._contact:
            arm, goal, radius = self._contact
            if side == arm and np.linalg.norm(tcp - goal) <= radius:
                return gap >= 0
        # Keep the subdivision displacement bound even for a reduced clearance.
        # Only a vertical approach at the grasp XY can use this exception.
        return (
            flange.rotation[2, 2] < -0.999999
            and gap >= max(MIN_GRASP_HEIGHT_M - IK_ROUNDING_M, self.margin / 2)
            and any(np.linalg.norm(tcp[:2] - xy) <= MIN_GRASP_HEIGHT_M for xy in self._grasps.get(side, ()))
        )

    def _hull_distances(self, first, second, *, signed):
        import coal

        def transform(obj, name):
            frame = self.data.oMi[obj.parentJoint]
            rotation = frame.rotation @ self.mount if name == "gripper" else frame.rotation
            return coal.Transform3s(rotation, frame.translation)

        a, b = first.name.split(".")[1], second.name.split(".")[1]
        x, y = transform(first, a), transform(second, b)
        request = coal.DistanceRequest()
        request.enable_signed_distance = signed
        return (coal.distance(u, x, v, y, request, coal.DistanceResult()) for u in self.hulls[a] for v in self.hulls[b])

    def shoulder_pitch_gap(self, position, side):
        q = LAYOUT.vector(position).reshape(2, 7)[:, :6].flatten()
        self.pin.forwardKinematics(self.model, self.data, q)
        shoulder, pitch = (
            self.boxes.geometryObjects[self.boxes.getGeometryId(f"{side}.{name}")] for name in ("shoulder", "pitch")
        )
        return float(np.min(list(self._hull_distances(shoulder, pitch, signed=True))))

    def _separated(self, first, second, folded, *, planning):
        """Only a still-folded peer can use the shoulder-pitch exemption."""
        side, a = first.name.split(".")
        other, b = second.name.split(".")
        if side != other or a not in self.hulls or b not in self.hulls:
            return False
        distances = self._hull_distances(first, second, signed=planning)
        if (a, b) == ("shoulder", "pitch"):
            if side in folded:
                return True
            gap = float(np.min(list(distances)))
            if not np.isfinite(gap):
                return False
            if gap > self.margin:
                return True
            value = "<= 0" if not planning and gap <= 0 else f"{gap * 1000:.3f}"
            raise ShoulderPitchError(side, f"model gap {value} mm, required > {self.margin * 1000:.3f} mm")
        return all(distance > self.margin for distance in distances)

    def check(self, position) -> None:
        self._check(position)

    def check_workspace(self, position):
        if self.bounds is not None:
            q = LAYOUT.vector(position).reshape(2, 7)[:, :6].flatten()
            self.pin.forwardKinematics(self.model, self.data, q)
            self._check_tcp_bounds()

    def _check_tcp_bounds(self):
        for side, index in self.flanges.items():
            flange = self.data.oMi[index]
            tcp = flange.translation + self.tcp_z * flange.rotation[:, 2]
            inside = (self.bounds[:, 0] <= tcp) & (tcp <= self.bounds[:, 1])
            if not inside.all():
                axis = "XYZ"[int(np.flatnonzero(~inside)[0])]
                raise CollisionError(f"{side} TCP exceeds workspace {axis} bounds")

    def _check(self, position, folded=(), *, planning=False):
        q = LAYOUT.vector(position).reshape(2, 7)[:, :6].flatten()
        collision = self.pin.computeCollisions(self.model, self.data, self.boxes, self.box_data, q, False)
        fingertip = None
        if collision:
            for index, result in enumerate(self.box_data.collisionResults):
                if result.isCollision():
                    pair = self.boxes.collisionPairs[index]
                    first, second = (self.boxes.geometryObjects[i] for i in (pair.first, pair.second))
                    if self._touches_padding(first, second):
                        continue
                    if not self._separated(first, second, folded, planning=planning):
                        if first.name.endswith(".fingers") and second.name == "site.table" and fingertip is None:
                            fingertip = first.name.split(".")[0]
                            continue
                        raise CollisionError(f"Insufficient clearance between {first.name} and {second.name}")
        if self.bounds is not None:
            self._check_tcp_bounds()
        if fingertip is not None:
            raise FingerTableError(fingertip)

    def check_rest_endpoint(self, position, side, folded, *, planning=False):
        """Check the proposed target or measured handoff, never the intervening motion."""
        other_folded = set(folded).difference(selected_arms(side))
        try:
            self._check(position, other_folded, planning=planning)
        except ShoulderPitchError:
            raise  # The planner can try a different wrist target for this pair.
        except CollisionError as error:
            phase = "target" if planning else "handoff"
            raise CollisionError(f"{side} recovery {phase}: {error}") from error

    def check_trajectory(self, trajectory, acceleration) -> None:
        """At the closest checked instant, relative point motion must be within the box inflation.

        For interval dt, the deviation from its chord is at most a*dt²/8 per axis.
        This also catches braking reversals between samples with nearly equal endpoints.
        """
        a = np.asarray(acceleration).reshape(2, 7)[:, :6]
        start, end = (np.array(trajectory.at_time(t)[0]) for t in (0.0, trajectory.duration))
        self.check(start)
        self.check(end)
        intervals = [(0.0, trajectory.duration, start, end)]
        # Dense subdivision can starve the SDK receive threads while the arms
        # are holding. Yield periodically without skipping any collision checks.
        yield_at = time.monotonic() + 0.002
        while intervals:
            if time.monotonic() >= yield_at:
                time.sleep(0.0005)
                yield_at = time.monotonic() + 0.002
            t, u, x, y = intervals.pop()
            displacement = np.abs(y - x).reshape(2, 7)[:, :6] / 2 + a * ((u - t) ** 2 / 8)
            if 2 * np.max(displacement @ self.radii) <= self.margin:
                continue
            middle = (t + u) / 2
            if not t < middle < u:
                raise CollisionError("Cannot bound trajectory clearance")
            q = np.array(trajectory.at_time(middle)[0])
            self.check(q)
            intervals.extend(((t, middle, x, q), (middle, u, q, y)))

    def check_move(self, move: JointMove) -> None:
        self.check_trajectory(move.trajectory, move.motion_caps[1])
