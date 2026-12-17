"""Station and world share +X forward, +Y left, +Z up. Optical axes remain OpenCV axes."""

import numpy as np

from ...geometry import apply, homogeneous, invert, rot_y, rot_z


def finger_flip(rotation):
    """Half-turn about the approach axis of the parallel gripper."""
    return rotation @ np.diag([1.0, -1.0, -1.0])


class Frames:
    def __init__(self, geometry):
        self.world_from_station = homogeneous(np.eye(3), geometry.origin_offset_m)
        self.station_from_world = invert(self.world_from_station)
        self.link6_from_tool = homogeneous(
            rot_z(geometry.flange_roll_offset_rad) @ rot_y(-np.pi / 2), (0, 0, geometry.tcp_z_offset_m)
        )
        self.tool_from_link6 = invert(self.link6_from_tool)

    def station_to_world_point(self, point):
        return apply(self.world_from_station, np.asarray(point))

    def world_to_station_point(self, point):
        return apply(self.station_from_world, np.asarray(point))

    def station_link6_to_rua_pose(self, station_link6):
        return self.world_from_station @ station_link6 @ self.link6_from_tool

    def rua_pose_to_station_link6(self, world_tool):
        return self.station_from_world @ world_tool @ self.tool_from_link6

    def camera_station_to_world(self, station_optical):
        return self.world_from_station @ station_optical
