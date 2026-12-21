"""piper calls available inside the Fast-RUA Python worker.

Units: metres, degrees.  World frame: +X forward (from bases toward workspace), +Y left, +Z up;
the task card reports base positions, table height and workspace bounds.  Pixels are (x, y) =
(column, row) from the top-left corner of each 320x240 image.

Refused/unreachable motions raise ``NotExecuted`` (nothing moves); bad arguments raise
``ValueError``; missing measurements raise ``NotFound``.  A stall or suspected slip may interrupt the cell
with ``Blocked`` or ``Dropped``. Tracking or hardware faults end the episode.
"""

from ...robot.proxy import Blocked, Dropped, NotExecuted, RobotError  # noqa: F401
from ...robot.proxy import Robot as DualArmRobot


class Robot(DualArmRobot):
    def goto(
        self,
        arm,
        xyz=None,
        *,
        by=None,
        pitch=None,
        yaw=None,
        roll=None,
        grip=None,
        path="auto",
        dry_run=False,
        contact=False,
        gentle=False,
    ):
        """Move a six-axis piper grasp point in metres and degrees (nominal offset 142.5 mm).

        World +X forward, +Y left, +Z up. At pitch 90 and yaw 0 the fingers close along Y.
        Omitted angles keep the last aim (including the new yaw after a symmetric 180-degree flip).
        line interpolates the tool; swing follows a joint path; auto tries a line first and allows
        limited deviation (3 cm, 1 cm dip) on a swing. A dry run checks the entire motion and
        spends no steps. grip starts with the arm. contact reduces finger clearance near the goal
        and suppresses Blocked and Dropped for that move. The hard table plane still applies.
        gentle slows the arm. Check the returned Move and inspect the result visually.
        """
        return self._call(
            "goto",
            (arm, xyz),
            dict(
                by=by,
                pitch=pitch,
                yaw=yaw,
                roll=roll,
                grip=grip,
                path=path,
                dry_run=dry_run,
                contact=contact,
                gentle=gentle,
            ),
        )

    def gripper(self, arm, opening):
        """Set 'open', 'close' or 0..1 (nominal 0..10 cm). Grip.width_m is measured, holding is inferred."""
        return self._call("gripper", (arm, opening), {})

    def home(self, arm="both"):
        """Return left, right or both to their episode start joints. Keep current gripper commands."""
        return self._call("home", (arm,), {})

    def wait(self, n):
        """Hold for 1..200 action steps while monitoring both arms."""
        return self._call("wait", (n,), {})

    def arc(self, arm, center, angle, *, axis=(0, 0, 1), grip=None, speed=None, dry_run=False):
        """Rotate the grasp point and hand around a world axis by up to 180 degrees.
        Use a point in metres and axis 'x', 'y', 'z' or a direction. Speed is capped in m/s.
        """
        return self._call("arc", (arm, center, angle), dict(axis=axis, grip=grip, speed=speed, dry_run=dry_run))

    def find(self, cam="head", text=None, *, at=None, points=None, labels=None, box=None):
        """Outline objects in one camera's current picture with SAM3 (requires --sam3-url).

        cam: 'head', 'left_wrist' ('left'), or 'right_wrist' ('right').  text: short noun phrase;
        at=(x, y): pixel on object; points/labels: prompt points (1 foreground, 0 background);
        box=(x0, y0, x1, y1).  Returns a list of Mask, best first.
        """
        return self._call("find", (cam, text), dict(at=at, points=points, labels=labels, box=box))

    def measure(self, target, *, cams="auto"):
        """Measure an object in 3-D in the piper world frame (+X forward, +Y left, +Z up).

        target: text, a Mask, (cam, (x, y)), a list of Masks across views, or a previous Thing.
        cams: 'auto' (all calibrated views that see it) or a list of camera names.
        Returns a Thing (.center, .top, .size, .grip_yaw, .on_z, .views, .masks).
        """
        return self._call("measure", (target,), dict(cams=cams))

    def to_world(self, cam, xy, *, z=None, pair=None):
        """Back-project aligned depth, intersect a known Z plane, or triangulate a matching pixel pair."""
        return self._call("to_world", (cam, xy), dict(z=z, pair=pair))

    def to_pixel(self, xyz, cam="head"):
        """Pixel (x, y) where world point ``xyz`` appears in ``cam``, or None if out of view."""
        return self._call("to_pixel", (xyz, cam), {})

    @property
    def task(self):
        """Task card summary: instruction, step budget (used / left), and episode start poses."""
        return self._call("task", (), {})

    def state(self):
        """Measured state of both arms: grasp point, angles, joints, gripper width/holding, budget."""
        return self._call("state", (), {})

    def image(self, cam="head"):
        """Current RGB picture of ``cam`` as a NumPy array (240, 320, 3), uint8."""
        return self._call("image", (cam,), {})

    def depth(self, cam="head"):
        """Aligned float32 optical depth in metres (240 rows, 320 columns). Holes are NaN."""
        return self._call("depth", (cam,), {})

    def look(
        self,
        cams="head",
        *,
        grid=False,
        marks=None,
        masks=None,
        crop=None,
        zoom=None,
        tile=False,
        note=None,
    ):
        """Attach current camera picture(s) to this cell's result.

        cams: 'head', 'left_wrist' ('left'), 'right_wrist' ('right'), a list of them, or 'all'.
        Optional overlays (grid, marks, masks, crop, zoom, tile, note) are keyword-only.
        """
        return self._call(
            "look",
            (cams,),
            dict(grid=grid, marks=marks, masks=masks, crop=crop, zoom=zoom, tile=tile, note=note),
        )

    def camera(self, cam="head"):
        """Calibrated camera model: focal length (px), image centre, intrinsics, and world pose."""
        return self._call("camera", (cam,), {})

    @property
    def things(self):
        """Every object measured so far in this episode (empty if SAM3 is disabled)."""
        return self._call("things", (), {})

    def __repr__(self):
        return (
            "robot: goto, arc, gripper, home, wait | find, measure, to_world, to_pixel | "
            "task, state, image, depth, look, camera, things"
        )
