"""Fast-RUA host for a pair of piper arms and calibrated RGB-D views."""

from __future__ import annotations

import math
from contextlib import nullcontext

import numpy as np

from ...benches.armhost import axis_of, number, opening_of, speed_of
from ...benches.pose import angles_of, rotation_of, shown_angles, shown_near
from ...errors import Refused
from ...geometry import angle_between, homogeneous
from ...kernel.host import CallFailed, Stop
from ...robot import results as R
from ...robot.host import point_of
from ...vision import overlay
from ...vision.cameras import check_cam
from ...vision.rgbd import closing_yaw_robocasa, spot
from ..franka.operator_stop import OperatorStop
from .config import CAMERAS
from .frames import finger_flip
from .joint.control_loop import Cancelled, ControlFault
from .layout import LAYOUT, selected_arms
from .motion.planner import MotionPlan, arc_pose, arm_slice

closing_yaw = closing_yaw_robocasa
ARMS = LAYOUT.arms
PUBLIC = (
    "goto",
    "arc",
    "gripper",
    "home",
    "wait",
    "find",
    "measure",
    "to_world",
    "to_pixel",
    "task",
    "state",
    "image",
    "depth",
    "look",
    "camera",
    "things",
)


class DualArmHost:
    def __init__(
        self,
        planner,
        controller,
        cameras,
        instruction,
        *,
        task_name="task",
        step_limit=None,
        scene=None,
        stop=None,
        log=None,
        attach=None,
        record_state=None,
    ):
        self.planner, self.controller, self.cameras = planner, controller, cameras
        self.config, self.scene, self.stop = planner.config, scene, stop
        self.instruction, self.task_name = instruction, task_name
        self.log = log or (lambda event: None)
        self.attach = attach or (lambda kind, image, caption: None)
        self.record_state = record_state or (lambda event: None)
        self.step, self.step_limit, self.ended = 0, step_limit, False
        self._pinned_views = None
        self.holding = {a: None for a in ARMS}
        self.read_state()
        self.start = self.target
        self.start_pose = {a: self.pose(a) for a in ARMS}
        self.asked = {a: angles_of(self.start_pose[a][:3, :3]) for a in ARMS}
        self.aim = {a: self.start_pose[a][:3, :3].copy() for a in ARMS}
        self.observations = self.refresh(self.config.cameras)
        if self.scene is not None:
            self.scene.bind(self.views, hands={a: (lambda a=a: self.pose(a)) for a in ARMS})

    @property
    def steps_left(self):
        return None if self.step_limit is None else max(0, self.step_limit - self.step)

    @property
    def over(self):
        return self.ended or (self.step_limit is not None and self.step >= self.step_limit)

    def dispatch(self, name, args, kwargs):
        if self.over:
            raise Stop(f"The piper episode is over (step {self.step}, limit {self.step_limit}).")
        if name not in PUBLIC:
            raise CallFailed("RobotError", f"robot has no '{name}'")
        try:
            return getattr(self, name)(*args, **kwargs)
        except Cancelled as exc:
            raise OperatorStop(str(exc)) from None
        except ControlFault as exc:
            self.ended = True
            raise Stop(str(exc)) from None
        except R.NotFound as exc:
            raise CallFailed("NotFound", str(exc)) from None
        except (Refused, ValueError) as exc:
            raise CallFailed("ValueError", str(exc)) from None
        except TypeError as exc:
            if "argument" in str(exc):
                raise CallFailed("TypeError", f"robot.{name}: {exc}") from None
            raise

    def _arm(self, arm):
        if arm not in ARMS:
            raise Refused(f"arm must be 'left' or 'right', not {arm!r}")
        return arm

    def read_state(self):
        self.states, self.target = self.controller.snapshot()
        self.arms = {}
        for arm, state in self.states.items():
            width = float(np.clip(state.position[6], 0, 1))
            goal = self.target[arm_slice(arm).stop]
            if self.holding[arm] and width <= goal + self.config.control.gripper_tolerance:
                self.holding[arm] = False
                if self.scene is not None:
                    self.scene.released(self.pose(arm), hand=arm)
            self.arms[arm] = {
                "joints": state.position[:6],
                "opening": width,
                "goal": goal,
                "holding": self.holding[arm],
                "width_m": width * self.config.arms[arm].gripper_max_m,
            }
        return self.arms

    def pose(self, arm):
        return self.planner.kin.fk_rua_pose(arm, self.states[arm].position)

    def refresh(self, cams, *, geometry=False):
        names = list(dict.fromkeys(cams))
        if missing := set(names) - self.config.cameras.keys():
            raise Refused(f"No camera configured for {sorted(missing)}")
        views = self.cameras.capture(names, self.step)
        if geometry and any(not hasattr(v, "camera") for v in views.values()):
            raise Refused("This camera needs calibration before 3D projection")
        return views

    def views(self, cams=None):
        names = list(CAMERAS if cams is None else cams)
        if self._pinned_views is not None:
            return {c: self._pinned_views[c] for c in names}
        return self.refresh(names, geometry=True)

    def _perceive(self, method, *args, **kwargs):
        if self.scene is None:
            raise Refused("find/measure need the SAM3 service; configure --sam3-url before this episode")
        self._pinned_views = self.refresh(CAMERAS, geometry=True)
        try:
            return getattr(self.scene, method)(*args, **kwargs)
        finally:
            self._pinned_views = None

    def find(self, cam="head", text=None, *, at=None, points=None, labels=None, box=None):
        return self._perceive("find", check_cam(cam), text, at=at, points=points, labels=labels, box=box)

    def measure(self, target, *, cams="auto"):
        return self._perceive("measure", target, cams=cams)

    def things(self):
        return [] if self.scene is None else self.scene.things()

    def _contact_note(self, target):
        if self.scene is None:
            return "No SAM3 measurement. Contact uses the requested coordinates only."
        for thing in self.scene.things():
            if (
                thing.step == self.step
                and thing.found
                and thing.center_xyz is not None
                and np.linalg.norm(target - thing.center_xyz) <= 0.06
            ):
                return f"Contact near measured Thing#{thing.id}."
        raise ValueError("contact=True needs a measured object within 6 cm. Measure it again at this step.")

    def _execute(self, plan):
        if self.steps_left is not None and plan.estimated_steps > self.steps_left:
            raise CallFailed("NotExecuted", "The complete checked path exceeds the remaining step budget.")
        with self.stop.defer() if self.stop else nullcontext():
            receipt = self.controller.execute(plan)
            if arm := plan.grip_arm:
                if plan.goal[arm_slice(arm).stop] <= 0.05 and receipt["outcome"] == "resistance_detected":
                    self.holding[arm] = None if receipt["final_opening"] >= 0.95 else True
                else:
                    self.holding[arm] = False
            self.read_state()
            if plan.grip_arm and self.scene is not None and self.holding[arm] is not None:
                method = self.scene.grasped if self.holding[arm] else self.scene.released
                method(self.pose(arm), hand=arm)
            self.step += plan.estimated_steps
            self.log({"kind": "piper_execution", "step": self.step, "report": receipt})
            self.record_state({"step": self.step, "arms": self.arms, "execution": receipt})
        return receipt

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
        arm = self._arm(arm)
        if path not in ("line", "auto", "swing"):
            raise Refused("path must be 'auto', 'line' or 'swing'")
        self.read_state()
        before = self.pose(arm)
        target = before[:3, 3].copy() if xyz is None else point_of(xyz)
        if by is not None:
            target = target + point_of(by)
        requested = tuple(number(v, name) for v, name in zip((pitch, yaw, roll), ("pitch", "yaw", "roll")))
        old = self.asked[arm] if self.asked[arm] is not None else angles_of(before[:3, :3])
        angles = tuple(a if b is None else b for a, b in zip(old, requested))
        rotation = (
            (self.aim[arm] if self.aim[arm] is not None else before[:3, :3])
            if all(v is None for v in requested)
            else rotation_of(*angles)
        )
        goal = None if grip is None else opening_of(grip)
        allow_flip = (
            roll is None
            and angles[0] >= 85
            and self.arms[arm]["opening"] >= 0.95
            and self.arms[arm]["goal"] >= 0.95
            and self.holding[arm] is not True
        )

        def build():
            contact_note = self._contact_note(target) if contact else None
            plan = self.planner.plan_goto(
                arm,
                self.target,
                homogeneous(rotation, target),
                path=path,
                grip=goal,
                gentle=gentle,
                contact=contact,
                allow_flip=allow_flip,
                measured_opening=self.arms[arm]["opening"],
            )
            return plan, contact_note

        return self._move(arm, target, rotation, angles, goal, path, dry_run, build)

    def arc(self, arm, center, angle, *, axis=(0, 0, 1), grip=None, speed=None, dry_run=False):
        arm = self._arm(arm)
        center, angle = point_of(center), number(angle, "angle")
        if angle is None or not 0 < abs(angle) <= 180:
            raise Refused("Arc angle must be nonzero and within ±180 degrees")
        turn = axis_of(axis) * math.radians(angle)
        goal = None if grip is None else opening_of(grip)
        speed = speed_of(speed)
        self.read_state()
        end = arc_pose(self.planner.pose(arm, self.target), center, turn)
        rotation = end[:3, :3]

        def build():
            plan = self.planner.plan_arc(
                arm,
                self.target,
                center,
                turn,
                speed=speed,
                grip=goal,
                measured_opening=self.arms[arm]["opening"],
            )
            return plan, None

        return self._move(arm, end[:3, 3], rotation, angles_of(rotation), goal, "arc", dry_run, build)

    def _move(self, arm, target, rotation, angles, goal, path, dry_run, build):
        before = self.pose(arm)
        try:
            plan, contact_note = build()
        except ValueError as exc:
            result = R.Move(
                arm,
                False,
                False,
                tuple(target),
                angles,
                tuple(before[:3, 3]),
                shown_angles(before[:3, :3]),
                path=path,
                dry_run=bool(dry_run),
                notes=[str(exc)],
                steps_left=self.steps_left,
            )
            if dry_run:
                return result
            raise CallFailed("NotExecuted", str(result)) from None
        if plan.flipped:
            rotation = finger_flip(rotation)
        executed_angles = shown_angles(rotation) if plan.flipped else angles
        notes = list(plan.notes)
        if contact_note:
            notes.append(contact_note)
        if dry_run:
            actual = self.planner.pose(arm, plan.goal)
        else:
            report = self._execute(plan)
            if goal is not None:
                notes.append(f"Gripper {report['outcome']}, measured {report['width_m']:.4f} m.")
            self.asked[arm], self.aim[arm] = executed_angles, rotation.copy()
            actual = self.pose(arm)
        err_mm = float(np.linalg.norm(actual[:3, 3] - target) * 1000)
        err_deg = math.degrees(angle_between(actual[:3, :3], rotation))
        return R.Move(
            arm,
            err_mm <= 10 and err_deg <= 5,
            not dry_run,
            tuple(target),
            executed_angles,
            tuple(actual[:3, 3]),
            shown_near(actual[:3, :3], executed_angles),
            err_mm=err_mm,
            err_deg=err_deg,
            steps=plan.estimated_steps,
            path=plan.kind,
            dry_run=bool(dry_run),
            notes=notes,
            steps_left=self.steps_left,
        )

    def gripper(self, arm, opening):
        arm, goal = self._arm(arm), opening_of(opening)
        self.read_state()
        plan = self.planner.plan_gripper(arm, self.target, goal, self.arms[arm]["opening"])
        receipt = self._execute(plan)
        notes = [f"{receipt['outcome']}, measured force {receipt['force_n']:.2f} N. Verify in a wrist picture."]
        if self.holding[arm] is None:
            notes.append("The jaws stayed nearly open. Check for a jam before continuing.")
        return R.Grip(
            arm,
            receipt["final_opening"],
            receipt["width_m"],
            self.holding[arm],
            plan.estimated_steps,
            goal=goal,
            steps_left=self.steps_left,
            notes=notes,
        )

    def home(self, arm="both"):
        sides = selected_arms("both" if arm in ("all", None) else arm)
        self.read_state()
        try:
            plan = self.planner.plan_home(arm, self.target, self.start)
        except ValueError as exc:
            raise CallFailed("NotExecuted", str(exc)) from None
        self._execute(plan)
        offsets = {}
        for a in sides:
            pose = self.pose(a)
            offsets[a] = (
                float(np.linalg.norm(pose[:3, 3] - self.start_pose[a][:3, 3]) * 1000),
                math.degrees(angle_between(pose[:3, :3], self.start_pose[a][:3, :3])),
            )
            self.asked[a], self.aim[a] = angles_of(pose[:3, :3]), pose[:3, :3].copy()
        return R.Homing(offsets, steps=plan.estimated_steps, steps_left=self.steps_left, notes=list(plan.notes))

    def wait(self, n):
        if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or not 1 <= n <= 200:
            raise Refused("wait requires a whole number of steps from 1 to 200")
        self.read_state()
        dt = self.config.control.step_s
        self._execute(MotionPlan(self.target, self.target, (), "wait", dt, wait_s=n * dt))
        return R.Waited(int(n), self.steps_left, step_s=dt)

    def to_world(self, cam, xy, *, z=None, pair=None):
        cam = check_cam(cam)
        names = [cam] if pair is None else [cam, check_cam(pair[0])]
        return spot(self.refresh(names, geometry=True), cam, xy, z=z, pair=pair, check_cam=check_cam)

    def to_pixel(self, xyz, cam="head"):
        cam = check_cam(cam)
        return self.refresh([cam], geometry=True)[cam].camera.pixel(point_of(xyz))

    def task(self):
        return R.TaskInfo(
            self.instruction,
            self.step,
            self.step_limit,
            {a: (tuple(p[:3, 3]), shown_angles(p[:3, :3])) for a, p in self.start_pose.items()},
            self.task_name,
        )

    def state(self):
        self.read_state()
        arms = {}
        for arm, state in self.arms.items():
            pose, start = self.pose(arm), self.start_pose[arm]
            arms[arm] = R.ArmStatus(
                arm,
                tuple(pose[:3, 3]),
                shown_angles(pose[:3, :3]),
                state["opening"],
                state["goal"],
                state["holding"],
                state["joints"],
                float(np.linalg.norm(pose[:3, 3] - start[:3, 3])),
                math.degrees(angle_between(pose[:3, :3], start[:3, :3])),
            )
            # Preserve the kernel's shared ArmStatus wire type.
            arms[arm].holding_known = state["holding"] is not None
            arms[arm].width_m = state["width_m"]
        return R.Status(self.step, self.step_limit, arms)

    def image(self, cam="head"):
        cam = check_cam(cam)
        return self.refresh([cam])[cam].image.copy()

    def depth(self, cam="head"):
        cam = check_cam(cam)
        return self.refresh([cam], geometry=True)[cam].depth.copy()

    def camera(self, cam="head"):
        cam = check_cam(cam)
        return self.refresh([cam], geometry=True)[cam].camera.info()

    def look(self, cams="head", *, grid=False, marks=None, masks=None, crop=None, zoom=None, tile=False, note=None):
        names = list(CAMERAS) if cams in ("all", None) else [cams] if isinstance(cams, str) else list(cams)
        names = [check_cam(c) for c in names]
        if not names or (crop is not None and len(names) != 1):
            raise Refused("look needs camera names; crop applies to exactly one camera")
        views = self.refresh(names)
        rendered, notes = [], []
        for cam in names:
            outlines = []
            for item in R.mask_items(masks) if masks is not None else []:
                mask = item.masks.get(cam) if isinstance(item, R.Thing) else item
                if not isinstance(mask, (R.Mask, type(None))):
                    raise Refused("look masks must be Masks or Things")
                if mask is not None and mask.cam == cam:
                    outlines.append((mask.pixels, f"#{mask.id} {mask.label}"))
            image, extra = overlay.render(
                views[cam].image,
                cam=cam,
                grid=bool(grid),
                marks=marks,
                outlines=outlines,
                crop=crop,
                zoom=zoom,
                project=(lambda p, c=views[cam].camera: c.pixel(point_of(p)))
                if hasattr(views[cam], "camera")
                else None,
            )
            rendered.append((cam, image))
            notes.extend(extra)
        extras = [name for name, on in (("grid", grid), ("marks", marks), ("outlines", masks), ("crop", crop)) if on]
        what = ", ".join(names) + (f" ({', '.join(extras)})" if extras else "")
        suffix = f" — {note}" if note else ""
        if tile and len(rendered) > 1:
            self.attach(
                "look",
                overlay.side_by_side([im for _, im in rendered]),
                f"look: {what} (side by side){suffix}",
            )
            what += ", side by side"
        else:
            for cam, image in rendered:
                self.attach("look", image, f"look: {cam}{suffix}")
        return R.Picture(cams=names, what=what, notes=notes)
