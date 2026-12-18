"""Fast-RUA host for a pair of piper arms and calibrated RGB-D views."""

from __future__ import annotations

import math
from contextlib import nullcontext
from dataclasses import replace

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
from .motion.planner import IKFailure, MotionPlan, arc_pose, arm_slice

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
        self._last_grip = {}
        self.released_arms = set()
        self.motion_stats = {
            "refused": 0,
            "unreachable_previews": 0,
            "unconfirmed_grasps": 0,
            "stop_reason": None,
        }
        self._refusals = []
        self._failed_previews = {}
        self._last_preview = None
        self.preview_reminder = ""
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
        except CallFailed as exc:
            if exc.kind != "NotExecuted":
                raise
            self.motion_stats["refused"] += 1
            # The Move headline includes the arm and requested pose. Count alternating
            # poses too, but never charge previews or observations as attempts.
            request = exc.text.splitlines()[0]
            self._refusals.append(request)
            repeats = self._refusals.count(request)
            if repeats >= 3 or len(self._refusals) >= 6:
                reason = f"{len(self._refusals)} refused motions without progress ({repeats} for {request})"
                self.motion_stats["stop_reason"] = reason
                self.log({"kind": "motion_stalled", "step": self.step, "reason": reason, "last_error": exc.text})
                self.ended = True
                raise Stop(reason) from None
            raise CallFailed(
                "NotExecuted", exc.text + "\nChange the pose or path and preview it before retrying."
            ) from None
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
        thing = self._perceive("measure", target, cams=cams)
        if thing.step == self.step and self._low_object(thing):
            # Keep pose-specific suggestions out of the scene's persistent measurements.
            thing = replace(thing, notes=thing.notes.copy())
            table = self.config.geometry.table_z
            thing.notes.append(
                f"Low object. Measured top Z={thing.top:.4f} m, table Z={table:.4f} m "
                f"({(thing.top - table) * 1000:.1f} mm apart). For a pinch, preview the grasp point within the object, "
                "without adding a hover or tool offset."
            )
            for arm in ARMS:
                tcp = self.pose(arm)[:3, 3]
                if self._open_for_grasp(arm) and tcp[2] > thing.top and self._over_object(tcp, thing):
                    yaw = thing.grip_yaw if thing.grip_yaw is not None else self.asked[arm][1]
                    thing.notes.append(self._grasp_preview(arm, thing, thing.center_xyz[:2], yaw))
        return thing

    def _open_for_grasp(self, arm):
        state = self.arms[arm]
        return state["opening"] >= 0.95 and state["goal"] >= 0.95 and self.holding[arm] is not True

    def _low_object(self, thing):
        table = self.config.geometry.table_z
        return (
            thing.found
            and thing.center_xyz is not None
            and thing.size is not None
            and thing.top is not None
            and thing.on_z is not None
            and abs(thing.on_z - table) <= 0.015
            and table < thing.top <= table + 0.05
        )

    @staticmethod
    def _over_object(target, thing):
        return np.linalg.norm(target[:2] - thing.center_xyz[:2]) <= min(0.025, min(thing.size[:2]) / 2)

    def _grasp_depth_note(self, arm, target, yaw):
        """Distinguish a reachable hover from a pinch over a freshly measured low object."""
        matches = [
            t for t in self.things() if t.step == self.step and self._low_object(t) and self._over_object(target, t)
        ]
        if len(matches) != 1:
            return None
        thing = matches[0]
        gap = target[2] - thing.top
        if not 0.005 < gap <= 0.06:
            return None
        note = (
            f"Hover only for Thing#{thing.id}. TCP is {gap * 1000:.0f} mm above measured top "
            f"Z={thing.top:.4f} m. Changing pitch alone keeps this gap."
        )
        return note + " " + self._grasp_preview(arm, thing, target[:2], yaw)

    def _grasp_preview(self, arm, thing, xy, yaw):
        bottom = max(thing.on_z, self.config.geometry.table_z)
        if thing.warning or thing.top - bottom <= 0.005:
            return "Depth uncertain. Recheck the wrist mask and depth before descending."
        # Aim just inside the measured surface. Check a straight descent with normal
        # clearance and no finger flip. This plan is never sent to the controller.
        z = round(thing.top - min(0.003, (thing.top - bottom) / 3), 4)
        xyz = (round(float(xy[0]), 5), round(float(xy[1]), 5), z)
        for pitch in (90, 85, 80, 75):
            try:
                plan = self.planner.plan_goto(
                    arm,
                    self.target,
                    homogeneous(rotation_of(pitch, yaw, 0), xyz),
                    path="line",
                    gentle=True,
                    suggest=False,
                )
            except ValueError:
                continue
            actual = self.planner.pose(arm, plan.goal)
            if bottom < actual[2, 3] < thing.top:
                return (
                    f"Check alignment and preview robot.goto('{arm}', {xyz}, pitch={pitch}, yaw={yaw:g}, "
                    "roll=0, path='line', gentle=True, dry_run=True) before closing."
                )
        return "No straight descent passed checks. Remeasure or change the approach."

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
            if plan.kind != "wait" and plan.estimated_steps:
                self._refusals.clear()
            if plan.kind != "wait":
                self._failed_previews.clear()
                self._last_preview = None
                self.preview_reminder = ""
            if arm := plan.grip_arm:
                # A release warrants a visual check. Opening an empty or jammed
                # gripper and the initial unknown state are not evidence of one.
                if (
                    (self.holding[arm] is True or self._last_grip.get(arm) == "possible_thin_object")
                    and receipt["outcome"] in ("open", "reached")
                    and receipt["final_opening"] > self.arms[arm]["opening"]
                ):
                    self.released_arms.add(arm)
                self._last_grip[arm] = receipt["outcome"]
                if receipt["outcome"] == "possible_thin_object":
                    self.holding[arm] = None
                elif plan.goal[arm_slice(arm).stop] <= 0.05 and receipt["outcome"] == "resistance_detected":
                    self.holding[arm] = None if receipt["final_opening"] >= 0.95 else True
                else:
                    self.holding[arm] = False
            self.read_state()
            if plan.grip_arm and self.arms[arm]["goal"] <= 0.05 and not self.holding[arm]:
                self.motion_stats["unconfirmed_grasps"] += 1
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
        allow_flip = roll is None and angles[0] >= 85 and self._open_for_grasp(arm)

        preview_key = (arm, tuple(target), angles, path, goal, bool(gentle), bool(contact), allow_flip)

        def build():
            return self.planner.plan_goto(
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

        move = self._move(arm, target, rotation, angles, goal, path, dry_run, build, preview_key, contact)
        if dry_run and not contact and self._open_for_grasp(arm) and target[2] < before[2, 3]:
            if note := self._grasp_depth_note(arm, target, angles[1]):
                move.notes.append(note)
                self.preview_reminder = str(move)
        return move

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
            return self.planner.plan_arc(
                arm,
                self.target,
                center,
                turn,
                speed=speed,
                grip=goal,
                measured_opening=self.arms[arm]["opening"],
            )

        preview_key = (arm, "arc", tuple(center), tuple(turn), speed, goal)
        return self._move(arm, end[:3, 3], rotation, angles_of(rotation), goal, "arc", dry_run, build, preview_key)

    def _move(self, arm, target, rotation, angles, goal, path, dry_run, build, key, contact=False):
        before = self.pose(arm)
        # Cache only rejected plans, never an executable trajectory. Recheck contact
        # evidence on every call because a new measurement can change it without motion.
        cached = self._failed_previews.get(key)
        repeated = key == self._last_preview
        self._last_preview = key if dry_run else None

        def refused(reason, alternatives=(), *, remember=True):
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
                notes=[reason],
                alternatives=list(alternatives),
                steps_left=self.steps_left,
            )
            if not dry_run:
                raise CallFailed("NotExecuted", str(result)) from None
            self.motion_stats["unreachable_previews"] += 1
            if not remember:
                return result
            count = cached[2] + 1 if cached else 1
            self._failed_previews[key] = (reason, alternatives, count)
            if count >= 2:
                reminder = f"Same failed preview {count} times without moving. "
                if count >= 5:
                    reminder += "Replan from a new waypoint or finish with status stuck."
                elif count >= 3 and alternatives:
                    reminder += "Preview a path-checked alternative below."
                else:
                    reminder += "Change the pose or path."
                result.notes.append(reminder)
            if count >= 2 or alternatives:
                self.preview_reminder = str(result)
            return result

        try:
            contact_note = self._contact_note(target) if contact else None
        except ValueError as exc:
            return refused(str(exc), remember=False)
        if cached and (dry_run or (repeated and path != "arc")):
            reason, alternatives, _ = cached
            if not dry_run:
                reason = f"Already rejected in preview. {reason}"
            return refused(reason, alternatives)
        try:
            plan = build()
        except IKFailure as exc:
            return refused(exc.reason, exc.alternatives)
        except ValueError as exc:
            return refused(str(exc))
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
        if receipt["outcome"] == "possible_thin_object":
            notes.append("A thin object may be between the fingers. Inspect the wrist view before reopening.")
        elif receipt["outcome"] == "closed_without_confirmed_object":
            z = self.pose(arm)[2, 3]
            notes.append(
                f"Closed at world Z={z:.4f} m ({(z - self.config.geometry.table_z) * 1000:.0f} mm above table). "
                "If empty, remeasure the object and compare its top with this Z before retrying."
            )
        elif self.holding[arm] is None:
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
