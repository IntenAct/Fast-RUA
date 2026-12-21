"""Fast-RUA host for a pair of piper arms and calibrated RGB-D views."""

from __future__ import annotations

import math
from contextlib import nullcontext

import numpy as np

from ...benches.armhost import axis_of, number, speed_of
from ...benches.pose import angles_of, rotation_of, shown_angles, shown_near
from ...errors import Refused
from ...geometry import angle_between, homogeneous, wrap_deg
from ...kernel.host import CallFailed, Stop
from ...motion.driver import (
    ALIAS_DEG,
    BLOCK_LAG_M,
    DESCENT_M,
    DROP_READING,
    FLIP_PITCH,
    FREE_GAP_M,
    NEAR_TABLE_M,
    OPEN_RAISE_LAG_M,
    RAISE_LAG_M,
    REACH_DEG,
    REACH_M,
    RELEASE_SHORT,
    SAME_DEG,
    SUSPECT_LAG_MM,
    MotionError,
    held_way,
    parse_opening,
    short_open_note,
)
from ...robot import results as R
from ...robot.host import RobotHost, point_of
from ...vision import overlay
from ...vision.cameras import check_cam
from ...vision.rgbd import closing_yaw_robocasa, spot
from ..franka.operator_stop import OperatorStop
from .config import CAMERAS
from .frames import finger_flip
from .joint.control_loop import Cancelled, ControlFault
from .layout import LAYOUT, selected_arms
from .motion.feedback import MotionWatch, path_note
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


def _rounded(point, digits=4):
    return tuple(round(float(v), digits) for v in point)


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
        self.tips = dict.fromkeys(ARMS)
        self.short = dict.fromkeys(ARMS)
        self.alias = dict.fromkeys(ARMS)
        self.caught = dict.fromkeys(ARMS)
        self.closes = []
        self.motion_stats = {
            "refused": 0,
            "unreachable_previews": 0,
            "unconfirmed_grasps": 0,
        }
        self.read_state()
        self.start = self.target
        self.start_pose = {a: self.pose(a) for a in ARMS}
        self.asked = {a: shown_angles(self.start_pose[a][:3, :3]) for a in ARMS}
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
            result = getattr(self, name)(*args, **kwargs)
            if isinstance(result, (R.Move, R.Grip)) and result.halt:
                rest = "the rest of the cell was skipped so you can look"
                if isinstance(result, R.Move) and result.skipped:
                    rest = "the rest of the motion and the cell were skipped - look where it stopped"
                raise CallFailed(result.halt, f"{result}\n{rest}")
            return result
        except CallFailed as exc:
            if exc.kind == "NotExecuted":
                self.motion_stats["refused"] += 1
            raise
        except Cancelled as exc:
            raise OperatorStop(str(exc)) from None
        except ControlFault as exc:
            self.ended = True
            raise Stop(str(exc)) from None
        except R.NotFound as exc:
            raise CallFailed("NotFound", str(exc)) from None
        except (MotionError, Refused, ValueError) as exc:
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
            if goal > 0.05:
                self.holding[arm] = False
            elif width >= 0.95:
                self.holding[arm] = None
            elif self.holding[arm] is None:
                self.holding[arm] = width > goal + self.config.control.gripper_tolerance
            elif self.holding[arm] and width <= goal + self.config.control.gripper_tolerance:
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

    def _open_for_grasp(self, arm):
        state = self.arms[arm]
        return state["opening"] >= 0.95 and state["goal"] >= 0.95 and self.holding[arm] is not True

    def things(self):
        return R.ThingList() if self.scene is None else R.ThingList(self.scene.things())

    def _execute(self, plan, watch=None):
        if self.steps_left is not None and plan.estimated_steps > self.steps_left:
            raise CallFailed("NotExecuted", "The complete checked path exceeds the remaining step budget.")
        arm = plan.grip_arm
        if arm:
            start = self.pose(arm)
            held = self.holding[arm]
            goal = plan.goal[arm_slice(arm).stop]
            opening = goal > 0.05
            held_width = self.arms[arm]["width_m"]
            releasing = self.arms[arm]["goal"] <= 0.05 and opening
        with self.stop.defer() if self.stop else nullcontext():
            receipt = self.controller.execute(plan, watch=watch)
            if arm:
                outcome = receipt["outcome"]
                if not opening and outcome == "resistance_detected":
                    self.holding[arm] = None if receipt["final_opening"] >= 0.95 else True
                else:
                    self.holding[arm] = False
            self.read_state()
            if arm:
                if opening and receipt["final_opening"] < goal - 0.05:
                    caught = bool(
                        held
                        and receipt["final_opening"] < goal - RELEASE_SHORT
                        and receipt["width_m"] < held_width + FREE_GAP_M
                    )
                    low = self.pose(arm)[2, 3] <= self.config.geometry.table_z + NEAR_TABLE_M
                    receipt["release_note"] = short_open_note(receipt["final_opening"], low, caught)
                    if caught and not watch.contact:
                        receipt.setdefault("halt", "Blocked")
                if not opening and not self.holding[arm]:
                    self.motion_stats["unconfirmed_grasps"] += 1
                if self.scene is not None:
                    if releasing:
                        self.scene.released(start, hand=arm)
                    elif held and not self.holding[arm]:
                        self.scene.released(self.pose(arm), hand=arm)
                    elif not held and self.holding[arm]:
                        pose = self.pose(arm)
                        caught = (pose[:3, 3].copy(), self.step + receipt.get("steps", plan.estimated_steps))
                        self.caught[arm] = caught
                        self.closes.append(caught)
                        self.scene.grasped(pose, hand=arm)
            self.step += receipt.get("steps", plan.estimated_steps)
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
        old = self.asked[arm]
        angles = tuple(a if b is None else b for a, b in zip(old, requested))
        goal = None if grip is None else parse_opening(grip)
        opening = self.arms[arm]["goal"] if goal is None else goal
        alias, kept = self.alias[arm], None
        if (
            alias is not None
            and yaw is not None
            and roll is None
            and self.arms[arm]["goal"] <= 0.05
            and opening <= 0.05
            and abs(angles[0]) >= FLIP_PITCH
            and abs(wrap_deg(angles[1] - alias[0])) <= ALIAS_DEG
        ):
            kept = angles[1]
            angles = (angles[0], wrap_deg(alias[1] + kept - alias[0]), angles[2])
        # The displayed yaw folds roll near vertical. Reuse the exact aim for the same request.
        same = all(abs(wrap_deg(a - b)) <= SAME_DEG for a, b in zip(angles, old))
        rotation = self.aim[arm] if same else rotation_of(*angles)
        allow_flip = roll is None and abs(angles[0]) >= FLIP_PITCH and opening >= 0.9 and self._open_for_grasp(arm)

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

        move = self._move(arm, target, rotation, angles, goal, path, dry_run, build, contact)
        if kept is not None and (move.moved or move.reached):
            move.notes.append(f"Kept the fingers' heading, yaw {angles[1]:.0f}. Pass roll=0 to turn to yaw {kept:.0f}.")
        return move

    def arc(self, arm, center, angle, *, axis=(0, 0, 1), grip=None, speed=None, dry_run=False):
        arm = self._arm(arm)
        center, angle = point_of(center), number(angle, "angle")
        if angle is None or not 0 < abs(angle) <= 180:
            raise Refused("Arc angle must be nonzero and within ±180 degrees")
        turn = axis_of(axis) * math.radians(angle)
        goal = None if grip is None else parse_opening(grip)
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

        return self._move(arm, end[:3, 3], rotation, angles_of(rotation), goal, "arc", dry_run, build)

    def _move(self, arm, target, rotation, angles, goal, path, dry_run, build, contact=False):
        before = self.pose(arm)

        def refused(reason, alternatives=()):
            result = R.Move(
                arm,
                False,
                False,
                tuple(map(float, target)),
                angles,
                tuple(map(float, before[:3, 3])),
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
            return result

        try:
            plan = build()
        except IKFailure as exc:
            return refused(exc.reason, exc.alternatives)
        except ValueError as exc:
            return refused(str(exc))
        if plan.raise_m:
            target = target + [0, 0, plan.raise_m]
        if plan.flipped:
            rotation = finger_flip(rotation)
        executed_angles = shown_angles(rotation) if plan.flipped else angles
        notes = list(plan.notes)
        if self.scene is not None and (warning := path_note(self, arm, plan, target, goal)):
            notes.append(warning)
        command = self.planner.pose(arm, plan.goal)
        actual = command
        steps, skipped = plan.estimated_steps, 0
        dropped = blocked = False
        lag_mm, halt = 0.0, ""
        if not dry_run:
            state = self.arms[arm]
            carry = self.holding[arm] and (goal is None or goal <= 0.05)
            descending = target[2] < before[2, 3] - DESCENT_M
            above = command[2, 3] + DESCENT_M if descending else -math.inf
            watch = MotionWatch(self, arm, carry, above, contact=contact)
            report = self._execute(plan, watch)
            steps, skipped = report.get("steps", steps), report.get("skipped", 0)
            halt = report.get("halt", "")
            if "release_note" in report:
                notes.append(report["release_note"])
            self.asked[arm], self.aim[arm] = executed_angles, rotation.copy()
            if plan.flipped:
                self.alias[arm] = (angles[1], executed_angles[1])
            elif self.alias[arm] and abs(wrap_deg(angles[1] - self.alias[arm][0])) <= ALIAS_DEG:
                self.alias[arm] = None
            actual = self.pose(arm)
            dropped = bool(carry and self.holding[arm] is False)
            if dropped or halt == "Dropped":
                notes.insert(
                    0, "The gripper closed on the way. What it held may have slipped out. Look before continuing."
                )
                if not contact and not descending and self.arms[arm]["opening"] <= DROP_READING:
                    halt = "Dropped"
            short = self.planner.pose(arm, report.get("command", self.target))[:3, 3] - actual[:3, 3]
            lag = float(np.linalg.norm(short))
            if halt == "Blocked" and watch.stall.lag > lag:
                short, lag = watch.stall.short, watch.stall.lag
            lag_mm = lag * 1000
            blocked = lag_mm > 1000 * BLOCK_LAG_M
            self.tips[arm] = self.short[arm] = None
            if blocked:
                way = held_way(short, target - before[:3, 3])
                notes.append(f"Held {way}, {lag_mm:.0f} mm behind its command.")
                rounded_lag = round(lag_mm)
                if not contact and not halt and rounded_lag > round(1000 * RAISE_LAG_M):
                    halt = "Blocked"
                if (
                    not contact
                    and way == "up"
                    and rounded_lag >= SUSPECT_LAG_MM
                    and target[2] <= before[2, 3] - DESCENT_M
                    and state["goal"] > 0.05
                    and state["opening"] >= 0.3
                    and self.arms[arm]["goal"] > 0.05
                ):
                    self.short[arm] = rounded_lag
                    if not halt and rounded_lag > round(1000 * OPEN_RAISE_LAG_M):
                        self.tips[arm] = rounded_lag
                        notes.append(
                            "The open fingertips may be resting on something. The next close here is refused once."
                        )
        err_mm = float(np.linalg.norm(actual[:3, 3] - target) * 1000)
        err_deg = math.degrees(angle_between(actual[:3, :3], rotation))
        return R.Move(
            arm,
            bool(dry_run) or (err_mm <= 1000 * REACH_M and err_deg <= REACH_DEG),
            not dry_run,
            tuple(target) if dry_run else _rounded(target),
            angles,
            tuple(actual[:3, 3]) if dry_run else _rounded(actual[:3, 3]),
            shown_near(actual[:3, :3], executed_angles),
            err_mm=err_mm,
            err_deg=err_deg,
            steps=steps,
            path=plan.kind,
            blocked=blocked,
            dropped=dropped,
            lag_mm=lag_mm,
            halt=halt,
            skipped=skipped,
            dry_run=bool(dry_run),
            notes=notes,
            steps_left=self.steps_left,
        )

    def gripper(self, arm, opening):
        arm, goal = self._arm(arm), parse_opening(opening)
        self.read_state()
        if goal <= 0.05 and self.tips[arm] is not None:
            rest, self.tips[arm] = self.tips[arm], None
            state = self.arms[arm]
            return R.Grip(
                arm,
                state["opening"],
                state["width_m"],
                False,
                goal=goal,
                steps_left=self.steps_left,
                refused=True,
                halt="Blocked",
                notes=[f"The last descent ended {rest} mm short. Check the fingertips before closing again."],
            )
        plan = self.planner.plan_gripper(arm, self.target, goal, self.arms[arm]["opening"])
        receipt = self._execute(plan, MotionWatch(self, arm))
        notes = []
        if goal <= 0.05:
            short, self.short[arm] = self.short[arm], None
            if short is not None and self.holding[arm]:
                notes.append(
                    f"it closed where the open descent stopped {short} mm short, held up on something: "
                    "check how it sits (its width, a picture) before carrying it far"
                )
        if "release_note" in receipt:
            notes.append(receipt["release_note"])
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
            halt=receipt.get("halt", ""),
        )

    def home(self, arm="both"):
        sides = selected_arms("both" if arm in ("all", None) else arm)
        self.read_state()
        try:
            plan = self.planner.plan_home(arm, self.target, self.start)
        except ValueError as exc:
            raise CallFailed("NotExecuted", str(exc)) from None
        held = [a for a in sides if self.holding[a]]
        self._execute(plan)
        drops = [f"{a}: the gripper closed on the way. Look for the object." for a in held if not self.holding[a]]
        offsets = {}
        for a in sides:
            self.tips[a] = self.short[a] = None
            pose = self.pose(a)
            offsets[a] = (
                float(np.linalg.norm(pose[:3, 3] - self.start_pose[a][:3, 3]) * 1000),
                math.degrees(angle_between(pose[:3, :3], self.start_pose[a][:3, :3])),
            )
            self.alias[a] = None
            self.asked[a], self.aim[a] = shown_angles(pose[:3, :3]), pose[:3, :3].copy()
        return R.Homing(
            offsets,
            steps=plan.estimated_steps,
            steps_left=self.steps_left,
            notes=drops + list(plan.notes),
            dropped=bool(drops),
        )

    def wait(self, n):
        try:
            n = int(n)
        except (ValueError, TypeError, OverflowError):
            raise Refused("wait(n): n is a whole number of steps, 1..200") from None
        if not 1 <= n <= 200:
            raise Refused("wait(n): n is a number of steps, 1..200")
        self.read_state()
        dt = self.config.control.step_s
        self._execute(MotionPlan(self.target, self.target, (), "wait", dt, wait_s=n * dt))
        return R.Waited(int(n), self.steps_left, step_s=dt)

    def to_world(self, cam, xy, *, z=None, pair=None):
        cam = check_cam(cam)
        names = [cam]
        if pair is not None:
            try:
                names.append(check_cam(pair[0]))
            except (IndexError, TypeError, KeyError):
                raise Refused("to_world(pair=(cam2, (x2, y2))): a pixel of the same point in another camera") from None
        return spot(self.refresh(names, geometry=True), cam, xy, z=z, pair=pair, check_cam=check_cam)

    def to_pixel(self, xyz, cam="head"):
        cam = check_cam(cam)
        px = self.refresh([cam], geometry=True)[cam].camera.pixel(point_of(xyz))
        return None if px is None else (round(px[0], 1), round(px[1], 1))

    def task(self):
        return R.TaskInfo(
            self.instruction,
            self.step,
            self.step_limit,
            {a: (_rounded(p[:3, 3], 3), shown_angles(p[:3, :3])) for a, p in self.start_pose.items()},
            self.task_name,
        )

    def state(self):
        self.read_state()
        arms = {}
        for arm, state in self.arms.items():
            pose, start = self.pose(arm), self.start_pose[arm]
            arms[arm] = R.ArmStatus(
                arm,
                _rounded(pose[:3, 3]),
                shown_angles(pose[:3, :3]),
                round(state["opening"], 3),
                float(state["goal"]),
                state["holding"],
                _rounded(state["joints"]),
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
            outlines = RobotHost._outlines(self, masks, cam)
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
        detail = f" ({', '.join(extras)})" if extras else ""
        what = ", ".join(names) + detail
        suffix = f" — {note}" if note else ""
        if tile and len(rendered) > 1:
            self.attach(
                "look",
                overlay.side_by_side([im for _, im in rendered]),
                f"look: {what}{suffix} (side by side)",
            )
            what += ", side by side"
        else:
            for cam, image in rendered:
                self.attach("look", image, f"look: {cam}{detail}{suffix}")
        return R.Picture(cams=names, what=what, notes=notes)
