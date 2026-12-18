"""piper lifecycle integration with the normal kernel, records and operator stop."""

from __future__ import annotations

import copy
import json
import time
from contextlib import ExitStack, closing, contextmanager
from types import SimpleNamespace
from uuid import uuid4

from ...kernel.host import CallFailed
from ...runtime.llm import GatewayError
from ...runtime.session import Session
from ...vision.cameras import check_cam
from ...vision.rgbd import DepthScene
from ..franka.operator_stop import OperatorEpisode, OperatorStop, TerminalStop
from .cameras import CalibratedCameras, RealSenseWorkers, SimulatedCameras, calibrated_views
from .config import CAMERAS
from .hardware.arm_state import FeedbackError
from .hardware.arms import SimulatedHardware, SocketCanHardware
from .host import DualArmHost, closing_yaw
from .joint.control_loop import ControlLoop
from .layout import LAYOUT
from .motion.planner import Planner


def check_stop(stop):
    if stop.requested:
        raise OperatorStop(stop.reason)


@contextmanager
def connected(config, *, motion=False, query_firmware=False):
    """Share the exact connection and teardown paths between diagnostics and episodes."""
    if config.backend == "simulated":
        hw = SimulatedHardware(config.control, config)
        hw.connect()
    else:
        hw = SocketCanHardware(config.control, config)
        hw.connect(allow_motion=motion, query_firmware=query_firmware)
    try:
        deadline = time.monotonic() + 2
        while True:
            states, errors = hw.diagnostics()
            if len(states) == 2:
                break
            if time.monotonic() > deadline:
                raise FeedbackError(f"Incomplete piper startup feedback: {errors}")
            time.sleep(config.control.control_period_s)
        yield hw
    finally:
        hw.shutdown()


def enable(hw, planner, stop):
    with stop.defer():
        hw.enable(LAYOUT.arms, lambda: check_stop(stop), planner.checker)
        check_stop(stop)
        return ControlLoop(hw, stop_requested=lambda: stop.requested)


FINISH_REMINDER = (
    "\nThe episode is ungraded. If the requested result is now visible, call the separate native finish tool "
    "with status and summary only. Keep the final pose. Do not repeat completed motions."
)

RELEASE_CHECK = (
    "Check the latest pictures against the entire task. If the requested result is visible, "
    "call finish(status='done', summary=...) now. For placement, the object can protrude above "
    "the rim. Do not regrasp, adjust the view or return home just to confirm a visible result. "
    "Only if a required condition is missing or obscured, call continue_task with a specific reason. "
    "Python is unavailable during this check."
)

CONTINUE_TASK = {
    "type": "function",
    "function": {
        "name": "continue_task",
        "description": "Resume on the next turn only if a required part of the task remains unmet or unseen.",
        "parameters": {
            "type": "object",
            "properties": {"reason": {"type": "string", "description": "Which required outcome is missing and why?"}},
            "required": ["reason"],
            "additionalProperties": False,
        },
    },
}


def compact_diagnostics(messages):
    """Shorten repeated planner notes in the wire copy only. Keep the latest tool result verbatim."""
    tools = [i for i, m in enumerate(messages) if m["role"] == "tool"]
    if len(tools) < 2:
        return messages
    latest_has_reminder = messages[tools[-1]]["content"].endswith(FINISH_REMINDER)
    notes = {}
    compact = messages.copy()
    saved = 0
    for i in tools[:-1]:
        text = messages[i]["content"]
        lines = (text.removesuffix(FINISH_REMINDER) if latest_has_reminder else text).split("\n")
        for j, line in enumerate(lines):
            if not line.startswith("  note: ") or len(line) < 80:
                continue
            if line in notes:
                lines[j] = f"  note: see #{notes[line]}"
            else:
                notes[line] = len(notes) + 1
                lines[j] = f"  note #{notes[line]}: {line[8:]}"
        short = "\n".join(lines)
        if short != text:
            compact[i] = messages[i] | {"content": short}
            saved += len(text) - len(short)
    return compact if saved > 0 else messages


def _tool_arguments(fn):
    try:
        args = json.loads(fn["arguments"])
    except (ValueError, TypeError):
        return {}
    return args if isinstance(args, dict) else {}


class DualArmEpisode(OperatorEpisode):
    finishing = False
    _report_attempts = 0
    _compact_history = False
    _review_turn = None
    _resume_after = None
    _review_errors = 0

    def _ask_model(self, messages):
        if self._compact_history:
            return super()._ask_model(compact_diagnostics(messages))
        try:
            return super()._ask_model(messages)
        except GatewayError as exc:
            if (
                self.s.script
                or self.s.api != "openai"
                or exc.kind != "refused"
                or exc.status != 400
                or "maximum context length" not in str(exc).lower()
            ):
                raise
            compact = compact_diagnostics(messages)
            if compact is messages:
                raise
        # Only retry the rejected model request. Never replay a tool call or start a new task.
        self.stop.check()
        self._compact_history = True
        self.rec.event({"kind": "context_compacted", "turn": self.turns + 1})
        return super()._ask_model(compact)

    def _progress_event(self, row):
        if row.get("kind") == "operator_stop" and self.session.enable_uncertain:
            # The terminal handler has no controller yet. Keep its JSON and event in sync.
            row["arm"].update(status="enable_interrupted", confirmed=False)
        super()._progress_event(row)

    def _answer_inner(self, call):
        # A malformed final report still ends the action phase. Never dispatch
        # code supplied as a finish argument or let a repair move the robot.
        fn = call["function"]
        if self.finish is None and not self.finishing and fn["name"] != "finish":
            if self._review_turn is not None:
                return self._review_answer(fn)
            if self._resume_after is not None and self.turns == self._resume_after:
                return "Not run. Wait for the next reply before using Python."
        if fn["name"] == "finish" and self.finish is None:
            self.finishing = True
            self.tools = [tool for tool in self.tools if tool["function"]["name"] == "finish"]
            args = _tool_arguments(fn)
            valid = self.tools[0]["function"]["parameters"]["properties"]["status"]["enum"]
            if (
                set(args) != {"status", "summary"}
                or args["status"] not in valid
                or not isinstance(args["summary"], str)
                or not args["summary"].strip()
            ):
                return self._report_error()
        elif self.finishing and self.finish is None:
            return self._report_error()
        return super()._answer_inner(call)

    def _review_answer(self, fn):
        # Do not accept a decision bundled with the release, before the fresh pictures.
        if self.turns == self._review_turn:
            return RELEASE_CHECK
        if fn["name"] == "continue_task":
            args = _tool_arguments(fn)
            if set(args) == {"reason"} and isinstance(args["reason"], str) and args["reason"].strip():
                self.rec.event({"kind": "release_continue", "turn": self.turns, "reason": args["reason"]})
                self.tools = self.session.tools()
                self._review_turn = None
                self._resume_after = self.turns
                return "Python is available next turn. Address only the missing requirement."
        self._review_errors += 1
        if self._review_errors > 2:
            raise ValueError("Invalid release check after two corrections. No further actions were executed.")
        return RELEASE_CHECK

    def _report_error(self):
        self._report_attempts += 1
        if self._report_attempts > 2:
            raise ValueError("Invalid finish report after two corrections. No further actions were executed.")
        return (
            "Motion ended. The finish tool has no code parameter. Call the native finish tool "
            'with only two string arguments: {"status": "done", "summary": "<what you verified>"} '
            "(or status stuck, keep_partial, or no_budget if incomplete)."
        )

    def _cell(self, code):
        host = self.session.host
        host.preview_reminder = ""
        answer = super()._cell(code)
        if self.s.script:
            return answer
        # A cell may assign a preview to a variable without printing the result.
        if host.preview_reminder and host.preview_reminder not in answer:
            answer += "\n" + host.preview_reminder
        if host.released_arms and not self.session.over:
            # Let the current cell complete its retreat, then take a fresh view
            # even when the model only requested pictures before opening.
            arms = sorted(host.released_arms)
            host.released_arms.clear()
            self.stop.check()
            host.look("all", tile=True, note="after release, check the task result")
            self._review_turn = self.turns
            self._review_errors = 0
            self.tools = [t for t in self.tools if t["function"]["name"] == "finish"] + [CONTINUE_TASK]
            self.rec.event({"kind": "release_check", "turn": self.turns, "step": self.session.step, "arms": arms})
            task = self.session.instruction
            return answer + f"\nPossible release by {', '.join(arms)}. Task: {task!r}. " + RELEASE_CHECK
        if not self.session.step:
            return answer
        # The SFT policy also saw auto-graded simulators. A fresh tool turn does
        # not imply that the last movement failed or needs to be repeated.
        return answer + FINISH_REMINDER

    def _setup(self):
        super()._setup()
        if self.s.script:
            # A scripted run cannot adapt later cells to an earlier failure.
            record = self.rec.cell

            def record_script_cell(number, code, row):
                record(number, code, row)
                if row.get("error"):
                    raise RuntimeError(f"Script cell {number} failed: {row['error']}")

            self.rec.cell = record_script_cell


class PerceptionSnapshot:
    """One stationary observation. No hardware handle survives into the script."""

    def __init__(self, config, kin, replay):
        from .calibration import _receive, load_verification

        if replay is None:
            with connected(config, motion=False) as hw, closing(RealSenseWorkers(config.cameras)) as workers:
                frames, positions = _receive(hw, kin, workers, CAMERAS)
        else:
            frames, positions, _, _ = load_verification(replay, config)
        self.views = calibrated_views(config, kin, frames, positions, 0)
        self.positions = positions

    def snapshot(self):
        states = {arm: SimpleNamespace(position=q) for arm, q in self.positions.items()}
        return states, LAYOUT.join(self.positions)

    def capture(self, names, step):
        return {name: self.views[name] for name in names}


class DualArmSession(Session):
    bench = "piper"
    proxy = "rua_harness.real.piper.proxy"
    deadline_budgets = 1

    def __init__(
        self,
        config,
        instruction,
        *,
        task_name="task",
        step_limit=1000,
        allow_motion=False,
        perception_only=False,
        replay=None,
    ):
        super().__init__({"task_name": task_name})
        self.config, self._instruction, self._step_limit = config, instruction, step_limit
        if replay is not None and not perception_only:
            raise ValueError("--replay requires --perception-only")
        if perception_only and (allow_motion or config.backend != "socketcan"):
            raise ValueError("--perception-only requires a physical site without motion authorization")
        self.perception_only, self.replay = perception_only, replay
        self.physical = config.backend == "socketcan" and replay is None
        if self.physical and not (allow_motion or perception_only):
            raise ValueError("Physical episodes require --allow-motion")
        if step_limit is not None and step_limit < 1:
            raise ValueError("step_limit must be positive")
        self.episode_id = uuid4().hex
        self.resources = ExitStack()
        self.host = self.controller = self.operator_stop = None
        self.enable_uncertain = False
        self.stop_request = TerminalStop()

    def _open_control(self, planner):
        camera_type = CalibratedCameras if self.physical else SimulatedCameras
        cameras = camera_type(self.config, planner.kin, None)
        self.resources.callback(cameras.close)
        self.stop_request.check()
        if self.physical:
            cameras.check_intrinsics()
        hw = self.resources.enter_context(connected(self.config, motion=True))
        try:
            self.controller = enable(hw, planner, self.stop_request)
        except BaseException:
            if hw.pending_enable is not None and hw.enable_uncertain():
                self.enable_uncertain = True
                self.errors.append("Interrupted enable. Check motor power and arm state on site.")
                self.rec.event({"kind": "piper_enable_uncertain", "side": hw.pending_enable})
            raise
        self.resources.callback(self.controller.close)
        self.controller.start()
        cameras.control = self.controller
        return self.controller, cameras

    def open(self, settings, rec, attach):
        self.rec = rec
        if self.perception_only:
            if errors := self.config.site_blockers():
                raise ValueError(", ".join(errors))
        else:
            self.config.require_commissioned()
        planner = Planner(self.config)
        scene = None
        if settings.sam3_url or self.perception_only:
            if errors := self.config.calibration_blockers():
                raise ValueError(", ".join(errors))
        if settings.sam3_url:
            scene = DepthScene(
                settings.sam3_url,
                cams=list(CAMERAS),
                check_cam=check_cam,
                log=rec.event,
                closing_yaw=closing_yaw,
                table_z=self.config.geometry.table_z,
            )
            self.resources.callback(scene.close)
        self.perception = scene is not None
        if self.perception_only:
            self.stop_request.check()
            source = cameras = PerceptionSnapshot(self.config, planner.kin, self.replay)
        else:
            source, cameras = self._open_control(planner)
        self.host = DualArmHost(
            planner,
            source,
            cameras,
            self.instruction,
            task_name=self.info["task_name"],
            step_limit=self.step_limit,
            scene=scene,
            stop=self.stop_request,
            log=rec.event,
            attach=attach,
            record_state=rec.state,
        )
        rec.state({"step": 0, "arms": self.host.arms, "episode_id": self.episode_id})

    def close(self):
        self.resources.close()

    def conclude(self, timeout_s):
        if self.controller is not None:
            result = self.controller.stop_owned_execution()
            self.rec.event({"kind": "piper_stop", **result, "max_cycle_s": self.controller.max_cycle_s})
            if not result["confirmed"]:
                self.errors.append(f"piper stop unconfirmed: {result}")
        if self.host and (reason := self.host.motion_stats["stop_reason"]):
            self.errors.append(f"Motion stalled: {reason}")
        return self.verdict

    def prompt_variant(self):
        return None if self.perception else "no_sam3"

    def record_name(self):
        return f"piper-{self.info['task_name']}"

    def dispatch(self, name, args, kwargs):
        self.stop_request.check()
        if self.perception_only and name not in (
            "state",
            "task",
            "look",
            "image",
            "depth",
            "camera",
            "to_pixel",
            "to_world",
            "find",
            "measure",
            "things",
        ):
            raise CallFailed("NotExecuted", f"robot.{name} is disabled in perception-only mode")
        return self.host.dispatch(name, args, kwargs)

    @property
    def over(self):
        return self.host is not None and (
            self.host.over or (self.controller is not None and self.controller.fault is not None)
        )

    @property
    def step(self):
        return self.host.step if self.host else 0

    @property
    def step_limit(self):
        return self._step_limit

    @property
    def instruction(self):
        return self._instruction

    @property
    def verdict(self):
        return {"success": None, "step": self.step, "step_limit": self.step_limit}

    def card(self, settings):
        g = self.config.geometry
        mode = "physical" if self.physical else "offline mock with synthetic RGB-D"
        if self.perception_only:
            mode = "read-only RGB-D replay" if self.replay else "read-only physical RGB-D snapshot"
        bases = [
            self.host.planner.kin.frames.station_to_world_point([0, sign * g.base_spacing_m / 2, 0]).round(5).tolist()
            for sign in (1, -1)
        ]
        widths = {a: self.config.arms[a].gripper_max_m for a in LAYOUT.arms}
        text = (
            f"# Task card\n\n{self.instruction!r}\n\n"
            f"AgileX piper, {mode}. World +X forward, +Y left, +Z up. Left and right bases in metres are {bases}. Table z = {g.table_z:.5f} m.\n"
            f"TCP offset {g.tcp_z_offset_m:g} m. Maximum jaw widths (m) {widths}.\n"
            f"World TCP bounds in metres (X, Y, Z) {g.workspace_bounds_m}. "
            f"TCP speed limit {self.config.control.default_speed_m_s:g} m/s.\n"
            f"Available cameras {list(self.config.cameras)}. Start poses for robot.home()\n{self.host.task()}\n"
            "End with a native finish call, e.g. " + '{"status":"done","summary":"what was verified"}. '
            "Finishing keeps the arm and jaw targets. There is no automatic grader.\n"
        )
        if errors := self.config.calibration_blockers():
            text += "Only use RGB images for uncalibrated cameras. " + ", ".join(errors) + "\n"
        return text, {
            "task": self.info["task_name"],
            "episode_id": self.episode_id,
            "world_axes": ["forward", "left", "up"],
            "physical_hardware": self.physical,
            "depth": True,
            "skill": False,
        }

    def start_pictures(self):
        return [(name, view.image) for name, view in self.host.observations.items()]

    def frames(self):
        try:
            return {cam: view.image for cam, view in self.host.refresh(self.config.cameras).items()}
        except Exception as exc:
            self.rec.event({"kind": "frames_failed", "error": str(exc)})
            return {}

    def over_text(self):
        if self.host and self.host.motion_stats["stop_reason"]:
            return f"piper stopped at step {self.step}. {self.host.motion_stats['stop_reason']}"
        return f"piper ended at step {self.step}. Task success is ungraded."

    def report(self, finish):
        return {
            "agent_report": finish,
            "evaluation": {"source": "none"},
            "success": None,
            "episode_id": self.episode_id,
            "world_axes": ["forward", "left", "up"],
            "physical_hardware": self.physical,
            "perception_only": self.perception_only,
            "replay": str(self.replay) if self.replay else None,
            "operator_stop": self.operator_stop,
            "motion_diagnostics": self.host.motion_stats if self.host else None,
        }

    def tools(self):
        tools = copy.deepcopy(super().tools())
        finish = next(t["function"] for t in tools if t["function"]["name"] == "finish")
        finish["description"] = "End the episode with two string arguments, status and summary. Use done when verified."
        finish["parameters"]["additionalProperties"] = False
        status = finish["parameters"]["properties"]["status"]
        status["enum"].insert(0, "done")
        status["description"] = "Use done for a verified result, otherwise say why you stopped."
        return tools

    def nudge_text(self):
        return "Choose an available tool. If the task is complete, call finish with a summary of what you observed."

    def finished_text(self):
        return "Episode ended. Your report was recorded."

    def timing_note(self):
        return (
            f"one action step is {self.config.control.step_s:g} s. The robot stays live while you think. "
            "After verifying completion, end immediately with a separate native finish tool call. "
            "Never put finish inside Python or return home unless requested."
        )
