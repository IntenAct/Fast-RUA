"""The only owner of CAN and USB. Commands run on the main thread of a spawned process."""

import contextlib
import json
import logging
import multiprocessing as mp
import os
import queue
import signal
import threading
import time
from contextlib import ExitStack
from uuid import uuid4

import cv2
import numpy as np

from ....benches.pose import angles_of
from ...franka.operator_stop import OperatorStop, TerminalStop
from ..__main__ import EpisodeSettings, home_plans, plan_return
from ..cameras import CalibratedCameras, oriented
from ..config import CAMERAS, CONFIG_DIR, load_config
from ..hardware.arm_state import bounded_hold
from ..hardware.rest import folded_sides, recover_rest, recovery_targets
from ..joint.control_loop import Cancelled, ControlLoop
from ..layout import BOTH_ARMS, LAYOUT
from ..motion.planner import Planner
from ..session import DualArmEpisode, DualArmSession, check_stop, connected
from .settings import episode_options, results


def startup_recovery(hw, planner, check_owner):
    """Preflight the entire return from the projected hold before any actuator command."""
    check_owner()
    positions = {k: state.position for k, state in hw.read(startup=True).items()}
    checker = planner.checker
    checker.check_workspace(LAYOUT.join(positions))
    folded = list(folded_sides(positions))
    if folded:
        side = BOTH_ARMS if len(folded) == 2 else folded[0]
        positions.update(recovery_targets(hw.config, side, positions, checker))
    targets = bounded_hold(positions, hw.config.joint_limits())
    checker.check(LAYOUT.join(positions))
    plan_return(planner, LAYOUT.join(targets), positions)
    check_owner()
    if folded:
        print(f"[piper] 折叠位置恢复 · {side}", flush=True)
        report = recover_rest(hw, side, checker, check_owner)
        if report["side"] != side or report["phase"] != "complete":
            raise RuntimeError(f"{side} 折叠位置恢复未完成")


def feedback(kin, positions):
    config = kin.robot_config
    geometry = config.geometry
    arms = {}
    for side, q in positions.items():
        tcp = kin.fk_rua_pose(side, q)
        base = kin.frames.station_to_world_point(kin._base(side))
        points = [base.tolist()] + [(base + kin.data.oMi[i].translation).tolist() for i in range(1, 7)]
        arms[side] = dict(
            points=points,
            tcp=tcp.tolist(),
            angles=angles_of(tcp[:3, :3]),
            joints_rad=list(q[:6]),
            opening_m=float(q[6] * config.arms[side].gripper_max_m),
            mount_rad=geometry.flange_roll_offset_rad,
        )
    return dict(floor=geometry.table_z, arms=arms)


def describe(kin, plans):
    target = feedback(kin, LAYOUT.split(plans[-1].goal))
    paths = {s: [] for s in LAYOUT.arms}
    for plan in plans:
        for t in np.linspace(0, plan.duration_s, min(120, 2 + int(plan.duration_s * 15))):
            for side, q in LAYOUT.split(plan.at_time(t)[0]).items():
                paths[side].append(kin.fk_rua_pose(side, q)[:3, 3].tolist())
    return dict(
        id=uuid4().hex,
        paths=paths,
        duration=sum(p.duration_s for p in plans),
        arms={s: dict(solution=v, target=v["tcp"]) for s, v in target["arms"].items()},
    )


class SharedSession(DualArmSession):
    """The normal episode owns its kernel, gateway and depth scene. The station retains the hardware."""

    def __init__(self, station, task, steps):
        super().__init__(station.config, task, allow_motion=True, step_limit=steps)
        self.station = station

    def _open_control(self, planner):
        self.stop_request.check()
        self.controller = self.station.controller
        return self.controller, self.station.cameras


class StationLoop(ControlLoop):
    def __init__(self, station):
        self.station = station
        super().__init__(station.hw, stop_requested=station.cancelled)

    def execute(self, plan, cancel_event=None):
        if self.station.action not in ("home", "startup"):
            self.station.plan = describe(self.station.planner.kin, [plan])
        if self.station.cancelled():
            raise OperatorStop("操作已取消")
        return super().execute(plan, cancel_event)


class SharedCameras(CalibratedCameras):
    """Serialize preview and model requests on the same worker pipes."""

    def __init__(self, *args):
        self.lock = threading.Lock()
        super().__init__(*args)

    def capture(self, names, step):
        with self.lock:
            return super().capture(names, step)

    def check_intrinsics(self):
        with self.lock:
            super().check_intrinsics()


class Station:
    def __init__(self, heartbeat, cancel, frames, status, startup_heartbeat):
        self.startup_heartbeat = startup_heartbeat
        self.heartbeat = heartbeat
        self.cancel = cancel
        self.frames = frames
        self.status = status
        self.bus = ExitStack()
        self.action = ""
        self.fault = self.camera_error = ""
        self.hw = self.controller = self.cameras = None
        self.preview_stop = threading.Event()
        self.guard = threading.Lock()
        self.stop = None
        self.plan = None
        self.home = None
        self.run = ""
        self.trace = None
        self.last_frame = 0
        self.stop_report = None
        self.episode = None

    def cancelled(self):
        heartbeat = self.startup_heartbeat if self.action == "startup" else self.heartbeat
        return (
            self.cancel.is_set()
            or time.monotonic() - heartbeat.value > 3
            or bool(self.fault or self.camera_error or (self.stop and self.stop.requested))
        )

    def watch(self):
        while True:
            time.sleep(0.04)
            if self.action not in ("startup", "enable", "home", "task"):
                continue
            if self.last_frame and time.monotonic() - self.last_frame > 3:
                self.camera_error = "相机预览超时，请重新连接"
            stop = self.stop
            if stop and not stop.requested and self.cancelled():
                stop.request(
                    self.fault or self.camera_error or ("网页停止" if self.cancel.is_set() else "控制心跳中断")
                )
                if self.action == "task":
                    os.kill(os.getpid(), signal.SIGUSR1)

    def preview(self):
        cam = self.cameras
        while not self.preview_stop.is_set():
            try:
                with cam.lock:
                    frames = cam.workers.capture(CAMERAS)
                data = {}
                for name, frame in frames.items():
                    rgb = oriented(frame, self.config.cameras[name], np.eye(4))[0]
                    data[name] = cv2.imencode(".jpg", rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 78])[1].tobytes()
                self.last_frame = time.monotonic()
                with contextlib.suppress(queue.Full):
                    self.frames.put_nowait((self.last_frame, data))
            except Exception as e:
                self.camera_error = str(e)
                return
            self.preview_stop.wait(0.04)

    def disconnect_cameras(self):
        if self.cameras:
            self.preview_stop.set()
            self.preview_thread.join()
            self.cameras.close()
            self.cameras = None

    def reconnect(self):
        self.disconnect_cameras()
        try:
            self.cameras = SharedCameras(self.config, self.planner.kin, self.controller)
            if self.controller:
                self.cameras.check_intrinsics()
        except Exception as e:
            if self.cameras:
                self.cameras.close()
                self.cameras = None
            self.camera_error = str(e)
            raise
        self.camera_error = ""
        self.last_frame = 0
        self.preview_stop.clear()
        self.preview_thread = threading.Thread(target=self.preview, daemon=True)
        self.preview_thread.start()

    def release(self):
        with self.guard:
            if self.controller:
                self.controller.close()
                self.controller = None
            self.bus.close()
            self.hw = None
        self.disconnect_cameras()
        self.fault = self.camera_error = ""
        self.home = self.plan = None
        self.episode = None  # The completed session also references the shared controller.
        self.last_frame = 0

    def prepare(self):
        self.config = load_config()
        if self.config.backend != "socketcan" or set(self.config.cameras) != set(CAMERAS):
            raise ValueError("需要 socketcan 真机配置和三路相机")
        if errors := self.config.site_blockers():
            raise ValueError(", ".join(errors))
        self.planner = Planner(self.config)
        self.reconnect()

    def connect(self):
        self.prepare()
        try:
            with self.guard:
                self.hw = self.bus.enter_context(connected(self.config))
        except BaseException:
            self.release()
            raise

    def require_owner(self):
        if self.cancelled():
            self.stop.request(self.camera_error or self.fault or "操作取消或控制心跳中断")
        check_stop(self.stop)

    def enable(self, *, startup=False):
        self.config.require_commissioned()
        self.cameras.check_intrinsics()
        self.require_owner()
        with self.guard:
            self.bus.close()
            self.hw = None
            self.hw = self.bus.enter_context(connected(self.config, motion=True))
            with self.stop.defer():
                if startup:
                    startup_recovery(self.hw, self.planner, self.require_owner)
                self.hw.enable(LAYOUT.arms, self.require_owner, self.planner.checker)
            self.controller = StationLoop(self).start()
            self.cameras.control = self.controller

    def startup(self):
        self.require_owner()
        self.prepare()
        deadline = time.monotonic() + 10
        while not self.last_frame:
            self.require_owner()
            if time.monotonic() > deadline:
                raise TimeoutError("等待首帧相机预览超时")
            time.sleep(0.04)
        self.enable(startup=True)
        self.require_owner()
        # Replan using the actual hold after takeover or recovery.
        with self.guard:
            plans = home_plans(self.controller, self.planner)
            self.plan = describe(self.planner.kin, plans)
        for plan in plans:
            self.require_owner()
            result = self.controller.execute(plan)
            if plan.grip_arm and result.get("outcome") != "open":
                raise RuntimeError(f"{plan.grip_arm} 夹爪打开未确认")
        states, _ = self.controller.snapshot()
        for side, goal in LAYOUT.split(plans[-1].goal).items():
            states[side].validate(enabled=True)
            if not states[side].within_hold(goal, self.config):
                raise RuntimeError(f"{side} 回零或开爪未确认")
        if self.controller.status != "HOLD":
            raise RuntimeError("双臂保持状态未确认")
        self.require_owner()
        print("[piper] 双臂已使能、开爪并回零，保持控制", flush=True)

    def task(self, task, c):
        defaults = json.loads((CONFIG_DIR / "piper.settings.example.json").read_text())
        # CLI environment overrides (including scripts) must not replace a confirmed web task.
        settings = EpisodeSettings(**(defaults | episode_options(c)))
        session = SharedSession(self, task, c["steps"])
        self.episode = DualArmEpisode(session, settings, results(c), stop=self.stop)
        self.run = self.episode.rec.dir.name
        self.plan = None
        with (self.episode.rec.dir / "trajectory.jsonl").open("w", buffering=1) as stream:
            with self.guard:
                self.trace = stream
            try:
                self.episode.run()
            finally:
                with self.guard:
                    self.trace = None
        if errors := self.episode.errors + session.errors:
            raise RuntimeError("\n".join(errors))

    def snapshot(self):
        with self.guard:
            if not self.hw:
                return {}
            if self.controller:
                states, _ = self.controller.snapshot()
            else:
                states, errors = self.hw.diagnostics()
                if errors:
                    raise RuntimeError(str(errors))
            positions = {s: a.position for s, a in states.items()}
            blockers = self.config.motion_blockers()
            if not self.controller:
                for side in folded_sides(positions):
                    j2, j3 = np.rad2deg(positions[side][1:3])
                    blockers.append(f"{side} 折叠下垂，J2 {j2:.2f}°、J3 {j3:.2f}°。手动使能前需要折叠恢复。")
            view = feedback(self.planner.kin, positions)
            links = self.hw.bus_status()
            for s, a in states.items():
                view["arms"][s].update(
                    powered=a.powered,
                    enabled=a.enabled,
                    channel=self.config.arms[s].channel,
                    can=links[s].get("state", "—"),
                )
            if self.trace:
                self.trace.write(
                    json.dumps(
                        dict(t=time.time(), view=view, plan=self.plan if self.plan is not self.recorded else None)
                    )
                    + "\n"
                )
                self.recorded = self.plan
            return dict(
                view=view,
                mode=self.controller.status if self.controller else "preview",
                blockers=blockers,
            )

    def publish(self):
        while True:
            try:
                data = self.snapshot()
            except Exception as e:
                self.fault = self.fault or str(e)
                data = {}
            episode = self.episode
            data.update(
                connected=bool(self.hw),
                enabled=bool(self.controller),
                fault=self.fault,
                camera_error=self.camera_error,
                plan=self.plan,
                home_id=self.plan["id"] if self.plan and self.home else None,
                action=self.action,
                run=self.run,
                report=self.stop_report,
                step=episode.session.step if episode else 0,
                turn=episode.turns if episode else 0,
            )
            with contextlib.suppress(queue.Full):
                self.status.put_nowait(data)
            time.sleep(0.1)

    def perform(self, action, data):
        if action == "startup" and not self.hw and not self.fault:
            return self.startup()
        if action == "release":
            return self.release()
        if action == "connect" and not self.hw and not self.fault:
            return self.connect()
        if not self.hw or self.fault:
            raise ValueError(self.fault or "请先连接设备")
        if action == "cameras":
            return self.reconnect()
        if self.cancelled() or time.monotonic() - self.last_frame > 3:
            raise ValueError("相机或网页连接未就绪")
        if action == "enable" and not self.controller:
            return self.enable()
        if not self.controller:
            raise ValueError("请先使能")
        if action == "preview_home":
            self.home = None
            plans = home_plans(self.controller, self.planner)
            self.plan = describe(self.planner.kin, plans)
            self.home = plans
            return self.plan
        if action == "home" and self.home and data.get("id") == self.plan["id"]:
            plans = self.home
            self.home = None
            for plan in plans:
                self.controller.execute(plan)
            return None
        if action == "task":
            self.home = None
            self.recorded = None
            return self.task(data["task"], data["config"])
        raise ValueError("当前状态无法执行该操作")

    def execute(self, action, data):
        self.stop = TerminalStop()
        self.action = action
        error = ""
        result = None
        try:
            if action in ("startup", "task", "home", "enable"):
                self.stop_report = None
            result = self.perform(action, data)
        except (OperatorStop, Cancelled):
            error = self.stop.reason or self.camera_error or self.fault or "操作已停止"
        except Exception as e:
            error = str(e) or type(e).__name__
        finally:
            self.stop.cleaning = True
            if error and action in ("startup", "enable"):
                label = "自动使能与回零" if action == "startup" else "使能"
                self.fault = error = f"{label}未完成：{error}。请现场核对电机及夹爪状态并释放控制"
                logging.error("[piper] %s", error)
            if self.controller and action in ("startup", "home", "task"):
                self.stop_report = self.controller.stop_owned_execution()
                self.stop_report["gripper"] = self.controller.gripper_in_flight
                if not self.stop_report["confirmed"] or self.stop_report["gripper"]:
                    self.fault = error + " 停止未确认或夹爪指令可能继续，请现场检查"
            self.action = ""
            self.stop = None
        return dict(error=error, result=result, report=self.stop_report)


def serve(pipe, heartbeat, cancel, frames, status, startup_heartbeat):
    os.setsid()
    frames.cancel_join_thread()
    status.cancel_join_thread()
    station = Station(heartbeat, cancel, frames, status, startup_heartbeat)

    def interrupt(*_):
        if station.stop and station.action == "task":
            station.stop.check()

    signal.signal(signal.SIGUSR1, interrupt)
    for method in (station.watch, station.publish):
        threading.Thread(target=method, daemon=True).start()
    try:
        while True:
            command = pipe.recv()
            if command is None:
                break
            pipe.send(station.execute(*command))
    except (EOFError, BrokenPipeError):
        pass
    finally:
        station.release()


class Robot:
    """One outstanding command. Stop and the heartbeat bypass the command pipe."""

    def __init__(self):
        ctx = mp.get_context("spawn")
        self.heartbeat = ctx.Value("d", 0)
        # Only the launcher owns startup. It cannot refresh a browser command lease.
        self.startup_heartbeat = ctx.Value("d", 0)
        self.cancel = ctx.Event()
        self.frames = ctx.Queue(2)
        self.status = ctx.Queue(2)
        self.pipe, child = ctx.Pipe()
        self.proc = ctx.Process(
            target=serve, args=(child, self.heartbeat, self.cancel, self.frames, self.status, self.startup_heartbeat)
        )
        self.proc.start()
        child.close()
        self.state = {}
        self.pending = ""
        self.error = ""
        self.images = {}
        self.frame_time = 0
        self.fps = 0
        self.last_status = time.monotonic()

    def update(self):
        if not self.proc.is_alive():
            self.error = "控制进程退出，停止状态未知，请现场检查"
            self.state = {}
            self.images = {}
            return
        if self.pending == "startup":
            now = time.monotonic()
            if now - self.startup_heartbeat.value > 3:
                self.cancel.set()
            self.startup_heartbeat.value = now
        while True:
            try:
                t, self.images = self.frames.get_nowait()
                if self.frame_time:
                    self.fps = round(1 / max(0.001, t - self.frame_time), 1)
                self.frame_time = t
            except queue.Empty:
                break
        while True:
            try:
                self.state = self.status.get_nowait()
                self.last_status = time.monotonic()
            except queue.Empty:
                break
        if time.monotonic() - self.last_status > 3 and self.pending in ("task", "home"):
            self.cancel.set()
            self.error = "控制器状态更新超时，正在请求停止，请现场核对"
        if self.pending and self.pipe.poll():
            reply = self.pipe.recv()
            self.pending = ""
            self.error = reply["error"]
            self.state["report"] = reply["report"]
            if reply["result"]:
                self.state["plan"] = reply["result"]
        if time.monotonic() - self.frame_time > 3 or not self.state.get("connected"):
            self.images = {}
            self.fps = 0

    def issue(self, name, data):
        if self.pending or not self.proc.is_alive():
            raise ValueError("控制器忙或已断开")
        self.cancel.clear()
        self.error = ""
        if name == "startup":
            self.startup_heartbeat.value = time.monotonic()
        self.pending = name
        self.pipe.send((name, data))

    def close(self):
        self.cancel.set()
        if self.proc.is_alive():
            self.pipe.send(None)
            self.proc.join()
        self.pipe.close()
        self.frames.close()
        self.status.close()
