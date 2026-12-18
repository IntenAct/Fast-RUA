# Adapted from PEAR for Fast-RUA (Apache-2.0).
"""Exercise the installed pyAgxArm parser using only in-memory python-can and the pinned SDK's test slave."""

import errno
import struct
import sys
import threading
import time
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import uuid4

import can
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "harness/src"))

from rua_harness.real.piper.config import load_config
from rua_harness.real.piper.hardware.arm_state import ActuatorFault, FeedbackError, FeedbackReader
from rua_harness.real.piper.hardware.arms import SocketCanHardware
from rua_harness.real.piper.hardware.rest import recover_rest
from rua_harness.real.piper.hardware.startup import StartupChecks
from rua_harness.real.piper.hardware.transmit import StrictCanSend
from rua_harness.real.piper.joint.control_loop import ControlLoop
from rua_harness.real.piper.layout import LAYOUT
from rua_harness.real.piper.motion.collision import CollisionChecker
from rua_harness.real.piper.motion.planner import Planner
from rua_harness.real.piper.session import connected


def verify_single(slave_type) -> None:
    print(StartupChecks.verify_sdk_revision())
    from pyAgxArm import AgxArmFactory, create_agx_arm_config

    config = load_config(mock=True)
    arm_config = config.arms["left"]
    channel = uuid4().hex
    slave = slave_type(channel)
    slave._joints_enabled = [True] * 6
    slave.start()
    bus = can.Bus(interface="virtual", channel=channel)
    done = threading.Event()

    def stream():
        while not done.wait(0.015):
            for frame in slave._standard_feedback_burst():
                bus.send(frame)
            bus.send(can.Message(arbitration_id=0x2A8, is_extended_id=False, data=bytes.fromhex("0000c35003e8c000")))

    worker = threading.Thread(target=stream, daemon=True)
    worker.start()
    try:
        spec = create_agx_arm_config(robot="piper", firmeware_version="v188", interface="virtual", channel=channel)
        arm = AgxArmFactory.create_arm(spec)
        try:
            arm._msg_mode.move_spd_rate_ctrl = arm_config.joint_speed_percent
            arm.connect()
            transmitter = StrictCanSend(arm)
            arm.set_joint_limits_enabled(True)
            gripper = arm.init_effector(arm.OPTIONS.EFFECTOR.AGX_GRIPPER)
            firmware = arm.get_firmware(timeout=2.0, min_interval=0.0)
            if not firmware or firmware.get("software_version") != arm_config.firmware_version:
                raise RuntimeError(f"Unexpected virtual firmware {firmware}")
            time.sleep(0.15)
            timeout = config.control.state_timeout_s
            reader = FeedbackReader(arm, gripper, arm_config, timeout)
            joint, grip = arm._parser.joint_12, gripper.get_gripper_status()
            stamps = joint.timestamp, grip.timestamp
            time.sleep(0.05)
            if (
                stamps != (joint.timestamp, grip.timestamp)
                or joint is arm._parser.joint_12
                or grip is gripper.get_gripper_status()
            ):
                raise RuntimeError("SDK did not publish independent joint and gripper samples")
            state = reader.read()
            state.validate(enabled=True)
            if any(state.position[:6]) or abs(state.position[-1] - 0.5) > 1e-9 or abs(state.effort[-1] - 1) > 1e-9:
                raise RuntimeError(f"Unexpected virtual feedback {state}")
            if set(transmitter.counts) != {0x4AF}:
                raise RuntimeError(f"Unexpected frame before control {transmitter.counts}")
            arm.move_j([0.0] * 6)
            gripper.move_gripper_m(value=0.05, force=1.0)
            if not {0x155, 0x156, 0x157, 0x159} <= set(transmitter.counts):
                raise RuntimeError(f"Missing joint or gripper command on virtual bus {transmitter.counts}")
            with patch.object(transmitter.bus, "send", side_effect=OSError(errno.ENOBUFS, "virtual queue full")):
                try:
                    gripper.move_gripper_m(value=0.05, force=1.0)
                except RuntimeError:
                    if not transmitter.fault:
                        raise
                else:
                    raise RuntimeError("Virtual send failure was silently ignored")
            done.set()
            worker.join(1)
            time.sleep(timeout + 0.1)
            try:
                reader.read()
            except FeedbackError:
                print(
                    f"Virtual CAN OK. Firmware {firmware['software_version']}, 50 mm opening, stale feedback rejected."
                )
            else:
                raise RuntimeError("Stale feedback was accepted")
        finally:
            arm.disconnect()
    finally:
        done.set()
        worker.join(1)
        bus.shutdown()
        slave.stop()


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def verify_station(config, followers):
    """Replay a folded pair through the web startup, with no camera or browser required."""
    from rua_harness.real.piper.web.robot import Station

    station = Station(SimpleNamespace(value=0), threading.Event(), None, None, SimpleNamespace(value=time.monotonic()))
    station.config = config
    station.planner = Planner(config)
    station.cameras = Mock()
    station.preview_thread = Mock()
    station.last_frame = time.monotonic()
    done = threading.Event()

    def monitor():
        while not done.wait(0.04):
            station.last_frame = station.startup_heartbeat.value = time.monotonic()

    heartbeat = threading.Thread(target=monitor)
    heartbeat.start()
    with patch.object(station, "prepare"):
        try:
            result = station.execute("startup", {})
            require(not result["error"] and result["report"]["confirmed"], result)
            states, _ = station.controller.snapshot()
            for side, state in states.items():
                state.validate(enabled=True)
                np.testing.assert_allclose(state.position, (0,) * 6 + (1,), atol=2e-5)
                ids = [m.arbitration_id for m in followers[side].host_frames]
                require(ids.count(0x471) == 1, ids)
        finally:
            done.set()
            heartbeat.join()
            station.release()
    print("Virtual station folded startup, open grippers and zero hold OK.")


def verify_pair(slave_type, *, rest=False, passive=False, query=False, station=False):
    StartupChecks.verify_sdk_revision()
    from pyAgxArm import create_agx_arm_config

    class Follower(slave_type):
        """Echo the joint pair payloads at ideal position, with independent width and enable feedback."""

        def __init__(self, channel):
            super().__init__(channel)
            self._ctrl_mode = self._mode_feedback = 0
            self.teaching_feedback = None
            self.position = [bytes(8) for _ in range(3)]
            if rest:
                self.position[0] = bytes(4) + (-2000).to_bytes(4, "big", signed=True)
                self.position[1] = (1400).to_bytes(4, "big") + bytes(4)
            self.gripper = (100000).to_bytes(4, "big") + bytes(4)
            self.pause = threading.Event()
            self.powered = False

        def _apply_host_command(self, aid, data):
            super()._apply_host_command(aid, data)
            with self._state_lock:
                if aid == 0x471:
                    self.powered = True
                if 0x155 <= aid <= 0x157 and (not rest or self.powered):
                    self.position[aid - 0x155] = data
                elif aid == 0x159:
                    self.gripper = data[:6] + bytes([64, 0])

        def _master_feedback_messages(self):
            frames = super()._master_feedback_messages()
            with self._state_lock:
                if self.teaching_feedback is not None:
                    frames[0].data[:4] = self.teaching_feedback
                for frame, data in zip(frames[-3:], self.position, strict=True):
                    frame.data = bytearray(data)
                frames.append(can.Message(arbitration_id=0x2A8, is_extended_id=False, data=self.gripper))
            return frames

        def stream(self):
            while not self._stop.wait(0.012):
                if not self.pause.is_set():
                    for frame in self._standard_feedback_burst():
                        self._send_and_record(frame)

    config = load_config(mock=True)
    config.backend = "socketcan"
    config.calibration_review = {"status": "verified"}  # Synthetic camera poses on the in-memory bus.
    for side, arm in config.arms.items():
        arm.adapter_serial = side
    control = config.control
    devices = {arm: uuid4().hex for arm in LAYOUT.arms}
    channels = {c.channel: devices[arm] for arm, c in config.arms.items()}

    def virtual_spec(*, robot, firmeware_version, interface, channel):
        return create_agx_arm_config(
            robot=robot, firmeware_version=firmeware_version, interface="virtual", channel=channels[channel]
        )

    def virtual_link(arm, snapshot):
        return {"channel": channels[arm.channel], "state": "VIRTUAL"}

    with ExitStack() as stack:
        followers = {arm: Follower(channel) for arm, channel in devices.items()}
        if station:
            for name, angles, width in (
                ("left", (3993, -2080, 2080, 18793, 22092, -18015), 99500),
                ("right", (-1335, -2166, 1707, -6341, 22149, 3640), 96500),
            ):
                followers[name].position = [struct.pack(">ii", *angles[i : i + 2]) for i in range(0, 6, 2)]
                followers[name].gripper = struct.pack(">II", width, 0)
        for follower in followers.values():
            follower.start()
            thread = threading.Thread(target=follower.stream, daemon=True)
            thread.start()
            stack.callback(thread.join, 1)
            stack.callback(follower.stop)

        # Exercise production paths through the SDK. No system CAN enumeration or real interfaces.
        stack.enter_context(patch("pyAgxArm.create_agx_arm_config", new=virtual_spec))
        links = {name: virtual_link(arm, {}) for name, arm in config.arms.items()}
        stack.enter_context(patch.object(StartupChecks, "reserve", return_value=links))
        if station:
            return verify_station(config, followers)
        if passive:
            left = followers["left"]
            with left._state_lock:
                left._joints_enabled = [True] * 6
                left.gripper = left.gripper[:6] + bytes([64, 0])
                # ctrl_mode, arm_status, mode_feedback, teach_status as seen on the D435 rig.
                left.teaching_feedback = bytes([2, 0, 0, 2])
            with connected(config) as hw:
                for status, teach in ((0, 2), (0x0B, 1)):
                    with left._state_lock:
                        left.teaching_feedback = bytes([2, status, 0, teach])
                    time.sleep(0.08)
                    states, errors = hw.diagnostics()
                    require(not errors, errors)
                    sample = states["left"]
                    require(sample.teaching and sample.powered and not sample.enabled, sample)
                    require(sample.status == (status, 0, teach), sample)
                    require(states["right"].mode == (0, 0), states["right"])
                    try:
                        hw.read(startup=True)
                    except ActuatorFault:
                        pass
                    else:
                        raise RuntimeError("Teaching was accepted by the motion reader")
            require(all(not follower.host_frames for follower in followers.values()), "Unexpected passive write")
            print("Virtual passive teaching and standby check OK, zero transmitted frames.")
            return
        hw = SocketCanHardware(control, config)
        hw.connect(allow_motion=not query, query_firmware=query)
        stack.callback(hw.shutdown)
        time.sleep(0.12)
        baseline = hw.read(startup=True)
        require(not any(s.enabled for s in baseline.values()), baseline)
        for tx in hw.transmitters.values():
            require(set(tx.counts) == {0x4AF}, "Unexpected preflight frame")
        if query:
            require(all(version == "S-V1.8-8" for version in hw.firmware.values()), hw.firmware)
            require(
                all({m.arbitration_id for m in f.host_frames} == {0x4AF} for f in followers.values()),
                "Unexpected write",
            )
            print("Virtual firmware check OK, query frames only.")
            return
        checker = CollisionChecker(config.geometry)
        if rest:
            result = recover_rest(hw, "both", checker, lambda: None)
            require(result["phase"] == "complete", result)
            for side in LAYOUT.arms:
                np.testing.assert_allclose(result["after"][side], result["target"][side], atol=2e-5)
            print("Virtual folded recovery OK.")
        hw.enable(LAYOUT.arms, lambda: None, checker)
        for follower in followers.values():
            ids = [m.arbitration_id for m in follower.host_frames]
            require(ids.count(0x471) == 1, ids)
            require(ids.index(0x157) < ids.index(0x471) < ids.index(0x159), ids)
        print("Virtual paired enable and takeover OK.")
        if rest:
            return
        # An already enabled pair must be adoptable without sending another command.
        counts = [t.counts.copy() for t in hw.transmitters.values()]
        hw.enabled.clear()
        hw.last_target.clear()
        hw.enable(LAYOUT.arms, lambda: None, checker)
        require(counts == [t.counts for t in hw.transmitters.values()], "Writes during takeover")
        planner = Planner(config)
        loop = ControlLoop(hw).start()
        stack.callback(loop.close)
        _, start = loop.snapshot()
        target = planner.pose("left", start)
        target[2, 3] += 0.02
        move = planner.plan_goto("left", start, target, path="line", grip=0.75)
        report = loop.execute(move)
        require(report["outcome"] == "reached", report)
        state, _ = loop.snapshot()
        np.testing.assert_allclose(state["left"].position, move.goal[:7], atol=0.001)
        require(hw.transmitters["right"].counts == counts[1], "Unexpected right arm writes")
        counts = [t.counts.copy() for t in hw.transmitters.values()]
        followers["right"].pause.set()
        time.sleep(control.state_timeout_s + 0.2)
        require(loop.fault and loop.status == "FAULT", loop.status)
        require(counts == [t.counts for t in hw.transmitters.values()], "Writes during stale status")
        print("Virtual line with synchronized gripper, silent peer, and stale-bus fault OK.")


if __name__ == "__main__":
    # The pinned SDK ships its reference simulator in the source tree only.
    sys.path.insert(0, str(Path(sys.prefix) / "virtual-can"))
    from tests.slaves.piper_can_slave import PiperCanSlave as CanSlave

    verify_single(CanSlave)
    verify_pair(CanSlave, passive=True)
    verify_pair(CanSlave, query=True)
    verify_pair(CanSlave)
    verify_pair(CanSlave, rest=True)
    verify_pair(CanSlave, rest=True, station=True)
