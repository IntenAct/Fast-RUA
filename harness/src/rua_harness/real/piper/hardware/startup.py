# Adapted from PEAR for Fast-RUA (Apache-2.0).
"""Read-only identity checks and shared advisory locks, acquired before opening either SDK bus."""

import fcntl
import json
import os
import re
import subprocess
from contextlib import ExitStack
from importlib import metadata
from pathlib import Path


class LinkFault(RuntimeError):
    """A successfully observed link or adapter is unsuitable for control."""


class StartupChecks:
    @staticmethod
    def usb_identity(device):
        for node in (device.resolve(), *device.resolve().parents):
            if (node / "idVendor").exists():
                keys = ("serial", "product", "idVendor", "idProduct")
                return {key: (node / key).read_text().strip() for key in keys if (node / key).exists()} | {
                    "usb_path": node.name
                }
        return {}

    @staticmethod
    def usb_bus_info(channel):
        # Full USB interface name used by the other controller's ethtool bus-info mapping.
        device = (Path("/sys/class/net") / channel / "device").resolve()
        for node in (device, *device.parents):
            if re.fullmatch(r"\d+-\d+(?:\.\d+)*:\d+\.\d+", node.name):
                return node.name
        return None

    @classmethod
    def inventory(cls):
        interfaces, cameras = {}, {}
        for node in sorted(Path("/sys/class/net").iterdir()):
            if (node / "type").read_text().strip() == "280":
                interfaces[node.name] = cls.usb_identity(node / "device") | {
                    "bus_info": cls.usb_bus_info(node.name),
                    "state": (node / "operstate").read_text().strip(),
                }
        for node in sorted(Path("/sys/class/video4linux").glob("*")):
            identity = cls.usb_identity(node / "device")
            usb_serial = identity.pop("serial", None)
            cameras.setdefault(usb_serial or node.name, identity | {"usb_serial": usb_serial, "nodes": []})[
                "nodes"
            ].append("/dev/" + node.name)
        info = {"can": interfaces, "usb_cameras": cameras}
        try:
            info["realsense"] = cls.realsense_devices()
        except (ImportError, RuntimeError, OSError) as exc:
            info["realsense_error"] = str(exc)
        return info

    @staticmethod
    def realsense_devices():
        """The camera serial that enable_device accepts differs from its USB ASIC serial."""
        import pyrealsense2 as rs

        context = rs.context()
        keys = {
            "serial": rs.camera_info.serial_number,
            "usb_serial": rs.camera_info.asic_serial_number,
            "model": rs.camera_info.name,
            "firmware": rs.camera_info.firmware_version,
        }
        return [
            {name: device.get_info(key) for name, key in keys.items() if device.supports(key)}
            for device in context.query_devices()
        ]

    @classmethod
    def verify_sdk_revision(cls):
        try:
            from pyAgxArm.protocols.can_protocol.drivers.core.table_driven import TableDriven
        except ImportError as error:
            raise RuntimeError("Install pyAgxArm with scripts/install/piper/install.sh") from error
        if not getattr(TableDriven, "SNAPSHOT_FIELDS", None):
            raise RuntimeError("Reinstall pyAgxArm with scripts/install/piper/install.sh for atomic feedback")
        try:
            version = metadata.version("pyAgxArm")
        except metadata.PackageNotFoundError:
            version = "unknown"
        return {"version": version}

    @staticmethod
    def can_links():
        output = subprocess.check_output(
            ["ip", "-details", "-statistics", "-json", "link", "show", "type", "can"], timeout=1
        )
        return {entry["ifname"]: entry for entry in json.loads(output)}

    @classmethod
    def inspect_bus(cls, config, links):
        channel = config.channel
        if channel not in links:
            raise LinkFault(f"{channel}: missing CAN interface")
        info = links[channel]
        identity = cls.usb_identity(Path("/sys/class/net") / channel / "device")
        bus_info = cls.usb_bus_info(channel)
        if (
            not config.has_identity
            or (config.adapter_serial is not None and config.adapter_serial != identity.get("serial"))
            or (config.adapter_bus_info is not None and config.adapter_bus_info != bus_info)
        ):
            raise LinkFault(f"{channel}: USB-CAN adapter identity mismatch")
        data = info["linkinfo"]["info_data"]
        if (
            "UP" not in info["flags"]
            or data.get("state") != "ERROR-ACTIVE"
            or data.get("bittiming", {}).get("bitrate") != 1000000
        ):
            raise LinkFault(f"{channel}: expected UP, ERROR-ACTIVE, 1 Mbps")
        return {
            "channel": channel,
            "serial": identity.get("serial"),
            "bus_info": bus_info,
            "state": data["state"],
            "errors": data.get("berr_counter"),
            "statistics": info.get("stats64"),
        }

    @staticmethod
    def ensure_idle(channels):
        paths = list(Path("/proc/net/can").glob("rcvlist_*"))
        if not paths:
            raise RuntimeError("Cannot inspect SocketCAN receivers")
        for path in paths:
            for line in path.read_text().splitlines():
                parts = line.split()
                if parts and parts[0] in (*channels, "any"):
                    raise RuntimeError(f"Existing CAN receiver on {parts[0]} ({path.name})")

    @classmethod
    def reserve(cls, cfg, stack: ExitStack):
        cls.verify_sdk_revision()
        channels = sorted(a.channel for a in cfg.arms.values())
        names = [f"piper-station-{os.getuid()}-{ch}" for ch in channels] + [f"piper-aio-{ch}" for ch in channels]
        for name in names:
            lock = Path("/tmp") / f"{name}.lock"
            fd = os.open(lock, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
            stack.callback(os.close, fd)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise BlockingIOError(
                    exc.errno, "piper CAN lock busy. Wait for the other client to exit", str(lock)
                ) from exc
        snapshot = cls.can_links()
        links = {name: cls.inspect_bus(a, snapshot) for name, a in cfg.arms.items()}
        cls.ensure_idle(channels)
        return links
