"""piper diagnostics, offline checks, maintenance and Fast-RUA episodes."""

from __future__ import annotations

import argparse
import json
import os
import time
from contextlib import closing
from pathlib import Path

import numpy as np

from ...benches.pose import angles_of
from ...runtime.episode import Settings
from ..franka.operator_stop import OperatorStop, TerminalStop
from .cameras import RealSenseWorkers, check_intrinsics
from .config import CONFIG_DIR, load_config
from .hardware.rest import folded_sides, recover_rest
from .hardware.startup import StartupChecks
from .layout import LAYOUT
from .motion.kinematics import Kinematics
from .motion.planner import Planner
from .session import DualArmEpisode, DualArmSession, check_stop, connected, enable


class EpisodeSettings(Settings):
    def api_key(self):
        return super().api_key() if self.api_key_file else "local-piper"


def workspace_check(config):
    planner = Planner(config)
    home = ((0.0,) * 6 + (1.0,)) * 2
    planner.checker.check(home)
    result = {"home": "ok"}
    for side in LAYOUT.arms:
        reference = planner.pose(side, home)
        for name, delta in (
            ("lift", [0, 0, 0.04]),
            ("reach", [0.03, 0, 0.02]),
            ("lateral", [0, -0.015, 0.02]),
            ("lower", [0, 0, -0.01]),
            ("rotate", [0, 0, 0.04]),
        ):
            pose = reference.copy()
            pose[:3, 3] += delta
            if name == "rotate":
                from ...geometry import rot_x

                pose[:3, :3] = pose[:3, :3] @ rot_x(0.1)
            try:
                plan = planner.plan_goto(side, home, pose)
                result[f"{side}_{name}"] = {"path": plan.kind, "seconds": round(plan.duration_s, 3)}
            except ValueError as exc:
                result[f"{side}_{name}"] = {"refused": str(exc)}
    return result


def diagnostics(config, query=False):
    info = {
        "sdk": StartupChecks.verify_sdk_revision(),
        "inventory": StartupChecks.inventory(),
        "motion": False,
        "world_axes": ["forward", "left", "up"],
        "query_firmware": query,
    }
    if config is None:
        info["motion_blockers"] = ["Create harness/config/piper.local.yaml from piper.example.yaml"]
        return info
    info.update(motion_blockers=config.motion_blockers(), calibration_blockers=config.calibration_blockers())
    info["calibration_review"] = config.calibration_review.get("status", "pending_revalidation")
    info["workspace_bounds_m"] = config.geometry.workspace_bounds_m
    if all(a.has_identity for a in config.arms.values()):
        try:
            with connected(config, query_firmware=query) as hw:
                states, _ = hw.diagnostics()
                positions = {a: v.position for a, v in states.items()}
                info["can"] = hw.bus_status()
                info["arms"] = {a: s.feedback(time.monotonic()) for a, s in states.items()}
                for side, state in states.items():
                    if state.teaching:
                        info["motion_blockers"].append(f"{side}: exit teaching mode before CAN motion control")
                info["folded"] = list(folded_sides(positions))
                if config.geometry.base_spacing_m:
                    kin = Kinematics(config)
                    for a, q in positions.items():
                        tcp = kin.fk_rua_pose(a, q)
                        info["arms"][a].update(xyz=tcp[:3, 3].tolist(), angles=angles_of(tcp[:3, :3]))
        except Exception as exc:
            info["can_error"] = str(exc)
            info["motion_blockers"].append(str(exc))
    if config.cameras:
        try:
            with closing(RealSenseWorkers(config.cameras)) as workers:
                first = workers.capture(config.cameras)
                second = workers.capture(config.cameras)
                for name, frame in second.items():
                    entry = config.cameras[name]
                    if entry.K is not None:
                        check_intrinsics(name, frame, entry)
                info["cameras"] = {
                    name: {
                        "depth_valid": float(np.isfinite(frame.depth).mean()),
                        "scale": frame.scale,
                        "fps": round(
                            (frame.number - first[name].number)
                            * 1000
                            / (frame.timestamp_ms - first[name].timestamp_ms),
                            2,
                        ),
                        "K": frame.k.tolist(),
                    }
                    for name, frame in second.items()
                }
        except Exception as exc:
            info["camera_error"] = str(exc)
            info["motion_blockers"].append(str(exc))
    return info


def home_plans(loop, planner):
    states, start = loop.snapshot()
    return plan_return(planner, start, {k: state.position for k, state in states.items()})


def plan_return(planner, start, positions):
    zeros = ((0.0,) * 6 + (1.0,)) * 2
    # Check the complete return before moving either gripper.
    planned = list(start)
    opens = []
    for side in LAYOUT.arms:
        part = planner.plan_gripper(side, planned, 1.0, positions[side][6])
        opens.append(part)
        planned = part.goal
    home = planner.plan_home("both", planned, zeros)
    return [*opens, home]


def maintenance(config, recovery):
    config.require_commissioned()
    planner = Planner(config)
    with TerminalStop() as stop, connected(config, motion=True) as hw:
        if recovery:
            with stop.defer():
                return recover_rest(hw, recovery, planner.checker, lambda: check_stop(stop))
        loop = enable(hw, planner, stop)
        with closing(loop.start()):
            plans = home_plans(loop, planner)
            with stop.defer():
                for plan in plans:
                    loop.execute(plan)
            return {"home": "completed", "grippers": "open"}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m rua_harness.real.piper", description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    for flag in ("check", "workspace-check", "mock", "allow-motion", "perception-only", "home"):
        mode.add_argument("--" + flag, action="store_true")
    mode.add_argument("--recover-rest", choices=["left", "right", "both"])
    parser.add_argument("--query-firmware", action="store_true", help="Permit active firmware queries in --check")
    parser.add_argument(
        "--yes", action="store_true", help="Confirm maintenance, including opening both jaws for --home"
    )
    parser.add_argument("--task")
    parser.add_argument("--name", default="task")
    parser.add_argument("--robot-config", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--script", default="")
    parser.add_argument("--replay", type=Path, help="Use a saved verification .npz in --perception-only mode")
    parser.add_argument("--results", type=Path, default=Path("runs"))
    parser.add_argument("--step-limit", type=int, default=1000)
    parser.add_argument("--api-base")
    parser.add_argument("--model")
    sam = parser.add_mutually_exclusive_group()
    sam.add_argument("--sam3-url")
    sam.add_argument("--no-sam3", action="store_true")
    args = parser.parse_args(argv)
    episode_mode = args.mock or args.allow_motion or args.perception_only
    check = not (episode_mode or args.home or args.recover_rest or args.workspace_check)
    if args.replay and not args.perception_only:
        parser.error("--replay requires --perception-only")
    if args.perception_only and not args.script:
        parser.error("--perception-only requires --script")
    if args.query_firmware and not check:
        parser.error("--query-firmware applies only to diagnostics")
    if (args.home or args.recover_rest) and not args.yes:
        parser.error("Maintenance requires --yes")
    if (args.task or args.script) and not episode_mode:
        parser.error("Episodes need --mock, --perception-only or --allow-motion")
    if episode_mode and not args.task:
        parser.error("Episodes need --task")
    path = args.robot_config or CONFIG_DIR / ("piper.simulated.yaml" if args.mock else "piper.local.yaml")
    try:
        if check and not args.robot_config and not path.exists():
            print(json.dumps(diagnostics(None, args.query_firmware), indent=2))
            return 0
        config = load_config(path)
        if args.workspace_check:
            print(json.dumps(workspace_check(config), indent=2))
            return 0
        if args.mock != (config.backend == "simulated"):
            parser.error("Use --mock only with a simulated site and physical modes only with socketcan")
        if check:
            info = diagnostics(config, args.query_firmware)
            print(json.dumps(info, indent=2))
            return int("can_error" in info or "camera_error" in info)
        if args.home or args.recover_rest:
            print(json.dumps(maintenance(config, args.recover_rest), indent=2))
            return 0
        options = json.loads(args.config.read_text()) if args.config else {}
        defaults = json.loads((CONFIG_DIR / "piper.settings.example.json").read_text())
        # The non-streaming evaluation preset is for OpenAI chat. Anthropic requires streaming.
        if os.environ.get("RUA_HARNESS_API", options.get("api", defaults["api"])) == "anthropic":
            defaults["stream"] = True
        settings = EpisodeSettings.from_config(defaults | options)
        if args.api_base:
            settings.api_base = args.api_base
        if args.model:
            settings.model = args.model
        if args.no_sam3:
            settings.sam3_url = ""
        elif args.sam3_url:
            settings.sam3_url = args.sam3_url
        if args.script:
            settings.script = args.script
        if (
            settings.script
            and not Path(settings.script.format(task=args.name, seed=None, layout=None)).expanduser().is_file()
        ):
            parser.error("Cannot read script")
        session = DualArmSession(
            config,
            args.task,
            task_name=args.name,
            step_limit=args.step_limit,
            allow_motion=args.allow_motion,
            perception_only=args.perception_only,
            replay=args.replay,
        )
        episode = DualArmEpisode(session, settings, args.results)
        episode.run()
        print(episode.rec.dir)
        return int(
            bool(episode.errors or session.errors) or episode.end not in ("finish", "operator_stop", "episode_over")
        )
    except OperatorStop:
        print("Operator stopped maintenance. Confirm the physical state on site.")
        return 130
    except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    finally:
        if args.allow_motion or args.home or args.recover_rest:
            print("piper exit does not disable motors. Arms and jaws may remain powered.")


if __name__ == "__main__":
    raise SystemExit(main())
