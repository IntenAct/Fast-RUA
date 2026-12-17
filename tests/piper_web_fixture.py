"""HTTPS UI test fixture. Uses isolated records, a local password and no physical devices."""

import json
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
from aiohttp import web

from rua_harness.real.piper.cameras import Frame
from rua_harness.real.piper.web import __main__ as launcher
from rua_harness.real.piper.web import robot, server, settings


class TestWorkers:
    def __init__(self, cameras):
        self.cameras = cameras

    def capture(self, names):
        time.sleep(0.06)
        return {
            s: Frame(np.full((480, 640, 3), 100, np.uint8), np.ones((480, 640)), self.cameras[s].K, 1, 0, 0.001)
            for s in names
        }

    def close(self):
        pass


class TestStation(robot.Station):
    def connect(self):
        self.config = robot.load_config(mock=True)
        self.planner = robot.Planner(self.config)
        self.reconnect()
        self.hw = self.bus.enter_context(robot.connected(self.config))


def offline_worker(*args):
    with (
        patch.object(robot, "Station", TestStation),
        patch("rua_harness.real.piper.cameras.RealSenseWorkers", TestWorkers),
    ):
        robot.serve(*args)


def main():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        settings.CONFIG = root / "config.json"
        settings.PRIVATE = launcher.PRIVATE = root
        settings.RUNS = root / "runs"
        settings.set_password("browser-test-only")
        config = settings.defaults()
        config.update(web_port=28842, vllm_port=28843, gateway_port=28844, sam3_port=28845)
        settings.save(config)
        records = settings.results(config) / "piper-example"
        records.mkdir(parents=True)
        (records / "result.json").write_text(
            json.dumps(dict(instruction="轨迹检查", end="finish", step=10, turns=2, seconds=1))
        )
        planner = robot.Planner(robot.load_config(mock=True))
        q = ((0.0,) * 6 + (1.0,)) * 2
        pose = planner.pose("left", q)
        pose[2, 3] += 0.02
        plan = planner.plan_goto("left", q, pose, path="line")
        with (records / "trajectory.jsonl").open("w") as f:
            for i in range(12):
                positions = robot.LAYOUT.split(plan.at_time(plan.duration_s * i / 11)[0])
                print(
                    json.dumps(
                        dict(
                            t=i * 0.1,
                            view=robot.feedback(planner.kin, positions),
                            plan=robot.describe(planner.kin, [plan]) if i == 0 else None,
                        )
                    ),
                    file=f,
                )
        robot.serve = offline_worker
        web.run_app(
            server.application(server.Console()),
            host="127.0.0.1",
            port=config["web_port"],
            ssl_context=launcher.tls(["127.0.0.1"]),
            access_log=None,
        )


if __name__ == "__main__":
    main()
