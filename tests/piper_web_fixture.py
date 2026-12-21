"""HTTPS UI test fixture. Uses isolated records and no physical devices."""

import asyncio
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
from aiohttp import web

from rua_harness.real.piper.cameras import Frame
from rua_harness.real.piper.web import __main__ as launcher
from rua_harness.real.piper.web import robot, server, services, settings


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
    def prepare(self):
        self.config = robot.load_config(mock=True)
        self.planner = robot.Planner(self.config)
        self.reconnect()


def offline_worker(*args):
    settings.RUNS = Path(os.environ["TEST_PIPER_RUNS"])
    with (
        patch.object(robot, "Station", TestStation),
        patch("rua_harness.real.piper.cameras.RealSenseWorkers", TestWorkers),
    ):
        robot.serve(*args)


def install_test_model(app, config):
    """Let the normal gateway submit one slow request and observe upstream cancellation."""
    status = {"requests": 0, "disconnected": False}

    async def models(request):
        return web.json_response({"data": [{"id": config["model"]}]})

    async def generate(request):
        await request.read()
        status["requests"] += 1
        if status["requests"] > 1:
            return web.json_response({"model": config["model"], "choices": []})
        while request.transport and not request.transport.is_closing():
            await asyncio.sleep(0.04)
        status["disconnected"] = True
        return web.Response()

    async def inference(request):
        return web.json_response(status)

    async def model_service(app):
        model = web.Application(client_max_size=16 << 20)
        model.router.add_get("/v1/models", models)
        model.router.add_post("/v1/chat/completions", generate)
        runner = web.AppRunner(model, shutdown_timeout=1)
        await runner.setup()
        try:
            await web.TCPSite(runner, "127.0.0.1", config["vllm_port"]).start()
            yield
        finally:
            await runner.cleanup()

    app.cleanup_ctx.append(model_service)
    app.router.add_get("/test/inference", inference)


def main():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        os.environ["HOME"] = str(root)
        for size in ("4B", "9B"):
            model = root / "models" / f"Fast-RUA-{size}-SFT"
            model.mkdir(parents=True)
            (model / "config.json").write_text("{}")
        settings.CONFIG = root / "config.json"
        settings.PRIVATE = launcher.PRIVATE = root
        settings.RUNS = root / "runs"
        os.environ["TEST_PIPER_RUNS"] = str(settings.RUNS)
        os.environ["PYTHON_BIN"] = sys.executable
        services.LOGS = root / "logs"
        config = settings.defaults()
        config.update(
            web_port=28842,
            vllm_port=28843,
            gateway_port=28844,
            sam3_port=28845,
            sam3=False,
            remote="",
            remote_sam3="",
            model_path=str(root / "models/Fast-RUA-4B-SFT"),
        )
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
        app = server.application(server.Console(auto_start=True))
        install_test_model(app, config)
        web.run_app(
            app,
            host="127.0.0.1",
            port=config["web_port"],
            ssl_context=launcher.tls(["127.0.0.1"]),
            access_log=None,
        )


if __name__ == "__main__":
    main()
