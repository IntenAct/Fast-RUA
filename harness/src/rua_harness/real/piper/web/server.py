"""Authenticated station API. Only one live socket receives a command token."""

import asyncio
import contextlib
import json
import re
import secrets
import time
from collections import deque
from pathlib import Path

import aiohttp
from aiohttp import web

from . import settings
from .robot import CAMERAS, Robot
from .services import LOGS, NAMES, Services, gpus

STATIC = settings.CONFIG_DIR.parent / "piper-ui" / "dist"
COOKIE = "__Host-rua-station"


def rows(path):
    if path.is_file() and not path.is_symlink():
        with path.open() as lines:
            for line in lines:
                if line.endswith("\n"):
                    yield json.loads(line)


def summary(path):
    result = path / "result.json"
    d = json.loads(result.read_text()) if result.is_file() and not result.is_symlink() else {}
    return dict(
        id=path.name,
        model=d.get("settings", {}).get("model"),
        **{
            k: d.get(k)
            for k in ("instruction", "step", "turns", "seconds", "tokens", "end", "finish", "errors", "operator_stop")
        },
    )


def detail(path, trajectory):
    info = summary(path)
    info["replies"] = [
        {k: r.get(k) for k in ("text", "turn", "seconds", "usage")}
        for r in rows(path / "events.jsonl")
        if r.get("kind") == "reply"
    ]
    info["cells"] = list(rows(path / "cells.jsonl"))
    info["images"] = [p.name for p in sorted((path / "pictures").glob("*.jpg")) if p.resolve().is_relative_to(path)]
    if trajectory:
        info["trajectory"] = list(rows(path / "trajectory.jsonl"))
        info["states"] = list(rows(path / "states.jsonl"))
    return info


def folder(c, name):
    base = settings.results(c)
    path = base / name
    if not re.fullmatch(r"piper-[\w.-]+", name) or path.is_symlink() or not path.is_dir():
        raise web.HTTPNotFound()
    return path


class Console:
    def __init__(self, robot_factory=Robot):
        self.robot_factory = robot_factory
        self.config = settings.load()
        self.port = self.config["web_port"]
        self.session = ""
        self.token = ""
        self.ws = None
        self.lock = asyncio.Lock()
        self.attempts = deque()
        self.task = ""
        self.started = 0

    async def lifecycle(self, app):
        self.robot = self.robot_factory()
        async with aiohttp.ClientSession(trust_env=False) as client:
            self.services = Services(client)

            async def monitor():
                while True:
                    self.robot.update()
                    await asyncio.sleep(0.04)

            async def health():
                while True:
                    await self.services.refresh(self.config)
                    self.services.gpu = await gpus()
                    await asyncio.sleep(4)

            tasks = [asyncio.create_task(fn()) for fn in (monitor, health)]
            try:
                yield
            finally:
                self.robot.cancel.set()
                for t in tasks:
                    t.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                await asyncio.to_thread(self.robot.close)
                await self.services.close()

    async def shutdown(self, app):
        self.robot.cancel.set()
        if self.ws:
            await self.ws.close()

    @web.middleware
    async def auth(self, r, handler):
        if r.method != "GET" or r.path == "/api/live":
            if r.headers.get("Origin") != "https://" + r.host:
                raise web.HTTPForbidden()
        if r.path.startswith("/api/") and r.path != "/api/login":
            if not self.session or not secrets.compare_digest(self.session, r.cookies.get(COOKIE, "")):
                raise web.HTTPUnauthorized()
            if r.method != "GET" and r.path != "/api/stop":
                if (
                    not self.token
                    or self.token != r.headers.get("X-Station")
                    or time.monotonic() - self.robot.heartbeat.value > 3
                ):
                    raise web.HTTPConflict(text="页面未连接或已有控制页面")
        try:
            response = await handler(r)
        except (ValueError, OSError, KeyError, RuntimeError) as exc:
            return web.Response(text=str(exc), status=400)
        return response

    async def login(self, r):
        now = time.monotonic()
        while self.attempts and self.attempts[0] < now - 60:
            self.attempts.popleft()
        if len(self.attempts) >= 10:
            raise web.HTTPTooManyRequests(text="请稍后重试")
        self.attempts.append(now)
        body = await r.json()
        if not isinstance(body, dict) or not await asyncio.to_thread(settings.valid_password, body.get("password")):
            raise web.HTTPUnauthorized(text="密码错误")
        self.attempts.clear()
        if not self.session:
            self.session = secrets.token_hex(32)
        res = web.json_response({})
        res.set_cookie(COOKIE, self.session, secure=True, httponly=True, samesite="Strict", max_age=86400 * 30)
        return res

    def state(self):
        robot = self.robot
        return dict(
            robot=robot.state
            | dict(
                pending=robot.pending,
                error=robot.error,
                images=bool(robot.images),
                fps=robot.fps,
                age=round(time.monotonic() - robot.frame_time, 2) if robot.images else None,
                task=self.task,
                started=self.started,
            ),
            services=self.services.state(self.config),
            gpu=self.services.gpu,
            remote=self.services.remote,
            web_port=self.port,
            working=bool(self.services.busy()),
        )

    async def live(self, r):
        if self.ws and not self.ws.closed:
            raise web.HTTPConflict(text="已打开控制页面")
        ws = web.WebSocketResponse(max_msg_size=256, receive_timeout=3.1)
        self.ws = ws
        try:
            await ws.prepare(r)
            self.token = secrets.token_hex(24)
            await ws.send_json(dict(token=self.token))

            async def send():
                while True:
                    await ws.send_json(self.state())
                    await asyncio.sleep(0.15)

            sender = asyncio.create_task(send())
            try:
                async for msg in ws:
                    if msg.data == "heartbeat":
                        now = time.monotonic()
                        if self.robot.pending in ("task", "enable", "home") and now - self.robot.heartbeat.value > 3:
                            self.robot.cancel.set()
                        self.robot.heartbeat.value = now
            except TimeoutError:
                await ws.close()
            finally:
                sender.cancel()
                await asyncio.gather(sender, return_exceptions=True)
        finally:
            if self.ws is ws:
                self.token = ""
                self.ws = None
        return ws

    async def camera(self, r):
        name = r.match_info["name"]
        if name not in CAMERAS:
            raise web.HTTPNotFound()
        image = self.robot.images.get(name)
        if not image:
            raise web.HTTPNotFound()
        return web.Response(body=image, content_type="image/jpeg")

    async def read(self, r):
        what = r.match_info["what"]
        if what == "config":
            key = settings.key_path(self.config)
            models = Path.home() / "models"
            return web.json_response(
                dict(
                    config=self.config,
                    defaults=settings.defaults(),
                    models=[str(p.parent) for p in models.glob("*/config.json")],
                    hasKey=key.exists() and key.stat().st_size > 0,
                )
            )
        if what == "state":
            return web.json_response(self.state())
        if what == "history":
            base = settings.results(self.config)

            def history():
                out = []
                for p in sorted(base.glob("piper-*"), key=lambda p: p.stat().st_mtime, reverse=True):
                    if p.is_dir() and not p.is_symlink():
                        with contextlib.suppress(OSError, ValueError):
                            out.append(summary(p))
                return out

            return web.json_response(await asyncio.to_thread(history))
        if what == "run":
            path = folder(self.config, r.query["id"])
            history = "history" in r.query
            return await asyncio.to_thread(lambda: web.json_response(detail(path, history)))
        if what == "picture":
            path = folder(self.config, r.query["id"])
            name = r.query["name"]
            image = path / "pictures" / name
            if not re.fullmatch(r"[\w.-]+\.jpg", name) or not image.resolve().is_relative_to(path):
                raise web.HTTPNotFound()
            return web.FileResponse(image)
        if what == "logs" and r.query["name"] in NAMES:
            f = LOGS / (r.query["name"] + ".log")
            if not f.exists():
                return web.Response(text="")
            with f.open("rb") as log:
                log.seek(max(0, f.stat().st_size - 128000))
                return web.Response(text=log.read().decode(errors="replace"))
        raise web.HTTPNotFound()

    async def stop(self, r):
        self.robot.cancel.set()
        # Invalidate commands that were in transit when stop was pressed.
        if self.ws and not self.ws.closed:
            self.token = secrets.token_hex(24)
            await self.ws.send_json(dict(token=self.token))
        return web.json_response({})

    async def write(self, r):
        body = await r.json()
        if (
            not self.token
            or self.token != r.headers.get("X-Station")
            or time.monotonic() - self.robot.heartbeat.value > 3
        ):
            raise web.HTTPConflict(text="控制页面已失效")
        if not isinstance(body, dict):
            raise ValueError("无效请求")
        action = r.match_info["what"]
        if self.lock.locked():
            raise ValueError("正在处理上一条指令")
        async with self.lock:
            if self.robot.pending:
                raise ValueError("请等待当前操作结束")
            if action == "config":
                if self.services.busy():
                    raise ValueError("请等待服务操作结束")
                c = body["config"]
                settings.save(c, body.get("key"))
                self.config = c
                self.services.remote = {}
                self.services.health.clear()
                await self.services.refresh(c)
            elif action == "password":
                if not await asyncio.to_thread(settings.valid_password, body.get("old")):
                    raise ValueError("当前密码错误")
                await asyncio.to_thread(settings.set_password, body["password"])
                self.session = ""
                await self.ws.close()
            elif action == "check":
                await self.services.check(self.config)
                return web.json_response(self.state())
            elif action == "service":
                await self.services.request(body["name"], body["action"], self.config)
            elif action in ("connect", "enable", "cameras", "release", "preview_home", "home", "task"):
                if action in ("enable", "release", "home", "task") and body.get("confirmed") is not True:
                    raise ValueError("需要显式确认")
                if action == "task":
                    if not self.robot.state.get("enabled") or not self.robot.images:
                        raise ValueError("真机或预览未就绪")
                    if self.services.busy():
                        raise ValueError("请等待服务启动完成")
                    task = body.get("task")
                    if not isinstance(task, str) or not task.strip() or len(task) > 12000:
                        raise ValueError("请输入任务指令")
                    s = self.services
                    rows = s.state(self.config)
                    if self.config["mode"] == "local":
                        if not rows["gateway"]["ready"] or any(rows[n]["pending"] for n in ("vllm", "gateway")):
                            raise ValueError("请先启动推理服务或应用已保存的配置")
                    elif not s.remote.get("model"):
                        raise ValueError("请先检查远端模型连接")
                    if self.config["sam3"]:
                        if self.config["remote_sam3"]:
                            if not s.remote.get("sam3"):
                                raise ValueError("请先检查远端 SAM3")
                        elif not rows["sam3"]["ready"] or rows["sam3"]["pending"]:
                            raise ValueError("请先启动 SAM3 或应用配置")
                    self.task = task.strip()
                    self.started = time.time()
                    body = dict(task=self.task, config=self.config)
                self.robot.issue(action, body)
            else:
                raise web.HTTPNotFound()
        return web.json_response({})


async def headers(request, response):
    response.headers.update(
        {
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer",
            "Content-Security-Policy": "default-src 'self'; img-src 'self' blob: data:; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'",
        }
    )


def application(console):
    app = web.Application(middlewares=[console.auth], client_max_size=65536)
    app.cleanup_ctx.append(console.lifecycle)
    app.on_shutdown.append(console.shutdown)
    app.on_response_prepare.append(headers)
    app.router.add_post("/api/login", console.login)
    app.router.add_post("/api/stop", console.stop)
    app.router.add_get("/api/live", console.live)
    app.router.add_get("/api/camera/{name}", console.camera)
    app.router.add_get("/api/{what}", console.read)
    app.router.add_post("/api/{what}", console.write)

    async def index(r):
        return web.FileResponse(STATIC / "index.html")

    app.router.add_get("/", index)
    app.router.add_static("/assets", STATIC / "assets")
    app.router.add_static("/model", STATIC.parent / "public" / "model")
    return app
