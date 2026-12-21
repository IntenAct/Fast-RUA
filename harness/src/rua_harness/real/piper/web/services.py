"""Only processes spawned here are eligible for shutdown."""

import asyncio
import contextlib
import os
import signal
import socket
import time
from pathlib import Path

import aiohttp

from .settings import ROOT, RUNS, endpoints, episode_options

NAMES = ("vllm", "gateway", "sam3")
LOGS = RUNS / "piper-web" / "logs"


async def gpus():
    try:
        p = await asyncio.create_subprocess_exec(
            "nvidia-smi",
            "--query-gpu=index,name,memory.used,memory.total",
            "--format=csv,noheader,nounits",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            data, _ = await asyncio.wait_for(p.communicate(), 4)
        except TimeoutError:
            p.kill()
            await p.wait()
            return []
        return [line.split(", ") for line in data.decode().splitlines() if line.count(", ") == 3]
    except OSError:
        return []


def command(name, c):
    python = os.getenv("PYTHON_BIN", str(ROOT / ".venv-serving/bin/python"))
    logs = str(LOGS)
    if name == "sam3":
        return [
            os.getenv("SAM3_PYTHON", python),
            "-u",
            "harness/services/sam3_server.py",
            "--port",
            str(c["sam3_port"]),
            "--checkpoint",
            str(Path(c["sam3_path"]).expanduser()),
        ], dict(CUDA_VISIBLE_DEVICES=str(c["sam3_gpu"]))
    # JSON from a browser may spell 1.0 as 1. Keep command comparisons stable after a round trip.
    env = dict(
        PYTHON_BIN=python,
        MODEL=c["model"],
        VLLM_PORT=c["vllm_port"],
        TEMPERATURE=float(c["temperature"]),
        TOP_P=float(c["top_p"]),
    )
    if name == "vllm":
        env.update(
            MODEL_PATH=str(Path(c["model_path"]).expanduser()),
            VLLM_GPUS=c["gpus"],
            GPU_MEM_UTIL=float(c["gpu_memory"]),
            MAX_MODEL_LEN=c["model_len"],
            MAX_NUM_SEQS=c["sequences"],
            MAX_IMAGES=c["images"],
            MAX_NEW_TOKENS=c["tokens"],
            SPEC_METHOD="none",
        )
    else:
        env.update(GW_PORT=c["gateway_port"], SERVER_LOG_DIR=logs, UPSTREAM=c["upstream"], GATEWAY_TIMEOUT=c["timeout"])
    return ["bash", f"serving/serve_piper_{name}.sh"], {k: str(v) for k, v in env.items()}


async def probe(client, name, url, model="", key=""):
    try:
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        async with client.get(url, headers=headers, allow_redirects=False, timeout=aiohttp.ClientTimeout(total=2)) as r:
            if r.status != 200:
                return False
            data = await r.json()
            if name == "sam3":
                return data.get("ok") is True
            if name == "gateway" and data.get("ready") is True:
                return data.get("model") == model
            return any(x.get("id") == model for x in data.get("data", []))
    except (aiohttp.ClientError, TimeoutError, ValueError, AttributeError, TypeError):
        return False


async def probe_remote(client, c):
    opts = episode_options(c | {"mode": "remote"})
    url = opts["api_base"]
    key = Path(opts["api_key_file"]).read_text().strip() if opts["api_key_file"] else ""
    if not url:
        return False
    return await probe(client, "gateway", url + "/models", opts["model"], key) or await probe(
        client, "gateway", url, opts["model"], key
    )


def port_busy(port):
    with socket.socket() as sock:
        return sock.connect_ex(("127.0.0.1", port)) == 0


class Services:
    def __init__(self, client):
        self.client = client
        self.processes = {}
        self.running = {}
        self.started = {}
        self.errors = {}
        self.jobs = {}
        self.health = {}
        self.gpu = []
        self.remote = {}
        self.batch = None

    def state(self, c):
        rows = {}
        for name in NAMES:
            p = self.processes.get(name)
            owned = bool(p and p.returncode is None)
            active = self.running[name] if owned else c
            ready = self.health.get(name, False)
            if name == "gateway" and not active["upstream"]:
                ready = ready and self.health.get("vllm", False)
            rows[name] = dict(
                owned=owned,
                ready=ready,
                pid=p.pid if owned else None,
                port=active[name + "_port"],
                started=self.started.get(name) if owned else None,
                error=self.errors.get(name, ""),
                busy=self.jobs.get(name, ""),
                pending=owned and command(name, active) != command(name, c),
                active=command(name, active)[1] if owned else {},
            )
        return rows

    async def refresh(self, c):
        async def poll(n):
            proc = self.processes.get(n)
            if proc and proc.returncode is not None:
                self.errors[n] = f"进程退出，返回码 {proc.returncode}，请查看日志"
                self.processes.pop(n)
            current = self.running[n] if n in self.processes else c
            url = endpoints(current)[n]
            ready = await probe(self.client, n, url, current["model"])
            if ready and n == "gateway" and current["upstream"]:
                upstream = current["upstream"].rstrip("/").removesuffix("/chat/completions")
                ready = await probe(self.client, "vllm", upstream + "/models", current["model"])
            self.health[n] = ready

        await asyncio.gather(*(poll(n) for n in NAMES))

    async def check(self, c):
        await self.refresh(c)
        self.remote = {}
        if c["remote"]:
            self.remote["model"] = await probe_remote(self.client, c)
        if c["remote_sam3"]:
            self.remote["sam3"] = await probe(self.client, "sam3", c["remote_sam3"].rstrip("/") + "/health")

    async def start(self, name, c):
        await self.refresh(c)
        row = self.state(c)[name]
        if row["pending"]:
            raise ValueError("配置已变更，请重启服务")
        if row["ready"]:
            return
        if row["owned"] or port_busy(c[name + "_port"]):
            raise ValueError(f"{name} 端口被占用或服务未就绪")
        if name == "gateway" and not c["upstream"] and not self.health["vllm"]:
            raise ValueError("请先启动 vLLM")
        if name == "vllm" and not (Path(c["model_path"]).expanduser() / "config.json").is_file():
            raise ValueError("模型目录缺少 config.json")
        if name == "sam3" and not Path(c["sam3_path"]).expanduser().is_file():
            raise ValueError("找不到 SAM3 权重")
        if name != "gateway":
            devices = {r[0] for r in await gpus()}
            requested = c["gpus"].split(",") if name == "vllm" else [str(c["sam3_gpu"])]
            if not set(requested) <= devices:
                raise ValueError("指定 GPU 不可用，请检查 nvidia-smi")
        args, settings = command(name, c)
        env = os.environ.copy()
        for k in ("PYTHONPATH", "VIRTUAL_ENV", "TP_SIZE"):
            env.pop(k, None)
        LOGS.mkdir(parents=True, exist_ok=True)
        with (LOGS / f"{name}.log").open("a") as log:
            print(time.strftime("\n%F %T"), name, flush=True, file=log)
            proc = await asyncio.create_subprocess_exec(
                *args,
                cwd=ROOT,
                env=env | settings,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=log,
                stderr=log,
                start_new_session=True,
            )
        self.processes[name] = proc
        self.running[name] = c.copy()
        self.started[name] = time.time()
        for _ in range(300):
            if proc.returncode is not None:
                raise RuntimeError(f"{name} 启动失败，请查看日志")
            await self.refresh(c)
            if self.state(c)[name]["ready"]:
                return
            await asyncio.sleep(2)
        raise RuntimeError(f"{name} 启动超时，请检查日志或停止服务")

    async def stop(self, name):
        p = self.processes.get(name)
        if p and p.returncode is None:
            self.jobs[name] = "停止中"
            with contextlib.suppress(ProcessLookupError):
                os.killpg(p.pid, signal.SIGTERM)
                try:
                    await asyncio.wait_for(p.wait(), 20)
                except TimeoutError:
                    os.killpg(p.pid, signal.SIGKILL)
                    await p.wait()
        if self.processes.pop(name, None) is not None:
            self.health[name] = False
        self.jobs.pop(name, None)
        self.errors.pop(name, None)

    async def run(self, name, action, c):
        targets = list(NAMES) if name == "all" else [name]
        current = name
        try:
            if action != "start":
                for current in reversed(targets):
                    await self.stop(current)
            if action != "stop":
                for current in targets:
                    if name == "all" and (
                        (current == "sam3" and (not c["sam3"] or c["remote_sam3"]))
                        or (current != "sam3" and c["mode"] == "remote")
                    ):
                        continue
                    self.jobs[current] = "启动中"
                    self.errors.pop(current, None)
                    await self.start(current, c)
                    self.jobs.pop(current, None)
        except Exception as exc:
            self.errors[current] = str(exc)
        finally:
            self.jobs.clear()

    async def cancel(self):
        if self.batch and not self.batch.done():
            self.batch.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self.batch

    def busy(self):
        return self.batch and not self.batch.done()

    async def request(self, name, action, c):
        if name not in (*NAMES, "all") or action not in ("start", "restart", "stop"):
            raise ValueError("未知服务指令")
        if self.busy():
            if action != "stop" or "停止中" in self.jobs.values():
                raise ValueError("正在处理上一条服务指令")
            await self.cancel()
        self.batch = asyncio.create_task(self.run(name, action, c))

    async def close(self):
        await self.cancel()
        for n in reversed(NAMES):
            await self.stop(n)
