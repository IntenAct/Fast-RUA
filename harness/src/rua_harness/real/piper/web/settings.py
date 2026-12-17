"""Local configuration, with credentials kept out of task records and browser responses."""

import hashlib
import hmac
import json
import math
import os
import re
import secrets
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

from ..config import CONFIG_DIR

ROOT = CONFIG_DIR.parents[1]
PRIVATE = CONFIG_DIR / ".piper-web"
CONFIG = CONFIG_DIR / "piper.web.local.json"
RUNS = ROOT / "runs"


def defaults():
    local = CONFIG_DIR / "piper.settings.local.json"
    settings = json.loads(local.read_text()) if local.exists() else {}
    return dict(
        mode="local",
        model="fast-rua-4b-sft",
        model_path=os.getenv("MODEL_PATH", str(Path.home() / "models/Fast-RUA-4B-SFT")),
        gpus=os.getenv("VLLM_GPUS", "0"),
        gpu_memory=float(os.getenv("GPU_MEM_UTIL", "0.65" if os.getenv("SAM3_GPU", "0") == "0" else "0.85")),
        model_len=16384,
        sequences=1,
        images=20,
        tokens=2048,
        temperature=0.35,
        top_p=0.9,
        vllm_port=18080,
        gateway_port=48710,
        upstream="",
        timeout=600,
        sam3=bool(os.getenv("SAM3_CHECKPOINT_PATH")),
        sam3_path=os.getenv("SAM3_CHECKPOINT_PATH", ""),
        sam3_gpu=int(os.getenv("SAM3_GPU", "0")),
        sam3_port=int(os.getenv("SAM3_PORT", "18300")),
        remote=settings.get("api_base", ""),
        remote_model=settings.get("model", "fast-rua-27b-sft"),
        remote_sam3=settings.get("sam3_url", ""),
        steps=1000,
        turns=100,
        results="eval_piper_real",
        web_port=18801,
    )


def atomic(path, text):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        f.write(text)
    os.replace(f.name, path)


def set_password(password):
    if not isinstance(password, str) or not 10 <= len(password) <= 256:
        raise ValueError("密码长度需要 10 至 256 个字符")
    salt = secrets.token_bytes(16)
    atomic(PRIVATE / "password", (salt + digest(password, salt)).hex())


def digest(password, salt):
    return hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1)


def valid_password(password):
    stored = bytes.fromhex((PRIVATE / "password").read_text())
    return (
        isinstance(password, str)
        and len(password) <= 256
        and hmac.compare_digest(stored[16:], digest(password, stored[:16]))
    )


def key_path(config):
    # Never send a saved key to a newly selected host.
    return PRIVATE / ("key-" + hashlib.sha256(config["remote"].encode()).hexdigest())


def results(config):
    path = (RUNS / config["results"]).resolve()
    if not path.is_relative_to(RUNS.resolve()) or path == RUNS.resolve():
        raise ValueError("结果目录必须位于 runs 内")
    return path


def validate(c):
    d = defaults()
    if not isinstance(c, dict) or c.keys() != d.keys():
        raise ValueError("配置字段不完整")
    for k, v in c.items():
        if type(d[k]) is float:
            if type(v) not in (int, float) or not math.isfinite(v):
                raise ValueError(k)
        elif type(v) is not type(d[k]):
            raise ValueError(k)
        if type(v) is int and not (0 if k == "sam3_gpu" else 1) <= v <= 1000000:
            raise ValueError(k)
        if isinstance(v, str) and (len(v) > 2048 or any(ord(s) < 32 for s in v)):
            raise ValueError(k)
    if c["mode"] not in ("local", "remote") or not c["model"].strip():
        raise ValueError("无效的模型设置")
    if c["mode"] == "remote" and not (c["remote"] and c["remote_model"].strip()):
        raise ValueError("请填写远端服务地址和模型名")
    if not re.fullmatch(r"\d+(,\d+)*", c["gpus"]) or len(set(c["gpus"].split(","))) != len(c["gpus"].split(",")):
        raise ValueError("GPU 编号必须是逗号分隔的不重复数字")
    ports = [v for k, v in c.items() if k.endswith("_port")]
    if len(set(ports)) != len(ports) or not all(1024 <= p <= 65535 for p in ports):
        raise ValueError("端口应在 1024–65535 内且互不重复")
    if not (0 < c["gpu_memory"] <= 1 and 0 < c["top_p"] <= 1 and 0 <= c["temperature"] <= 2):
        raise ValueError("显存比例、Top P 或温度超出范围")
    for k in ("remote", "remote_sam3", "upstream"):
        if c[k]:
            url = urlsplit(c[k])
            if (
                url.scheme not in ("http", "https")
                or not url.hostname
                or url.username is not None
                or url.query
                or url.fragment
                or url.port == 0
            ):
                raise ValueError(f"无效的服务地址 {k}")
    if not re.fullmatch(r"[\w-]+(?:/[\w-]+)*", c["results"]):
        raise ValueError("请填写 runs 下的相对目录名")
    results(c)
    return c


def load():
    return validate(defaults() | (json.loads(CONFIG.read_text()) if CONFIG.exists() else {}))


def save(c, key=None):
    validate(c)
    if key is not None:
        if not c["remote"] or not isinstance(key, str) or "\n" in key or "\r" in key:
            raise ValueError("请检查远端地址及密钥")
        atomic(key_path(c), key.strip())
    atomic(CONFIG, json.dumps(c, ensure_ascii=False, indent=2) + "\n")


def endpoints(c):
    return {
        "vllm": f"http://127.0.0.1:{c['vllm_port']}/v1/models",
        "gateway": f"http://127.0.0.1:{c['gateway_port']}/v1",
        "sam3": f"http://127.0.0.1:{c['sam3_port']}/health",
    }


def episode_options(c):
    local = endpoints(c)
    remote = c["mode"] == "remote"
    api = c["remote"] if remote else local["gateway"]
    sam = c["remote_sam3"] or local["sam3"].removesuffix("/health")
    key = key_path(c)
    return dict(
        api_base=api.rstrip("/"),
        model=c["remote_model"] if remote else c["model"],
        api_key_file=str(key) if remote and key.exists() and key.stat().st_size else "",
        sam3_url=sam.rstrip("/") if c["sam3"] else "",
        max_tokens=c["tokens"],
        max_turns=c["turns"],
        request_timeout_s=c["timeout"],
        images_max=c["images"],
        images_low=min(12, c["images"]),
    )
