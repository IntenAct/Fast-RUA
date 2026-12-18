"""启动 piper 工作台。默认立即使能双臂、打开双爪并回零。"""

import argparse
import ipaddress
import os
import socket
import ssl
import subprocess

from aiohttp import web

from .server import Console, application
from .settings import PRIVATE, atomic


def tls(addresses):
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    cert, key = PRIVATE / "cert.pem", PRIVATE / "key.pem"
    names = "DNS:localhost," + ",".join("IP:" + ip for ip in addresses)
    stamp = PRIVATE / "addresses"
    if os.environ.get("RUA_TLS_CERT"):
        cert, key = os.environ["RUA_TLS_CERT"], os.environ["RUA_TLS_KEY"]
    elif not (cert.exists() and key.exists() and stamp.exists() and stamp.read_text() == names):
        subprocess.run(
            [
                "openssl",
                "req",
                "-x509",
                "-newkey",
                "rsa:2048",
                "-nodes",
                "-days",
                "365",
                "-keyout",
                str(key),
                "-out",
                str(cert),
                "-subj",
                "/CN=Fast-RUA",
                "-addext",
                "subjectAltName=" + names,
            ],
            check=True,
            stderr=subprocess.PIPE,
        )
        atomic(stamp, names)
    ctx.load_cert_chain(cert, key)
    return ctx


def main():
    parser = argparse.ArgumentParser(prog="./start-piper", description=__doc__, allow_abbrev=False)
    parser.add_argument("--manual", action="store_true", help="仅启动工作台，手动连接设备，不自动使能或回零")
    args = parser.parse_args()
    PRIVATE.mkdir(mode=0o700, exist_ok=True)
    addresses = ["127.0.0.1"]
    try:
        ips = subprocess.check_output(["hostname", "-I"], text=True, stderr=subprocess.DEVNULL).split()
    except (OSError, subprocess.CalledProcessError):
        ips = []
    addresses.extend(sorted(ip for ip in ips if ipaddress.ip_address(ip).version == 4))
    console = Console(auto_start=not args.manual)
    # Reserve the port and load TLS before authorizing any actuator requests.
    with socket.create_server(("0.0.0.0", console.port)) as sock:
        context = tls(addresses)
        for address in addresses:
            print(f"Fast-RUA + piper  https://{address}:{console.port}")
        print("工作台无需密码，仅限可信局域网。关闭服务及释放控制不会使电机断电。")
        if args.manual:
            print("等待手动连接设备。")
        else:
            print("即将使能双臂、打开双爪并回零。请确保双爪空载、工作区无人无障碍、急停可用。", flush=True)
        web.run_app(application(console), sock=sock, ssl_context=context, access_log=None)


if __name__ == "__main__":
    main()
