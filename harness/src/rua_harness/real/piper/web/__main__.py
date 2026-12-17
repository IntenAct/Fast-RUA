"""Start the authenticated console without connecting to any device."""

import argparse
import getpass
import ipaddress
import os
import ssl
import subprocess

from aiohttp import web

from .server import Console, application
from .settings import PRIVATE, atomic, set_password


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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reset-password", action="store_true")
    args = parser.parse_args()
    PRIVATE.mkdir(mode=0o700, exist_ok=True)
    if args.reset_password or not (PRIVATE / "password").exists():
        pw = getpass.getpass("设置工作台密码（至少 10 个字符）：")
        if pw != getpass.getpass("再次输入密码："):
            parser.error("密码不一致")
        set_password(pw)
    addresses = ["127.0.0.1"]
    try:
        ips = subprocess.check_output(["hostname", "-I"], text=True, stderr=subprocess.DEVNULL).split()
    except (OSError, subprocess.CalledProcessError):
        ips = []
    addresses.extend(sorted(ip for ip in ips if ipaddress.ip_address(ip).version == 4))
    console = Console()
    for address in addresses:
        print(f"Fast-RUA + piper  https://{address}:{console.port}")
    print("等待手动连接设备。关闭服务及释放控制不会使电机断电。")
    web.run_app(application(console), host="0.0.0.0", port=console.port, ssl_context=tls(addresses), access_log=None)


if __name__ == "__main__":
    main()
