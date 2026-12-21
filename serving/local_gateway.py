"""Local OpenAI-compatible capture gateway forwarding harness episodes to a local Fast-RUA vLLM server."""

import argparse
import asyncio
import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx


def write_json(path: Path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


async def forward_until_disconnect(connection, upstream, body, timeout):
    """Close this request's upstream connection when the task stops waiting."""
    async with httpx.AsyncClient(trust_env=False, timeout=timeout) as client:
        loop = asyncio.get_running_loop()
        request = asyncio.create_task(client.post(upstream, json=body))

        def check_peer():
            loop.remove_reader(connection)
            try:
                if connection.recv(1, socket.MSG_PEEK):
                    return  # Another request, not EOF.
            except OSError:
                pass
            request.cancel()

        loop.add_reader(connection, check_peer)
        try:
            return await request
        except asyncio.CancelledError:
            return None
        finally:
            loop.remove_reader(connection)


def main(*, temperature=0.0, top_p=1.0):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=48710)
    ap.add_argument("--model", required=True)
    ap.add_argument("--upstream", default="http://127.0.0.1:18080/v1/chat/completions")
    ap.add_argument("--records-dir", type=Path, default=Path("./gateway_records"))
    ap.add_argument("--temperature", type=float, default=temperature)
    ap.add_argument("--top-p", type=float, default=top_p)
    ap.add_argument("--enable-thinking", action="store_true", default=False)
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--cancel-on-disconnect", action="store_true", help="Abort the upstream request on client EOF")
    args = ap.parse_args()

    args.records_dir.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    serial = 1 + max(
        (int(p.name) for p in args.records_dir.iterdir() if p.is_dir() and p.name.isdigit()),
        default=-1,
    )
    client = httpx.Client(
        trust_env=False,
        timeout=httpx.Timeout(args.timeout, connect=30.0),
        limits=httpx.Limits(max_connections=16, max_keepalive_connections=8),
    )

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def reply(self, code, payload):
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            self.reply(200, {"ready": True, "model": args.model, "upstream": args.upstream})

        def do_POST(self):
            nonlocal serial
            started = time.monotonic()
            folder = None
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                body["model"] = args.model
                body["temperature"] = args.temperature
                body["top_p"] = args.top_p
                body["chat_template_kwargs"] = {"enable_thinking": args.enable_thinking}
                body.pop("reasoning_effort", None)
                body["stream"] = False
                body.pop("stream_options", None)

                with lock:
                    idx = serial
                    serial += 1
                    folder = args.records_dir / f"{idx:05d}"
                    folder.mkdir(parents=True, exist_ok=True)

                write_json(folder / "request.json", body)
                if args.cancel_on_disconnect:
                    resp = asyncio.run(forward_until_disconnect(self.connection, args.upstream, body, client.timeout))
                    if resp is None:
                        write_json(
                            folder / "result.json",
                            {
                                "path": self.path,
                                "status": "cancelled",
                                "seconds": round(time.monotonic() - started, 3),
                            },
                        )
                        return
                else:
                    resp = client.post(args.upstream, json=body)
                try:
                    data = resp.json()
                except Exception:
                    data = {"error": {"message": resp.text[:1000]}}
                write_json(folder / "response.json", data)
                write_json(
                    folder / "result.json",
                    {
                        "path": self.path,
                        "status": "completed" if resp.status_code == 200 else "provider_error",
                        "http_status": resp.status_code,
                        "seconds": round(time.monotonic() - started, 3),
                        "model": data.get("model") if isinstance(data, dict) else None,
                        "usage": data.get("usage") if isinstance(data, dict) else None,
                    },
                )
                self.reply(resp.status_code, data)
            except Exception as exc:
                if folder is not None:
                    write_json(
                        folder / "result.json",
                        {
                            "status": "failed",
                            "error": str(exc),
                            "seconds": round(time.monotonic() - started, 3),
                        },
                    )
                self.reply(502, {"error": {"message": str(exc)}})

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Fast-RUA gateway listening on {args.host}:{args.port} -> {args.upstream} (model={args.model})", flush=True)
    try:
        srv.serve_forever()
    finally:
        srv.server_close()
        client.close()


if __name__ == "__main__":
    main()
