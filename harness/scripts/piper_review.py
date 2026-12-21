"""Build a portable read-only replay of recent PiPER tests. Requires only Python 3.10+."""

import argparse
import base64
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
UI = Path(__file__).with_suffix("")
CAMERAS = ("head", "left_wrist", "right_wrist")
CLOSE = re.compile(r"""['"](left|right)['"],\s*['"]close['"]""")


def rows(path):
    if path.is_file():
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)


def photo(path):
    if path.is_file() and not path.is_symlink():
        return "data:image/jpeg;base64," + base64.b64encode(path.read_bytes()).decode()
    return None


def trajectory(path):
    # Each row is [elapsed s, left/right height above table, left/right jaw gap, left/right pitch].
    samples = []
    start = floor = None
    for row in rows(path):
        view = row["view"]
        if start is None:
            start = row["t"]
            floor = view["floor"]
        arms = [view["arms"][key] for key in ("left", "right")]
        heights = [round(1000 * (a["tcp"][2][3] - view["floor"]), 2) for a in arms]
        widths = [round(1000 * a["opening_m"], 2) for a in arms]
        pitch = [round(a["angles"][0], 1) for a in arms]
        samples.append([round(row["t"] - start, 3), *heights, *widths, *pitch])
    return samples, floor


def category(error):
    if not error:
        return ""
    if "NotExecuted:" in error:
        return "运动拒绝"
    if "EpisodeOver:" in error:
        return "任务终止"
    return error.strip().splitlines()[-1].split(":", 1)[0][:60]


def observations(folder):
    """Crops and marks attached to model replies are separate from the three raw cameras."""
    path = folder / "transcript.json"
    images = {}
    if not path.is_file():
        return images
    turn = 0
    for message in json.loads(path.read_text(encoding="utf-8")):
        if message["role"] == "assistant":
            turn += 1
        content = message.get("content")
        if not turn or not isinstance(content, list):
            continue
        for part in content:
            name = part.get("file", "")
            # A long conversation replaces older inline pictures with numbered
            # placeholders, while the corresponding JPEG stays on disk.
            removed = re.match(r"\[picture (\d+) removed to keep the conversation small", part.get("text", ""))
            if removed:
                name = f"pictures/{int(removed[1]):03}_look.jpg"
            elif part.get("type") != "picture":
                continue
            if re.fullmatch(r"pictures/\d+_look\.jpg", name):
                image = photo(folder / name)
                if image:
                    images.setdefault(turn, []).append(image)
    return images


def episode(folder):
    result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    samples, floor = trajectory(folder / "trajectory.jsonl")
    seconds = max(result.get("seconds") or 0, samples[-1][0] if samples else 0)
    stop = result.get("operator_stop") or {}
    diagnostics = result.get("motion_diagnostics") or {}
    pictures = observations(folder)
    cells = []
    snapshots = [[0, 0, [photo(folder / "pictures" / f"{n:03}_start_{cam}.jpg") for n, cam in enumerate(CAMERAS, 1)]]]
    for row in rows(folder / "cells.jsonl"):
        num, t = int(row["cell"]), row["t"]
        # result.seconds is rounded to tenths, but cell times retain milliseconds.
        seconds = max(seconds, t)
        error = row.get("error") or ""
        kind = category(error)
        closes = []
        for call in row.get("calls", []):
            if call["name"] != "gripper" or call.get("error"):
                continue
            match = CLOSE.match(call["args"])
            if match:
                # Tool timestamps are relative to cell start; cell.t is the end.
                at = t - row["seconds"] + call["t"] + call["s"]
                side = int(match[1] == "right")
                nearest = min(samples, key=lambda s: abs(s[0] - at)) if samples else None
                height = nearest[1 + side] if nearest and abs(nearest[0] - at) < 0.3 else None
                closes.append([side, height])
        images = [photo(folder / "frames" / f"cell{num:03}_{cam}.jpg") for cam in CAMERAS]
        if any(images):
            snapshots.append([num, t, images])
        cells.append(
            dict(
                n=num,
                t=t,
                code=row["code"],
                output=row.get("output") or "",
                error=error,
                kind=kind,
                step=int(row["step_after"]),
                closes=closes,
                pictures=pictures.get(row.get("turn", num), []),
            )
        )
    active = stop.get("active_cell")
    if active and not any(c["n"] == active["cell"] for c in cells):
        cells.append(
            dict(
                n=int(active["cell"]),
                t=seconds,
                code=active["code"],
                output="",
                error="操作员中断了本轮执行",
                kind="人工中断",
                step=int(result["step"]),
                closes=[],
            )
        )
    problems = Counter(c["kind"] for c in cells if c["kind"] not in ("", "运动拒绝", "人工中断", "任务终止"))
    model = result.get("settings", {}).get("model") or "未知模型"
    short = re.search(r"(\d+[bB])\b", model)
    return dict(
        id=folder.name,
        stamp=folder.name.split("-")[2],
        model=model,
        short=short[1].upper() if short else model,
        instruction=result.get("instruction", ""),
        steps=int(result["step"]),
        seconds=seconds,
        floor=round(floor * 1000, 2) if floor is not None else None,
        end=result.get("end"),
        reason=diagnostics.get("stop_reason") or stop.get("reason") or "",
        refused=int(diagnostics["refused"]) if diagnostics.get("refused") is not None else None,
        previews=diagnostics.get("unreachable_previews"),
        unconfirmed=diagnostics.get("unconfirmed_grasps"),
        problems=problems,
        trace=samples,
        cells=cells,
        shots=snapshots,
    )


def build(source, output, limit):
    folders = sorted(
        (
            d
            for d in source.glob("piper-task-*")
            if (d / "result.json").is_file()
            and not d.is_symlink()
            and re.fullmatch(r"piper-task-\d{8}T\d{6}(-\d+)?", d.name)
        ),
        reverse=True,
    )
    runs = []
    for folder in folders:
        try:
            runs.append(episode(folder))
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            print(f"Skipped {folder.name}: {exc}")
        if len(runs) == limit:
            break
    if not runs:
        raise SystemExit(f"No readable runs under {source}")
    # Logs are data only. In particular, never embed the raw settings or execute cell code.
    payload = json.dumps(runs, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    html = (UI / "index.html").read_text(encoding="utf-8")
    for name in ("style.css", "app.js"):
        html = html.replace("/*" + name + "*/", (UI / name).read_text(encoding="utf-8"))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html.replace("/*data*/", payload), encoding="utf-8")
    print(f"{len(runs)} runs · {sum(len(r['cells']) for r in runs)} cells · {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "runs/eval_piper_real")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/piper-review/index.html")
    parser.add_argument("--limit", type=int, default=16)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    build(args.source, args.output, args.limit)
