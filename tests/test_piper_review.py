"""Exercise the offline replay generator with synthetic task records."""

import json
import subprocess
import sys
from pathlib import Path

REVIEW = Path(__file__).resolve().parents[1] / "harness/scripts/piper_review.py"


def test_review_embeds_only_readable_runs_and_keeps_code_as_data(tmp_path):
    old = tmp_path / "piper-task-20261219T120000"
    run = tmp_path / "piper-task-20261219T130000"
    incomplete = tmp_path / "piper-task-20261219T140000"
    for folder in (old, run, incomplete):
        folder.mkdir()
    (old / "result.json").write_text('{"step": 1}')
    (incomplete / "result.json").write_text("{")
    result = {
        "step": 2,
        "settings": {"model": "fast-rua-4b-sft", "api_key_file": "private-file"},
        "operator_stop": {"active_cell": {"cell": 2, "code": "robot.wait(1)"}},
    }
    (run / "result.json").write_text(json.dumps(result))
    code = "print('</script><script>unexpected()</script>')"
    cell = dict(cell=1, t=0.75, step_after=2, code=code)
    (run / "cells.jsonl").write_text(json.dumps(cell))

    output = tmp_path / "replay.html"
    subprocess.run([sys.executable, REVIEW, "--source", tmp_path, "--output", output, "--limit", "1"], check=True)
    html = output.read_text(encoding="utf-8")
    assert "private-file" not in html and code not in html
    payload = html.split('id="records">', 1)[1].split("</script>", 1)[0]
    (record,) = json.loads(payload)
    assert record["id"] == run.name
    assert record["cells"][0]["code"] == code
    assert record["cells"][1]["kind"] == "人工中断"
    assert record["problems"] == {}
