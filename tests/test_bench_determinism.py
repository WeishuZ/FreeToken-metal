"""Check replay paths without requiring invariance across different kernels."""

import json
import subprocess
import sys
from pathlib import Path


def test_replay_controls(tmp_path: Path) -> None:
    output = tmp_path / "replay.jsonl"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "benchmarks.e2e.bench_determinism",
            "--depth",
            "65",
            "--steps",
            "3",
            "--batch-sizes",
            "1",
            "2",
            "--chunk-sizes",
            "32",
            "65",
            "--output",
            str(output),
        ],
        check=True,
    )
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    cached, single, paired, prefill, chunked, full = rows
    assert cached["hits"] == 64
    assert paired["batch_sizes"] == [2] * 4
    assert prefill["scenario"] == "prefill_vs_decode"
    assert prefill["compared_positions"] == 3
    assert chunked["chunks"] == 3
    for control in (single, full):
        assert control["max_abs_error"] == 0
        assert control["bitwise_match_rate"] == control["top1_match_rate"] == 1
        assert control["first_divergence"] is None
