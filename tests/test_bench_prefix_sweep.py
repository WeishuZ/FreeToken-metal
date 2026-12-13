"""Verify sweep reporting from saved prefix traces without loading a model."""

import csv
import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

COMMAND = [sys.executable, "-m", "benchmarks.e2e.bench_prefix_sweep"]


def test_summarize_and_plot(tmp_path: Path) -> None:
    trace = tmp_path / "runs.jsonl"
    report = tmp_path / "summary.csv"
    sample = dict(
        schema_version=3,
        scenario="shared",
        depth=192,
        repeat=0,
        concurrency=3,
        cache_state="cold",
        input_sha256="a",
        input_tokens=300,
        hits=[0, 50, 100],
        prefill_tokens=150,
        request_ttft_ms=[1, 2, 100],
        output_tokens_per_s=700,
        evicted_pages=3,
        peak_active_pages=12,
        peak_resident_pages=14,
        resident_pages=10,
    )
    rows = [
        sample,
        dict(sample, repeat=1, request_ttft_ms=[3, 5, 8]),
        dict(sample, cache_state="warm"),
        dict(sample, input_sha256="b"),
        dict(sample, schema_version=2, ttft_ms=7),
    ]
    trace.write_text("".join(json.dumps(row) + "\n" for row in rows))
    subprocess.run([*COMMAND, "--summarize", trace, "--output", report], check=True)
    with report.open(newline="") as stream:
        cold, warm, other, legacy = csv.DictReader(stream)
    assert cold["requests"] == "6"
    assert float(cold["ttft_ms"]) == 4
    assert float(cold["cache_hit_rate"]) == 0.5
    assert warm["cache_state"] == "warm"
    assert other["input_sha256"] == "b"
    assert legacy["ttft_basis"] == "repeat_medians"
    assert float(legacy["ttft_ms"]) == 7
    chart = subprocess.check_output([*COMMAND, "--plot", report], text=True)
    assert "warm" in chart and "cold" in chart


def test_sweep_preserves_existing_results(tmp_path: Path) -> None:
    previous = tmp_path / "run-0000.jsonl"
    previous.write_text("old results")
    result = subprocess.run(
        [*COMMAND, "--depths", "192,256", "--output", tmp_path], capture_output=True
    )
    assert result.returncode == 2
    assert b"already exists" in result.stderr
    assert previous.read_text() == "old results"


def test_compare_matched_inputs(tmp_path: Path) -> None:
    summaries = []
    for version in (1, 2):
        trace = tmp_path / f"v{version}.jsonl"
        sample = dict(
            schema_version=3,
            revision=f"v{version}",
            depth=192,
            scenario="shared",
            repeat=0,
            cache_state="cold",
            input_sha256="same",
            hits=[0] * 100,
            input_tokens=100,
            prefill_tokens=100,
            request_ttft_ms=[version] * 100,
            output_tokens_per_s=400,
            peak_active_pages=50,
            peak_resident_pages=50,
            resident_pages=20,
            evicted_pages=0,
        )
        trace.write_text(
            json.dumps(sample)
            + "\n"
            + json.dumps(dict(sample, input_sha256=f"different{version}"))
            + "\n"
        )
        summary = tmp_path / f"v{version}.csv"
        subprocess.run([*COMMAND, "--summarize", trace, "--output", summary], check=True)
        summaries.append(summary)
    diff = tmp_path / "comparison.csv"
    output = subprocess.check_output(
        [*COMMAND, "--compare", *summaries, "--output", diff], text=True
    )
    assert "Matched configurations: 1" in output
    with diff.open(newline="") as stream:
        rows = {row["metric"]: row for row in csv.DictReader(stream)}
    assert all(row["input_sha256"] == "same" for row in rows.values())
    assert float(rows["ttft_ms"]["change_pct"]) == 100
    assert float(rows["p99_ms"]["delta"]) == 1
    assert rows["evicted_pages"]["change_pct"] == ""


def test_concurrency_curves(tmp_path: Path) -> None:
    trace = tmp_path / "paired.jsonl"
    summary = tmp_path / "summary.csv"
    chart = tmp_path / "paired.svg"
    sample = dict(
        schema_version=3,
        revision="01234567",
        depth=192,
        device="A&B",
        repeat=0,
        input_sha256="test",
        scenario="shared",
        request_ttft_ms=[1, 2],
        hits=[0, 10],
        input_tokens=20,
        prefill_tokens=10,
        peak_active_pages=20,
        peak_resident_pages=22,
        resident_pages=22,
        evicted_pages=0,
        output_tokens_per_s=500,
    )
    with trace.open("w") as stream:
        for state in ("cold", "warm"):
            for concurrency in (1, 2):
                row = dict(sample, cache_state=state, concurrency=concurrency)
                stream.write(json.dumps(row) + "\n")
    subprocess.run([*COMMAND, "--summarize", trace, "--output", summary], check=True)
    subprocess.run([*COMMAND, "--plot", summary, "--output", chart], check=True)
    document = ET.parse(chart)
    assert len(document.findall(".//{*}polyline")) == 4
    assert len(document.findall(".//{*}circle")) == 8
