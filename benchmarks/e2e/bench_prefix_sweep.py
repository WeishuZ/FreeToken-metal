"""Run a prefix cache matrix, summarize existing JSONL files, or plot a scenario."""

from __future__ import annotations

import argparse
import csv
import io
import itertools
import json
import subprocess
import sys
from collections import defaultdict
from html import escape
from pathlib import Path
from statistics import median, quantiles

AXES = (
    "depths capacity concurrency page-size shared-prefix groups prompts-per-group "
    "chunk-size suffix answer"
).split()
CONFIG = (
    "revision device mlx macos python dtype model_seed seed depth pages page_size chunk_size "
    "concurrency groups prompts_per_group shared_prefix suffix answer turns checked "
    "command_graph cache_state "
    "scenario input_sha256 schema_version"
).split()
MEDIANS = (
    "input_tokens prefill_tokens output_tokens_per_s peak_active_pages peak_resident_pages "
    "resident_pages"
).split()
SUMMARY = (
    "repeats",
    "requests",
    "cache_hit_rate",
    "ttft_ms",
    "ttft_basis",
    "p95_ms",
    "p99_ms",
    "evicted_pages",
)


def positive_values(value: str) -> list[int]:
    values = [int(token) for token in value.split(",")]
    if min(values) < 1 or len(set(values)) != len(values):
        raise argparse.ArgumentTypeError("expected distinct positive integers")
    return values


def summarize(paths: list[Path], destination: Path) -> None:
    """Keep each file, effective configuration and prompt history separate."""
    report = io.StringIO()
    writer = csv.writer(report)
    writer.writerow(["source", *CONFIG, *SUMMARY, *MEDIANS])
    for path in paths:
        groups = defaultdict(list)
        with path.open() as trace:
            for line in trace:
                sample = json.loads(line)
                if sample.get("schema_version") not in (2, 3) or "input_sha256" not in sample:
                    raise ValueError(f"{path}: expected a prefix cache schema 2 or 3 trace")
                groups[tuple(sample.get(name) for name in CONFIG)].append(sample)
        if not groups:
            raise ValueError(f"{path}: empty trace")
        for key, samples in groups.items():
            if len({sample["repeat"] for sample in samples}) != len(samples):
                raise ValueError(f"{path}: duplicate repeats for {samples[0]['scenario']}")
            requests = sum(len(sample["hits"]) for sample in samples)
            hits = sum(sum(sample["hits"]) for sample in samples)
            total = sum(sample["input_tokens"] for sample in samples)
            if samples[0]["schema_version"] == 3:
                times = [value for sample in samples for value in sample["request_ttft_ms"]]
                if any(len(row["request_ttft_ms"]) != len(row["hits"]) for row in samples):
                    raise ValueError(f"{path}: missing per-request TTFT values")
                basis = "requests"
                p95 = quantiles(times, n=20, method="inclusive")[18] if requests >= 20 else ""
                p99 = quantiles(times, n=100, method="inclusive")[98] if requests >= 100 else ""
                evicted = median(sample["evicted_pages"] for sample in samples)
            else:
                times = [sample["ttft_ms"] for sample in samples]
                basis = "repeat_medians"
                p95 = p99 = evicted = ""
            writer.writerow(
                [
                    path,
                    *key,
                    len(samples),
                    requests,
                    hits / total,
                    median(times),
                    basis,
                    p95,
                    p99,
                    evicted,
                    *(median(row[name] for row in samples) for name in MEDIANS),
                ]
            )
    with destination.open("x", newline="") as output:
        output.write(report.getvalue())


def compare(baseline: Path, candidate: Path, destination: Path) -> None:
    """Pair only identical environments, workloads and ordered prompt hashes."""
    fields = [name for name in CONFIG if name != "revision"]

    def load(path: Path) -> dict[tuple[str, ...], dict[str, str]]:
        indexed = {}
        with path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                key = tuple(row[name] for name in fields)
                if key in indexed:
                    raise ValueError(f"{path}: duplicate settings for {row['scenario']}")
                indexed[key] = row
        return indexed

    before, after = load(baseline), load(candidate)
    common = before.keys() & after.keys()
    if not common:
        raise ValueError("no matching workload, environment and input hash")
    metrics = ("cache_hit_rate", "ttft_ms", "p95_ms", "p99_ms", "evicted_pages", *MEDIANS)
    with destination.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["baseline", "candidate", *fields, "metric", "before", "after", "delta", "change_pct"]
        )
        for key in sorted(common):
            left, right = before[key], after[key]
            for metric in metrics:
                if not left[metric] or not right[metric]:
                    continue
                old, new = float(left[metric]), float(right[metric])
                change = 100 * (new - old) / old if old else ""
                writer.writerow(
                    [left["revision"], right["revision"], *key, metric, old, new, new - old, change]
                )
    print(
        f"Matched configurations: {len(common)}. Unmatched baseline {len(before) - len(common)}, "
        f"candidate {len(after) - len(common)}."
    )


def curves(rows: list[dict[str, str]], destination: Path) -> None:
    """Draw a concurrency sweep for one fixed workload using only the standard library."""
    fixed = [name for name in CONFIG if name not in ("revision", "concurrency", "cache_state")]
    if len({tuple(row[name] for name in [*fixed, "requests"]) for row in rows}) != 1:
        raise ValueError(
            "SVG requires one workload and input hash. Fix --prompts-per-group and depth."
        )
    series = defaultdict(dict)
    for row in rows:
        key = (row["revision"], row["cache_state"])
        count = int(row["concurrency"])
        if count in series[key]:
            raise ValueError("duplicate concurrency in a series")
        series[key][count] = row
    counts = sorted({int(row["concurrency"]) for row in rows})
    if len(counts) < 2:
        raise ValueError("SVG requires at least two concurrency values")
    first = rows[0]
    height = 378 + 24 * len(series)
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="940" height="{height}" '
        f'viewBox="0 0 940 {height}" font-family="system-ui,sans-serif" fill="#162b43">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="28" y="34" font-size="20" font-weight="600">{escape(first["scenario"].title())}'
        f" · {escape(first['device'])} · {escape(first['requests'])} requests per point</text>",
        '<text x="910" y="34" text-anchor="end" font-size="13">'
        f"Input hash {escape(first['input_sha256'][:10])}</text>",
        '<text x="470" y="348" text-anchor="middle">Outstanding requests</text>',
    ]
    panels = [("ttft_ms", "Median TTFT (ms)"), ("output_tokens_per_s", "Output (tokens/s)")]
    for panel, (metric, label) in enumerate(panels):
        left = 82 + panel * 460
        scale = max(float(row[metric]) for row in rows) or 1
        svg.append(f'<text x="{left}" y="74" font-weight="600">{label}</text>')
        for tick in range(5):
            y = 294 - 48 * tick
            value = scale * tick / 4
            tick_label = f"{value:,.0f}" if scale >= 100 else f"{value:.3f}"
            svg.append(f'<path d="M{left} {y}h350" stroke="#d6dee6"/>')
            svg.append(
                f'<text x="{left - 8}" y="{y + 4}" font-size="12" text-anchor="end">'
                f"{tick_label}</text>"
            )
        positions = {n: left + 350 * (n - counts[0]) / (counts[-1] - counts[0]) for n in counts}
        for count, x in positions.items():
            svg.append(f'<text x="{x}" y="316" text-anchor="middle">{count}</text>')
        for index, ((revision, state), values) in enumerate(sorted(series.items())):
            color = f"hsl({(211 + 139 * index) % 360},72%,36%)"
            points = []
            for count, row in sorted(values.items()):
                value = float(row[metric])
                x, y = positions[count], 294 - 192 * value / scale
                points.append(f"{x},{y}")
                svg.append(
                    f'<circle cx="{x}" cy="{y}" r="4" fill="{color}">'
                    f"<title>{value:.4f}</title></circle>"
                )
            svg.append(
                f'<polyline points="{" ".join(points)}" fill="none" '
                f'stroke="{color}" stroke-width="2.5"/>'
            )
            if panel == 0:
                y = 377 + index * 24
                svg.append(
                    f'<path d="M82 {y - 4}h25" stroke="{color}" stroke-width="3"/>'
                    f'<text x="116" y="{y}" fill="{color}" font-weight="600">'
                    f"{escape(state)} · {escape(revision[:8])}</text>"
                )
    with destination.open("x") as output:
        output.write("\n".join([*svg, "</svg>"]))


def plot(path: Path, scenario: str, destination: Path | None) -> None:
    """Show relative TTFT and throughput on independent linear scales."""
    with path.open(newline="") as report:
        rows = [row for row in csv.DictReader(report) if row["scenario"] == scenario]
    if not rows:
        raise ValueError(f"{path}: no rows for {scenario}")
    if destination:
        curves(rows, destination)
        return
    rows.sort(
        key=lambda row: (
            row["revision"],
            row["cache_state"],
            int(row["depth"]),
            int(row["concurrency"]),
        )
    )
    metrics = ("ttft_ms", "output_tokens_per_s")
    maxima = {name: max(float(row[name]) for row in rows) for name in metrics}
    print(f"{scenario} ({len(rows)} configurations)")
    print(f"{'Revision State    Depth Conc Input':35} {'TTFT (ms)':28} Output (tok/s)")
    for row in rows:
        print(
            f"{row['revision'][:8]:8} {row['cache_state']:6} {row['depth']:>6} "
            f"{row['concurrency']:>4} {row['input_sha256'][:6]:6}",
            end="",
        )
        for metric, maximum in maxima.items():
            value = float(row[metric])
            width = round(18 * value / maximum) if maximum else 0
            print(f" {value:9.3f} {'#' * width:18}", end="")
        print(f" {Path(row['source']).name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--depths", type=positive_values, help="Sweep comma-separated depths")
    modes.add_argument("--summarize", type=Path, nargs="+", help="Combine existing JSONL files")
    modes.add_argument(
        "--compare",
        type=Path,
        nargs=2,
        metavar=("BASE", "CANDIDATE"),
        help="Compare two summary CSVs",
    )
    modes.add_argument("--plot", type=Path, help="Print a bar chart from a summary CSV")
    parser.add_argument("--scenario", help="Scenario to plot (default shared)")
    parser.add_argument("--output", type=Path, help="New sweep directory, report CSV or plot SVG")
    for axis in AXES[1:]:
        parser.add_argument(f"--{axis}", type=positive_values, help="Comma-separated values")
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--shared-cache", choices=["cold", "warm", "both"])
    args = parser.parse_args()
    axes = {name: values for name in AXES if (values := vars(args)[name.replace("-", "_")])}
    if not args.depths and (axes or args.repeats is not None or args.shared_cache):
        parser.error("sweep settings require --depths")
    if args.plot:
        if args.output and args.output.suffix != ".svg":
            parser.error("--plot output must end in .svg")
        plot(args.plot, args.scenario or "shared", args.output)
        return
    if args.scenario:
        parser.error("--scenario requires --plot")
    if not args.output:
        parser.error("specify --output for runs or summaries")
    if args.output.exists():
        parser.error(f"{args.output} already exists")
    if args.compare:
        compare(*args.compare, args.output)
    elif args.summarize:
        summarize(args.summarize, args.output)
    else:
        command = [sys.executable, "-m", "benchmarks.e2e.bench_prefix_cache"]
        if args.repeats is not None:
            if args.repeats < 1:
                parser.error("--repeats must be positive")
            command.extend(["--repeats", str(args.repeats)])
        if args.shared_cache:
            command.extend(["--shared-cache", args.shared_cache])
        args.output.mkdir(parents=True)
        traces = []
        for index, values in enumerate(itertools.product(*axes.values())):
            path = args.output / f"run-{index:04d}.jsonl"
            invocation = command.copy()
            for name, value in zip(axes, values, strict=True):
                invocation.extend([f"--{name}", str(value)])
            invocation.extend(["--output", str(path)])
            print(" ".join(invocation), flush=True)
            subprocess.run(invocation, check=True)
            traces.append(path)
        summarize(traces, args.output / "summary.csv")


if __name__ == "__main__":
    main()
