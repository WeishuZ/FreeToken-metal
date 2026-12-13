# Prefix cache sweeps

From the repository root, use a fresh output directory for each revision. Keep the
GPU idle. The example runs the [prefix benchmark](prefix_cache.md) four times,
once for each combination of depth and concurrency.

```sh
uv run python -m benchmarks.e2e.bench_prefix_sweep --depths 192,256 \
  --concurrency 1,2 --groups 2 --prompts-per-group 2 --shared-cache both \
  --repeats 3 --output baseline
uv run python -m benchmarks.e2e.bench_prefix_sweep --plot baseline/summary.csv --scenario shared
```

The runner starts one process at a time. Each process measures a single depth,
so automatic KV capacity can vary. Set `--capacity` explicitly to compare depths
under the same budget. Every combination must fit. A failure stops the sweep
and leaves completed JSONL files in place.

Supply comma-separated positive integers for any of `--depths` (required),
`--capacity`, `--page-size`, `--chunk-size`, `--shared-prefix`, `--groups`,
`--prompts-per-group`, `--suffix`, `--answer` and `--concurrency`. Omitted options use the prefix
benchmark defaults. The runner forwards `--repeats` and `--shared-cache`
unchanged to each process.

## Compare saved runs

Run the same matrix on the next revision with `--output candidate`. The
following commands read saved results without using the GPU.

```sh
uv run python -m benchmarks.e2e.bench_prefix_sweep \
  --summarize baseline/*.jsonl candidate/*.jsonl --output comparison.csv
uv run python -m benchmarks.e2e.bench_prefix_sweep --plot comparison.csv --scenario follow_shared
```

Each CSV row summarizes repeats with the same source file, configuration,
scenario, cache state and input hash. Check the hash before comparing revisions.
If generated replies change across repeats, the report keeps different histories
separate. Compare runs with the same page budget (`pages * page_size`), software
environment and workload. A chart shows the first six hash digits and scales
TTFT and throughput independently across displayed rows.

- `cache_hit_rate` divides total hits by total input tokens across repeats.
- `ttft_ms` is the median across individual requests. Older schema 2 traces only
  have a per-repeat median, so those rows use `ttft_basis=repeat_medians`.
- Input, prefill, output throughput and page counts are medians over repeats.
  Refer to the original JSONL for the samples behind a row.

For numeric differences, pass two separate summaries, one per revision.

```sh
uv run python -m benchmarks.e2e.bench_prefix_sweep --compare baseline/summary.csv \
  candidate/summary.csv --output changes.csv
```

Only identical configurations, environments and prompt hashes are paired. The
command reports unmatched counts and fails if no pair matches or a key is
ambiguous. Use the same version of the harness on both checkouts. Delta is
candidate minus baseline. Relative change is blank for a zero baseline.
Hit rates use the 0–1 scale. The P95 and P99 TTFT columns are blank below 20
and 100 requests or when an older trace lacks per-request times. Latencies
and throughput can vary across runs. Inspect raw samples before drawing conclusions.

## Plot concurrency curves

For an SVG with separate latency and throughput panels, vary only concurrency.
The number of prompts and the ordered input hash must stay fixed. Run from
a fresh directory name. Use `--plot` without `--output` for mixed workloads.

```sh
uv run python -m benchmarks.e2e.bench_prefix_sweep --depths 2048 --concurrency 1,2,4,8 \
  --groups 4 --prompts-per-group 10 --shared-cache both --capacity 4096 \
  --repeats 3 --output scaling
uv run python -m benchmarks.e2e.bench_prefix_sweep --plot scaling/summary.csv \
  --scenario shared --output scaling/shared.svg
```
