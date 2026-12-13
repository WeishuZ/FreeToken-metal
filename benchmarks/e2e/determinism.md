# Scheduler logit comparisons

Run from the repository root after uv sync.

```sh
uv run python -m benchmarks.e2e.bench_determinism --output logits.jsonl
uv run python -m benchmarks.e2e.bench_determinism --depth 257 --steps 8 \
  --batch-sizes 1 2 4 8 --chunk-sizes 64 128 256 257 --strict --output controls.jsonl
```

The reference is one cold request with a single prefill followed by decode on the
same tiny BF16 full-attention fixture as the prefix benchmark. A diagnostic sampler
captures logits before substituting seeded continuation tokens for request zero.
Each decode verifies its actual input token. This synchronizes the device, so use
the separate prefix benchmark for timing.

- Cached replay reuses all but the last prompt token from the completed reference.
- Batch replay runs the target alongside independent equal-length greedy requests.
  The target comes first. Recorded sizes exclude graph padding.
- Chunk replay starts cold with a fresh scheduler per prefill budget.
- Prefill vs decode recomputes the entire history cold after each forced token.
  This costs one full prefill per decode step. Start with short prompts.

Each JSONL row compares one path to the reference. Cache, batch and chunk rows
include the last prompt position and each forced token. Prefill vs decode begins
at the first forced token. The first divergence is zero-based within that set,
or null. Bitwise agreement counts individual logits after conversion to float32.
Top-1 agreement counts positions before forcing. Errors cover all vocabulary entries.
Batch size one and a chunk budget at least as large as the prompt serve as controls.

Differences are measurements of path sensitivity on synthetic inputs. Neither path
is an independent accuracy oracle. Strict mode exits 1 after writing results if any
bits differ. Invalid traces or nonfinite values fail even without strict mode.
