"""Compare next-token logits on fixed token histories through the plain Radix scheduler."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import mlx.core as mx
import numpy as np

from benchmarks.e2e.bench_prefix_cache import measure
from ftmetal.core import Batch
from ftmetal.engine.config import EngineConfig
from ftmetal.engine.sample import BatchSamplingArgs, Sampler
from ftmetal.scheduler.prefill import ChunkedReq
from ftmetal.scheduler.scheduler import Scheduler
from tests.tiny_model import TINY_FULL_ATTENTION_CONFIG, build_reference, save_checkpoint


class ReplaySampler(Sampler):
    """Record request zero before forcing its next token, independent of row order."""

    def __init__(self, vocab_size: int, tokens: np.ndarray) -> None:
        super().__init__(vocab_size)
        self.tokens = tokens
        self.rows: list[np.ndarray] = []
        self.sizes: list[int] = []
        self.hits = 0
        self.chunks = 0
        self.target: int | None = None

    def prepare(self, batch: Batch) -> BatchSamplingArgs:
        self.target = None
        for index, req in enumerate(batch.reqs):
            if req.uid == 0:
                if batch.is_decode:
                    assert int(batch.input_ids[index].item()) == self.tokens[len(self.rows) - 1]
                self.chunks += int(batch.is_prefill)
                if not isinstance(req, ChunkedReq):
                    self.target = index
                    self.sizes.append(batch.size)
        return super().prepare(batch)

    def sample(self, logits: mx.array, args: BatchSamplingArgs) -> mx.array:
        tokens = super().sample(logits, args)
        if self.target is not None:
            step = len(self.rows)
            self.rows.append(np.array(logits[self.target].astype(mx.float32)))
            if step < len(self.tokens):
                tokens[self.target] = int(self.tokens[step])
        return tokens


def replay(scheduler: Scheduler, prompts: list[np.ndarray], forced: np.ndarray) -> ReplaySampler:
    original = scheduler.engine.sampler
    sampler = ReplaySampler(original.vocab_size, forced)
    scheduler.engine.sampler = sampler
    try:
        sample, outputs = measure(scheduler, "replay", prompts, len(forced) + 1, False)
        np.testing.assert_array_equal(outputs[0][:-1], forced)
        assert len(sampler.rows) == len(forced) + 1
        sampler.hits = sample.hits[0]
        return sampler
    finally:
        scheduler.engine.sampler = original


def compare(reference: np.ndarray, candidate: np.ndarray) -> dict[str, float | int | None]:
    assert reference.shape == candidate.shape
    if not np.isfinite(reference).all() or not np.isfinite(candidate).all():
        raise ValueError("non-finite logits")
    error = np.abs(reference - candidate)
    equal = reference.view(np.uint32) == candidate.view(np.uint32)
    differing = np.flatnonzero(~equal.all(axis=1))
    return dict(
        max_abs_error=float(error.max()),
        mean_abs_error=float(error.mean()),
        bitwise_match_rate=float(equal.mean()),
        top1_match_rate=float((reference.argmax(axis=1) == candidate.argmax(axis=1)).mean()),
        first_divergence=int(differing[0]) if differing.size else None,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depth", type=int, default=257)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[2, 4, 8])
    parser.add_argument("--chunk-sizes", type=int, nargs="+", default=[64, 128, 256])
    parser.add_argument("--strict", action="store_true", help="Fail on any bitwise difference")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.depth < 2 or args.steps < 1 or args.seed < 0:
        parser.error("need depth >= 2, steps >= 1 and seed >= 0")
    if not all(1 <= size <= 8 for size in args.batch_sizes):
        parser.error("batch sizes must be in [1, 8]")
    if min(args.chunk_sizes) < 1:
        parser.error("chunk sizes must be positive")
    rng = np.random.default_rng(args.seed)
    prompts = list(rng.integers(1, 120, (max(args.batch_sizes), args.depth), dtype=np.int32))
    forced = np.random.default_rng([args.seed, 1]).integers(1, 120, args.steps, dtype=np.int32)
    capacity = max(1024, (args.depth + args.steps + 2) * len(prompts))
    rows = []
    with tempfile.TemporaryDirectory() as directory:
        config = dict(TINY_FULL_ATTENTION_CONFIG, max_position_embeddings=capacity)
        model = build_reference(10, config)
        model.set_dtype(mx.bfloat16)
        save_checkpoint(model, Path(directory), None)

        def build(chunk_size: int) -> Scheduler:
            return Scheduler(
                EngineConfig(
                    model_path=directory,
                    dtype=mx.bfloat16,
                    max_running_req=8,
                    page_size=1,
                    num_page_override=capacity,
                    max_extend_tokens_override=chunk_size,
                ),
                set(),
            )

        scheduler = build(capacity)
        baseline = replay(scheduler, prompts[:1], forced)
        assert baseline.hits == 0 and baseline.chunks == 1
        reference = np.stack(baseline.rows)

        def record(scenario: str, candidate: ReplaySampler) -> None:
            rows.append(
                dict(
                    scenario=scenario,
                    seed=args.seed,
                    depth=args.depth,
                    steps=args.steps,
                    device=mx.device_info()["device_name"],
                    mlx=mx.__version__,
                    hits=candidate.hits,
                    batch_sizes=candidate.sizes,
                    chunks=candidate.chunks,
                    chunk_size=scheduler.config.max_extend_tokens,
                    **compare(reference, np.stack(candidate.rows)),
                )
            )

        cached = replay(scheduler, prompts[:1], forced)
        assert cached.hits == args.depth - 1
        record("cached", cached)
        for size in args.batch_sizes:
            scheduler.cache_manager.flush()
            batch = replay(scheduler, prompts[:size], forced)
            assert batch.hits == 0 and all(actual == size for actual in batch.sizes)
            record("batch", batch)

        prefill_rows = []
        for step in range(1, args.steps + 1):
            scheduler.cache_manager.flush()
            history = np.concatenate((prompts[0], forced[:step]))
            prefill = replay(scheduler, [history], forced[:0])
            assert prefill.hits == 0 and prefill.chunks == 1
            prefill_rows.extend(prefill.rows)
        rows.append(
            dict(
                scenario="prefill_vs_decode",
                seed=args.seed,
                depth=args.depth,
                steps=args.steps,
                device=mx.device_info()["device_name"],
                mlx=mx.__version__,
                **compare(reference[1:], np.stack(prefill_rows)),
            )
        )
        for size in args.chunk_sizes:
            scheduler = build(size)
            chunked = replay(scheduler, prompts[:1], forced)
            assert chunked.hits == 0 and chunked.chunks == (args.depth + size - 1) // size
            record("chunk", chunked)
    for row in rows:
        row.update(
            dtype="bfloat16",
            model_seed=10,
            page_size=1,
            capacity=capacity,
            command_graph=scheduler.config.command_graph,
        )
        row["compared_positions"] = (
            args.steps if row["scenario"] == "prefill_vs_decode" else args.steps + 1
        )
    report = "".join(json.dumps(row) + "\n" for row in rows)
    print(report, end="")
    if args.output:
        args.output.write_text(report)
    if args.strict and any(row["first_divergence"] is not None for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
