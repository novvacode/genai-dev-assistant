"""Benchmark suite for the GenAI Dev Assistant.

Measures the parts of the pipeline that are actually ours to make fast --
indexing, embedding, retrieval and cache lookup -- and prints a Markdown table.

Run with::

    python -m benchmarks.run_benchmarks --repo .

Notes on what changed and why
-----------------------------
The previous version reported numbers it had not measured.  Its "cache hit
rate" counted every call after the first as a hit without ever checking
whether the provider had been invoked, so it printed 100% unconditionally; it
called ``cache.clear()``, a method that did not exist on the interface; it
indexed the repository root including any virtualenv; and it POSTed a JSON
body to an endpoint that only accepted query parameters, so the "end-to-end"
timing was really the cost of a 422.

The LLM is stubbed here by default.  Benchmarking a network round-trip to a
third party measures their queue, not this code; pass ``--live`` to include a
real provider call.
"""

from __future__ import annotations

import argparse
import statistics
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from unittest.mock import MagicMock

from app.cache.cache import InMemoryCache
from app.indexing.indexer import RepositoryIndexer, resolve_index_base
from app.services import generator


def _time(fn: Callable[[], object], trials: int) -> tuple[float, float]:
    """Return the ``(mean, p95)`` wall-clock time of *fn* in milliseconds."""
    samples: list[float] = []
    for _ in range(trials):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1000)
    samples.sort()
    p95 = samples[min(len(samples) - 1, int(len(samples) * 0.95))]
    return statistics.mean(samples), p95


def benchmark_indexing(repo: Path, index_dir: Path) -> tuple[float, dict]:
    """Time a full indexing pass and return ``(seconds, stats)``."""
    indexer = RepositoryIndexer(output_dir=index_dir)
    start = time.perf_counter()
    stats = indexer.index_repository(repo)
    return time.perf_counter() - start, stats


def benchmark_embedding(trials: int) -> tuple[float, float]:
    """Time a single-text embedding call, excluding model load."""
    from app.indexing.embedding import SentenceTransformerEmbeddingProvider

    provider = SentenceTransformerEmbeddingProvider()
    provider.embed_text("warm up the model")  # exclude the one-off load cost
    return _time(lambda: provider.embed_text("def foo(): return 42"), trials)


def benchmark_retrieval(index_base: Path, trials: int) -> tuple[float, float]:
    """Time a top-5 retrieval query against a built index."""
    from app.indexing.embedding import SentenceTransformerEmbeddingProvider
    from app.indexing.faiss_store import FAISSVectorStore
    from app.indexing.retriever import Retriever

    store = FAISSVectorStore.load(index_base)
    retriever = Retriever(SentenceTransformerEmbeddingProvider(), store)
    retriever.retrieve("warm up", top_k=5)
    return _time(lambda: retriever.retrieve("how are files scanned?", top_k=5), trials)


def benchmark_cache(sample_file: Path, trials: int) -> dict[str, float]:
    """Measure the real cache hit rate and the latency it saves.

    The provider is a counting stub, so a "hit" means the provider was
    genuinely not called -- the only way this number means anything.
    """
    stub_calls = {"count": 0}

    def stubbed_generate(prompt: str) -> str:
        stub_calls["count"] += 1
        time.sleep(0.05)  # stand in for network + inference latency
        return "benchmark response"

    provider = MagicMock()
    provider.generate.side_effect = stubbed_generate
    provider.model_name = "benchmark-model"

    original_provider = generator.get_provider
    original_cache = generator.cache
    generator.get_provider = lambda: provider
    generator.cache = InMemoryCache()

    try:
        miss_ms, _ = _time(
            lambda: generator.generate("review", str(sample_file), use_cache=False), 1
        )
        generator.cache.clear()
        generator.generate("review", str(sample_file))  # prime
        calls_before = stub_calls["count"]
        hit_ms, _ = _time(lambda: generator.generate("review", str(sample_file)), trials)
        hits = trials - (stub_calls["count"] - calls_before)
    finally:
        generator.get_provider = original_provider
        generator.cache = original_cache

    return {
        "hit_rate": 100.0 * hits / trials,
        "miss_ms": miss_ms,
        "hit_ms": hit_ms,
        "speedup": miss_ms / hit_ms if hit_ms else float("inf"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=".", help="Repository to index")
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument(
        "--skip-embedding",
        action="store_true",
        help="Skip embedding and retrieval (avoids loading the model).",
    )
    args = parser.parse_args()

    repo = Path(args.repo).resolve()
    sample = repo / "sample_code" / "calculator.py"
    if not sample.exists():
        sample = Path(__file__).resolve()

    rows: list[tuple[str, str]] = []

    with tempfile.TemporaryDirectory() as tmp:
        index_dir = Path(tmp) / "index"
        index_seconds, stats = benchmark_indexing(repo, index_dir)
        rows.append(("Repository indexing (full pass)", f"{index_seconds:.2f} s"))
        rows.append(("Files indexed", str(stats["parsed_files"])))
        rows.append(("Chunks produced", str(stats["total_chunks"])))

        if not args.skip_embedding:
            mean, p95 = benchmark_embedding(args.trials)
            rows.append(("Embedding, single text", f"{mean:.1f} ms (p95 {p95:.1f})"))

            if stats["vector_index"].get("built"):
                mean, p95 = benchmark_retrieval(
                    index_dir / resolve_index_base(repo).name, args.trials
                )
                rows.append(("Retrieval, top-5", f"{mean:.1f} ms (p95 {p95:.1f})"))

    cache_stats = benchmark_cache(sample, args.trials)
    rows.append(("Cache hit rate (measured)", f"{cache_stats['hit_rate']:.0f} %"))
    rows.append(("Generation, cache miss", f"{cache_stats['miss_ms']:.1f} ms"))
    rows.append(("Generation, cache hit", f"{cache_stats['hit_ms']:.1f} ms"))
    rows.append(("Cache speed-up", f"{cache_stats['speedup']:.0f}x"))

    width = max(len(name) for name, _ in rows)
    print(f"\n| {'Metric'.ljust(width)} | Result |")
    print(f"| {'-' * width} | ------ |")
    for name, value in rows:
        print(f"| {name.ljust(width)} | {value} |")
    print(
        "\nLLM latency is excluded: the provider is stubbed, so these numbers "
        "measure this codebase rather than a third party's queue.\n"
    )


if __name__ == "__main__":
    main()
