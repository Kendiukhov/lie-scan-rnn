from __future__ import annotations

from lie_scan.benchmark import benchmark_scans, resolve_device, summarize_benchmarks


def test_cpu_benchmark_returns_tidy_positive_timings() -> None:
    records = benchmark_scans(
        [3, 7],
        batch_size=2,
        repeats=2,
        warmup=0,
        device="cpu",
        include_backward=False,
    )
    assert len(records) == 2 * 2 * 2
    assert set(records["implementation"]) == {"serial", "hillis_steele"}
    assert (records["elapsed_ms"] > 0).all()
    summary = summarize_benchmarks(records)
    assert len(summary) == 2 * 2
    assert (summary["blocks"] == 2).all()


def test_auto_device_resolves_to_supported_backend() -> None:
    assert resolve_device("auto").type in {"cpu", "mps", "cuda"}
