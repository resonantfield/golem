"""Unit tests for the stdlib benchmark/smoke helpers (run with: uv run pytest tests)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import bench_metrics
import smoke
import summarize_bench

PROM_BEFORE = """\
# HELP vllm:num_preemptions_total Cumulative number of preemptions.
# TYPE vllm:num_preemptions_total counter
vllm:num_preemptions_total{engine="0",model_name="qwen3.8-27b-uncensored"} 2.0
vllm:prompt_tokens_total{engine="0",model_name="qwen3.8-27b-uncensored"} 1000.0
vllm:generation_tokens_total{engine="0",model_name="qwen3.8-27b-uncensored"} 50.0
vllm:kv_cache_usage_perc{engine="0",model_name="qwen3.8-27b-uncensored"} 0.25
vllm:prefix_cache_queries_total{engine="0"} 100.0
vllm:prefix_cache_hits_total{engine="0"} 10.0
"""
PROM_AFTER = """\
vllm:num_preemptions_total{engine="0",model_name="qwen3.8-27b-uncensored"} 2.0
vllm:prompt_tokens_total{engine="0",model_name="qwen3.8-27b-uncensored"} 25000.0
vllm:generation_tokens_total{engine="0",model_name="qwen3.8-27b-uncensored"} 6050.0
vllm:kv_cache_usage_perc{engine="0",model_name="qwen3.8-27b-uncensored"} 0.75
vllm:prefix_cache_queries_total{engine="0"} 200.0
vllm:prefix_cache_hits_total{engine="0"} 60.0
vllm:cache_config_info{block_size="1056",num_gpu_blocks="120",cache_dtype="auto"} 1.0
vllm:weird NaN
"""


def test_parse_sums_label_sets_and_skips_nonfinite() -> None:
    text = 'm{a="1"} 2\nm{a="2"} 3\nn +Inf\n'
    assert bench_metrics.parse_prometheus(text) == {"m": 5.0}


def test_delta_and_cache_labels() -> None:
    result = bench_metrics.delta(PROM_BEFORE, PROM_AFTER)
    counters = result["counters"]
    assert isinstance(counters, dict)
    assert counters["vllm:num_preemptions_total"] == 0.0
    assert counters["vllm:generation_tokens_total"] == 6000.0
    assert result["cache_config"] == {
        "block_size": "1056",
        "num_gpu_blocks": "120",
        "cache_dtype": "auto",
    }


def _write_level(
    d: Path,
    shape: str,
    conc: int,
    *,
    tpot_ms: float,
    ttft_p95_ms: float,
    preempt: int = 0,
    completed: int | None = None,
) -> None:
    n = conc * 2
    (d / f"{shape}_c{conc}.json").write_text(
        json.dumps(
            {
                "num_prompts": n,
                "completed": n if completed is None else completed,
                "output_throughput": conc * 1000.0 / tpot_ms,
                "median_tpot_ms": tpot_ms,
                "median_ttft_ms": ttft_p95_ms / 2,
                "p95_ttft_ms": ttft_p95_ms,
                "median_itl_ms": tpot_ms * 0.8,
            }
        )
    )
    (d / f"{shape}_c{conc}.metrics.json").write_text(
        json.dumps(
            {
                "counters": {"vllm:num_preemptions_total": preempt},
                "cache_config": {"block_size": "1056", "num_gpu_blocks": "120"},
            }
        )
    )
    (d / f"{shape}_c{conc}.sample.json").write_text(
        json.dumps({"max": {"vllm:kv_cache_usage_perc": 0.5}})
    )


def test_recommendation_stops_at_preemption(tmp_path: Path) -> None:
    for c, tpot in [(1, 20.0), (2, 25.0), (4, 35.0), (6, 50.0)]:
        _write_level(tmp_path, "loop", c, tpot_ms=tpot, ttft_p95_ms=5000)
    _write_level(tmp_path, "writeup", 1, tpot_ms=22.0, ttft_p95_ms=9000)
    _write_level(tmp_path, "writeup", 2, tpot_ms=27.0, ttft_p95_ms=12000)
    _write_level(tmp_path, "writeup", 4, tpot_ms=40.0, ttft_p95_ms=20000)
    _write_level(tmp_path, "writeup", 6, tpot_ms=55.0, ttft_p95_ms=30000, preempt=3)
    assert summarize_bench.main(["--dir", str(tmp_path)]) == 0
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["gating_shape"] == "writeup"
    assert summary["recommended_slots"] == 4
    assert summary["kv_pool_tokens"] == 126720
    assert summary["rows"][0]["decode_tps"] > summary["rows"][0]["stream_tps"]


def test_kv_tokens_prefers_smoke_figure(tmp_path: Path) -> None:
    bench = tmp_path / "bench"
    bench.mkdir()
    _write_level(bench, "loop", 1, tpot_ms=20.0, ttft_p95_ms=1000)
    (tmp_path / "smoke.json").write_text(json.dumps({"kv_cache_tokens": 81237}))
    assert summarize_bench.kv_tokens(bench) == 81237


def test_slow_stream_is_not_usable(tmp_path: Path) -> None:
    _write_level(tmp_path, "loop", 8, tpot_ms=100.0, ttft_p95_ms=1000)  # 10 tok/s per stream
    assert summarize_bench.main(["--dir", str(tmp_path), "--min-stream-tps", "15"]) == 0
    assert json.loads((tmp_path / "summary.json").read_text())["recommended_slots"] == 0


def test_reasoning_field_detection() -> None:
    assert smoke.reasoning_fields({"reasoning": "x", "reasoning_content": ""}) == ["reasoning"]
    assert smoke.reasoning_fields({"reasoning_content": " t "}) == ["reasoning_content"]
    assert smoke.reasoning_fields({"content": "391"}) == []


def test_clock_reason_decoding(tmp_path: Path) -> None:
    assert summarize_bench.decode_reasons(0x0) == "none"
    assert summarize_bench.decode_reasons(0x48) == "hw-slowdown+hw-thermal"
    csv = tmp_path / "loop_c2.reasons.csv"
    csv.write_text(
        "83, 198.5, 370.0, 690, 0x0000000000000048\n84, 201.0, 370.0, 690, 0x0000000000000048\n"
        "80, 360.0, 370.0, 1800, 0x0000000000000004\n"
    )
    r = summarize_bench.parse_reasons(csv)
    assert r["temp_max"] == 84.0 and r["power_limit"] == 370.0
    assert r["reasons"].startswith("hw-slowdown+hw-thermal 66%")
    assert r["fan"] is None
    csv.write_text("83, 198.5, 370.0, 690, 0x0000000000000020, 62\n")
    assert summarize_bench.parse_reasons(csv)["fan"] == 62.0
