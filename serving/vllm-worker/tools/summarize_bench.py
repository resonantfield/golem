"""Summarize a bench-worker.sh run and recommend a Golem ``slots`` value.

Reads ``<shape>_c<N>.json`` (vllm bench serve results) plus the matching
``.metrics.json`` and ``.sample.json`` files, writes ``summary.md`` and ``summary.json``
into the same directory, and prints the table.

A concurrency level is *usable* when every request completed, there were zero
preemptions, median per-stream decode is at least ``--min-stream-tps``, and p95 TTFT is
at most ``--max-ttft-p95-s``. The recommendation is the highest usable level of the
gating shape (``writeup`` if measured, else ``loop``) that is also usable for the other
shapes measured at that level, except ``ceiling``, which is an informational worst case.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import re
import statistics
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

_RESULT_RE = re.compile(r"^(?P<shape>[a-z]+)_c(?P<conc>\d+)\.json$")
GATING_ORDER: tuple[str, ...] = ("writeup", "loop", "ceiling", "short")


@dataclass(frozen=True)
class Row:
    """One benchmark level."""

    shape: str
    concurrency: int
    requests: int
    completed: int
    output_tps: float
    stream_tps: float
    decode_tps: float
    ttft_p50_s: float
    ttft_p95_s: float
    preemptions: int
    kv_usage_max_pct: float
    prefix_hit_pct: float | None
    spec_accept_pct: float | None
    usable: bool


def _load(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    data: dict[str, Any] = json.loads(path.read_text())
    return data


def _num(data: dict[str, Any], *keys: str) -> float:
    for key in keys:
        value = data.get(key)
        if isinstance(value, (int, float)):
            return float(value)
    return 0.0


def _ratio(num: float, den: float) -> float | None:
    return round(100.0 * num / den, 1) if den > 0 else None


def build_row(result_path: Path, min_stream_tps: float, max_ttft_p95_s: float) -> Row | None:
    """Build a Row from one result file and its sidecars, or None if not a result."""
    match = _RESULT_RE.match(result_path.name)
    if match is None:
        return None
    stem = result_path.name.removesuffix(".json")
    result = _load(result_path)
    counters: dict[str, float] = _load(result_path.with_name(f"{stem}.metrics.json")).get(
        "counters", {}
    )
    gauges: dict[str, float] = _load(result_path.with_name(f"{stem}.sample.json")).get("max", {})

    requests = int(_num(result, "num_prompts"))
    completed = int(_num(result, "completed"))
    # TPOT includes stalls while other requests prefill; ITL p50 is the pure decode step.
    tpot_ms = _num(result, "median_tpot_ms", "p50_tpot_ms")
    stream_tps = 1000.0 / tpot_ms if tpot_ms > 0 else 0.0
    itl_ms = _num(result, "median_itl_ms", "p50_itl_ms")
    decode_tps = 1000.0 / itl_ms if itl_ms > 0 else 0.0
    ttft_p50 = _num(result, "median_ttft_ms", "p50_ttft_ms") / 1000.0
    ttft_p95 = _num(result, "p95_ttft_ms") / 1000.0
    preemptions = int(counters.get("vllm:num_preemptions_total", 0.0))
    kv_frac = max(
        gauges.get("vllm:kv_cache_usage_perc", 0.0), gauges.get("vllm:gpu_cache_usage_perc", 0.0)
    )
    usable = (
        requests > 0
        and completed == requests
        and preemptions == 0
        and stream_tps >= min_stream_tps
        and ttft_p95 <= max_ttft_p95_s
    )
    return Row(
        shape=match.group("shape"),
        concurrency=int(match.group("conc")),
        requests=requests,
        completed=completed,
        output_tps=round(_num(result, "output_throughput"), 1),
        stream_tps=round(stream_tps, 1),
        decode_tps=round(decode_tps, 1),
        ttft_p50_s=round(ttft_p50, 2),
        ttft_p95_s=round(ttft_p95, 2),
        preemptions=preemptions,
        kv_usage_max_pct=round(100.0 * kv_frac, 1),
        prefix_hit_pct=_ratio(
            counters.get("vllm:prefix_cache_hits_total", 0.0),
            counters.get("vllm:prefix_cache_queries_total", 0.0),
        ),
        spec_accept_pct=_ratio(
            counters.get("vllm:spec_decode_num_accepted_tokens_total", 0.0),
            counters.get("vllm:spec_decode_num_draft_tokens_total", 0.0),
        ),
        usable=usable,
    )


def recommend(rows: list[Row]) -> tuple[str | None, int]:
    """Return (gating shape, recommended slots); slots is 0 if nothing is usable."""
    shapes = {r.shape for r in rows}
    gate = next((s for s in ("writeup", "loop") if s in shapes), None)
    if gate is None:
        return None, 0
    by_level: dict[int, list[Row]] = {}
    for row in rows:
        by_level.setdefault(row.concurrency, []).append(row)
    best = 0
    for row in rows:
        if row.shape != gate or not row.usable:
            continue
        if all(
            other.usable
            for other in by_level[row.concurrency]
            if other.shape in ("writeup", "loop")
        ):
            best = max(best, row.concurrency)
    return gate, best


def parse_dmon(path: Path) -> dict[str, float]:
    """Median of each numeric column in an ``nvidia-smi dmon`` capture (header-driven)."""
    if not path.is_file():
        return {}
    cols: list[str] = []
    values: dict[str, list[float]] = {}
    for line in path.read_text(errors="replace").splitlines():
        if line.startswith("#"):
            if not cols:
                cols = line.lstrip("#").split()
            continue
        fields = line.split()
        if not cols or len(fields) != len(cols):
            continue
        for name, raw in zip(cols, fields, strict=True):
            try:
                values.setdefault(name, []).append(float(raw))
            except ValueError:
                continue
    return {k: statistics.median(v) for k, v in values.items() if v}


# NVML clock event (throttle) reason bits.
CLOCK_REASONS: tuple[tuple[int, str], ...] = (
    (0x1, "idle"),
    (0x2, "app-clocks"),
    (0x4, "sw-power-cap"),
    (0x8, "hw-slowdown"),
    (0x10, "sync-boost"),
    (0x20, "sw-thermal"),
    (0x40, "hw-thermal"),
    (0x80, "hw-power-brake"),
    (0x100, "display-clock"),
)


def decode_reasons(mask: int) -> str:
    """Human-readable names for an NVML clock event reason bitmask."""
    names = [name for bit, name in CLOCK_REASONS if mask & bit]
    return "+".join(names) if names else "none"


def parse_reasons(path: Path) -> dict[str, Any]:
    """Median temperature/power/limit and the most frequent clock-limit reason."""
    if not path.is_file():
        return {}
    temps: list[float] = []
    power: list[float] = []
    limit: list[float] = []
    fan: list[float] = []
    counts: dict[str, int] = {}
    for line in path.read_text(errors="replace").splitlines():
        fields = [f.strip() for f in line.split(",")]
        if len(fields) not in (5, 6):
            continue
        try:
            temps.append(float(fields[0]))
            power.append(float(fields[1]))
            limit.append(float(fields[2]))
            mask = int(fields[4], 16)
        except ValueError:
            continue
        if len(fields) == 6:
            with contextlib.suppress(ValueError):
                fan.append(float(fields[5]))
        name = decode_reasons(mask)
        counts[name] = counts.get(name, 0) + 1
    if not temps:
        return {}
    total = sum(counts.values())
    top = sorted(counts.items(), key=lambda kv: -kv[1])[:2]
    return {
        "temp": statistics.median(temps),
        "temp_max": max(temps),
        "power_limit": statistics.median(limit),
        "fan": statistics.median(fan) if fan else None,
        "reasons": ", ".join(f"{name} {100 * n // total}%" for name, n in top),
    }


def observe_rows(directory: Path) -> list[str]:
    """Markdown rows for levels that have observation captures."""
    rows: list[str] = []
    for dmon in sorted(directory.glob("*_c*.dmon.txt")):
        tag = dmon.name.removesuffix(".dmon.txt")
        g = parse_dmon(dmon)
        r = parse_reasons(directory / f"{tag}.reasons.csv")
        cpu = _load(directory / f"{tag}.cpu.json").get("summary", {})
        by_label = {v.get("label"): v for v in cpu.values() if isinstance(v, dict)}
        eng, api = by_label.get("engine", {}), by_label.get("api", {})

        def f(d: dict[str, Any], k: str) -> str:
            v = d.get(k)
            return "-" if v is None else f"{v:g}"

        rows.append(
            f"| {tag} | {f(g, 'sm')} | {f(g, 'mem')} | {f(g, 'pwr')} "
            f"| {f(r, 'power_limit')} | {f(g, 'pclk')} "
            f"| {f(g, 'mclk')} | {f(g, 'gtemp')} | {f(r, 'temp_max')} | {f(r, 'fan')} "
            f"| {r.get('reasons', '-')} "
            f"| {f(eng, 'median_busiest_thread_pct')} | {f(eng, 'median_total_pct')} "
            f"| {f(api, 'median_busiest_thread_pct')} |"
        )
    return rows


def kv_tokens(directory: Path) -> int | None:
    """KV pool size in tokens.

    Prefers vLLM's own "GPU KV cache size" figure recorded by the smoke test in the parent
    evidence directory. blocks x block_size from vllm:cache_config_info overstates it for
    hybrid (DeltaNet + attention) models, whose blocks also carry recurrent state.
    """
    smoke = _load(directory.parent / "smoke.json")
    if isinstance(smoke.get("kv_cache_tokens"), int):
        return int(smoke["kv_cache_tokens"])
    for path in sorted(directory.glob("*.metrics.json")):
        info: dict[str, str] = _load(path).get("cache_config", {})
        try:
            return int(info["num_gpu_blocks"]) * int(info["block_size"])
        except (KeyError, ValueError):
            continue
    return None


def _fmt(value: float | None) -> str:
    return "-" if value is None else f"{value:g}"


def render(
    rows: list[Row], gate: str | None, slots: int, kv: int | None, args: argparse.Namespace
) -> str:
    """Render the markdown summary."""
    head = (
        "| shape | conc | done | out tok/s | stream tok/s | decode tok/s "
        "| TTFT p50 s | TTFT p95 s "
        "| preempt | KV max % | prefix hit % | MTP accept % | usable |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|\n"
    )
    body = "".join(
        f"| {r.shape} | {r.concurrency} | {r.completed}/{r.requests} | {r.output_tps:g} "
        f"| {r.stream_tps:g} | {r.decode_tps:g} | {r.ttft_p50_s:g} | {r.ttft_p95_s:g} "
        f"| {r.preemptions} "
        f"| {r.kv_usage_max_pct:g} | {_fmt(r.prefix_hit_pct)} | {_fmt(r.spec_accept_pct)} "
        f"| {'yes' if r.usable else 'no'} |\n"
        for r in rows
    )
    kv_line = f"KV pool: {kv:,} tokens ({kv / 32768:.2f} full 32K sequences)\n" if kv else ""
    note = (
        "stream tok/s = 1000/median TPOT (includes stalls during other requests' prefill); "
        "decode tok/s = 1000/median ITL (pure decode step).\n"
    )
    criteria = (
        "Usable = all requests completed, 0 preemptions, "
        f"stream >= {args.min_stream_tps:g} tok/s, "
        f"TTFT p95 <= {args.max_ttft_p95_s:g} s.\n"
    )
    rec = (
        (
            f"Recommended Golem slots: **{slots}** "
            f"(gating shape: {gate}; also set max-num-seqs to {slots})\n"
        )
        if slots
        else (
            "Recommended Golem slots: **none usable**; relax thresholds or change the profile.\n"
            if gate
            else "Recommended Golem slots: n/a (only diagnostic shapes were measured).\n"
        )
    )
    obs = observe_rows(args.dir)
    obs_text = (
        "\n## Observation (medians over each level)\n\n"
        "| level | SM % | mem BW % | power W | power limit W | SM clk MHz | mem clk MHz "
        "| GPU temp C "
        "| GPU temp max C | fan % | clock limited by | engine busiest thread % | engine total % "
        "| API busiest thread % |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n"
        + "\n".join(obs)
        + "\n"
        if obs
        else ""
    )
    return (
        f"# Worker benchmark summary\n\n{kv_line}{criteria}{note}\n{head}{body}\n{rec}{obs_text}"
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dir", required=True, type=Path)
    parser.add_argument("--min-stream-tps", type=float, default=15.0)
    parser.add_argument("--max-ttft-p95-s", type=float, default=45.0)
    args = parser.parse_args(argv)

    rows = [
        row
        for path in sorted(args.dir.glob("*_c*.json"))
        if (row := build_row(path, args.min_stream_tps, args.max_ttft_p95_s)) is not None
    ]
    rows.sort(
        key=lambda r: (
            GATING_ORDER.index(r.shape) if r.shape in GATING_ORDER else 9,
            r.concurrency,
        )
    )
    if not rows:
        print(f"no results in {args.dir}", file=sys.stderr)
        return 1
    gate, slots = recommend(rows)
    kv = kv_tokens(args.dir)
    text = render(rows, gate, slots, kv, args)
    (args.dir / "summary.md").write_text(text)
    (args.dir / "summary.json").write_text(
        json.dumps(
            {
                "rows": [asdict(r) for r in rows],
                "gating_shape": gate,
                "recommended_slots": slots,
                "kv_pool_tokens": kv,
                "min_stream_tps": args.min_stream_tps,
                "max_ttft_p95_s": args.max_ttft_p95_s,
            },
            indent=2,
        )
        + "\n"
    )
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
