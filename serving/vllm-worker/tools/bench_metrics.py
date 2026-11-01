"""Prometheus helpers for the worker benchmark: snapshot, sample, and delta.

Stdlib only, so it runs under any vLLM venv's interpreter with ``python -I``.

Commands:
    snapshot URL OUT                 save the raw /metrics text
    sample URL OUT [--interval S]    poll gauges until SIGTERM, write their maxima as JSON
    delta BEFORE AFTER OUT           counter deltas plus cache config labels as JSON
    cpu-sample OUT PID... [--interval S]
                                     per-thread CPU % of each PID from /proc until SIGTERM;
                                     answers "is the engine loop CPU-bound?"
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import FrameType

_SAMPLE_RE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{(.*)\})?\s+(\S+)")
_LABEL_RE = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:[^"\\]|\\.)*)"')

COUNTERS: tuple[str, ...] = (
    "vllm:num_preemptions_total",
    "vllm:prompt_tokens_total",
    "vllm:generation_tokens_total",
    "vllm:request_success_total",
    "vllm:prefix_cache_queries_total",
    "vllm:prefix_cache_hits_total",
    "vllm:spec_decode_num_draft_tokens_total",
    "vllm:spec_decode_num_accepted_tokens_total",
)
GAUGES: tuple[str, ...] = (
    "vllm:kv_cache_usage_perc",
    "vllm:gpu_cache_usage_perc",
    "vllm:num_requests_running",
    "vllm:num_requests_waiting",
)
CACHE_INFO = "vllm:cache_config_info"


class MetricsError(Exception):
    """Raised when the /metrics endpoint cannot be read."""


def parse_prometheus(text: str) -> dict[str, float]:
    """Sum every sample of each metric name across its label sets.

    Args:
        text: Prometheus text exposition format.

    Returns:
        Mapping of metric name to the sum of its finite sample values.
    """
    sums: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        match = _SAMPLE_RE.match(line)
        if match is None:
            continue
        try:
            value = float(match.group(3))
        except ValueError:
            continue
        if value != value or value in (float("inf"), float("-inf")):
            continue
        name = match.group(1)
        sums[name] = sums.get(name, 0.0) + value
    return sums


def parse_labels(text: str, name: str) -> dict[str, str]:
    """Return the label set of the first sample of ``name``, or an empty dict."""
    for line in text.splitlines():
        match = _SAMPLE_RE.match(line)
        if match is not None and match.group(1) == name and match.group(2):
            return dict(_LABEL_RE.findall(match.group(2)))
    return {}


def fetch(url: str, timeout: float = 10.0) -> str:
    """GET ``url``/metrics and return the body.

    Raises:
        MetricsError: on any HTTP or network failure.
    """
    try:
        with urllib.request.urlopen(f"{url.rstrip('/')}/metrics", timeout=timeout) as resp:
            body: bytes = resp.read()
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise MetricsError(f"cannot read {url}/metrics: {exc}") from exc
    return body.decode("utf-8", errors="replace")


def delta(before: str, after: str) -> dict[str, object]:
    """Counter deltas between two snapshots plus cache configuration labels."""
    b, a = parse_prometheus(before), parse_prometheus(after)
    counters = {name: a.get(name, 0.0) - b.get(name, 0.0) for name in COUNTERS if name in a}
    return {"counters": counters, "cache_config": parse_labels(after, CACHE_INFO)}


def read_thread_ticks(pid: int) -> dict[int, tuple[str, int]]:
    """Return {tid: (comm, utime + stime ticks)} for every thread of ``pid``.

    Threads that exit while being read are skipped.
    """
    out: dict[int, tuple[str, int]] = {}
    task_dir = Path(f"/proc/{pid}/task")
    try:
        tids = [int(t.name) for t in task_dir.iterdir()]
    except OSError:
        return out
    for tid in tids:
        try:
            raw = (task_dir / str(tid) / "stat").read_text()
        except OSError:
            continue
        lpar, rpar = raw.find("("), raw.rfind(")")
        comm = raw[lpar + 1 : rpar]
        rest = raw[rpar + 2 :].split()
        # rest[0] is field 3 (state); utime and stime are fields 14 and 15.
        out[tid] = (comm, int(rest[11]) + int(rest[12]))
    return out


def _install_stop() -> list[bool]:
    flag = [False]

    def _handler(_signum: int, _frame: FrameType | None) -> None:
        flag[0] = True

    signal.signal(signal.SIGTERM, _handler)
    signal.signal(signal.SIGINT, _handler)
    return flag


def _sleep_until(deadline: float, stop: list[bool]) -> None:
    while not stop[0] and time.monotonic() < deadline:
        time.sleep(0.2)


def _cmd_cpu_sample(args: argparse.Namespace) -> int:
    stop = _install_stop()
    hz = os.sysconf("SC_CLK_TCK")
    prev = {pid: read_thread_ticks(pid) for pid in args.pids}
    t_prev = time.monotonic()
    samples: list[dict[str, object]] = []
    while not stop[0]:
        _sleep_until(time.monotonic() + args.interval, stop)
        now = time.monotonic()
        dt = now - t_prev
        if dt <= 0:
            continue
        sample: dict[str, object] = {"t": round(time.time(), 1)}
        for pid in args.pids:
            cur = read_thread_ticks(pid)
            pct = sorted(
                (
                    (100.0 * (ticks - prev[pid].get(tid, (comm, ticks))[1]) / hz / dt, tid, comm)
                    for tid, (comm, ticks) in cur.items()
                ),
                reverse=True,
            )
            sample[str(pid)] = {
                "total_pct": round(sum(x[0] for x in pct), 1),
                "top": [[tid, comm, round(v, 1)] for v, tid, comm in pct[:3]],
            }
            prev[pid] = cur
        t_prev = now
        samples.append(sample)

    def _median(pid: int, key: str) -> float | None:
        vals: list[float] = []
        for smp in samples:
            entry = smp.get(str(pid))
            if not isinstance(entry, dict):
                continue
            if key == "busiest_thread_pct":
                top = entry["top"]
                vals.append(float(top[0][2]) if top else 0.0)
            else:
                vals.append(float(entry["total_pct"]))
        return round(statistics.median(vals), 1) if vals else None

    summary = {
        str(pid): {
            "label": label,
            "median_total_pct": _median(pid, "total_pct"),
            "median_busiest_thread_pct": _median(pid, "busiest_thread_pct"),
        }
        for pid, label in zip(args.pids, args.labels or [str(p) for p in args.pids], strict=False)
    }
    Path(args.out).write_text(
        json.dumps({"summary": summary, "samples": samples}, indent=1) + "\n"
    )
    return 0


def _cmd_snapshot(args: argparse.Namespace) -> int:
    Path(args.out).write_text(fetch(args.url))
    return 0


def _cmd_sample(args: argparse.Namespace) -> int:
    stop = False

    def _handler(_signum: int, _frame: FrameType | None) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, _handler)
    signal.signal(signal.SIGINT, _handler)
    maxima: dict[str, float] = {}
    samples = errors = 0
    while not stop:
        try:
            values = parse_prometheus(fetch(args.url, timeout=5.0))
        except MetricsError:
            errors += 1
        else:
            samples += 1
            for name in GAUGES:
                if name in values:
                    maxima[name] = max(maxima.get(name, 0.0), values[name])
        deadline = time.monotonic() + args.interval
        while not stop and time.monotonic() < deadline:
            time.sleep(0.2)
    Path(args.out).write_text(
        json.dumps({"max": maxima, "samples": samples, "errors": errors}, indent=2) + "\n"
    )
    return 0


def _cmd_delta(args: argparse.Namespace) -> int:
    result = delta(Path(args.before).read_text(), Path(args.after).read_text())
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("snapshot")
    p.add_argument("url")
    p.add_argument("out")
    p.set_defaults(func=_cmd_snapshot)
    p = sub.add_parser("sample")
    p.add_argument("url")
    p.add_argument("out")
    p.add_argument("--interval", type=float, default=2.0)
    p.set_defaults(func=_cmd_sample)
    p = sub.add_parser("cpu-sample")
    p.add_argument("out")
    p.add_argument("pids", type=int, nargs="+")
    p.add_argument("--labels", nargs="*", default=None)
    p.add_argument("--interval", type=float, default=2.0)
    p.set_defaults(func=_cmd_cpu_sample)
    p = sub.add_parser("delta")
    p.add_argument("before")
    p.add_argument("after")
    p.add_argument("out")
    p.set_defaults(func=_cmd_delta)
    args = parser.parse_args(argv)
    try:
        rc: int = args.func(args)
    except MetricsError as exc:
        print(f"bench_metrics: {exc}", file=sys.stderr)
        return 2
    return rc


if __name__ == "__main__":
    sys.exit(main())
