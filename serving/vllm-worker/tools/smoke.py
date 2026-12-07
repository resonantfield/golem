"""Smoke test a Golem vLLM worker endpoint before it may be promoted.

Required checks cover what Golem workers depend on: the served model and context length,
plain chat, chat with thinking disabled per request (the finalize retry path), tool calling,
and JSON-schema structured output with thinking on (the engine feature behind the finalize
path; this check sends the schema as ``response_format``, while Golem sends vLLM's
``structured_outputs`` parameter). The checks also record the reasoning field name
(``reasoning`` vs ``reasoning_content``; the Golem client reads either), the vLLM version,
and the KV pool size.

Writes ``smoke.json`` and raw responses under ``--out-dir/raw``. Exit status is 0 only if
every required check passed. Stdlib only; run with ``python -I``.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

JSON = dict[str, Any]
THINKING_SAMPLING: JSON = {"temperature": 1.0, "top_p": 0.95, "top_k": 20}
REASONING_KEYS: tuple[str, ...] = ("reasoning_content", "reasoning")


class SmokeError(Exception):
    """A check failed in a way that is reported, not raised to the top level."""


@dataclass
class Check:
    """Outcome of one smoke check."""

    name: str
    required: bool
    passed: bool = False
    detail: str = ""
    seconds: float = 0.0


class Client:
    """Minimal JSON-over-HTTP client for the OpenAI-compatible endpoint."""

    def __init__(self, base_url: str, raw_dir: Path) -> None:
        self.base_url = base_url.rstrip("/")
        self.raw_dir = raw_dir

    def get(self, path: str, timeout: float = 15.0) -> str:
        """GET ``path`` and return the body text."""
        return self._send(urllib.request.Request(f"{self.base_url}{path}"), timeout)

    def post(self, path: str, body: JSON, name: str, timeout: float = 300.0) -> JSON:
        """POST JSON to ``path``; save request and response as ``raw/<name>.json``."""
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        text = self._send(req, timeout)
        try:
            data: JSON = json.loads(text)
        except ValueError as exc:
            raise SmokeError(f"non-JSON response: {text[:200]}") from exc
        (self.raw_dir / f"{name}.json").write_text(
            json.dumps({"request": body, "response": data}, indent=2) + "\n"
        )
        return data

    @staticmethod
    def _send(req: urllib.request.Request, timeout: float) -> str:
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body: bytes = resp.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            raise SmokeError(f"HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise SmokeError(f"request failed: {exc}") from exc
        return body.decode("utf-8", errors="replace")


def message(resp: JSON) -> JSON:
    """First choice's message, or SmokeError."""
    try:
        msg: JSON = resp["choices"][0]["message"]
    except (KeyError, IndexError, TypeError) as exc:
        raise SmokeError(f"no choices[0].message in response: {str(resp)[:200]}") from exc
    return msg


def reasoning_fields(msg: JSON) -> list[str]:
    """Names of message fields that carry non-empty reasoning text."""
    return [k for k in REASONING_KEYS if isinstance(msg.get(k), str) and msg[k].strip()]


class Smoke:
    """Runs the checks and collects results."""

    def __init__(
        self, client: Client, model: str, expect_max_len: int, server_log: Path | None
    ) -> None:
        self.client = client
        self.model = model
        self.expect_max_len = expect_max_len
        self.server_log = server_log
        self.checks: list[Check] = []
        self.facts: JSON = {}

    def run(self, name: str, required: bool, fn: Callable[[], str]) -> None:
        """Run one check; SmokeError and malformed-data errors become a failed Check."""
        check = Check(name=name, required=required)
        t0 = time.monotonic()
        try:
            check.detail = fn()
            check.passed = True
        except (SmokeError, ValueError, KeyError, TypeError, IndexError) as exc:
            check.detail = str(exc)
        check.seconds = round(time.monotonic() - t0, 2)
        self.checks.append(check)
        status = "PASS" if check.passed else ("FAIL" if required else "info")
        print(f"[{status:4}] {name:<18} {check.seconds:>7.2f}s  {check.detail}", flush=True)

    def chat(self, name: str, messages: list[JSON], **extra: Any) -> JSON:  # noqa: ANN401 -- extra request-body fields, forwarded verbatim into the JSON POST
        body: JSON = {"model": self.model, "messages": messages, "max_tokens": 4096}
        body.update(THINKING_SAMPLING)
        body.update(extra)
        return self.client.post("/v1/chat/completions", body, name)

    def health(self) -> str:
        self.client.get("/health")
        return "ok"

    def models(self) -> str:
        data = json.loads(self.client.get("/v1/models"))
        entry = next((m for m in data["data"] if m["id"] == self.model), None)
        if entry is None:
            raise SmokeError(f"{self.model} not served; have {[m['id'] for m in data['data']]}")
        max_len = entry.get("max_model_len")
        self.facts["max_model_len"] = max_len
        if max_len != self.expect_max_len:
            raise SmokeError(f"max_model_len={max_len}, expected {self.expect_max_len}")
        return f"{self.model} max_model_len={max_len}"

    def version(self) -> str:
        version = json.loads(self.client.get("/version")).get("version", "?")
        self.facts["vllm_version"] = version
        return str(version)

    def chat_thinking(self) -> str:
        msg = message(
            self.chat(
                "chat_thinking",
                [{"role": "user", "content": "What is 17 * 23? Answer with just the number."}],
            )
        )
        fields = reasoning_fields(msg)
        self.facts["reasoning_fields"] = fields
        content = msg.get("content") or ""
        if "391" not in content:
            raise SmokeError(f"expected 391 in content, got {content[:120]!r}")
        return f"content ok, reasoning in {fields or 'NO FIELD'}"

    def chat_no_thinking(self) -> str:
        msg = message(
            self.chat(
                "chat_no_thinking",
                [{"role": "user", "content": "What is 17 * 23? Answer with just the number."}],
                max_tokens=256,
                temperature=0.7,
                top_p=0.8,
                chat_template_kwargs={"enable_thinking": False},
            )
        )
        content = msg.get("content") or ""
        if "391" not in content:
            raise SmokeError(f"expected 391 in content, got {content[:120]!r}")
        if fields := reasoning_fields(msg):
            raise SmokeError(f"thinking disabled but reasoning present in {fields}")
        return "content ok, no reasoning"

    def tool_call(self) -> str:
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get the current weather for a city.",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string", "description": "City name"}},
                        "required": ["city"],
                    },
                },
            }
        ]
        msg = message(
            self.chat(
                "tool_call",
                [
                    {
                        "role": "user",
                        "content": "Use the get_weather tool to look up the weather in Paris.",
                    }
                ],
                tools=tools,
                tool_choice="auto",
            )
        )
        calls = msg.get("tool_calls") or []
        if not calls:
            raise SmokeError(f"no tool_calls; content={str(msg.get('content'))[:120]!r}")
        fn = calls[0]["function"]
        args = json.loads(fn["arguments"])
        if fn["name"] != "get_weather" or "paris" not in str(args.get("city", "")).lower():
            raise SmokeError(f"unexpected call {fn['name']}({fn['arguments']})")
        return f"{fn['name']}({fn['arguments']})"

    def structured(self) -> str:
        schema = {
            "type": "object",
            "properties": {"country": {"type": "string"}, "capital": {"type": "string"}},
            "required": ["country", "capital"],
            "additionalProperties": False,
        }
        msg = message(
            self.chat(
                "structured",
                [{"role": "user", "content": "What is the capital of France? Respond as JSON."}],
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": "capital", "schema": schema, "strict": True},
                },
            )
        )
        data = json.loads(msg.get("content") or "")
        if "paris" not in str(data.get("capital", "")).lower():
            raise SmokeError(f"unexpected JSON {data}")
        return f"{data} (reasoning in {reasoning_fields(msg) or 'none'})"

    def kv_capacity(self) -> str:
        found: list[str] = []
        if self.server_log is not None and self.server_log.is_file():
            text = self.server_log.read_text(errors="replace")
            if m := list(re.finditer(r"GPU KV cache size: ([\d,]+) tokens", text)):
                self.facts["kv_cache_tokens"] = int(m[-1].group(1).replace(",", ""))
                found.append(f"{self.facts['kv_cache_tokens']:,} tokens")
            if m := list(
                re.finditer(
                    r"Maximum concurrency for ([\d,]+) tokens per request: ([\d.]+)x", text
                )
            ):
                self.facts["max_concurrency_at_max_len"] = float(m[-1].group(2))
                found.append(f"{m[-1].group(2)}x at {m[-1].group(1)} tokens")
        if not found:
            raise SmokeError("KV lines not found in server log")
        return ", ".join(found)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--expect-max-model-len", type=int, default=32768)
    parser.add_argument("--server-log", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    raw = args.out_dir / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    smoke = Smoke(
        Client(args.base_url, raw), args.model, args.expect_max_model_len, args.server_log
    )
    smoke.run("health", True, smoke.health)
    smoke.run("models", True, smoke.models)
    smoke.run("version", False, smoke.version)
    smoke.run("chat_thinking", True, smoke.chat_thinking)
    smoke.run("chat_no_thinking", True, smoke.chat_no_thinking)
    smoke.run("tool_call", True, smoke.tool_call)
    smoke.run("structured", True, smoke.structured)
    smoke.run("kv_capacity", False, smoke.kv_capacity)

    passed = all(c.passed for c in smoke.checks if c.required)
    report = {
        "passed": passed,
        "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "base_url": args.base_url,
        "model": args.model,
        **smoke.facts,
        "checks": [asdict(c) for c in smoke.checks],
    }
    (args.out_dir / "smoke.json").write_text(json.dumps(report, indent=2) + "\n")
    fields = smoke.facts.get("reasoning_fields")
    print(
        f"\nsmoke {'PASSED' if passed else 'FAILED'}; reasoning field(s): {fields}; "
        f"report: {args.out_dir / 'smoke.json'}"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
