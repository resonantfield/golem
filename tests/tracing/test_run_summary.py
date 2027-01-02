"""Tests for the run summary block on forced, traced, non-streaming responses."""

import json

import httpx
import respx

from golem.tracing import TraceMode
from tests.tracing.support import attrs
from tests.tracing.test_trace_tree import (
    CHAT,
    RESEARCH_SUPERVISOR,
    SUP_URL,
    WRK_URL,
    _App,
    _by_objective,
    _call,
    _config,
    _open_app,
    _reply,
    _research_workers,
    _scripted,
    _sse,
)

FORCE = {"x-golem-trace": "1"}
PLAIN_KEYS = {"id", "object", "model", "choices", "usage"}


def _mock_quick() -> None:
    respx.post(WRK_URL).mock(
        side_effect=_scripted(
            [
                _reply(tool_calls=[_call("calculator", {"expression": "6*7"}, "c1")]),
                _reply("The answer is 42."),
            ]
        )
    )


async def _post(
    app: _App, model: str, *, headers: dict[str, str] | None = None, stream: bool = False
) -> httpx.Response:
    return await app.client.post(
        CHAT,
        json={"model": model, "stream": stream, "messages": [{"role": "user", "content": "q"}]},
        headers=headers or {},
    )


async def test_forced_blocking_quick_request_carries_the_block() -> None:
    async with _open_app(_config()) as app:
        app.mem.runtime.set_enabled(False)
        with respx.mock:
            _mock_quick()
            response = await _post(app, "quick", headers=FORCE)
        body = response.json()
        assert set(body) == PLAIN_KEYS | {"golem"}
        summary = body["golem"]
        assert summary["trace_id"] == response.headers["x-golem-trace-id"]
        assert summary["topology"] == "quick"
        assert isinstance(summary["duration_ms"], int)
        assert summary["duration_ms"] >= 0
        assert summary["direct"] is None
        assert summary["rounds"] is None
        assert summary["stop_reason"] is None
        assert summary["report_outcome"] is None
        assert summary["findings"] is None
        assert summary["stopped_on_limit"] is False
        assert summary["usage"] == {
            "prompt_tokens": 20,
            "completion_tokens": 10,
            "total_tokens": 30,
        }
        assert summary["usage"] == body["usage"]
        assert summary["llm_calls"] == 2
        assert summary["calls_without_usage"] == 0
        assert set(summary) == {
            "trace_id",
            "topology",
            "duration_ms",
            "direct",
            "rounds",
            "stop_reason",
            "stopped_on_limit",
            "report_outcome",
            "findings",
            "usage",
            "llm_calls",
            "calls_without_usage",
        }
        # The trace went to the eval project, and its root agrees with the block.
        root = next(s for s in app.mem.spans(TraceMode.EVAL) if s.parent is None)
        assert attrs(root)["golem.usage.llm_calls"] == summary["llm_calls"]
        assert app.mem.spans() == []


async def test_forced_blocking_quick_budget_stop_sets_stopped_on_limit() -> None:
    async with _open_app(_config(quick_llm_calls=1)) as app:
        with respx.mock:
            respx.post(WRK_URL).mock(
                side_effect=_scripted(
                    [_reply(tool_calls=[_call("calculator", {"expression": "1+1"}, "c1")])]
                )
            )
            response = await _post(app, "quick", headers=FORCE)
        assert response.json()["golem"]["stopped_on_limit"] is True


async def test_forced_blocking_research_request_carries_the_run_values() -> None:
    async with _open_app(_config()) as app:
        with respx.mock:
            respx.post(SUP_URL).mock(side_effect=_scripted([_sse(t) for t in RESEARCH_SUPERVISOR]))
            respx.post(WRK_URL).mock(side_effect=_by_objective(_research_workers()))
            response = await _post(app, "research", headers=FORCE)
        summary = response.json()["golem"]
        assert summary["topology"] == "research"
        assert summary["direct"] is False
        assert summary["rounds"] == 2
        assert summary["stop_reason"] is None
        assert summary["stopped_on_limit"] is False
        assert summary["findings"] == {"ok": 2, "partial": 0, "empty": 1, "errored": 0}
        assert summary["report_outcome"] == "complete"
        spans = app.mem.spans(TraceMode.EVAL)
        root = next(s for s in spans if s.parent is None)
        assert attrs(root)["golem.report.outcome"] == "complete"
        synth = next(s for s in spans if s.name == "research.synthesize")
        assert attrs(synth)["golem.synthesis.outcome"] == "complete"
        assert attrs(synth)["golem.synthesis.attempts"] == 1
        assert summary["llm_calls"] == 11
        assert summary["usage"]["total_tokens"] == 11 * 15


async def test_forced_research_limit_stop_and_direct_answer() -> None:
    async with _open_app(_config(max_rounds=1)) as app:
        with respx.mock:
            respx.post(SUP_URL).mock(
                side_effect=_scripted(
                    [
                        _sse(RESEARCH_SUPERVISOR[0]),
                        _sse("Report [1]."),
                        _sse(json.dumps({"kind": "answer", "answer": "Four."})),
                    ]
                )
            )
            respx.post(WRK_URL).mock(side_effect=_by_objective(_research_workers()))
            stopped = (await _post(app, "research", headers=FORCE)).json()["golem"]
            direct = (await _post(app, "research", headers=FORCE)).json()["golem"]
        assert stopped["stopped_on_limit"] is True
        assert stopped["stop_reason"]
        assert stopped["rounds"] == 1
        assert direct["direct"] is True
        assert direct["report_outcome"] is None
        assert direct["rounds"] == 0
        assert direct["findings"] == {"ok": 0, "partial": 0, "empty": 0, "errored": 0}


async def test_unforced_and_switch_on_requests_keep_the_plain_shape() -> None:
    async with _open_app(_config()) as app:
        app.mem.runtime.set_enabled(False)
        with respx.mock:
            _mock_quick()
            untraced = await _post(app, "quick")
        app.mem.runtime.set_enabled(True)
        with respx.mock:
            _mock_quick()
            switch_on = await _post(app, "quick")
        assert "x-golem-trace-id" not in untraced.headers
        assert "x-golem-trace-id" in switch_on.headers
        for response in (untraced, switch_on):
            assert set(response.json()) == PLAIN_KEYS
        # Byte for byte the same body apart from the per-request id.
        strip = lambda r: {k: v for k, v in r.json().items() if k != "id"}  # noqa: E731
        assert strip(untraced) == strip(switch_on)
        assert list(untraced.json()) == list(switch_on.json())


async def test_forced_background_task_keeps_the_plain_shape() -> None:
    async with _open_app(_config()) as app:
        with respx.mock:
            _mock_quick()
            response = await _post(
                app, "quick", headers={**FORCE, "x-openwebui-task": "title_generation"}
            )
        assert set(response.json()) == PLAIN_KEYS
        assert "x-golem-trace-id" not in response.headers


async def test_forced_streaming_request_has_the_header_and_no_block() -> None:
    async with _open_app(_config()) as app:
        with respx.mock:
            _mock_quick()
            response = await _post(app, "quick", headers=FORCE, stream=True)
        assert response.status_code == 200
        assert response.headers["x-golem-trace-id"]
        assert '"golem"' not in response.text
        assert "The answer is 42." in response.text
        assert [s.name for s in app.mem.spans(TraceMode.EVAL) if s.parent is None] == [
            "golem.quick"
        ]


def _sse_cut(text: str) -> httpx.Response:
    """A streamed supervisor reply the backend stopped at its token cap."""
    frames = [
        {"choices": [{"delta": {"content": text}}]},
        {"choices": [{"delta": {}, "finish_reason": "length"}]},
        {
            "choices": [],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        },
    ]
    body = "".join(f"data: {json.dumps(frame)}\n\n" for frame in frames) + "data: [DONE]\n\n"
    return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})


async def test_forced_research_truncated_report_reaches_the_block_and_spans() -> None:
    async with _open_app(_config(max_rounds=1)) as app:
        with respx.mock:
            respx.post(SUP_URL).mock(
                side_effect=_scripted(
                    [_sse(RESEARCH_SUPERVISOR[0]), _sse_cut("A whole sentence [1]. And half a")]
                )
            )
            respx.post(WRK_URL).mock(side_effect=_by_objective(_research_workers()))
            body = (await _post(app, "research", headers=FORCE)).json()
        summary = body["golem"]
        assert summary["report_outcome"] == "truncated"
        # What stopped_on_limit means is unchanged: the round cap stopped the run.
        assert summary["stopped_on_limit"] is True
        answer = body["choices"][0]["message"]["content"]
        assert answer.startswith("> **Note:** This report reached its length limit")
        assert "And half a" not in answer
        assert "[golem:continue]" not in answer
        spans = app.mem.spans(TraceMode.EVAL)
        root = next(s for s in spans if s.parent is None)
        assert attrs(root)["golem.report.outcome"] == "truncated"
        synth = next(s for s in spans if s.name == "research.synthesize")
        assert attrs(synth)["golem.synthesis.outcome"] == "truncated"
        assert attrs(synth)["golem.continuation_offered"] is False
