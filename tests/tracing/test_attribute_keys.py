"""Guard: no span attribute key is both a value and a namespace.

OpenTelemetry naming guidance says a name must not also be a namespace, and a
trace store that rebuilds nested objects by splitting keys on dots cannot hold
both ``a`` and ``a.b``. The guard takes the union of keys over whole traces,
because a store may unflatten per trace as well as per span.
"""

import respx

from golem import tracing
from tests.tracing.support import MemoryTracing, attrs
from tests.tracing.test_trace_tree import (
    RESEARCH_SUPERVISOR,
    SUP_URL,
    WRK_URL,
    _by_objective,
    _call,
    _config,
    _open_app,
    _reply,
    _research_workers,
    _scripted,
    _sse,
)

GOLEM_NAMESPACE = "golem."


def namespace_collisions(keys: set[str]) -> list[tuple[str, str]]:
    """Return every pair ``(a, b)`` of keys where ``a`` is a dot-prefix of ``b``."""
    return sorted((prefix, key) for key in keys for prefix in keys if key.startswith(f"{prefix}."))


def golem_collisions(keys: set[str]) -> list[tuple[str, str]]:
    """Return the collisions Golem can fix: those inside its own namespace."""
    return [pair for pair in namespace_collisions(keys) if pair[0].startswith(GOLEM_NAMESPACE)]


async def _end_to_end_keys() -> set[str]:
    """Collect the keys of a Quick run and the two-round research run."""
    async with _open_app(_config()) as app:
        with respx.mock:
            respx.post(SUP_URL).mock(side_effect=_scripted([_sse(t) for t in RESEARCH_SUPERVISOR]))
            respx.post(WRK_URL).mock(side_effect=_by_objective(_research_workers()))
            research = await app.chat("research", "What is the state of X?")
        with respx.mock:
            respx.post(WRK_URL).mock(
                side_effect=_scripted(
                    [
                        _reply(tool_calls=[_call("calculator", {"expression": "6*7"}, "c1")]),
                        _reply("The answer is 42."),
                    ]
                )
            )
            quick = await app.chat("quick", "what is 6 times 7")
        assert research.status_code == 200
        assert quick.status_code == 200
        spans = app.mem.spans()
    names = {s.name for s in spans}
    assert {"golem.research", "golem.quick", "research.worker", "worker.finalize"} <= names
    return {key for s in spans for key in attrs(s)}


def _truncated_span_keys() -> set[str]:
    """Collect the keys of one span that carries a truncated value."""
    mem = MemoryTracing(max_attribute_chars=1024)
    try:
        with mem.request(), tracing.span("capped", kind=tracing.CHAIN):
            tracing.set_attributes({"golem.test.payload": "x" * 5000})
        keys = set(attrs(mem.one("capped")))
    finally:
        mem.close()
    assert any("trunc" in key for key in keys), keys
    return keys


class TestCollisionHelper:
    """The guard's own detection, so a pass below means something."""

    def test_detects_a_value_that_is_also_a_namespace(self) -> None:
        assert namespace_collisions({"a", "a.b", "a.b.c", "ab"}) == [
            ("a", "a.b"),
            ("a", "a.b.c"),
            ("a.b", "a.b.c"),
        ]

    def test_siblings_and_shared_stems_do_not_collide(self) -> None:
        assert namespace_collisions({"a.b", "a.c", "a.b_c", "a.bc"}) == []

    def test_only_the_golem_namespace_is_ours_to_fix(self) -> None:
        keys = {"golem.x", "golem.x.y", "other", "other.z"}
        assert golem_collisions(keys) == [("golem.x", "golem.x.y")]


class TestNoKeyIsBothValueAndNamespace:
    """The union of keys over the end-to-end traces has no golem collision."""

    async def test_end_to_end_traces_and_a_truncated_span(self) -> None:
        keys = await _end_to_end_keys() | _truncated_span_keys()
        assert golem_collisions(keys) == []
