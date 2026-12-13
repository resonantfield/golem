"""Guard: no span attribute key is both a value and a namespace.

OpenTelemetry naming guidance says a name must not also be a namespace, and a
trace store that rebuilds nested objects by splitting keys on dots cannot hold
both ``a`` and ``a.b``. The guard takes the union of keys over whole traces,
because a store may unflatten per trace as well as per span.

Two guards: a dynamic one over the keys real traces carry, and a static one
over every ``golem.`` string literal in the source, which also covers keys the
end-to-end runs never reach.
"""

import ast
from pathlib import Path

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
SOURCE_ROOT = Path(__file__).resolve().parents[2] / "src" / "golem"
# Appended to the constant prefix of an f-string, so the collected name stands
# for every key the f-string can build and is never itself a prefix of a key.
FSTRING_MARK = "*"

# ``golem.`` string literals in the source that are not span attribute keys.
# The static scan cannot tell these from keys, so each is listed with what it
# is. An entry that no longer appears in the source fails the test, so the
# list cannot outlive what it excuses.
NOT_ATTRIBUTE_KEYS: dict[str, str] = {
    "golem.request": "root span name before the topology resolves",
    "golem.*": "root span name once it resolves, f'golem.{topology_key}'",
    "golem.api.app:create_app": "uvicorn application import string",
    "golem.md": "default project context file name",
    "golem.yaml": "config file name",
    "golem.yaml default": "status page label for a setting's origin",
}


def namespace_collisions(keys: set[str]) -> list[tuple[str, str]]:
    """Return every pair ``(a, b)`` of keys where ``a`` is a dot-prefix of ``b``."""
    return sorted((prefix, key) for key in keys for prefix in keys if key.startswith(f"{prefix}."))


def golem_collisions(keys: set[str]) -> list[tuple[str, str]]:
    """Return the collisions Golem can fix: those inside its own namespace."""
    return [pair for pair in namespace_collisions(keys) if pair[0].startswith(GOLEM_NAMESPACE)]


def collect_golem_names(source: str) -> set[str]:
    """Return every ``golem.`` string literal in one module's source.

    A plain literal is collected as written. An f-string whose leading
    constant part starts with ``golem.`` is collected as that part plus
    :data:`FSTRING_MARK`.

    Args:
        source: Python source text.

    Returns:
        The collected names.
    """
    tree = ast.parse(source)
    names: set[str] = set()
    inside_fstring: set[int] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.JoinedStr):
            continue
        inside_fstring.update(id(part) for part in node.values)
        head = node.values[0] if node.values else None
        if (
            isinstance(head, ast.Constant)
            and isinstance(head.value, str)
            and head.value.startswith(GOLEM_NAMESPACE)
        ):
            names.add(head.value + FSTRING_MARK)
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and node.value.startswith(GOLEM_NAMESPACE)
            and id(node) not in inside_fstring
        ):
            names.add(node.value)
    return names


def static_collisions(names: set[str], allowed: set[str]) -> list[tuple[str, str]]:
    """Return the namespace collisions among collected names, allowlist removed."""
    return namespace_collisions(names - allowed)


def _source_names() -> set[str]:
    """Collect the ``golem.`` names of every module under ``src/golem``."""
    files = sorted(SOURCE_ROOT.rglob("*.py"))
    assert files, f"no source files under {SOURCE_ROOT}"
    names: set[str] = set()
    for path in files:
        names |= collect_golem_names(path.read_text(encoding="utf-8"))
    return names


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


SYNTHETIC_COLLIDING = """
KEY = "golem.thing"
OTHER = "unrelated.thing"

def build(status: str, n: int) -> dict[str, int]:
    return {f"golem.thing.{status}": n, "golem.other.count": n, f"plain {n}": n}
"""

SYNTHETIC_CLEAN = """
def build(status: str, n: int) -> dict[str, int]:
    return {f"golem.thing.{status}": n, "golem.thing_total": n, "golem.other.count": n}
"""


class TestStaticCollector:
    """The collector and the static check, on synthetic source."""

    def test_collects_literals_and_fstring_prefixes(self) -> None:
        assert collect_golem_names(SYNTHETIC_COLLIDING) == {
            "golem.thing",
            "golem.thing.*",
            "golem.other.count",
        }

    def test_a_literal_under_an_fstring_namespace_collides(self) -> None:
        names = collect_golem_names(SYNTHETIC_COLLIDING)
        assert static_collisions(names, set()) == [("golem.thing", "golem.thing.*")]

    def test_two_literals_collide(self) -> None:
        names = collect_golem_names('A = "golem.a.b"\nB = "golem.a.b.c"\n')
        assert static_collisions(names, set()) == [("golem.a.b", "golem.a.b.c")]

    def test_clean_source_has_no_collision(self) -> None:
        assert static_collisions(collect_golem_names(SYNTHETIC_CLEAN), set()) == []

    def test_an_allowlisted_name_is_not_reported(self) -> None:
        names = collect_golem_names(SYNTHETIC_COLLIDING)
        assert static_collisions(names, {"golem.thing"}) == []


class TestStaticScanOfTheSource:
    """No ``golem.`` literal in ``src/golem`` is both a value and a namespace."""

    def test_no_collision_among_source_literals(self) -> None:
        assert static_collisions(_source_names(), set(NOT_ATTRIBUTE_KEYS)) == []

    def test_the_scan_sees_known_keys(self) -> None:
        names = _source_names()
        assert {"golem.trace.mode", "golem.usage.llm_calls", "golem.findings.*"} <= names

    def test_every_allowlist_entry_still_appears_in_the_source(self) -> None:
        assert set(NOT_ATTRIBUTE_KEYS) - _source_names() == set()

    def test_the_allowlist_is_what_keeps_the_span_name_out(self) -> None:
        """Without its entry, the root span name collides with a real key."""
        allowed = set(NOT_ATTRIBUTE_KEYS) - {"golem.request"}
        assert ("golem.request", "golem.request.messages") in static_collisions(
            _source_names(), allowed
        )
