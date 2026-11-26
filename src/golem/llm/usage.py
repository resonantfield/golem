"""Request-scoped token usage: what one API request cost across all its LLM calls.

A single request can make many backend calls: a ReAct loop calls the model once
per turn, and a research run adds supervisor calls, parallel workers, repair
calls and the worker finalize calls that the per-agent budgets deliberately
leave uncounted. The budgets (``BudgetUsage``) are per-agent control signals that
keep only ``total_tokens`` and never roll up, so they cannot say what the request
as a whole consumed. This module keeps that number separately, without touching
budget enforcement.

The tally lives in a :class:`~contextvars.ContextVar`, installed once per request
by the API layer and recorded into by :meth:`golem.llm.client.LLMClient.chat`,
the one point every backend call passes through for both topologies. LangGraph
and ``asyncio`` copy the context into every node, gathered worker and heartbeat
task, and the copy holds the same tally object, so mutations made anywhere in the
request land in one place. The tally must therefore be installed once and only
mutated afterwards: a ``ContextVar.set`` inside a node or worker would not reach
the next node and would split the count.

The figure is a lower bound. A call that times out, stalls or fails over before
the backend returns usage contributes nothing, because no usage is observable for
it, and a backend that omits usage is recorded as zero (and counted in
:attr:`UsageTally.calls_without_usage`).
"""

import logging
from contextvars import ContextVar, Token
from dataclasses import dataclass

from golem.llm.models import TokenUsage

logger = logging.getLogger(__name__)


@dataclass
class UsageTally:
    """The summed usage of every successful backend call made for one request.

    Args:
        prompt_tokens: Prompt tokens summed over every call. Each call re-sends
            its own context, so this counts tokens presented to the backends, not
            the size of the conversation.
        completion_tokens: Completion tokens summed over every call.
        llm_calls: Backend calls recorded.
        calls_without_usage: Recorded calls whose usage was all zero, i.e. the
            backend reported none (the client maps missing usage to zeros).
    """

    prompt_tokens: int = 0
    completion_tokens: int = 0
    llm_calls: int = 0
    calls_without_usage: int = 0

    def record(self, usage: TokenUsage) -> None:
        """Add one backend call's usage to the tally.

        Args:
            usage: The call's token usage as parsed by the client.
        """
        self.prompt_tokens += usage.prompt_tokens
        self.completion_tokens += usage.completion_tokens
        self.llm_calls += 1
        if usage.prompt_tokens == 0 and usage.completion_tokens == 0:
            self.calls_without_usage += 1

    def snapshot(self) -> TokenUsage:
        """Return the tally as a :class:`TokenUsage`.

        The total is derived as prompt + completion rather than summed from the
        backends' own totals, so the reported object always satisfies the OpenAI
        invariant even when a backend reports a total that disagrees with its
        split (or a total alone).

        Returns:
            The summed usage, with ``total_tokens`` equal to the split's sum.
        """
        return TokenUsage(
            prompt_tokens=self.prompt_tokens,
            completion_tokens=self.completion_tokens,
            total_tokens=self.prompt_tokens + self.completion_tokens,
        )


_TALLY: ContextVar[UsageTally | None] = ContextVar("golem_usage_tally", default=None)


def activate_usage_tally() -> tuple[UsageTally, Token[UsageTally | None]]:
    """Install a fresh tally for the current context (one API request).

    Returns:
        The tally, which the caller keeps to read after the run, and the token
        to hand back to :func:`deactivate_usage_tally`. The caller must
        deactivate in a ``finally`` so a tally never outlives its request.
    """
    tally = UsageTally()
    return tally, _TALLY.set(tally)


def deactivate_usage_tally(token: Token[UsageTally | None]) -> None:
    """Restore whatever tally was installed before the matching activation.

    Args:
        token: The token returned by :func:`activate_usage_tally`.
    """
    _TALLY.reset(token)


def record_usage(usage: TokenUsage) -> None:
    """Record one backend call's usage into the active request tally.

    A no-op when no tally is active (a call made outside any API request, such as
    in a unit test).

    Args:
        usage: The call's token usage as parsed by the client.
    """
    tally = _TALLY.get()
    if tally is None:
        return
    tally.record(usage)
