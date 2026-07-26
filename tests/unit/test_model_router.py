"""Tests for golem.llm.router.ModelRouter."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from golem.config import BackendConfig
from golem.exceptions import NoCapableBackendError
from golem.llm.client import LLMClient
from golem.llm.router import ModelRouter


def make_mock_client(name: str, capabilities: frozenset[str]) -> LLMClient:
    """Return a MagicMock that quacks like an LLMClient."""
    client = MagicMock(spec=LLMClient)
    client.backend_name = name
    client.capabilities = capabilities
    client.close = AsyncMock()
    return client


def make_config(capabilities: frozenset[str]) -> BackendConfig:
    return BackendConfig(
        url="http://localhost:8080/v1",
        model_name="test-model",
        capabilities=capabilities,
        server_type="llama-server",
    )


@pytest.fixture
def text_client() -> LLMClient:
    return make_mock_client("text-backend", frozenset({"text"}))


@pytest.fixture
def vision_client() -> LLMClient:
    return make_mock_client("vision-backend", frozenset({"text", "vision"}))


@pytest.fixture
def router(text_client: LLMClient, vision_client: LLMClient) -> ModelRouter:
    clients = {
        "text-backend": text_client,
        "vision-backend": vision_client,
    }
    configs = {
        "text-backend": make_config(frozenset({"text"})),
        "vision-backend": make_config(frozenset({"text", "vision"})),
    }
    return ModelRouter(clients=clients, configs=configs)


# ---------------------------------------------------------------------------
# route()
# ---------------------------------------------------------------------------


def test_route_no_filter_returns_first(router: ModelRouter) -> None:
    client = router.route()
    assert client.backend_name == "text-backend"


def test_route_text_capability_matches_first(router: ModelRouter) -> None:
    client = router.route(capabilities_needed={"text"})
    assert client.backend_name == "text-backend"


def test_route_vision_capability_skips_text_only(router: ModelRouter) -> None:
    client = router.route(capabilities_needed={"vision"})
    assert client.backend_name == "vision-backend"


def test_route_prefers_named_backend_when_capable(router: ModelRouter) -> None:
    client = router.route(
        capabilities_needed={"text"},
        preferred_backend="vision-backend",
    )
    assert client.backend_name == "vision-backend"


def test_route_ignores_preference_when_backend_lacks_capability(
    router: ModelRouter,
) -> None:
    # text-backend does not have vision; preference is ignored, falls back to capable one
    client = router.route(
        capabilities_needed={"vision"},
        preferred_backend="text-backend",
    )
    assert client.backend_name == "vision-backend"


def test_route_raises_when_no_backend_is_capable(router: ModelRouter) -> None:
    with pytest.raises(NoCapableBackendError):
        router.route(capabilities_needed={"nonexistent"})


def test_route_error_message_lists_available_backends(router: ModelRouter) -> None:
    with pytest.raises(NoCapableBackendError, match="text-backend"):
        router.route(capabilities_needed={"nonexistent"})


# ---------------------------------------------------------------------------
# get()
# ---------------------------------------------------------------------------


def test_get_returns_named_client(router: ModelRouter) -> None:
    client = router.get("vision-backend")
    assert client.backend_name == "vision-backend"


def test_get_raises_for_unknown_name(router: ModelRouter) -> None:
    with pytest.raises(NoCapableBackendError):
        router.get("no-such-backend")


def test_get_error_message_names_backend(router: ModelRouter) -> None:
    with pytest.raises(NoCapableBackendError, match="no-such-backend"):
        router.get("no-such-backend")


# ---------------------------------------------------------------------------
# backend_config()
# ---------------------------------------------------------------------------


def test_backend_config_returns_named_config(router: ModelRouter) -> None:
    config = router.backend_config("text-backend")
    assert config.capabilities == frozenset({"text"})
    assert config.slots == 1  # default when unset


def test_backend_config_raises_for_unknown_name(router: ModelRouter) -> None:
    with pytest.raises(NoCapableBackendError, match="no-such-backend"):
        router.backend_config("no-such-backend")


# ---------------------------------------------------------------------------
# close_all()
# ---------------------------------------------------------------------------


async def test_close_all_closes_every_client(
    router: ModelRouter,
    text_client: LLMClient,
    vision_client: LLMClient,
) -> None:
    await router.close_all()
    text_client.close.assert_called_once()  # type: ignore[attr-defined]
    vision_client.close.assert_called_once()  # type: ignore[attr-defined]
