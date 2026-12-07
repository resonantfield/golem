"""Model router: selects an LLM client by capability or name."""

import logging

from golem.config import BackendConfig
from golem.exceptions import NoCapableBackendError
from golem.llm.client import LLMClient

logger = logging.getLogger(__name__)


class ModelRouter:
    """Selects an LLM client based on required capabilities or explicit name.

    Args:
        clients: Mapping of backend name to LLMClient.
        configs: Mapping of backend name to BackendConfig (for metadata).
    """

    def __init__(
        self,
        clients: dict[str, LLMClient],
        configs: dict[str, BackendConfig],
    ) -> None:
        self._clients = clients
        self._configs = configs

    def route(
        self,
        capabilities_needed: set[str] | None = None,
        preferred_backend: str | None = None,
    ) -> LLMClient:
        """Return a client whose backend satisfies the required capabilities.

        If ``preferred_backend`` is provided and capable, it is returned first.
        Otherwise returns the first capable backend in insertion order.

        Args:
            capabilities_needed: Set of capability tags that the backend must
                support. ``None`` means any backend matches.
            preferred_backend: Name of the backend to prefer if capable.

        Returns:
            An LLMClient for a matching backend.

        Raises:
            NoCapableBackendError: If no registered backend satisfies
                ``capabilities_needed``.
        """
        capable = [
            name
            for name, client in self._clients.items()
            if capabilities_needed is None or capabilities_needed.issubset(client.capabilities)
        ]

        if not capable:
            needed = capabilities_needed or set()
            raise NoCapableBackendError(
                f"No backend supports capabilities {needed}. "
                f"Available backends: {list(self._clients.keys())}"
            )

        if preferred_backend is not None and preferred_backend in capable:
            return self._clients[preferred_backend]

        return self._clients[capable[0]]

    def get(self, backend_name: str) -> LLMClient:
        """Return the client for a specific backend by name.

        Args:
            backend_name: Backend key as defined in ``golem.yaml``.

        Returns:
            The LLMClient for the named backend.

        Raises:
            NoCapableBackendError: If the name is not registered.
        """
        if backend_name not in self._clients:
            raise NoCapableBackendError(
                f"Backend '{backend_name}' is not registered. "
                f"Known backends: {list(self._clients.keys())}"
            )
        return self._clients[backend_name]

    def backend_config(self, backend_name: str) -> BackendConfig:
        """Return the configuration for a named backend.

        The admission layer reads each backend's ``slots`` through this
        accessor when sizing its slot pool.

        Args:
            backend_name: Backend key as defined in ``golem.yaml``.

        Returns:
            The :class:`BackendConfig` for the named backend.

        Raises:
            NoCapableBackendError: If the name is not registered.
        """
        if backend_name not in self._configs:
            raise NoCapableBackendError(
                f"Backend '{backend_name}' is not registered. "
                f"Known backends: {list(self._configs.keys())}"
            )
        return self._configs[backend_name]

    def backends(self) -> list[LLMClient]:
        """Return all managed backend clients.

        Used by the health monitor, which probes each backend as a
        ``ProbeableBackend`` (name, ``server_type``, ``health_base_url``).

        Returns:
            The list of registered :class:`LLMClient` instances.
        """
        return list(self._clients.values())

    async def close_all(self) -> None:
        """Close all managed httpx clients.

        Not called by the app: ``teardown_dependencies`` closes each client
        directly.
        """
        for name, client in self._clients.items():
            logger.debug("Closing LLM client", extra={"backend": name})
            await client.close()
