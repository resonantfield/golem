"""Unit tests for golem.exceptions."""

import pytest

from golem.exceptions import (
    BudgetExhaustedError,
    ConfigurationError,
    DuplicateToolError,
    GolemError,
    LLMClientError,
    LLMTimeoutError,
    NoCapableBackendError,
    ToolExecutionError,
    ToolNotFoundError,
)


class TestGolemError:
    """Tests for the GolemError base class."""

    def test_can_raise_and_catch(self) -> None:
        """GolemError can be raised and caught."""
        with pytest.raises(GolemError) as exc_info:
            raise GolemError("something went wrong")
        assert exc_info.value.message == "something went wrong"

    def test_message_attribute(self) -> None:
        """message attribute is set correctly."""
        err = GolemError("test message")
        assert err.message == "test message"

    def test_str_representation(self) -> None:
        """Exception str includes the message."""
        err = GolemError("test message")
        assert "test message" in str(err)


class TestConfigurationError:
    """Tests for ConfigurationError."""

    def test_can_raise_and_catch(self) -> None:
        """ConfigurationError can be raised and caught."""
        with pytest.raises(ConfigurationError) as exc_info:
            raise ConfigurationError("bad config")
        assert exc_info.value.message == "bad config"

    def test_is_golem_error(self) -> None:
        """ConfigurationError is a GolemError."""
        err = ConfigurationError("bad config")
        assert isinstance(err, GolemError)

    def test_caught_as_golem_error(self) -> None:
        """ConfigurationError is caught by GolemError handler."""
        with pytest.raises(GolemError):
            raise ConfigurationError("bad config")


class TestLLMClientError:
    """Tests for LLMClientError."""

    def test_can_raise_and_catch(self) -> None:
        """LLMClientError can be raised and caught."""
        with pytest.raises(LLMClientError) as exc_info:
            raise LLMClientError("connection failed", backend_name="qwen-27b")
        assert exc_info.value.message == "connection failed"

    def test_backend_name_attribute(self) -> None:
        """backend_name attribute is set correctly."""
        err = LLMClientError("failed", backend_name="qwen-27b")
        assert err.backend_name == "qwen-27b"

    def test_status_code_defaults_to_none(self) -> None:
        """status_code defaults to None."""
        err = LLMClientError("failed", backend_name="qwen-27b")
        assert err.status_code is None

    def test_status_code_set_explicitly(self) -> None:
        """status_code is set when provided."""
        err = LLMClientError("failed", backend_name="qwen-27b", status_code=503)
        assert err.status_code == 503

    def test_is_golem_error(self) -> None:
        """LLMClientError is a GolemError."""
        err = LLMClientError("failed", backend_name="qwen-27b")
        assert isinstance(err, GolemError)

    def test_caught_as_golem_error(self) -> None:
        """LLMClientError is caught by GolemError handler."""
        with pytest.raises(GolemError):
            raise LLMClientError("failed", backend_name="qwen-27b")


class TestLLMTimeoutError:
    """Tests for LLMTimeoutError."""

    def test_can_raise_and_catch(self) -> None:
        """LLMTimeoutError can be raised and caught."""
        with pytest.raises(LLMTimeoutError) as exc_info:
            raise LLMTimeoutError("timed out", backend_name="qwen-27b")
        assert exc_info.value.message == "timed out"

    def test_backend_name_attribute(self) -> None:
        """backend_name is accessible from LLMTimeoutError."""
        err = LLMTimeoutError("timed out", backend_name="qwen-27b")
        assert err.backend_name == "qwen-27b"

    def test_status_code_attribute(self) -> None:
        """status_code is accessible from LLMTimeoutError."""
        err = LLMTimeoutError("timed out", backend_name="qwen-27b", status_code=504)
        assert err.status_code == 504

    def test_is_llm_client_error(self) -> None:
        """LLMTimeoutError is an LLMClientError."""
        err = LLMTimeoutError("timed out", backend_name="qwen-27b")
        assert isinstance(err, LLMClientError)

    def test_is_golem_error(self) -> None:
        """LLMTimeoutError is a GolemError."""
        err = LLMTimeoutError("timed out", backend_name="qwen-27b")
        assert isinstance(err, GolemError)

    def test_caught_as_llm_client_error(self) -> None:
        """LLMTimeoutError is caught by LLMClientError handler."""
        with pytest.raises(LLMClientError):
            raise LLMTimeoutError("timed out", backend_name="qwen-27b")

    def test_caught_as_golem_error(self) -> None:
        """LLMTimeoutError is caught by GolemError handler."""
        with pytest.raises(GolemError):
            raise LLMTimeoutError("timed out", backend_name="qwen-27b")


class TestSimpleSubclasses:
    """Tests for the simple GolemError subclasses."""

    @pytest.mark.parametrize(
        "exc_class",
        [
            NoCapableBackendError,
            ToolNotFoundError,
            DuplicateToolError,
            ToolExecutionError,
            BudgetExhaustedError,
        ],
    )
    def test_can_raise_and_catch(self, exc_class: type[GolemError]) -> None:
        """Each exception can be raised and caught by its own type."""
        with pytest.raises(exc_class) as exc_info:
            raise exc_class("test error")
        assert exc_info.value.message == "test error"

    @pytest.mark.parametrize(
        "exc_class",
        [
            NoCapableBackendError,
            ToolNotFoundError,
            DuplicateToolError,
            ToolExecutionError,
            BudgetExhaustedError,
        ],
    )
    def test_caught_as_golem_error(self, exc_class: type[GolemError]) -> None:
        """Each exception is caught by GolemError handler."""
        with pytest.raises(GolemError):
            raise exc_class("test error")

    @pytest.mark.parametrize(
        "exc_class",
        [
            NoCapableBackendError,
            ToolNotFoundError,
            DuplicateToolError,
            ToolExecutionError,
            BudgetExhaustedError,
        ],
    )
    def test_message_attribute(self, exc_class: type[GolemError]) -> None:
        """Each exception sets the message attribute."""
        err = exc_class("the message")
        assert err.message == "the message"
