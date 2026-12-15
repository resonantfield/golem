"""Classification of a failed run into what a caller may be told.

Pure code: no route is involved. The texts are pinned exactly, since they are
what callers and a later history clean-up will see.
"""

import json

import httpx
import pytest

from golem.api.failures import (
    RUN_FAILURE_TYPES,
    FailureKind,
    PublicFailure,
    classify_failure,
    failure_chat_text,
    failure_message,
    failure_response,
)
from golem.exceptions import (
    BackendsExhaustedError,
    DeadlineExceededError,
    LLMClientError,
    LLMStallError,
    LLMTimeoutError,
    ToolNotFoundError,
)

# A real vLLM 0.32.0 reply to a prompt longer than the context window, verbatim.
VLLM_CONTEXT_BODY = (
    '{"error":{"message":"This model\'s maximum context length is 32768 tokens. '
    "However, your prompt contains at least 32769 input tokens, which exceeds this "
    "limit even without any output tokens. Please reduce the length of the input "
    'prompt. (parameter=input_tokens, value=32769)","type":"BadRequestError",'
    '"param":"input_tokens","code":400}}'
)
SECRET = "BACKEND-SECRET-TEXT"
REQUEST_ID = "0193a5b2-7c1e-7d3a-9f00-123456789abc"


def _client_error(status: int | None, body: str | None = None) -> LLMClientError:
    return LLMClientError(
        f"HTTP {status} from 'wrk': {SECRET}",
        backend_name="wrk",
        status_code=status,
        response_body=body,
    )


def _stall() -> LLMStallError:
    return LLMStallError(
        f"stalled {SECRET}",
        "sup",
        seconds_since_last_event=61.0,
        events_received=3,
        chars_aggregated=40,
    )


class TestClassify:
    def test_vllm_context_length_body(self) -> None:
        failure = classify_failure(_client_error(400, VLLM_CONTEXT_BODY))
        assert failure == PublicFailure(
            kind=FailureKind.CONTEXT_LENGTH_EXCEEDED,
            http_status=400,
            error_type="invalid_request_error",
            param="messages",
            upstream_status=400,
        )

    def test_marker_is_case_insensitive(self) -> None:
        failure = classify_failure(_client_error(400, "Maximum Context Length is 10"))
        assert failure.kind is FailureKind.CONTEXT_LENGTH_EXCEEDED

    def test_body_cut_mid_json_still_holding_the_marker(self) -> None:
        cut = VLLM_CONTEXT_BODY[:70]
        with pytest.raises(json.JSONDecodeError):
            json.loads(cut)
        assert classify_failure(_client_error(400, cut)).kind is (
            FailureKind.CONTEXT_LENGTH_EXCEEDED
        )

    def test_400_with_another_body_is_rejected(self) -> None:
        failure = classify_failure(_client_error(400, '{"error":{"message":"bad tool"}}'))
        assert failure == PublicFailure(
            kind=FailureKind.BACKEND_REJECTED,
            http_status=502,
            error_type="server_error",
            upstream_status=400,
        )

    def test_400_without_a_body_is_rejected(self) -> None:
        assert classify_failure(_client_error(400)).kind is FailureKind.BACKEND_REJECTED

    def test_marker_on_another_status_is_not_context_length(self) -> None:
        failure = classify_failure(_client_error(422, VLLM_CONTEXT_BODY))
        assert failure.kind is FailureKind.BACKEND_REJECTED
        assert failure.upstream_status == 422

    @pytest.mark.parametrize("status", [401, 404, 499])
    def test_4xx_is_rejected(self, status: int) -> None:
        failure = classify_failure(_client_error(status))
        assert failure.kind is FailureKind.BACKEND_REJECTED
        assert failure.http_status == 502
        assert failure.upstream_status == status

    @pytest.mark.parametrize("status", [500, 503])
    def test_5xx_is_backend_error(self, status: int) -> None:
        failure = classify_failure(_client_error(status))
        assert failure == PublicFailure(
            kind=FailureKind.BACKEND_ERROR,
            http_status=502,
            error_type="server_error",
            upstream_status=status,
        )

    def test_no_status_is_backend_error(self) -> None:
        failure = classify_failure(_client_error(None))
        assert failure.kind is FailureKind.BACKEND_ERROR
        assert failure.http_status == 502
        assert failure.upstream_status is None

    def test_timeout_is_backend_timeout_not_classified_by_missing_status(self) -> None:
        failure = classify_failure(LLMTimeoutError("timed out", backend_name="wrk"))
        assert failure == PublicFailure(
            kind=FailureKind.BACKEND_TIMEOUT, http_status=504, error_type="server_error"
        )

    def test_stall_is_backend_timeout(self) -> None:
        failure = classify_failure(_stall())
        assert failure.kind is FailureKind.BACKEND_TIMEOUT
        assert failure.http_status == 504

    @pytest.mark.parametrize(
        "exc",
        [
            BackendsExhaustedError("all failed"),
            DeadlineExceededError("no slot"),
            httpx.ConnectError("refused"),
            httpx.ReadTimeout("slow"),
        ],
    )
    def test_unavailable_group(self, exc: Exception) -> None:
        assert classify_failure(exc) == PublicFailure(
            kind=FailureKind.BACKEND_UNAVAILABLE, http_status=503, error_type="server_error"
        )

    @pytest.mark.parametrize(
        "exc",
        [RuntimeError("boom"), ToolNotFoundError("no tool"), json.JSONDecodeError("x", "y", 0)],
    )
    def test_anything_else_is_internal_error(self, exc: Exception) -> None:
        assert classify_failure(exc) == PublicFailure(
            kind=FailureKind.INTERNAL_ERROR, http_status=500, error_type="server_error"
        )

    def test_total_over_base_exceptions(self) -> None:
        assert classify_failure(KeyboardInterrupt()).kind is FailureKind.INTERNAL_ERROR

    def test_run_failure_types(self) -> None:
        assert set(RUN_FAILURE_TYPES) == {
            LLMClientError,
            BackendsExhaustedError,
            DeadlineExceededError,
            httpx.RequestError,
        }


def _failure(kind: FailureKind, status: int | None = None) -> PublicFailure:
    return PublicFailure(
        kind=kind, http_status=500, error_type="server_error", upstream_status=status
    )


MESSAGES: list[tuple[FailureKind, int | None, str]] = [
    (
        FailureKind.CONTEXT_LENGTH_EXCEEDED,
        400,
        "The request is longer than the model's context window.",
    ),
    (FailureKind.BACKEND_TIMEOUT, None, "The model server did not respond in time."),
    (
        FailureKind.BACKEND_REJECTED,
        404,
        "The model server rejected the request (upstream status 404).",
    ),
    (FailureKind.BACKEND_ERROR, 503, "The model server failed (upstream status 503)."),
    (FailureKind.BACKEND_ERROR, None, "The model server failed."),
    (FailureKind.BACKEND_UNAVAILABLE, None, "The model server is unavailable."),
    (FailureKind.INTERNAL_ERROR, None, "Something went wrong inside Golem."),
]

CHAT_TEXTS: list[tuple[FailureKind, int | None, str]] = [
    (
        FailureKind.CONTEXT_LENGTH_EXCEEDED,
        400,
        "I could not answer this. The conversation is longer than this model can read. "
        "Please start a new chat or shorten your message.",
    ),
    (
        FailureKind.BACKEND_TIMEOUT,
        None,
        "The model took too long to respond, so I stopped waiting. Please try again. "
        "If this keeps happening, it may be time to buy a new GPU.",
    ),
    (
        FailureKind.BACKEND_REJECTED,
        404,
        "The model server would not accept this request (it answered 404). Sending it "
        "again will probably fail the same way. Please pass the reference below to "
        "whoever runs this server.",
    ),
    (
        FailureKind.BACKEND_ERROR,
        503,
        "The model server hit an error of its own (it answered 503). Please try again "
        "in a minute. If it keeps failing, pass the reference below to whoever runs "
        "this server.",
    ),
    (
        FailureKind.BACKEND_ERROR,
        None,
        "The model server hit an error of its own. Please try again in a minute. If it "
        "keeps failing, pass the reference below to whoever runs this server.",
    ),
    (
        FailureKind.BACKEND_UNAVAILABLE,
        None,
        "The model server cannot be reached right now. It may be restarting or busy. "
        "Please try again in a minute.",
    ),
    (
        FailureKind.INTERNAL_ERROR,
        None,
        "Something went wrong inside Golem. Please try again. If it keeps failing, "
        "pass the reference below to whoever runs this server.",
    ),
]


class TestTexts:
    @pytest.mark.parametrize(("kind", "status", "expected"), MESSAGES)
    def test_message(self, kind: FailureKind, status: int | None, expected: str) -> None:
        assert failure_message(_failure(kind, status)) == expected

    @pytest.mark.parametrize(("kind", "status", "expected"), CHAT_TEXTS)
    def test_chat_text_with_a_request_id(
        self, kind: FailureKind, status: int | None, expected: str
    ) -> None:
        text = failure_chat_text(_failure(kind, status), REQUEST_ID)
        assert text == f"{expected}\n\nReference: {REQUEST_ID}"

    @pytest.mark.parametrize(("kind", "status", "expected"), CHAT_TEXTS)
    @pytest.mark.parametrize("request_id", [None, ""])
    def test_chat_text_without_a_request_id(
        self, kind: FailureKind, status: int | None, expected: str, request_id: str | None
    ) -> None:
        assert failure_chat_text(_failure(kind, status), request_id) == expected

    def test_every_kind_has_both_texts(self) -> None:
        for kind in FailureKind:
            assert failure_message(_failure(kind))
            assert failure_chat_text(_failure(kind), None)

    @pytest.mark.parametrize(
        "exc",
        [
            _client_error(400, VLLM_CONTEXT_BODY),
            _client_error(400, SECRET),
            _client_error(500, SECRET),
            _client_error(None, SECRET),
            LLMTimeoutError(f"timed out {SECRET}", backend_name="wrk"),
            _stall(),
            BackendsExhaustedError(SECRET),
            httpx.ConnectError(SECRET),
            RuntimeError(SECRET),
        ],
    )
    def test_no_text_carries_the_exception_message_or_the_backend_body(
        self, exc: Exception
    ) -> None:
        failure = classify_failure(exc)
        body = failure_response(failure).body.decode()
        for text in (failure_message(failure), failure_chat_text(failure, REQUEST_ID), body):
            assert SECRET not in text
            assert "32768" not in text
            assert "wrk" not in text
            assert str(exc) not in text


class TestResponse:
    def test_context_length_body_and_status(self) -> None:
        response = failure_response(classify_failure(_client_error(400, VLLM_CONTEXT_BODY)))
        assert response.status_code == 400
        assert response.media_type == "application/json"
        assert json.loads(response.body) == {
            "error": {
                "message": "The request is longer than the model's context window.",
                "type": "invalid_request_error",
                "param": "messages",
                "code": "context_length_exceeded",
            }
        }

    def test_server_error_body_and_status(self) -> None:
        response = failure_response(classify_failure(_client_error(500)))
        assert response.status_code == 502
        assert json.loads(response.body) == {
            "error": {
                "message": "The model server failed (upstream status 500).",
                "type": "server_error",
                "param": None,
                "code": "backend_error",
            }
        }


class TestResponseBodyAttribute:
    def test_defaults_to_none(self) -> None:
        exc = LLMClientError("m", backend_name="b", status_code=500)
        assert exc.response_body is None

    def test_is_kept_and_the_message_is_unchanged(self) -> None:
        exc = LLMClientError("m", backend_name="b", status_code=400, response_body="body")
        assert exc.response_body == "body"
        assert str(exc) == "m"
        assert exc.message == "m"

    def test_subclasses_are_unaffected(self) -> None:
        assert LLMTimeoutError("m", backend_name="b").response_body is None
        assert _stall().response_body is None
