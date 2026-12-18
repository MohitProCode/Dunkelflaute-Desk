"""Tests for ingestion.http: retries, backoff, rate limiting, redaction."""

from __future__ import annotations

import pytest
import requests

from ingestion.http import (
    HttpRequestError,
    RateLimiter,
    RetryConfig,
    request_with_retry,
    sanitize,
)


def _response(
    status: int,
    body: str = "",
    *,
    url: str = "https://example.com/api",
    headers: dict[str, str] | None = None,
) -> requests.Response:
    response = requests.Response()
    response.status_code = status
    response._content = body.encode("utf-8")
    response.url = url
    if headers:
        response.headers.update(headers)
    return response


def test_success_first_try_makes_one_attempt() -> None:
    attempts: list[str] = []
    sleeps: list[float] = []

    def operation() -> requests.Response:
        attempts.append("x")
        return _response(200, "ok")

    response = request_with_retry(operation, sleep=sleeps.append)
    assert response.status_code == 200
    assert len(attempts) == 1
    assert sleeps == []


def test_retries_then_succeeds_with_exponential_backoff() -> None:
    attempts: list[str] = []
    sleeps: list[float] = []
    script = [_response(500), _response(503), _response(200, "ok")]

    def operation() -> requests.Response:
        attempts.append("x")
        return script[len(attempts) - 1]

    response = request_with_retry(
        operation, retry_config=RetryConfig(base_delay_seconds=1.0), sleep=sleeps.append
    )
    assert response.status_code == 200
    assert len(attempts) == 3
    assert sleeps == [1.0, 2.0]


def test_retry_after_header_is_respected() -> None:
    sleeps: list[float] = []
    script = [_response(429, headers={"Retry-After": "5"}), _response(200)]

    def operation() -> requests.Response:
        return script.pop(0)

    request_with_retry(operation, sleep=sleeps.append)
    assert sleeps == [5.0]


def test_retry_after_is_capped_and_invalid_values_ignored() -> None:
    sleeps: list[float] = []
    script = [
        _response(429, headers={"Retry-After": "3600"}),
        _response(429, headers={"Retry-After": "soon"}),
        _response(200),
    ]

    def operation() -> requests.Response:
        return script.pop(0)

    request_with_retry(
        operation,
        retry_config=RetryConfig(base_delay_seconds=1.0, max_delay_seconds=60.0),
        sleep=sleeps.append,
    )
    assert sleeps == [60.0, 2.0]


def test_non_retryable_status_raises_immediately() -> None:
    attempts: list[str] = []

    def operation() -> requests.Response:
        attempts.append("x")
        return _response(400, "bad request details")

    with pytest.raises(HttpRequestError, match="bad request details") as exc_info:
        request_with_retry(operation, sleep=lambda _: None)
    assert exc_info.value.status_code == 400
    assert len(attempts) == 1


def test_exhaustion_raises_after_max_attempts() -> None:
    attempts: list[str] = []
    sleeps: list[float] = []

    def operation() -> requests.Response:
        attempts.append("x")
        return _response(500, "boom")

    with pytest.raises(HttpRequestError, match="after 3 attempt"):
        request_with_retry(
            operation,
            retry_config=RetryConfig(max_attempts=3, base_delay_seconds=1.0),
            sleep=sleeps.append,
        )
    assert len(attempts) == 3
    assert sleeps == [1.0, 2.0]


def test_connection_error_retried_then_succeeds() -> None:
    attempts: list[str] = []
    sleeps: list[float] = []

    def operation() -> requests.Response:
        attempts.append("x")
        if len(attempts) == 1:
            raise requests.ConnectionError("dns down")
        return _response(200)

    request_with_retry(operation, sleep=sleeps.append)
    assert len(attempts) == 2
    assert sleeps == [1.0]


def test_connection_error_exhaustion_raises() -> None:
    def operation() -> requests.Response:
        raise requests.Timeout("slow")

    with pytest.raises(HttpRequestError, match="connection failed after 2 attempt"):
        request_with_retry(
            operation, retry_config=RetryConfig(max_attempts=2), sleep=lambda _: None
        )


def test_connection_error_not_retried_when_disabled() -> None:
    attempts: list[str] = []

    def operation() -> requests.Response:
        attempts.append("x")
        raise requests.ConnectionError("down")

    with pytest.raises(HttpRequestError, match="connection failed after 1 attempt"):
        request_with_retry(
            operation,
            retry_config=RetryConfig(retry_on_connection_error=False),
            sleep=lambda _: None,
        )
    assert len(attempts) == 1


def test_limiter_waited_before_every_attempt() -> None:
    waits: list[str] = []

    class ProbeLimiter(RateLimiter):
        def wait(self) -> None:
            waits.append("x")

    script = [_response(500), _response(200)]

    def operation() -> requests.Response:
        return script.pop(0)

    request_with_retry(operation, limiter=ProbeLimiter(0), sleep=lambda _: None)
    assert waits == ["x", "x"]


def test_error_message_and_url_redact_secrets() -> None:
    def operation() -> requests.Response:
        return _response(
            500, "key=SECRET-KEY-123", url="https://x.test/?securityToken=SECRET-KEY-123"
        )

    with pytest.raises(HttpRequestError) as exc_info:
        request_with_retry(
            operation,
            retry_config=RetryConfig(max_attempts=1),
            sleep=lambda _: None,
            secrets=("SECRET-KEY-123",),
        )
    assert "SECRET-KEY-123" not in str(exc_info.value)
    assert "***" in str(exc_info.value)
    assert exc_info.value.url == "https://x.test/?securityToken=***"


def test_sanitize_ignores_empty_secrets() -> None:
    assert sanitize("hello", ("",)) == "hello"
    assert sanitize("aabbcc", ("bb",)) == "aa***cc"


def test_retry_config_validation() -> None:
    with pytest.raises(ValueError, match="max_attempts"):
        RetryConfig(max_attempts=0)
    with pytest.raises(ValueError, match="delays"):
        RetryConfig(base_delay_seconds=-1.0)


def test_rate_limiter_throttles() -> None:
    now = [100.0]
    sleeps: list[float] = []
    limiter = RateLimiter(2.0, clock=lambda: now[0], sleep=sleeps.append)
    limiter.wait()
    assert sleeps == []
    limiter.wait()  # clock frozen: full interval still owing
    assert sleeps == [2.0]
    now[0] += 10.0
    limiter.wait()  # interval elapsed: no sleep
    assert sleeps == [2.0]


def test_rate_limiter_rejects_negative_interval() -> None:
    with pytest.raises(ValueError, match="min_interval_seconds"):
        RateLimiter(-1.0)


def test_gateway_timeout_599_is_retried() -> None:
    attempts: list[str] = []
    script = [_response(599, "connect timeout"), _response(200, "ok")]

    def operation() -> requests.Response:
        attempts.append("x")
        return script[len(attempts) - 1]

    response = request_with_retry(operation, sleep=lambda _: None)
    assert response.status_code == 200
    assert len(attempts) == 2
