"""Resilient HTTP helpers: retries with exponential backoff and rate limiting.

Every API client in this package routes requests through :func:`request_with_retry`
so retry behavior and secret redaction live in one tested place. The actual HTTP
call is injected as a zero-argument callable, which keeps all clients
unit-testable offline.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import requests

__all__ = ["HttpRequestError", "RateLimiter", "RetryConfig", "request_with_retry", "sanitize"]


@dataclass(frozen=True)
class RetryConfig:
    """Retry policy for one logical request.

    Attributes:
        max_attempts: Total tries including the first attempt (must be >= 1).
        base_delay_seconds: Delay after the first failure; doubles per attempt.
        max_delay_seconds: Cap for any single delay (also caps Retry-After).
        retry_statuses: HTTP statuses worth retrying.
        retry_on_connection_error: Whether to retry connection errors/timeouts.
    """

    max_attempts: int = 4
    base_delay_seconds: float = 1.0
    max_delay_seconds: float = 60.0
    # 599: proxy/gateway connect timeout (seen from ENTSO-E's gateway, Dec 2026).
    retry_statuses: frozenset[int] = frozenset({429, 500, 502, 503, 504, 599})
    retry_on_connection_error: bool = True

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        if self.base_delay_seconds < 0 or self.max_delay_seconds < 0:
            raise ValueError("delays must be >= 0")

    def backoff_seconds(self, failed_attempt: int) -> float:
        """Exponential backoff after 1-based ``failed_attempt``."""
        return min(self.max_delay_seconds, self.base_delay_seconds * (2.0 ** (failed_attempt - 1)))


class HttpRequestError(Exception):
    """A request failed: non-retryable response, or retries exhausted."""

    def __init__(
        self, message: str, *, status_code: int | None = None, url: str | None = None
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.url = url


def sanitize(message: str, secrets: Sequence[str]) -> str:
    """Replace every occurrence of each secret in ``message`` with ``***``.

    API keys travel in query strings (ENTSO-E) and headers (GIE); error messages
    must never leak them into logs.
    """
    redacted = message
    for secret in secrets:
        if secret:
            redacted = redacted.replace(secret, "***")
    return redacted


class RateLimiter:
    """Enforces a minimum interval between consecutive :meth:`wait` calls."""

    def __init__(
        self,
        min_interval_seconds: float,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if min_interval_seconds < 0:
            raise ValueError("min_interval_seconds must be >= 0")
        self._min_interval_seconds = min_interval_seconds
        self._clock = clock
        self._sleep = sleep
        self._last: float | None = None

    def wait(self) -> None:
        """Block until ``min_interval_seconds`` elapsed since the previous call."""
        now = self._clock()
        if self._last is not None:
            remaining = self._min_interval_seconds - (now - self._last)
            if remaining > 0:
                self._sleep(remaining)
        self._last = self._clock()


def request_with_retry(
    operation: Callable[[], requests.Response],
    *,
    retry_config: RetryConfig | None = None,
    limiter: RateLimiter | None = None,
    sleep: Callable[[float], None] = time.sleep,
    secrets: Sequence[str] = (),
) -> requests.Response:
    """Run ``operation`` with backoff retries; return the first success response.

    Args:
        operation: Zero-argument callable performing one HTTP attempt.
        retry_config: Policy to use (defaults to ``RetryConfig()``).
        limiter: Optional rate limiter waited on before every attempt.
        sleep: Sleep function (injectable for deterministic tests).
        secrets: Values to redact from any raised error message.

    Raises:
        HttpRequestError: On a non-retryable response, or when attempts run out.
    """
    config = retry_config if retry_config is not None else RetryConfig()
    attempt = 0
    while True:
        attempt += 1
        if limiter is not None:
            limiter.wait()
        try:
            response = operation()
        except (requests.ConnectionError, requests.Timeout) as exc:
            if not config.retry_on_connection_error or attempt >= config.max_attempts:
                raise HttpRequestError(
                    sanitize(f"connection failed after {attempt} attempt(s): {exc}", secrets)
                ) from exc
            sleep(config.backoff_seconds(attempt))
            continue
        if response.status_code < 400:
            return response
        if response.status_code not in config.retry_statuses or attempt >= config.max_attempts:
            raise HttpRequestError(
                _failure_message(response, attempt, secrets),
                status_code=response.status_code,
                url=sanitize(response.url, secrets),
            )
        retry_after = _retry_after_seconds(response)
        if retry_after is None:
            sleep(config.backoff_seconds(attempt))
        else:
            sleep(min(retry_after, config.max_delay_seconds))


def _retry_after_seconds(response: requests.Response) -> float | None:
    raw = response.headers.get("Retry-After")
    if raw is None:
        return None
    try:
        seconds = float(raw)
    except ValueError:
        return None
    return seconds if seconds > 0 else None


def _failure_message(response: requests.Response, attempts: int, secrets: Sequence[str]) -> str:
    body = (response.text or "")[:500]
    message = (
        f"request to {response.url} failed with status {response.status_code} "
        f"after {attempts} attempt(s): {body}"
    )
    return sanitize(message, secrets)
