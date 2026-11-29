"""Sentry error reporting. A no-op without SENTRY_DSN; personal data is stripped by
app.core.redaction before anything is sent."""

import hashlib
import json
import os
from collections import OrderedDict
from typing import Any

import sentry_sdk

from app.core.redaction import sentry_before_breadcrumb, sentry_before_send

TRACES_SAMPLE_RATE = 0.05
_initialised = False


def init_sentry(
    dsn: str | None = None, environment: str | None = None, release: str | None = None
) -> bool:
    """Start Sentry in this process (the API process and every worker/consumer process calls it; it is idempotent)."""
    global _initialised
    dsn = dsn if dsn is not None else os.environ.get("SENTRY_DSN", "")
    if not dsn:
        return False
    if _initialised:
        return True
    sentry_sdk.init(
        dsn=dsn,
        environment=environment
        or os.environ.get("SENTRY_ENVIRONMENT")
        or os.environ.get("ENVIRONMENT")
        or "development",
        release=release or os.environ.get("SENTRY_RELEASE") or None,
        traces_sample_rate=TRACES_SAMPLE_RATE,
        send_default_pii=False,
        include_local_variables=False,
        max_request_body_size="never",
        before_send=sentry_before_send,  # type: ignore[arg-type]
        before_breadcrumb=sentry_before_breadcrumb,  # type: ignore[arg-type]
    )
    _initialised = True
    return True


def init_sentry_from_settings(settings: Any) -> bool:
    """Read SENTRY_DSN / SENTRY_ENVIRONMENT / SENTRY_RELEASE from the settings object (so .env
    works), falling back to ENVIRONMENT."""
    return init_sentry(
        getattr(settings, "SENTRY_DSN", "") or "",
        getattr(settings, "SENTRY_ENVIRONMENT", "")
        or getattr(settings, "ENVIRONMENT", "")
        or "development",
        getattr(settings, "SENTRY_RELEASE", "") or "",
    )


_seen: OrderedDict[Any, None] = OrderedDict()
_SEEN_MAX = 1000


def capture_consumer_error(exc: BaseException, event_key: Any) -> bool:
    """Report a consumer failure once per event. `event_key` identifies the event (topic,
    partition, offset); retries of the same
    event, and the final DLQ hand-off, share it, so only the first call reports. Returns True if it was reported.
    """
    if event_key in _seen:
        _seen.move_to_end(event_key)
        return False
    _seen[event_key] = None
    if len(_seen) > _SEEN_MAX:
        _seen.popitem(last=False)
    if not _initialised:
        return False
    sentry_sdk.capture_exception(exc)
    return True


_VOLATILE = frozenset(
    {"attempt_count", "retry_count", "deferred_since", "last_error", "next_retry"}
)


def _stable(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _stable(v) for k, v in sorted(value.items()) if k not in _VOLATILE}
    if isinstance(value, list | tuple):
        return [_stable(v) for v in value]
    return value


def payload_event_key(kind: str, payload: Any) -> tuple[str, str]:
    """A key that stays the same across retries of one event: retry counters and timestamps are
    left out of the digest."""
    try:
        digest = hashlib.sha1(
            json.dumps(_stable(payload), sort_keys=True, default=str).encode()
        ).hexdigest()
    except Exception:
        digest = repr(type(payload))
    return (kind, digest)
