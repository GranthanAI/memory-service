"""Sentry redaction on a fake event (no network, no DSN)."""

from app.core import sentry
from app.core.redaction import REDACTED, sentry_before_send

JWT = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjMifQ.c2lnbmF0dXJl"


def _fake_event():
    return {
        "message": f"failed for jane@example.com with {JWT}",
        "request": {
            "url": "http://svc/x?token=abc123&page=2",
            "query_string": "token=abc123",
            "data": {"content": "private chat text"},
            "cookies": {"session": "s3"},
            "headers": {
                "Authorization": f"Bearer {JWT}",
                "Cookie": "a=b",
                "X-Api-Key": "k",
                "Accept": "json",
            },
        },
        "user": {"id": "u1", "email": "jane@example.com", "ip_address": "1.2.3.4"},
        "extra": {
            "document_text": "secret document",
            "share_token": "st_1",
            "invite_token": "it_1",
            "otp": "123456",
            "code": "999",
            "razorpay_payment_id": "pay_ABCDEFGHIJKL12",
            "api_key": "sk-abcdefghijklmnopqrstuvwxyz",
            "note": "paid via pay_ABCDEFGHIJKL12 by bob@example.org",
            "count": 3,
            "footprint": "kept",
            "contexts": "kept",
        },
        "exception": {
            "values": [
                {
                    "type": "ValueError",
                    "value": f"bad Bearer {JWT}",
                    "stacktrace": {"frames": [{"vars": {"x": 1}}]},
                }
            ]
        },
    }


def test_before_send_strips_everything_sensitive():
    out = sentry_before_send(_fake_event())
    flat = repr(out)
    for leaked in (
        "jane@example",
        "bob@example",
        JWT,
        "private chat",
        "secret document",
        "st_1",
        "it_1",
        "123456",
        "pay_ABC",
        "sk-abcdef",
        "abc123",
        "s3",
        "1.2.3.4",
    ):
        assert leaked not in flat, leaked
    assert "data" not in out["request"] and "cookies" not in out["request"]
    assert out["request"]["headers"]["Authorization"] == REDACTED
    assert out["request"]["headers"]["Accept"] == "json"
    assert out["user"] == {"id": "u1"}
    assert (
        out["extra"]["count"] == 3
        and out["extra"]["footprint"] == "kept"
        and out["extra"]["contexts"] == "kept"
    )
    assert "vars" not in out["exception"]["values"][0]["stacktrace"]["frames"][0]
    assert out["exception"]["values"][0]["type"] == "ValueError"


def test_no_dsn_does_nothing(monkeypatch):
    monkeypatch.delenv("SENTRY_DSN", raising=False)
    assert sentry.init_sentry() is False
    assert sentry.init_sentry_from_settings(object()) is False


def test_consumer_error_captured_once_per_event(monkeypatch):
    sent = []
    monkeypatch.setattr(sentry, "_initialised", True)
    monkeypatch.setattr(
        sentry.sentry_sdk, "capture_exception", lambda e: sent.append(e)
    )
    sentry._seen.clear()
    key = ("topic-x", 0, 42)
    results = [sentry.capture_consumer_error(ValueError("boom"), key) for _ in range(3)]
    assert results == [True, False, False] and len(sent) == 1
    assert (
        sentry.capture_consumer_error(ValueError("other"), ("topic-x", 0, 43)) is True
    )


def test_init_with_dsn_sets_options(monkeypatch):
    import sentry_sdk

    monkeypatch.setattr(sentry, "_initialised", False)
    assert sentry.init_sentry("http://key@127.0.0.1:9/1", "staging", "abc123") is True
    try:
        options = sentry_sdk.get_client().options
        assert options["traces_sample_rate"] == 0.05
        assert options["environment"] == "staging" and options["release"] == "abc123"
        assert options["before_send"] is sentry.sentry_before_send
    finally:
        sentry_sdk.get_client().close(timeout=0)
        sentry_sdk.init()  # back to a disabled client
        monkeypatch.setattr(sentry, "_initialised", False)


def test_payload_event_key_ignores_retry_counters():
    first = sentry.payload_event_key(
        "jobs",
        {
            "conversation_id": "c1",
            "attempt_count": 0,
            "payload": {"m": 1, "retry_count": 0},
        },
    )
    retry = sentry.payload_event_key(
        "jobs",
        {
            "conversation_id": "c1",
            "attempt_count": 3,
            "payload": {"m": 1, "retry_count": 2},
        },
    )
    other = sentry.payload_event_key(
        "jobs", {"conversation_id": "c2", "attempt_count": 0, "payload": {"m": 1}}
    )
    assert first == retry and first != other
