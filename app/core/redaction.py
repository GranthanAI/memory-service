"""Strip personal data and secrets from anything that leaves the process for Sentry.

Pure Python, no imports from the rest of the service. Redacts by key name (anything named like a
key, token, secret, password,
credential, otp or code; Authorization and cookie headers; message, document and request-body
content; e-mail addresses; share and
invite tokens; Razorpay ids) and by value shape (JWTs, Bearer tokens, e-mail addresses, Razorpay
ids, API keys), so a secret inside
an exception string is masked as well.
"""

import re
from collections.abc import Mapping
from typing import Any

REDACTED = "[redacted]"

# Substrings of the lower-cased key.
_SUBSTRING_KEYS = (
    "key",
    "token",
    "secret",
    "password",
    "passwd",
    "credential",
    "authorization",
    "cookie",
    "jwt",
    "bearer",
    "razorpay",
    "email",
    "invite",
    "share",
    "signature",
)
# Whole words (a key is split on _ - . space and camelCase first): "otp" must not match "footprint",
# "text" not "contexts".
_WORD_KEYS = frozenset(
    {
        "otp",
        "code",
        "codes",
        "pin",
        "phone",
        "session",
        "dsn",
        "content",
        "contents",
        "body",
        "document",
        "documents",
        "prompt",
        "transcript",
        "message",
        "messages",
        "text",
        "snippet",
        "summary",
        "fact",
        "facts",
        "title",
        "filename",
        "payload",
    }
)
# Structural Sentry containers: kept, but everything inside is still redacted.
_KEEP_TOP_LEVEL = frozenset(
    {"message", "logentry", "exception", "breadcrumbs", "threads"}
)

EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
JWT = re.compile(r"eyJ[A-Za-z0-9_\-]{5,}\.[A-Za-z0-9_\-]{5,}\.[A-Za-z0-9_\-]*")
BEARER = re.compile(r"(?i)\b(bearer|basic)\s+[A-Za-z0-9._~+/=\-]{8,}")
RAZORPAY = re.compile(
    r"\b(?:pay|order|rfnd|sub|cust|inv|plan|qr|acc|card)_[A-Za-z0-9]{8,}\b|\brzp_(?:live|test)_[A-Za-z0-9]+"
)
API_KEY = re.compile(
    r"\b(?:sk|pk|gsk|rk|xox[bap]|ghp|glpat)[-_][A-Za-z0-9_\-]{16,}\b|\bAIza[A-Za-z0-9_\-]{20,}\b"
)
URL_SECRET = re.compile(
    r"(?i)([?&][a-z_]*(?:key|token|secret|password|sig|code|otp)[a-z_]*=)[^&\s]+"
)
URL_CREDS = re.compile(r"(://[^/\s:@]+:)[^@\s/]+@")
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_SPLIT = re.compile(r"[\s_\-.]+")


def is_sensitive_key(key: Any) -> bool:
    raw = str(key)
    lowered = raw.lower()
    if any(s in lowered for s in _SUBSTRING_KEYS):
        return True
    return any(w in _WORD_KEYS for w in _SPLIT.split(_CAMEL.sub("_", raw).lower()))


def scrub_string(value: str) -> str:
    value = JWT.sub(REDACTED, value)
    value = BEARER.sub(lambda m: f"{m.group(1)} {REDACTED}", value)
    value = URL_SECRET.sub(lambda m: m.group(1) + REDACTED, value)
    value = URL_CREDS.sub(lambda m: m.group(1) + REDACTED + "@", value)
    value = EMAIL.sub(REDACTED, value)
    value = RAZORPAY.sub(REDACTED, value)
    return API_KEY.sub(REDACTED, value)


def redact(value: Any, *, top: bool = False) -> Any:
    """A copy of `value` with sensitive keys blanked and secrets masked inside strings."""
    if isinstance(value, Mapping):
        out: dict[Any, Any] = {}
        for k, v in value.items():
            if top and str(k) in _KEEP_TOP_LEVEL:
                out[k] = redact(v)
            elif is_sensitive_key(k) and not isinstance(
                v, bool | int | float | type(None)
            ):
                out[k] = REDACTED
            else:
                out[k] = redact(v)
        return out
    if isinstance(value, list | tuple):
        return [redact(v) for v in value]
    if isinstance(value, str):
        return scrub_string(value)
    return value


def sentry_before_send(
    event: dict[str, Any], hint: Any = None
) -> dict[str, Any] | None:
    request = event.get("request")
    if isinstance(request, dict):
        for dropped in ("data", "cookies", "env"):
            request.pop(dropped, None)
        if "query_string" in request:
            request["query_string"] = REDACTED
    user = event.get("user")
    if isinstance(user, dict):
        event["user"] = {"id": user["id"]} if "id" in user else {}
    for exc in (event.get("exception") or {}).get("values", []) or []:
        for frame in (exc.get("stacktrace") or {}).get("frames", []) or []:
            frame.pop("vars", None)
    result: dict[str, Any] = redact(event, top=True)
    return result


def sentry_before_breadcrumb(
    crumb: dict[str, Any], hint: Any = None
) -> dict[str, Any] | None:
    result: dict[str, Any] = redact(crumb)
    return result
