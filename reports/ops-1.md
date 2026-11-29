# ops-1 report: memory-service

| Part | Status |
| --- | --- |
| O1 CI (`.github/workflows/ci.yml`) | red locally |
| O2 Dockerfile / .dockerignore | new, built OK, 621MB |
| O3 metrics | n/a |
| O4 Sentry | done, tested with a fake event |

## O1 CI
`uv venv` + `uv pip install -r requirements.txt` (requirements.txt is the dependency source; pyproject.toml is Poetry-style), lint (`black --check`, `isort --check-only`, `flake8`, i.e. `make lint`), `pytest tests/unit`, `docker build`. **Red on main, left red on purpose.**

Unit tests: Without a .env (as in CI): 446 passed, 2 failed, 3 errors. (1) `test_entitlements_cap.py::test_bundled_free_limits_match_plans_yaml`: the bundled Free limits contain `think_longer_per_day`, plans.yaml does not (a real drift, not caused by this work). (2) `test_di_container_lifecycle` and the 3 `test_api_grpc.py` errors fail with `Failed to bind to address [::]:50051` because the running dev memory-service holds that port on this machine; they are expected to pass on a CI runner but that was not verified here. With the local .env present 2 more fail on port/host expectations (8004, 127.0.0.1).

## O2 Docker
New multi-stage Dockerfile (python:3.12-slim, venv copied, non-root uid 10001, `PYTHONUNBUFFERED`, `EXPOSE 8000 50051`, HEALTHCHECK on /health, uvicorn with `--proxy-headers --forwarded-allow-ips ${FORWARDED_ALLOW_IPS:-127.0.0.1} --workers ${WEB_CONCURRENCY:-1}`), .dockerignore, README section. **One command only**: the API and every worker/consumer (outbox, memory-update, summary, branch summary, idle compaction, conversation delete, fact, embedding, retry scheduler, billing events) start inside the FastAPI lifespan, exactly as `make run` does; there is no separate worker entry point. Keep WEB_CONCURRENCY=1 (gRPC port 50051, in-process workers). `docker build` passes, **image size 621MB** (as reported by `docker images`).

## O3 Metrics
Not in scope (already has `/metrics` and prometheus-client).

## O4 Sentry
`app/core/sentry.py` + `app/core/redaction.py`; initialised once in `app/main.py` (covers the API and all in-process workers). Failed jobs are captured once per event in `retry_support.schedule_retry_or_park` and `MemoryService.handle_failure`; the key ignores retry counters, so the retries and the final dead-letter record of one event report once. Deferrals (Groq busy) are not reported. Test: `tests/unit/test_sentry.py`.

Redaction (`app/core/redaction.py`): drops request bodies, cookies and `request.env`, query strings, local variables and user data except the id; blanks any key named like key, token, secret, password, credential, authorization, cookie, jwt, bearer, email, invite, share, signature, razorpay (substring) or otp, code, pin, phone, session, content, body, document, prompt, message, text, snippet, summary, fact, title, filename, payload (whole word); masks JWTs, Bearer tokens, e-mail addresses, Razorpay ids, API keys and URL secrets inside strings. `traces_sample_rate` 0.05, `send_default_pii=False`, no local variables. Without a DSN nothing starts.

## Environment variables the owner must set
`SENTRY_DSN` (empty = Sentry off), `SENTRY_ENVIRONMENT` (defaults to `ENVIRONMENT`), `SENTRY_RELEASE` (the git sha, set by the deploy)
`WEB_CONCURRENCY` (default 1), `FORWARDED_ALLOW_IPS` (the gateway / load balancer).

## Still red / not done
Lint is red: black would reformat 156 files, isort flags 98 lines, flake8 reports about 4450 findings (the new files were formatted with black so they do not add to it). Unit tests: the plans.yaml drift above (1 genuine failure). The port-50051 failures need confirming on a clean runner.
