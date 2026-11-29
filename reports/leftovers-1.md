# leftovers-1 (memory-service)

| Check | Before | After |
|---|---|---|
| `black --check app tests` | 153 files would be reformatted (exit 1) | 204 unchanged (exit 0) |
| `isort --check-only app tests` | 98 output lines of errors (exit 1) | clean (exit 0) |
| `flake8 app tests` | 4438 findings (exit 1) | 0 (exit 0) |
| `pytest tests/unit` | 3 failed... see below | 449 passed, 2 failed |
| `docker build -t memory-service .` | - | exit 0 |

## Format
black + isort over `app tests` (one commit, no behaviour change).

## flake8
- `.flake8` added: max-line-length 120 (black wraps code at 88 but cannot split strings, prompts, SQL, docstrings), `extend-ignore = E203,W503` (black-compatible), generated `*_pb2.py` E501 and `*_pb2_grpc.py` E501/F401. No blanket ignores.
- 91 unused imports removed, 13 unused variables (F841) dropped, one unused `global`, E741 `l` renamed, E306 fixed, ~2,500 over-long lines wrapped (comments/docstrings re-flowed, string literals split into implicit concatenations, SQL/stopword text split on whitespace).
- Per-line noqa: `memory_update_worker.py` MAX_INGEST_ATTEMPTS re-export (F401, used by tests); `fact_worker.py` `messages_payload` (F841, dead value kept so evaluation errors are unchanged).

## Port 50051
Baseline: 4 unit tests failed because the dev service owns 50051 (3 `test_api_grpc` errors + `test_di_container_lifecycle`). `tests/conftest.py` now has a session autouse fixture setting `MEMORY_CONTEXT_GRPC_PORT = 0`; `GrpcServer.start` records `bound_port` from `add_insecure_port` and logs it. Result: all 4 pass with the dev service running.

## Remaining (not in scope, local only)
`test_core::test_system_settings_loading` (HTTP_PORT 8004 vs 8000) and `test_db::...all_three_healthy` (127.0.0.1 vs localhost) fail only because the local `.env` overrides defaults; with `.env` moved aside both pass (14 passed), as in CI where there is no `.env`.

Unit totals with the dev service running: 449 passed, 2 failed (.env-only). Dev service was not touched.
