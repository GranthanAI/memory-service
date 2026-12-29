# Deploy-1 (memory-service)

| Item | Change |
|---|---|
| F2 | `groq>=1.6.0,<2` added to requirements.txt; `tests/unit/test_dependencies.py` checks every import under `app/` is installed. |
| F3 | No file was missing: the service creates keyspace, tables and Milvus collection at startup. README documents that, a schema-only command and the Kafka topics that must exist. |
| F4 | `CASSANDRA_ALLOW_SINGLE_NODE` (default false); keyspace.py is byte-identical with conversation-service; docs updated. |
| CI | The built image is run: uvicorn launcher and `import app.main`. |

Image `memory-service:deploy1`, 626 MB. Run locally with `--network none`: launcher OK, import OK, non-root (uid 10001),
production + RF 1 + flag logs the single-copy warning. The README schema command imports and reaches the driver
(NoHostAvailable without a server); it was not run against a real Cassandra. The Kafka topic commands were not run.

Unit tests (`tests/unit` + `tests/test_production_config_guard.py`): 464 passed, 3 failed. The failures are outside
this work: `test_system_settings_loading` and `test_initialization_success_all_three_healthy` read the local `.env`
(port 8004, host 127.0.0.1); `test_bundled_free_limits_match_plans_yaml` differs from billing's plans.yaml
(`connectors`, `connector_writes_per_day`). black, isort and flake8 pass.

Open: the image logs "tiktoken unavailable" without internet (it downloads its encoding at run time).
