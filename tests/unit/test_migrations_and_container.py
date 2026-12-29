"""
tests/unit/test_migrations_and_container.py

Unit tests for Phase 21 Database Migration System and Phase 22 Dependency Injection Container.
"""

from unittest.mock import MagicMock, patch

import pytest

from app.core.container import Container
from app.db.migrations import Migration, MigrationManager
from tests.unit.test_graph_and_embedding_clients import (
    billing_events_stub,
    infrastructure_stubs,
)


class MockRow:
    def __init__(self, version):
        self.version = version


# ─── Migration System Tests ──────────────────────────────────────────────────


def test_migration_manager_get_current_version_empty():
    """get_current_version returns 0 if no migrations have been applied."""
    session = MagicMock()
    session.execute.return_value = []

    manager = MigrationManager(session)
    assert manager.get_current_version() == 0


def test_migration_manager_get_current_version_existing():
    """get_current_version returns the highest version applied."""
    session = MagicMock()
    session.execute.return_value = [MockRow(1), MockRow(2)]

    manager = MigrationManager(session)
    assert manager.get_current_version() == 2


def test_migration_manager_run_migrations_all_pending():
    """run_migrations applies all migrations when database is fresh."""
    session = MagicMock()

    # Simple side effect that avoids StopIteration for write statements
    def execute_side_effect(query, *args, **kwargs):
        if "SELECT version" in str(query):
            return []
        return []

    session.execute.side_effect = execute_side_effect

    manager = MigrationManager(session)

    # Track upgrades executed
    upgrades_called = []

    class TempMigration1(Migration):
        version = 1
        description = "Test 1"

        def upgrade(self, s) -> None:
            upgrades_called.append(1)

    class TempMigration2(Migration):
        version = 2
        description = "Test 2"

        def upgrade(self, s) -> None:
            upgrades_called.append(2)

    with patch("app.db.migrations.MIGRATIONS", [TempMigration1(), TempMigration2()]):
        manager.run_migrations()

    assert upgrades_called == [1, 2]
    # Check that execute was called at least 3 times (1 tracking table create, 2 run upgrades, 2 write applied entries)
    assert session.execute.call_count >= 3


def test_migration_manager_run_migrations_subset_pending():
    """run_migrations applies only pending migrations starting from the current version."""
    session = MagicMock()

    def execute_side_effect(query, *args, **kwargs):
        if "SELECT version" in str(query):
            return [MockRow(1)]
        return []

    session.execute.side_effect = execute_side_effect

    manager = MigrationManager(session)
    upgrades_called = []

    class TempMigration1(Migration):
        version = 1
        description = "Test 1"

        def upgrade(self, s) -> None:
            upgrades_called.append(1)

    class TempMigration2(Migration):
        version = 2
        description = "Test 2"

        def upgrade(self, s) -> None:
            upgrades_called.append(2)

    with patch("app.db.migrations.MIGRATIONS", [TempMigration1(), TempMigration2()]):
        manager.run_migrations()

    # Only V2 should be run
    assert upgrades_called == [2]


ALL_COLUMNS = [
    "conversation_id",
    "state",
    "message_count",
    "snapshot_metadata",
    "summary_text",
    "summary_version",
    "through_message_id",
    "through_created_at",
    "prompt_version",
    "llm_provider",
    "event_id",
    "processed_at",
    "job_id",
    "status",
    "topic",
    "payload",
    "claimed_date",
    "claimed_at",
    "next_retry",
    "user_id",
    "category",
    "fact_id",
    "statement",
    "importance",
    "content",
    "message_id",
    "created_at",
    "memory_enabled",
    "statement_hash",
    "anchor_id",
    "kind",
    "anchor_text",
]


def test_validate_schema_success():
    """validate_schema passes if all expected tables and columns are present."""
    session = MagicMock()
    keyspace = MagicMock()

    # Configure mock tables
    tables = [
        "conversation_snapshots",
        "conversation_summaries",
        "processed_events",
        "outbox_jobs",
        "outbox_processing_index",
        "retry_jobs",
        "user_facts",
        "conversation_recent_messages",
        "user_memory_settings",
        "user_fact_tombstones",
        "conversation_summary_versions",
        "conversation_anchors",
    ]

    keyspace_tables = {}
    for t_name in tables:
        t_mock = MagicMock()
        t_mock.columns = list(ALL_COLUMNS)
        keyspace_tables[t_name] = t_mock

    keyspace.tables = keyspace_tables
    session.cluster.metadata.keyspaces = {"graphgpt_memory": keyspace}

    manager = MigrationManager(session)
    # Should not raise any error
    manager.validate_schema()


def test_validate_schema_requires_the_columns_added_by_later_migrations():
    """The summary watermark, summary metadata and the new tables (migrations 5-9) are part of the validated schema."""

    def keyspace_without(table, column):
        keyspace = MagicMock()
        keyspace.tables = {}
        for name in (
            "conversation_snapshots",
            "conversation_summaries",
            "processed_events",
            "outbox_jobs",
            "outbox_processing_index",
            "retry_jobs",
            "user_facts",
            "conversation_recent_messages",
            "user_memory_settings",
            "user_fact_tombstones",
            "conversation_summary_versions",
            "conversation_anchors",
        ):
            t = MagicMock()
            t.columns = [c for c in ALL_COLUMNS if not (name == table and c == column)]
            keyspace.tables[name] = t
        session = MagicMock()
        session.cluster.metadata.keyspaces = {"graphgpt_memory": keyspace}
        return MigrationManager(session)

    for table, column in (
        ("conversation_summaries", "prompt_version"),
        ("conversation_summaries", "llm_provider"),
        ("conversation_summaries", "through_message_id"),
        ("conversation_anchors", "anchor_text"),
        ("conversation_summary_versions", "summary_text"),
    ):
        with pytest.raises(RuntimeError, match=column):
            keyspace_without(table, column).validate_schema()


def test_validate_schema_missing_table():
    """validate_schema raises RuntimeError if a table is missing."""
    session = MagicMock()
    keyspace = MagicMock()

    # Omit "conversation_snapshots"
    keyspace.tables = {"conversation_summaries": MagicMock()}
    session.cluster.metadata.keyspaces = {"graphgpt_memory": keyspace}

    manager = MigrationManager(session)
    with pytest.raises(RuntimeError) as exc:
        manager.validate_schema()
    assert "Expected table" in str(exc.value)


def test_validate_schema_missing_column():
    """validate_schema raises RuntimeError if a table is missing a required column."""
    session = MagicMock()
    keyspace = MagicMock()

    t_mock = MagicMock()
    # Missing snapshot_metadata
    t_mock.columns = ["conversation_id", "state", "message_count"]

    keyspace.tables = {"conversation_snapshots": t_mock}
    session.cluster.metadata.keyspaces = {"graphgpt_memory": keyspace}

    manager = MigrationManager(session)
    with pytest.raises(RuntimeError) as exc:
        manager.validate_schema()
    assert "Column 'snapshot_metadata' is missing" in str(exc.value)


# ─── DI Container Tests ──────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_di_container_lifecycle():
    """DI container successfully connects, registers, wires providers, and shuts down resources."""
    container = Container()

    # Mock DB clients resolution
    with (
        patch("app.core.container.get_session"),
        patch("app.core.container.get_redis_client"),
        patch("app.core.container.MilvusRepository"),
        patch.multiple("app.core.container", **infrastructure_stubs()),
        billing_events_stub(),
    ):

        # Execute container bootstrap
        await container.init_resources()

        # Assert all singletons and wire connections exist
        assert container.cassandra_session is not None
        assert container.redis_client is not None
        assert container.milvus_repo is not None
        assert container.llm_service is not None
        assert container.graph_client is not None
        assert container.memory_service is not None
        assert container.summary_service is not None
        assert container.long_memory_service is not None
        assert container.retrieval_service is not None
        assert container.context_builder is not None

        # Execute container teardown
        await container.shutdown_resources()
