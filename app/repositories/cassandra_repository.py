"""
app/repositories/cassandra_repository.py

Repository for handling all Cassandra DML read and write operations.
"""

import logging
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from cassandra.cluster import Session
from cassandra.query import BatchStatement, BatchType

logger = logging.getLogger("memory_service.repositories.cassandra_repository")


class CassandraRepository:
    """
    Handles persistence and queries across all Cassandra tables.
    Includes Snapshots, Summaries, Outbox Jobs, Retry Jobs, User Facts,
    and durable recent message windows.
    """

    def __init__(self, session: Session):
        self.session = session
        self._prepare_statements()

    def _prepare_statements(self):
        # ─── Snapshot DML ────────────────────────────────────────────────────
        self._get_snap = self.session.prepare("""
            SELECT conversation_id, user_id, message_count, state,
                   summary_version, fact_version, snapshot_version,
                   last_summary_msg_id, updated_at
            FROM conversation_snapshots
            WHERE conversation_id = ?
        """)
        self._upsert_snap = self.session.prepare("""
            INSERT INTO conversation_snapshots (
                conversation_id, user_id, message_count, state,
                summary_version, fact_version, snapshot_version,
                last_summary_msg_id, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """)

        # ─── Summary DML ─────────────────────────────────────────────────────
        self._get_memory_settings = self.session.prepare(
            "SELECT memory_enabled FROM user_memory_settings WHERE user_id = ?"
        )
        self._set_memory_settings = self.session.prepare(
            "INSERT INTO user_memory_settings (user_id, memory_enabled, updated_at) VALUES (?, ?, ?)"
        )
        self._add_tombstone = self.session.prepare(
            "INSERT INTO user_fact_tombstones (user_id, statement_hash, deleted_at) VALUES (?, ?, ?)"
        )
        self._get_tombstones = self.session.prepare(
            "SELECT statement_hash FROM user_fact_tombstones WHERE user_id = ?"
        )
        self._get_fact = self.session.prepare(
            "SELECT * FROM user_facts WHERE user_id = ? AND category = ? AND fact_id = ?"
        )
        self._get_summary = self.session.prepare("""
            SELECT conversation_id, summary_text, summary_version,
                   model_name, model_version, generated_at,
                   through_message_id, through_created_at, prompt_version, llm_provider
            FROM conversation_summaries
            WHERE conversation_id = ?
        """)
        self._upsert_summary = self.session.prepare("""
            INSERT INTO conversation_summaries (
                conversation_id, summary_text, summary_version,
                model_name, model_version, generated_at
            ) VALUES (?, ?, ?, ?, ?, ?)
        """)

        # Conditional (LWT) summary writes: the summary row is the single source of truth for
        # text + version + watermark, and a stale writer can never replace a newer one.
        self._insert_summary_cas = self.session.prepare("""
            INSERT INTO conversation_summaries (
                conversation_id, summary_text, summary_version, model_name, model_version,
                generated_at, through_message_id, through_created_at, prompt_version, llm_provider
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) IF NOT EXISTS
        """)
        self._update_summary_cas = self.session.prepare("""
            UPDATE conversation_summaries
            SET summary_text = ?, summary_version = ?, model_name = ?, model_version = ?,
                generated_at = ?, through_message_id = ?, through_created_at = ?,
                prompt_version = ?, llm_provider = ?
            WHERE conversation_id = ?
            IF summary_version = ?
        """)

        # Immutable summary history (see Migration7): a superseded summary is archived before it is overwritten.
        self._archive_summary_version = self.session.prepare("""
            INSERT INTO conversation_summary_versions (
                conversation_id, summary_version, summary_text, through_message_id, through_created_at,
                model_name, model_version, llm_provider, prompt_version, generated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) IF NOT EXISTS
        """)
        self._list_summary_versions = self.session.prepare("""
            SELECT conversation_id, summary_version, summary_text, through_message_id, through_created_at,
                   model_name, model_version, llm_provider, prompt_version, generated_at
            FROM conversation_summary_versions
            WHERE conversation_id = ?
            LIMIT ?
        """)

        # Anchor ledger (Migration9). Upserts are idempotent by (conversation_id, anchor_id).
        self._upsert_anchor = self.session.prepare("""
            INSERT INTO conversation_anchors (conversation_id, anchor_id, kind, anchor_text,
                source_message_id, status, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """)
        self._list_anchors = self.session.prepare("""
            SELECT conversation_id, anchor_id, kind, anchor_text, source_message_id, status, created_at
            FROM conversation_anchors WHERE conversation_id = ?
        """)

        # Purge of everything memory-service holds for one conversation (conversation.deleted).
        self._purge = [
            self.session.prepare(f"DELETE FROM {table} WHERE conversation_id = ?")
            for table in (
                "conversation_recent_messages",
                "conversation_summaries",
                "conversation_summary_versions",
                "conversation_snapshots",
                "conversation_anchors",
            )
        ]

        # Column-scoped snapshot writes. A whole-row upsert of a snapshot read earlier overwrites counters that other
        # writers bumped in between (the dispatcher's message_count / snapshot_version), so writers that own only a few
        # columns touch only those.
        self._update_snap_summary = self.session.prepare("""
            UPDATE conversation_snapshots
            SET summary_version = ?, last_summary_msg_id = ?, updated_at = ?
            WHERE conversation_id = ?
        """)
        self._update_snap_state_cas = self.session.prepare("""
            UPDATE conversation_snapshots
            SET state = ?, snapshot_version = ?, updated_at = ?
            WHERE conversation_id = ?
            IF snapshot_version = ?
        """)

        # ─── Recent Messages DML ─────────────────────────────────────────────
        self._get_recent = self.session.prepare("""
            SELECT message_id, role, content, created_at
            FROM conversation_recent_messages
            WHERE conversation_id = ?
            LIMIT ?
        """)
        self._append_recent = self.session.prepare("""
            INSERT INTO conversation_recent_messages (
                conversation_id, created_at, message_id, role, content
            ) VALUES (?, ?, ?, ?, ?)
        """)
        self._delete_recent = self.session.prepare("""
            DELETE FROM conversation_recent_messages
            WHERE conversation_id = ? AND created_at = ? AND message_id = ?
        """)

        # ─── User Facts DML ──────────────────────────────────────────────────
        self._get_facts = self.session.prepare("""
            SELECT user_id, category, fact_id, conversation_id,
                   statement, importance, fact_version, embedding_version,
                   created_at, updated_at, status, superseded_by, valid_to, last_confirmed, last_used
            FROM user_facts
            WHERE user_id = ? AND category = ?
        """)
        self._upsert_fact = self.session.prepare("""
            INSERT INTO user_facts (
                user_id, category, fact_id, conversation_id,
                statement, importance, fact_version, embedding_version,
                created_at, updated_at, status, last_confirmed
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'ACTIVE', ?)
        """)
        self._retire_fact = self.session.prepare("""
            UPDATE user_facts SET status = 'SUPERSEDED', superseded_by = ?, valid_to = ?, updated_at = ?
            WHERE user_id = ? AND category = ? AND fact_id = ?
        """)
        self._touch_fact = self.session.prepare("""
            UPDATE user_facts SET last_confirmed = ?, conversation_id = ?
            WHERE user_id = ? AND category = ? AND fact_id = ?
        """)
        self._mark_fact_used = self.session.prepare("""
            UPDATE user_facts SET last_used = ?
            WHERE user_id = ? AND category = ? AND fact_id = ?
        """)
        self._delete_fact = self.session.prepare("""
            DELETE FROM user_facts
            WHERE user_id = ? AND category = ? AND fact_id = ?
        """)

        # ─── Outbox DML ──────────────────────────────────────────────────────
        self._get_outbox_pending = self.session.prepare("""
            SELECT job_id, status, topic, conversation_id, payload,
                   attempt_count, last_error, created_at, claimed_at
            FROM outbox_jobs
            WHERE status = 'PENDING'
            LIMIT ?
        """)
        self._get_outbox_job = self.session.prepare("""
            SELECT job_id, status, topic, conversation_id, payload,
                   attempt_count, last_error, created_at, claimed_at
            FROM outbox_jobs
            WHERE status = ? AND created_at = ? AND job_id = ?
        """)
        self._insert_outbox = self.session.prepare("""
            INSERT INTO outbox_jobs (
                status, created_at, job_id, topic, conversation_id,
                payload, attempt_count, last_error, claimed_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """)
        self._insert_outbox_lwt = self.session.prepare("""
            INSERT INTO outbox_jobs (
                status, created_at, job_id, topic, conversation_id,
                payload, attempt_count, last_error, claimed_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            IF NOT EXISTS
        """)
        self._delete_outbox = self.session.prepare("""
            DELETE FROM outbox_jobs
            WHERE status = ? AND created_at = ? AND job_id = ?
        """)
        self._delete_outbox_lwt = self.session.prepare("""
            DELETE FROM outbox_jobs
            WHERE status = ? AND created_at = ? AND job_id = ?
            IF EXISTS
        """)

        # ─── Retry DML ───────────────────────────────────────────────────────
        self._get_retry_pending = self.session.prepare("""
            SELECT status, next_retry, job_id, job_type, payload,
                   retry_count, max_retry, last_error, created_at
            FROM retry_jobs
            WHERE status = 'PENDING' AND next_retry < ?
            LIMIT ?
        """)
        self._insert_retry = self.session.prepare("""
            INSERT INTO retry_jobs (
                status, next_retry, job_id, job_type, payload,
                retry_count, max_retry, last_error, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """)
        self._insert_retry_lwt = self.session.prepare("""
            INSERT INTO retry_jobs (
                status, next_retry, job_id, job_type, payload,
                retry_count, max_retry, last_error, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            IF NOT EXISTS
        """)
        self._delete_retry_lwt = self.session.prepare("""
            DELETE FROM retry_jobs
            WHERE status = ? AND next_retry = ? AND job_id = ?
            IF EXISTS
        """)

        # ─── Outbox Processing Index DML ─────────────────────────────────────
        self._insert_processing_index = self.session.prepare("""
            INSERT INTO outbox_processing_index (
                claimed_date, claimed_at, job_id
            ) VALUES (?, ?, ?)
        """)
        self._delete_processing_index = self.session.prepare("""
            DELETE FROM outbox_processing_index
            WHERE claimed_date = ? AND claimed_at = ? AND job_id = ?
        """)

    # ─── Snapshot Operations ─────────────────────────────────────────────────

    def get_snapshot(self, conversation_id: str) -> Optional[Dict[str, Any]]:
        """Reads a conversation snapshot by ID."""
        rows = self.session.execute(self._get_snap, (conversation_id,))
        row = rows.one()
        return row._asdict() if row else None

    def upsert_snapshot(self, snapshot: Dict[str, Any]) -> None:
        """Saves a conversation snapshot metadata state."""
        self.session.execute(
            self._upsert_snap,
            (
                snapshot["conversation_id"],
                snapshot["user_id"],
                snapshot["message_count"],
                snapshot["state"],
                snapshot["summary_version"],
                snapshot["fact_version"],
                snapshot["snapshot_version"],
                snapshot.get("last_summary_msg_id"),
                snapshot.get("updated_at") or datetime.now(timezone.utc),
            ),
        )

    def list_anchors(self, conversation_id: str) -> List[Dict[str, Any]]:
        """The ledger, as dicts with keys kind / text / source_message_id / status / created_at / anchor_id."""
        return [
            {
                "anchor_id": r.anchor_id,
                "kind": r.kind,
                "text": r.anchor_text,
                "source_message_id": r.source_message_id,
                "status": r.status,
                "created_at": r.created_at,
            }
            for r in self.session.execute(self._list_anchors, (conversation_id,))
        ]

    def upsert_anchors(self, conversation_id: str, anchors: List[Any]) -> None:
        """Writes ledger entries (kind/text/source/status per Anchor). Idempotent."""
        now = datetime.now(timezone.utc)
        for a in anchors:
            self.session.execute(
                self._upsert_anchor,
                (
                    conversation_id,
                    a.anchor_id,
                    a.kind,
                    a.text,
                    a.source_message_id,
                    a.status,
                    now,
                ),
            )

    def delete_conversation_data(self, conversation_id: str) -> None:
        """Removes the message window, summary, archived summary versions and snapshot of a conversation."""
        for statement in self._purge:
            self.session.execute(statement, (conversation_id,))

    def archive_summary_version(self, row: Dict[str, Any]) -> None:
        """Archives a summary row (idempotent: IF NOT EXISTS, so an archived version is never rewritten)."""
        self.session.execute(
            self._archive_summary_version,
            (
                row["conversation_id"],
                int(row.get("summary_version") or 0),
                row.get("summary_text") or "",
                row.get("through_message_id"),
                row.get("through_created_at"),
                row.get("model_name"),
                row.get("model_version"),
                row.get("llm_provider"),
                row.get("prompt_version"),
                row.get("generated_at"),
            ),
        )

    def list_summary_versions(
        self, conversation_id: str, limit: int = 50
    ) -> List[Dict[str, Any]]:
        """Archived versions, newest first."""
        return [
            r._asdict()
            for r in self.session.execute(
                self._list_summary_versions, (conversation_id, limit)
            )
        ]

    def update_snapshot_summary_fields(
        self,
        conversation_id: str,
        summary_version: int,
        last_summary_msg_id: Optional[str],
    ) -> None:
        """Records the committed summary on the snapshot WITHOUT touching message_count / snapshot_version / state."""
        self.session.execute(
            self._update_snap_summary,
            (
                summary_version,
                last_summary_msg_id,
                datetime.now(timezone.utc),
                conversation_id,
            ),
        )

    def update_snapshot_state_if_current(
        self, conversation_id: str, state: str, new_version: int, expected_version: int
    ) -> bool:
        """Sets `state` only if snapshot_version is still `expected_version`. False = someone else wrote first."""
        result = self.session.execute(
            self._update_snap_state_cas,
            (
                state,
                new_version,
                datetime.now(timezone.utc),
                conversation_id,
                expected_version,
            ),
        )
        return bool(result.was_applied)

    # ─── Summary Operations ──────────────────────────────────────────────────

    def get_summary(self, conversation_id: str) -> Optional[Dict[str, Any]]:
        """Reads a conversation summary by ID."""
        rows = self.session.execute(self._get_summary, (conversation_id,))
        row = rows.one()
        return row._asdict() if row else None

    def upsert_summary(self, summary: Dict[str, Any]) -> None:
        """Saves a versioned summary record."""
        self.session.execute(
            self._upsert_summary,
            (
                summary["conversation_id"],
                summary["summary_text"],
                summary["summary_version"],
                summary["model_name"],
                summary["model_version"],
                summary.get("generated_at") or datetime.now(timezone.utc),
            ),
        )

    def write_summary_if_current(
        self, summary: Dict[str, Any], expected_version: Optional[int]
    ) -> bool:
        """Writes `summary` only if the stored summary is still at `expected_version` (None = no summary
        exists yet). Returns whether it was applied; False means another writer got there first.
        """
        generated_at = summary.get("generated_at") or datetime.now(timezone.utc)
        if expected_version is None:
            result = self.session.execute(
                self._insert_summary_cas,
                (
                    summary["conversation_id"],
                    summary["summary_text"],
                    summary["summary_version"],
                    summary["model_name"],
                    summary["model_version"],
                    generated_at,
                    summary.get("through_message_id"),
                    summary.get("through_created_at"),
                    summary.get("prompt_version"),
                    summary.get("llm_provider"),
                ),
            )
        else:
            result = self.session.execute(
                self._update_summary_cas,
                (
                    summary["summary_text"],
                    summary["summary_version"],
                    summary["model_name"],
                    summary["model_version"],
                    generated_at,
                    summary.get("through_message_id"),
                    summary.get("through_created_at"),
                    summary.get("prompt_version"),
                    summary.get("llm_provider"),
                    summary["conversation_id"],
                    expected_version,
                ),
            )
        return bool(result.was_applied)

    # ─── Recent Messages Operations ──────────────────────────────────────────

    def get_recent_messages(
        self, conversation_id: str, limit: int = 20
    ) -> List[Dict[str, Any]]:
        """Reads the sliding message window from Cassandra, sorted DESC (most recent first)."""
        rows = self.session.execute(self._get_recent, (conversation_id, limit))
        return [row._asdict() for row in rows]

    def append_recent_message(
        self, conversation_id: str, message: Dict[str, Any]
    ) -> None:
        """Appends a new message to the durable recent message window in Cassandra."""
        self.session.execute(
            self._append_recent,
            (
                conversation_id,
                message.get("created_at") or datetime.now(timezone.utc),
                message["message_id"],
                message["role"],
                message["content"],
            ),
        )

    def delete_recent_message_row(
        self, conversation_id: str, created_at: datetime, message_id: str
    ) -> None:
        """Removes a specific message row (used in sliding window pruning sweeps)."""
        self.session.execute(
            self._delete_recent, (conversation_id, created_at, message_id)
        )

    # ─── User Facts Operations ───────────────────────────────────────────────

    def get_facts(
        self, user_id: str, category: str, include_inactive: bool = False
    ) -> List[Dict[str, Any]]:
        """Reads all facts under a user's category partition."""
        rows = self.session.execute(self._get_facts, (user_id, category))
        facts = [row._asdict() for row in rows]
        if include_inactive:
            return facts
        return [
            f for f in facts if (f.get("status") or "ACTIVE") == "ACTIVE"
        ]  # NULL = rows from before Migration8

    def retire_fact(
        self,
        user_id: str,
        category: str,
        fact_id: uuid.UUID,
        superseded_by: Optional[uuid.UUID],
    ) -> None:
        """Marks a fact SUPERSEDED (kept as history, never returned as current memory)."""
        now = datetime.now(timezone.utc)
        self.session.execute(
            self._retire_fact, (superseded_by, now, now, user_id, category, fact_id)
        )

    def touch_fact_confirmed(
        self,
        user_id: str,
        category: str,
        fact_id: uuid.UUID,
        conversation_id: Optional[str] = None,
    ) -> None:
        """The user said this again (in `conversation_id`): recency counts from here, and the fact's source becomes that
        conversation, so deleting the conversation it was first learned in does not take a fact the
        user has since restated.
        """
        if conversation_id is None:
            existing = self.get_fact(user_id, category, fact_id) or {}
            conversation_id = existing.get("conversation_id")
        self.session.execute(
            self._touch_fact,
            (datetime.now(timezone.utc), conversation_id, user_id, category, fact_id),
        )

    def mark_fact_used(self, user_id: str, category: str, fact_id: uuid.UUID) -> None:
        """The fact was injected into an answer."""
        self.session.execute(
            self._mark_fact_used,
            (datetime.now(timezone.utc), user_id, category, fact_id),
        )

    def upsert_fact(self, fact: Dict[str, Any]) -> None:
        """Saves a structured long-term fact."""
        self.session.execute(
            self._upsert_fact,
            (
                fact["user_id"],
                fact["category"],
                fact["fact_id"],
                fact.get("conversation_id"),
                fact["statement"],
                fact["importance"],
                fact["fact_version"],
                fact["embedding_version"],
                fact.get("created_at") or datetime.now(timezone.utc),
                fact.get("updated_at") or datetime.now(timezone.utc),
                fact.get("last_confirmed")
                or fact.get("created_at")
                or datetime.now(timezone.utc),
            ),
        )

    def delete_fact(self, user_id: str, category: str, fact_id: uuid.UUID) -> None:
        """Removes a specific user fact."""
        self.session.execute(self._delete_fact, (user_id, category, fact_id))

    def get_fact(
        self, user_id: str, category: str, fact_id: uuid.UUID
    ) -> Optional[Dict[str, Any]]:
        """One fact, looked up inside the user's own partition (so it can never return
        another user's fact)."""
        row = self.session.execute(self._get_fact, (user_id, category, fact_id)).one()
        return row._asdict() if row else None

    # ─── User memory controls ───────────────────────────────────────────────

    def get_memory_enabled(self, user_id: str) -> Optional[bool]:
        """None when the user never changed the setting."""
        row = self.session.execute(self._get_memory_settings, (user_id,)).one()
        return None if row is None else row.memory_enabled

    def set_memory_enabled(self, user_id: str, enabled: bool) -> None:
        self.session.execute(
            self._set_memory_settings, (user_id, enabled, datetime.now(timezone.utc))
        )

    def add_fact_tombstone(self, user_id: str, statement_hash: str) -> None:
        self.session.execute(
            self._add_tombstone, (user_id, statement_hash, datetime.now(timezone.utc))
        )

    def delete_user_memory_controls(self, user_id: str) -> None:
        """user.deleted: the user's memory on/off row and every tombstone of a deleted wording."""
        self.session.execute(
            "DELETE FROM user_memory_settings WHERE user_id = %s", (user_id,)
        )
        self.session.execute(
            "DELETE FROM user_fact_tombstones WHERE user_id = %s", (user_id,)
        )

    def get_fact_tombstones(self, user_id: str) -> set:
        return {
            row.statement_hash
            for row in self.session.execute(self._get_tombstones, (user_id,))
        }

    # ─── Outbox Operations ───────────────────────────────────────────────────

    def get_pending_outbox_jobs(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Queries up to LIMIT outbox jobs in PENDING state."""
        rows = self.session.execute(self._get_outbox_pending, (limit,))
        return [row._asdict() for row in rows]

    def get_outbox_job(
        self, status: str, created_at: datetime, job_id: uuid.UUID
    ) -> Optional[Dict[str, Any]]:
        """Fetches a specific outbox job."""
        rows = self.session.execute(self._get_outbox_job, (status, created_at, job_id))
        row = rows.one()
        return row._asdict() if row else None

    def insert_outbox_job(self, job: Dict[str, Any]) -> None:
        """Creates an outbox job row using LWT to ensure Paxos timestamp consistency."""
        self.session.execute(
            self._insert_outbox_lwt,
            (
                job.get("status") or "PENDING",
                job.get("created_at") or datetime.now(timezone.utc),
                job["job_id"],
                job["topic"],
                job["conversation_id"],
                job["payload"],
                job.get("attempt_count") or 0,
                job.get("last_error"),
                job.get("claimed_at"),
            ),
        )

    def delete_outbox_job(
        self, status: str, created_at: datetime, job_id: uuid.UUID
    ) -> None:
        """Removes a processed outbox job."""
        self.session.execute(self._delete_outbox, (status, created_at, job_id))

    def claim_outbox_job(self, job: Dict[str, Any]) -> bool:
        """
        Transitions job status PENDING -> PROCESSING atomically using Cassandra LWT.
        Since status is the partition key, we must delete the PENDING row and
        insert the PROCESSING row in a single transaction if the delete is applied.
        """
        job_id = job["job_id"]
        created_at = job["created_at"]
        now = datetime.now(timezone.utc)
        today = now.strftime("%Y-%m-%d")

        # 1. Attempt to atomically delete the PENDING row using LWT
        result = self.session.execute(
            self._delete_outbox_lwt, ("PENDING", created_at, job_id)
        )
        applied = result.one().applied

        if not applied:
            # Another worker claimed it first
            return False

        # 2. If deleted successfully, write the PROCESSING row and index it for clean reaping
        batch = BatchStatement(batch_type=BatchType.LOGGED)
        batch.add(
            self._insert_outbox,
            (
                "PROCESSING",
                created_at,
                job_id,
                job["topic"],
                job["conversation_id"],
                job["payload"],
                job["attempt_count"],
                job.get("last_error"),
                now,
            ),
        )
        batch.add(self._insert_processing_index, (today, now, job_id))
        self.session.execute(batch)
        return True

    def fail_outbox_job(self, job: Dict[str, Any], last_error: str) -> None:
        """
        Records failure details for a job. Since status remains PROCESSING,
        we execute a direct INSERT (upsert) to overwrite and update the attempt_count and error fields.
        This avoids the delete-then-insert tombstone timestamp ordering issue.
        """
        created_at = job["created_at"]
        job_id = job["job_id"]
        claimed_at = job.get("claimed_at") or datetime.now(timezone.utc)

        self.session.execute(
            self._insert_outbox,
            (
                "PROCESSING",
                created_at,
                job_id,
                job["topic"],
                job["conversation_id"],
                job["payload"],
                job["attempt_count"] + 1,
                last_error,
                claimed_at,
            ),
        )

    # ─── Retry Operations ────────────────────────────────────────────────────

    def get_pending_retry_jobs(
        self, next_retry_before: datetime, limit: int = 50
    ) -> List[Dict[str, Any]]:
        """Queries retry jobs that are scheduled for execution."""
        rows = self.session.execute(self._get_retry_pending, (next_retry_before, limit))
        return [row._asdict() for row in rows]

    def insert_retry_job(self, job: Dict[str, Any]) -> None:
        """Saves a retry job schedule using LWT to ensure Paxos timestamp consistency."""
        self.session.execute(
            self._insert_retry_lwt,
            (
                job.get("status") or "PENDING",
                job["next_retry"],
                job["job_id"],
                job["job_type"],
                job["payload"],
                job.get("retry_count") or 0,
                job["max_retry"],
                job.get("last_error"),
                job.get("created_at") or datetime.now(timezone.utc),
            ),
        )

    def claim_retry_job(self, job: Dict[str, Any]) -> bool:
        """
        Atomic transition of retry job PENDING -> PROCESSING.
        Deletes the PENDING row using LWT and inserts the PROCESSING row if applied.
        """
        job_id = job["job_id"]
        next_retry = job["next_retry"]
        now = datetime.now(timezone.utc)

        result = self.session.execute(
            self._delete_retry_lwt, ("PENDING", next_retry, job_id)
        )
        applied = result.one().applied

        if not applied:
            return False

        # Write the processing row
        self.session.execute(
            self._insert_retry,
            (
                "PROCESSING",
                next_retry,
                job_id,
                job["job_type"],
                job["payload"],
                job["retry_count"],
                job["max_retry"],
                job.get("last_error"),
                job.get("created_at") or now,
            ),
        )
        return True

    def delete_retry_job(
        self, status: str, next_retry: datetime, job_id: uuid.UUID
    ) -> None:
        """Removes a retry job completely (called when complete or moved to DLQ)."""
        self.session.execute(self._delete_retry_lwt, (status, next_retry, job_id))
