"""
app/workers/summary_worker.py

Summary generation background worker.
Polls summary requests from Kafka, generates new summaries, and transitions states.
"""

import asyncio
import json
import logging
import uuid
from datetime import datetime, timezone

from aiokafka import AIOKafkaConsumer

from app.core.config import settings
from app.core.logging import clear_log_context, set_log_context
from app.models.memory import MemoryState
from app.repositories.cassandra_repository import CassandraRepository
from app.services.memory_service import MemoryService
from app.services.summary_service import SummaryService
from app.services.usage_metering import metered_job

logger = logging.getLogger("memory_service.workers.summary_worker")


class SummaryWorker:
    """
    Background worker that consumes memory.summary.request events, updates the
    conversation summary via LLM gRPC pool, and schedules fact extraction.
    """

    def __init__(
        self,
        cassandra_session,
        memory_service: MemoryService,
        summary_service: SummaryService,
        bootstrap_servers: str = settings.KAFKA_BOOTSTRAP_SERVERS,
        group_id: str = "summary-worker-group",
    ):
        self.session = cassandra_session
        self.memory_service = memory_service
        self.summary_service = summary_service
        self.cassandra_repo = CassandraRepository(self.session)
        self.bootstrap_servers = bootstrap_servers
        self.group_id = group_id
        self._consumer = None
        self.is_running = False
        self._task = None

    async def start(self) -> None:
        """Starts the SummaryWorker consumer loop."""
        logger.info(f"Starting SummaryWorker on topic {settings.KAFKA_SUMMARY_TOPIC}")
        try:
            self._consumer = AIOKafkaConsumer(
                settings.KAFKA_SUMMARY_TOPIC,
                bootstrap_servers=self.bootstrap_servers,
                group_id=self.group_id,
                enable_auto_commit=False,
                session_timeout_ms=settings.KAFKA_SESSION_TIMEOUT_MS,
                max_poll_interval_ms=settings.KAFKA_MAX_POLL_INTERVAL_MS,
            )
            await self._consumer.start()
            self.is_running = True
            self._task = asyncio.create_task(self._loop())
            logger.info("SummaryWorker started successfully.")
        except Exception as e:
            logger.critical(f"Failed to start SummaryWorker: {e}")
            raise e

    async def _loop(self) -> None:
        """Primary message loop."""
        while self.is_running:
            try:
                msg_batch = await self._consumer.getmany(timeout_ms=1000)
                if not msg_batch:
                    continue

                for tp, messages in msg_batch.items():
                    for msg in messages:
                        payload = None
                        conversation_id = "unknown"
                        try:
                            payload = json.loads(msg.value.decode("utf-8"))
                            conversation_id = payload["conversation_id"]
                            user_id = payload.get("user_id", "unknown_user")
                            version = payload.get("version", 0)
                            trace_id = payload.get("trace_id") or str(uuid.uuid4())

                            set_log_context(
                                trace_id=trace_id,
                                conversation_id=conversation_id,
                                summary_version=version,
                            )

                            logger.info(
                                f"Processing summary request for conversation: {conversation_id}"
                            )
                            # One metered job per request: a bounded (branch) summary, a compaction
                            # (pressure / idle / stale read) or a plain summary.
                            feature = (
                                "memory.branch_summary"
                                if payload.get("upto_message_id")
                                else (
                                    "memory.compaction"
                                    if payload.get("reason")
                                    in ("pressure", "idle", "stale_read")
                                    else "memory.summary"
                                )
                            )
                            job_key = (
                                f"{feature}:{tp.topic}:{tp.partition}:{msg.offset}"
                            )

                            async with metered_job(
                                feature,
                                job_key,
                                user_id,
                                conversation_id,
                                payload.get("request_message_id"),
                            ):
                                # 1. Transition snapshot to SUMMARIZING
                                await self.memory_service.transition_state(
                                    conversation_id, MemoryState.SUMMARIZING
                                )

                                # 2. Call SummaryService to execute Incremental Summarization
                                # A branch request bounds the summary at the branch message (payload.upto_message_id).
                                bounds = (
                                    {"upto_message_id": payload["upto_message_id"]}
                                    if payload.get("upto_message_id")
                                    else {}
                                )
                                updated_snap = await self.summary_service.process_incremental_summary(
                                    conversation_id, **bounds
                                )

                                # 3. Transition snapshot to FACT_PENDING
                                await self.memory_service.transition_state(
                                    conversation_id, MemoryState.FACT_PENDING
                                )

                                # 4. Schedule outbox job for Fact Worker
                                outbox_job = {
                                    "status": "PENDING",
                                    "created_at": datetime.now(timezone.utc),
                                    "job_id": uuid.uuid4(),
                                    "topic": settings.KAFKA_FACT_TOPIC,
                                    "conversation_id": conversation_id,
                                    "payload": json.dumps(
                                        {
                                            "conversation_id": conversation_id,
                                            "user_id": user_id,
                                            "version": updated_snap.get(
                                                "summary_version"
                                            )
                                            or version,
                                            # the exact messages this summary job consumed (capped; newest kept)
                                            "message_ids": list(
                                                updated_snap.get("consumed_message_ids")
                                                or []
                                            )[-120:],
                                            **(
                                                {
                                                    "request_message_id": payload[
                                                        "request_message_id"
                                                    ]
                                                }
                                                if payload.get("request_message_id")
                                                else {}
                                            ),
                                        }
                                    ),
                                    "attempt_count": 0,
                                }
                                self.cassandra_repo.insert_outbox_job(outbox_job)
                                from app.clients.groq_budget import (
                                    MEMORY_JOBS_SUCCEEDED,
                                )

                                MEMORY_JOBS_SUCCEEDED.labels(type="summary").inc()

                        except Exception as e:
                            if getattr(e, "wait_s", None) is None:
                                logger.error(
                                    f"Error in SummaryWorker processing job: {e}"
                                )
                            if payload and conversation_id != "unknown":
                                # Handle retry/DLQ scheduling
                                await self.memory_service.handle_failure(
                                    conversation_id=conversation_id,
                                    failed_state=MemoryState.SUMMARIZING,
                                    job_type="summary",
                                    payload=payload,
                                    error_msg=str(e),
                                    attempt_count=payload.get("attempt_count", 0),
                                    **(
                                        {"defer_seconds": e.wait_s}
                                        if getattr(e, "wait_s", None) is not None
                                        else {}
                                    ),
                                )
                        finally:
                            clear_log_context()

                    # Commit partition batch offsets
                    await self._consumer.commit()

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"SummaryWorker polling loop error: {e}")
                await asyncio.sleep(2.0)

    async def stop(self) -> None:
        """Gracefully stops the worker connection and loops."""
        logger.info("Initiating graceful shutdown for SummaryWorker...")
        self.is_running = False
        if self._task:
            try:
                # Wait up to 10 seconds for the active message batch to finish processing
                await asyncio.wait_for(asyncio.shield(self._task), timeout=10.0)
                logger.info("SummaryWorker loop exited cleanly.")
            except asyncio.TimeoutError:
                logger.warning(
                    "Graceful shutdown timed out. Forcefully cancelling SummaryWorker loop."
                )
                self._task.cancel()
                try:
                    await self._task
                except asyncio.CancelledError:
                    pass
            except asyncio.CancelledError:
                pass
            self._task = None

        if self._consumer:
            await self._consumer.stop()
            self._consumer = None
            logger.info("SummaryWorker consumer stopped.")
