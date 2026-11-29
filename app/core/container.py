"""
app/core/container.py

Dependency Injection Container for the Memory Service.
Centralizes resource allocation, singleton provider registration, and service wiring.
"""

import asyncio
import logging
from typing import Optional

from app.clients.embedding_client import (
    EmbeddingClient,
    GRPCEmbeddingClient,
    MockEmbeddingClient,
)
from app.clients.graph_client import GraphClient
from app.core.config import settings
from app.db.cassandra import get_session
from app.db.redis import get_redis_client
from app.events.dispatcher import EventDispatcher
from app.events.kafka_producer import KafkaProducer
from app.factories.llm_factory import LLMFactory
from app.managers.llm_manager import LLMManager
from app.proto.server import GRPCServer
from app.repositories.cassandra_repository import CassandraRepository
from app.repositories.memory_repository import MemoryRepository
from app.repositories.milvus_repository import MilvusRepository
from app.repositories.processed_event_repository import ProcessedEventRepository
from app.repositories.redis_repository import RedisRepository
from app.services.compaction_scheduler import CompactionScheduler
from app.services.context_builder import ContextBuilder
from app.services.history_search import HistorySearch
from app.services.llm_service import LLMService
from app.services.long_memory_service import LongMemoryService
from app.services.memory_controls import MemoryControls
from app.services.memory_service import MemoryService
from app.services.ranking_service import RankingService
from app.services.retrieval_service import RetrievalService
from app.services.snapshot_service import SnapshotService
from app.services.summary_service import SummaryService
from app.services.user_memory_service import UserMemoryService
from app.workers.branch_summary_worker import BranchSummaryWorker
from app.workers.conversation_delete_worker import ConversationDeleteWorker
from app.workers.embedding_worker import EmbeddingWorker
from app.workers.fact_worker import FactWorker
from app.workers.idle_compaction_worker import IdleCompactionWorker
from app.workers.memory_update_worker import MemoryUpdateWorker
from app.workers.outbox_worker import OutboxDaemonWorker
from app.workers.summary_worker import SummaryWorker

logger = logging.getLogger("memory_service.core.container")


class Container:
    """
    IOC Container managing resources and dependency wiring for services,
    repositories, and clients.
    """

    def __init__(self):
        # Database Sessions & Clients
        self.cassandra_session = None
        self.redis_client = None
        self.milvus_repo = None
        self.graph_client: Optional[GraphClient] = None
        self.embedding_client: Optional[EmbeddingClient] = None
        self.llm_manager: Optional[LLMManager] = None

        # Repositories
        self.cassandra_repo: Optional[CassandraRepository] = None
        self.redis_repo: Optional[RedisRepository] = None
        self.processed_event_repo: Optional[ProcessedEventRepository] = None
        self.memory_repo: Optional[MemoryRepository] = None

        # Services
        self.snapshot_service: Optional[SnapshotService] = None
        self.memory_service: Optional[MemoryService] = None
        self.summary_service: Optional[SummaryService] = None
        self.long_memory_service: Optional[LongMemoryService] = None
        self.ranking_service: Optional[RankingService] = None
        self.retrieval_service: Optional[RetrievalService] = None
        self.memory_controls: Optional[MemoryControls] = None
        self.user_memory_service: Optional[UserMemoryService] = None
        self.context_builder: Optional[ContextBuilder] = None
        self.llm_service: Optional[LLMService] = None
        self.grpc_server: Optional[GRPCServer] = None

        # Ingestion pipeline (memory.update.requested -> EventDispatcher ->
        # summary/fact/embedding worker chain)
        self.kafka_producer: Optional[KafkaProducer] = None
        self.event_dispatcher: Optional[EventDispatcher] = None
        self.memory_update_worker: Optional[MemoryUpdateWorker] = None
        self.outbox_worker: Optional[OutboxDaemonWorker] = None
        self.summary_worker: Optional[SummaryWorker] = None
        self.branch_summary_worker: Optional[BranchSummaryWorker] = None
        self.idle_compaction_worker: Optional[IdleCompactionWorker] = None
        self.conversation_delete_worker: Optional[ConversationDeleteWorker] = None
        self.fact_worker: Optional[FactWorker] = None
        self.embedding_worker: Optional[EmbeddingWorker] = None

    async def init_resources(self) -> None:
        """
        Bootstraps and wires all providers.
        Assumes initialize_db_sessions() has been executed.
        """
        logger.info("Initializing dependency injection container providers...")

        # 1. Resolve connection clients from session pools
        self.cassandra_session = get_session()
        self.redis_client = get_redis_client()
        self.milvus_repo = MilvusRepository()

        # 2. Build clients
        self.graph_client = GraphClient(base_url=settings.GRAPH_SERVICE_URL)
        await self.graph_client.connect()

        # Pluggable Embedding Client
        client_type = settings.EMBEDDING_CLIENT_TYPE.lower().strip()
        if client_type == "mock":
            self.embedding_client = MockEmbeddingClient(
                dimension=settings.VECTOR_DIMENSION
            )  # must match the Milvus collection
        else:
            self.embedding_client = GRPCEmbeddingClient(
                target=f"{settings.LLM_SERVICE_HOST}:{settings.LLM_SERVICE_PORT}",
                pool_size=settings.GRPC_POOL_SIZE,
            )
        await self.embedding_client.connect()

        # Internal LLM module
        self.llm_provider = LLMFactory.create_provider()
        self.llm_manager = LLMManager(self.llm_provider)

        # 3. Setup Repositories
        self.cassandra_repo = CassandraRepository(self.cassandra_session)
        self.redis_repo = RedisRepository(self.redis_client)
        self.processed_event_repo = ProcessedEventRepository(self.cassandra_session)
        self.memory_repo = MemoryRepository(self.cassandra_repo, self.redis_repo)
        from app.services import usage_metering

        usage_metering.configure(
            self.cassandra_repo
        )  # usage.metered events go through the existing outbox

        # 4. Setup Services
        # llm_service must be constructed before SummaryService, which only
        # stores the reference passed at __init__ time — passing the
        # not-yet-assigned self.llm_service (still None here) silently broke
        # every summarization job with "'NoneType' object has no attribute
        # 'summarize'".
        self.llm_service = LLMService(self.llm_manager)
        self.snapshot_service = SnapshotService(self.cassandra_session, self.redis_repo)
        self.memory_service = MemoryService(self.memory_repo, self.cassandra_repo)
        self.compaction_scheduler = CompactionScheduler(
            self.redis_client, self.cassandra_repo
        )
        self.summary_service = SummaryService(
            self.memory_repo,
            self.cassandra_repo,
            self.llm_service,
            scheduler=self.compaction_scheduler,
        )
        from app.clients.billing_client import billing_client
        from app.services.entitlements_service import EntitlementsService

        self.entitlements = EntitlementsService(billing_client, self.redis_client)
        self.long_memory_service = LongMemoryService(
            self.cassandra_repo,
            self.milvus_repo,
            judge=self.llm_service.judge_fact_relation,
            entitlements=self.entitlements,
        )
        self.ranking_service = RankingService()

        # 5. Setup Retrieval & Context services
        self.memory_controls = MemoryControls(self.cassandra_repo)
        self.retrieval_service = RetrievalService(
            memory_repo=self.memory_repo,
            milvus_repo=self.milvus_repo,
            controls=self.memory_controls,
        )
        self.user_memory_service = UserMemoryService(
            cassandra_repo=self.cassandra_repo,
            milvus_repo=self.milvus_repo,
            embedding_client=self.embedding_client,
            controls=self.memory_controls,
        )
        self.context_builder = ContextBuilder(
            retrieval_service=self.retrieval_service,
            graph_client=self.graph_client,
            scheduler=self.compaction_scheduler,
            history_search=HistorySearch(self.cassandra_repo),
        )

        # Wire combined gRPC server: internal LLM Service (summarization/fact
        # extraction) + Memory Context Service (consumed by llm-service's
        # ContextCollector via GetMemoryContext/GetShortTermMemory)
        self.grpc_server = GRPCServer(
            settings.MEMORY_CONTEXT_GRPC_PORT,
            self.llm_service,
            context_builder=self.context_builder,
            embedding_client=self.embedding_client,
        )
        await self.grpc_server.start()

        # 6. Wire the ingestion pipeline: memory.update.requested -> EventDispatcher
        # (appends messages, advances snapshot state) -> outbox -> summary/fact/embedding
        # worker chain. Without this chain, nothing populates Cassandra/Redis/Milvus
        # from real conversations even though the read-side (ContextBuilder,
        # GetMemoryContext gRPC) is fully wired.
        self.kafka_producer = KafkaProducer(
            bootstrap_servers=settings.KAFKA_BOOTSTRAP_SERVERS
        )
        await self.kafka_producer.start()

        self.event_dispatcher = EventDispatcher(
            processed_event_repo=self.processed_event_repo,
            memory_repo=self.memory_repo,
            snapshot_service=self.snapshot_service,
            summary_threshold=settings.SUMMARY_THRESHOLD,
            scheduler=self.compaction_scheduler,
        )

        self.memory_update_worker = MemoryUpdateWorker(
            dispatcher=self.event_dispatcher, cassandra_repo=self.cassandra_repo
        )
        await self.memory_update_worker.start()

        self.outbox_worker = OutboxDaemonWorker(
            cassandra_session=self.cassandra_session, producer=self.kafka_producer
        )
        asyncio.create_task(self.outbox_worker.start())

        # Re-dispatches the retry_jobs rows (failed jobs AND Groq-busy deferrals) once their
        # next_retry is due. Without it those
        # rows are written and never run.
        from app.events.retry_scheduler import RetryScheduler

        self.retry_scheduler = RetryScheduler(
            self.cassandra_session, self.kafka_producer
        )
        await self.retry_scheduler.start()

        self.summary_worker = SummaryWorker(
            cassandra_session=self.cassandra_session,
            memory_service=self.memory_service,
            summary_service=self.summary_service,
        )
        await self.summary_worker.start()

        self.branch_summary_worker = BranchSummaryWorker(
            memory_repo=self.memory_repo,
            cassandra_repo=self.cassandra_repo,
            scheduler=self.compaction_scheduler,
        )
        await self.branch_summary_worker.start()

        self.idle_compaction_worker = IdleCompactionWorker(
            self.redis_client,
            self.memory_repo,
            self.memory_service,
            self.cassandra_repo,
        )
        await self.idle_compaction_worker.start()

        self.conversation_delete_worker = ConversationDeleteWorker(
            self.memory_repo, self.cassandra_repo, self.milvus_repo, self.redis_client
        )
        await self.conversation_delete_worker.start()

        self.fact_worker = FactWorker(
            cassandra_session=self.cassandra_session,
            memory_service=self.memory_service,
            memory_repo=self.memory_repo,
            llm_service=self.llm_service,
        )
        await self.fact_worker.start()

        self.embedding_worker = EmbeddingWorker(
            cassandra_session=self.cassandra_session,
            memory_service=self.memory_service,
            long_memory_service=self.long_memory_service,
            embedding_client=self.embedding_client,
        )
        await self.embedding_worker.start()

        # entitlements.changed (billing) and user.deleted (auth): drop the cached plan limits;
        # user.deleted also deletes the
        # user's memory data.
        from app.services.user_deletion import UserDeletionService

        self.user_deletion_service = UserDeletionService(
            self.cassandra_repo,
            self.milvus_repo,
            self.redis_client,
            purge_conversation=self.conversation_delete_worker.purge,
        )  # the existing conversation-delete path
        from app.workers.billing_events_worker import BillingEventsWorker

        self.billing_events_worker = BillingEventsWorker(
            entitlements=self.entitlements,
            processed_event_repo=self.processed_event_repo,
            user_deleter=getattr(self, "user_deletion_service", None),
        )
        await self.billing_events_worker.start()

        logger.info("✓ Dependency injection container wired successfully.")

    async def shutdown_resources(self) -> None:
        """Gracefully tears down clients and active connection pools."""
        logger.info("Tearing down container clients...")
        for worker_name in (
            "memory_update_worker",
            "outbox_worker",
            "retry_scheduler",
            "summary_worker",
            "branch_summary_worker",
            "idle_compaction_worker",
            "conversation_delete_worker",
            "fact_worker",
            "embedding_worker",
            "billing_events_worker",
        ):
            worker = getattr(self, worker_name, None)
            if worker:
                try:
                    await worker.stop()
                    logger.info(f"✓ {worker_name} stopped.")
                except Exception as e:
                    logger.error(f"Error stopping {worker_name}: {e}")

        if self.kafka_producer:
            try:
                await self.kafka_producer.stop()
                logger.info("✓ Kafka Producer stopped.")
            except Exception as e:
                logger.error(f"Error stopping Kafka Producer: {e}")

        if self.grpc_server:
            try:
                await self.grpc_server.stop()
                logger.info("✓ internal LLM gRPC server stopped.")
            except Exception as e:
                logger.error(f"Error stopping internal LLM gRPC server: {e}")
        if self.embedding_client:
            try:
                await self.embedding_client.close()
                logger.info("✓ Embedding Client closed.")
            except Exception as e:
                logger.error(f"Error closing embedding client: {e}")

        if self.graph_client:
            try:
                await self.graph_client.close()
                logger.info("✓ Graph Client closed.")
            except Exception as e:
                logger.error(f"Error closing graph client: {e}")
        logger.info("Container teardown finished.")
