"""A remote (token-billed) embedding model: metering, model / dimension guards, the Milvus collection,
per-model thresholds and the re-embed job. No network: the gRPC stub and Milvus are doubles.
"""

import asyncio
import json
import uuid
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.clients.embedding_client import EmbeddingMismatchError, GRPCEmbeddingClient
from app.core.config import SystemSettings, settings
from app.proto import embedding_pb2
from app.repositories.milvus_repository import MilvusRepository
from app.scripts import reembed
from app.services import memory_policy, usage_metering
from app.services.usage_metering import metered_job

MODEL = "text-embedding-3-small"
USER = "0b8f3c1a-2d4e-4f6a-8b9c-1d2e3f4a5b6c"


class Sink:
    def __init__(self):
        self.jobs = []

    def insert_outbox_job(self, job):
        self.jobs.append(job)

    @property
    def events(self):
        return [json.loads(j["payload"]) for j in self.jobs]


@pytest.fixture
def sink(monkeypatch):
    s = Sink()
    monkeypatch.setattr(usage_metering, "_sink", s)
    return s


@pytest.fixture
def remote(monkeypatch):
    monkeypatch.setattr(settings, "EMBEDDING_MODEL_NAME", MODEL)
    monkeypatch.setattr(settings, "VECTOR_DIMENSION", 4)


def client_answering(*replies):
    client = GRPCEmbeddingClient("localhost:1", 1)
    client.pool.get_channel = AsyncMock()
    stub = MagicMock()
    stub.GenerateEmbedding = AsyncMock(side_effect=list(replies))
    patcher = patch(
        "app.clients.embedding_client.embedding_pb2_grpc.EmbeddingServiceStub",
        return_value=stub,
    )
    patcher.start()
    return client


@pytest.fixture(autouse=True)
def stop_patches():
    yield
    patch.stopall()


def reply(tokens=None, model=MODEL, dimension=4):
    r = embedding_pb2.EmbeddingResponse(
        model=model, dimension=dimension, embedding=[0.5] * dimension
    )
    if tokens is not None:
        r.total_tokens = tokens
    return r


@pytest.mark.asyncio
async def test_one_job_publishes_one_event_with_its_embedding_tokens(sink, remote):
    client = client_answering(reply(7), reply(5))
    async with metered_job("memory.facts", "job-1", USER, "conv-1"):
        await client.generate_embedding("a")
        await client.generate_embedding("b")
    assert len(sink.events) == 1
    event = sink.events[0]
    assert (event["user_id"], event["feature"], event["producer"]) == (
        USER,
        "memory.facts",
        "memory-service",
    )
    assert event["calls"] == [
        {
            "provider": "openai",
            "model": MODEL,
            "purpose": "memory.facts",
            "input_tokens": tokens,
            "cached_input_tokens": 0,
            "output_tokens": 0,
            "usage_estimated": False,
        }
        for tokens in (7, 5)
    ]
    assert sink.jobs[0]["conversation_id"] == USER  # the Kafka key


@pytest.mark.asyncio
@pytest.mark.parametrize("tokens", [None, 0])
async def test_local_models_and_cache_hits_publish_nothing(sink, tokens):
    client = client_answering(
        reply(tokens, settings.EMBEDDING_MODEL_NAME, settings.VECTOR_DIMENSION)
    )
    async with metered_job("memory.facts", "job-2", USER):
        await client.generate_embedding("a")
    assert sink.jobs == []


@pytest.mark.asyncio
async def test_a_local_answer_is_not_checked_so_local_setups_behave_as_before(remote):
    client = client_answering(reply(None, "anything", 7))
    assert len(await client.generate_embedding("a")) == 7


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer", [reply(3, "another-model"), reply(3, MODEL, 8)], ids=["model", "size"]
)
async def test_model_or_dimension_mismatch_is_refused_after_metering(
    sink, remote, answer
):
    client = client_answering(answer)
    with pytest.raises(EmbeddingMismatchError):
        async with metered_job("memory.facts", "job-3", USER):
            await client.generate_embedding("a")
    assert len(sink.events) == 1  # it was paid for


@pytest.mark.asyncio
async def test_a_context_lookup_publishes_off_the_request_path(sink, remote):
    from app.proto import memory_pb2
    from app.proto.memory_handlers import MemoryContextHandler

    builder = MagicMock()
    builder.retrieval_service.get_or_hydrate_recent_messages = AsyncMock(
        return_value=[]
    )
    builder.build_context = AsyncMock(return_value={})
    context = MagicMock()
    context.invocation_metadata.return_value = []
    handler = MemoryContextHandler(builder, client_answering(reply(9)))

    await handler.GetMemoryContext(
        memory_pb2.GetMemoryContextRequest(
            user_id=USER, conversation_id="c", query="what do I like"
        ),
        context,
    )
    await asyncio.gather(*usage_metering._background)

    (event,) = sink.events
    assert event["feature"] == "memory.lookup" and event["user_id"] == USER
    assert event["calls"][0]["input_tokens"] == 9


# ─── Milvus ───────────────────────────────────────────────────────────────


def collection_of(dim):
    field = MagicMock(params={"dim": dim})
    field.name = "vector"
    collection = MagicMock()
    collection.schema.fields = [field]
    return collection


@pytest.fixture
def milvus():
    module = "app.repositories.milvus_repository"
    with (
        patch(f"{module}.utility") as utility,
        patch(f"{module}.Collection") as collection,
    ):
        utility.has_collection.return_value = True
        yield utility, collection


def test_an_existing_collection_of_another_dimension_stops_startup_untouched(
    milvus, monkeypatch
):
    utility, factory = milvus
    old = factory.return_value = collection_of(384)
    monkeypatch.setattr(settings, "VECTOR_DIMENSION", 768)
    with pytest.raises(RuntimeError, match="384-dimensional.*VECTOR_DIMENSION=768"):
        MilvusRepository()
    old.drop.assert_not_called()
    utility.drop_collection.assert_not_called()
    old.load.assert_not_called()


def test_the_collection_name_is_configurable(milvus, monkeypatch):
    utility, factory = milvus
    factory.return_value = collection_of(settings.VECTOR_DIMENSION)
    monkeypatch.setattr(settings, "MILVUS_COLLECTION_NAME", "facts_768")
    assert MilvusRepository().collection_name == "facts_768"
    factory.assert_called_once_with("facts_768")


# ─── thresholds ───────────────────────────────────────────────────────────


def test_thresholds_are_unchanged_by_default():
    assert memory_policy.candidate_min_similarity() == 0.6
    assert memory_policy.same_memory_threshold("personal") == 0.88
    assert memory_policy.similarity("retrieval_min", 0.3) == 0.3


def test_thresholds_can_be_set_for_one_embedding_model_only(monkeypatch):
    overrides = {MODEL: {"candidate_min": 0.11, "goals": 0.22}}
    monkeypatch.setattr(settings, "EMBEDDING_SIMILARITY_OVERRIDES", overrides)
    monkeypatch.setattr(settings, "EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2")
    assert memory_policy.candidate_min_similarity() == 0.6
    monkeypatch.setattr(settings, "EMBEDDING_MODEL_NAME", MODEL)
    assert memory_policy.candidate_min_similarity() == 0.11
    assert memory_policy.threshold_for("goals", "likes tea") == 0.22


def test_a_misspelt_threshold_key_is_refused():
    with pytest.raises(ValueError, match="unknown keys"):
        SystemSettings(
            _env_file=None,
            EMBEDDING_SIMILARITY_OVERRIDES={MODEL: {"retrieval": 0.2}},
        )


# ─── re-embed ─────────────────────────────────────────────────────────────


def fact(n, status=None):
    return {
        "user_id": USER,
        "category": "goals",
        "fact_id": uuid.UUID(int=n),
        "conversation_id": "c",
        "statement": f"fact {n}",
        "importance": 0.7,
        "fact_version": 1,
        "created_at": datetime(2026, 1, 1, tzinfo=timezone.utc),
        "status": status,
    }


class Target:
    """The new collection: query() by fact_id and the repository insert."""

    def __init__(self):
        self.rows = {}

    def query(self, expr, **kw):
        ids = json.loads(expr.split(" in ", 1)[1])
        return [self.rows[i] for i in ids if i in self.rows]

    def insert_facts(self, records):
        self.rows.update({r["fact_id"]: r for r in records})


FACTS = [fact(1), fact(2, "ACTIVE"), fact(3, "SUPERSEDED"), fact(4)]


@pytest.mark.asyncio
async def test_dry_run_embeds_and_writes_nothing():
    client = AsyncMock()
    stats = await reembed.reembed(FACTS, None, None, client, dry_run=True)
    assert (stats["active"], stats["to_embed"], stats["written"]) == (3, 3, 0)
    client.generate_embedding.assert_not_called()


@pytest.mark.asyncio
async def test_a_failed_run_resumes_without_duplicates(monkeypatch):
    monkeypatch.setattr(reembed, "BATCH", 1)
    monkeypatch.setattr(reembed, "ATTEMPTS", 1)
    target, client = Target(), AsyncMock()
    client.generate_embedding.side_effect = [[0.1], RuntimeError("down")]
    with pytest.raises(RuntimeError):
        await reembed.reembed(FACTS, target, target, client, dry_run=False)
    client.generate_embedding.side_effect = [[0.2], [0.4]]
    stats = await reembed.reembed(FACTS, target, target, client, dry_run=False)
    assert (stats["already_there"], stats["written"]) == (1, 2)
    assert sorted(target.rows) == [str(uuid.UUID(int=n)) for n in (1, 2, 4)]


@pytest.mark.asyncio
async def test_pointing_the_job_at_the_old_collection_is_refused():
    target = Target()
    target.rows[str(uuid.UUID(int=1))] = {
        "fact_id": str(uuid.UUID(int=1)),
        "embedding_ver": "something-old",
    }
    with pytest.raises(EmbeddingMismatchError, match="NEW collection"):
        await reembed.reembed(FACTS, target, target, AsyncMock(), dry_run=False)
