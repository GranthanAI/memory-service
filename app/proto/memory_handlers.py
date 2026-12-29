"""
app/proto/memory_handlers.py

gRPC handler serving the Memory Service context API consumed by the LLM
Service's ContextCollector (llm-service/proto/memory.proto). Delegates to the
existing ContextBuilder / RetrievalService — no new business logic, just the
missing transport wired to already-built short/medium/long-term memory tiers.
"""

import logging
import uuid
from datetime import datetime, timezone

import grpc

from app.clients.embedding_client import EmbeddingClient
from app.core.logging import clear_log_context, set_log_context
from app.proto import memory_pb2, memory_pb2_grpc
from app.services.context_builder import ContextBuilder
from app.services.summary_service import message_key
from app.services.usage_metering import metered_job
from app.utils.token_counter import TokenCounter

_COUNTER = TokenCounter()
MESSAGE_OVERHEAD_TOKENS = 4


def build_retrieval_query(current: str, recent_messages: list) -> str:
    """The text to embed for long-term fact retrieval: the current message, plus the previous user message when the
    current one is too short to carry a topic on its own."""
    from app.core.config import settings

    current = (current or "").strip()
    if not settings.RETRIEVAL_INCLUDE_PREVIOUS_TURN or not current:
        return current
    if len(current.split()) >= settings.RETRIEVAL_SHORT_QUERY_WORDS:
        return current
    for m in recent_messages or []:  # newest first
        text = str(m.get("content") or "").strip()
        if m.get("role") == "user" and text and text != current:
            return f"{text[:600]}\n{current}"
    return current


def fit_context_to_budget(result: dict, max_tokens: int) -> int:
    """Applies the caller's token budget to an assembled context and returns the REAL token total.

    `max_tokens` <= 0 means "no budget": nothing is dropped. Otherwise the summary, ancestor
    summaries and facts are kept
    (they are the compact layers) and the verbatim parts give way, least valuable first: retrieved older messages (last
    ranked first), then the oldest recent messages. The newest message is always kept.
    """

    def tokens(text) -> int:
        return _COUNTER.count(str(text or "")) + MESSAGE_OVERHEAD_TOKENS

    def total() -> int:
        return (
            (
                tokens(result.get("current_summary"))
                if result.get("current_summary")
                else 0
            )
            + sum(
                tokens(a.get("summary")) for a in result.get("ancestor_summaries", [])
            )
            + sum(
                tokens(f.get("statement") or f.get("content"))
                for f in result.get("relevant_facts", [])
            )
            + sum(tokens(m.get("content")) for m in result.get("retrieved_history", []))
            + sum(
                tokens(m.get("content")) for m in result.get("short_term_messages", [])
            )
            + sum(
                tokens(a.get("text")) for a in result.get("anchors", [])
            )  # counted, but never dropped
        )

    used = total()
    if max_tokens and max_tokens > 0 and used > max_tokens:
        retrieved = list(result.get("retrieved_history", []))
        while retrieved and used > max_tokens:
            used -= tokens(retrieved.pop().get("content"))
        result["retrieved_history"] = retrieved
        recent = list(result.get("short_term_messages", []))
        while len(recent) > 1 and used > max_tokens:
            used -= tokens(
                recent.pop(0).get("content")
            )  # oldest first; the newest message stays
        result["short_term_messages"] = recent
        used = total()
        result.setdefault("metadata", {})["budget_trimmed"] = True
    return used


logger = logging.getLogger("memory_service.proto.memory_handlers")


def _to_epoch_millis(value) -> int:
    """
    Converts a datetime, ISO string, or numeric epoch timestamp to epoch
    milliseconds; 0 if unavailable. Milvus-sourced facts store created_at as
    a raw DOUBLE (epoch seconds) — see MilvusRepository's schema — while
    Cassandra-sourced messages store it as a real datetime, so both shapes
    must be handled here.
    """
    if value is None:
        return 0
    if isinstance(value, (int, float)):
        return int(value * 1000)
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value)
        except ValueError:
            return 0
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return int(value.timestamp() * 1000)


def _extract_trace_id(context) -> str:
    for key, val in context.invocation_metadata() or []:
        if key.lower() in ("x-trace-id", "x-request-id"):
            return val
    return str(uuid.uuid4())


def _messages_to_proto(messages: list[dict]) -> list["memory_pb2.Message"]:
    return [
        memory_pb2.Message(
            role=m.get("role", "user"),
            content=m.get("content", ""),
            timestamp=_to_epoch_millis(m.get("created_at")),
            message_id=str(m.get("message_id", "")),
        )
        for m in messages
    ]


def _facts_to_proto(facts: list[dict]) -> list["memory_pb2.Fact"]:
    return [
        memory_pb2.Fact(
            content=f.get("statement", ""),
            confidence=float(f.get("importance") or 0.0),
            category=f.get("category", ""),
            last_updated=_to_epoch_millis(f.get("created_at")),
            fact_id=str(f.get("fact_id") or ""),
        )
        for f in facts
    ]


class MemoryContextHandler(memory_pb2_grpc.MemoryServiceServicer):
    """
    gRPC handler for MemoryService.GetMemoryContext / GetShortTermMemory.
    Delegates to ContextBuilder (short/medium/long-term aggregation) and
    RetrievalService (recent-messages-only path), converting a text query
    into a vector via EmbeddingClient when semantic fact retrieval is needed.
    """

    def __init__(
        self, context_builder: ContextBuilder, embedding_client: EmbeddingClient
    ):
        self.context_builder = context_builder
        self.embedding_client = embedding_client

    async def GetMemoryContext(self, request, context):
        trace_id = _extract_trace_id(context)
        set_log_context(trace_id=trace_id, conversation_id=request.conversation_id)
        try:
            logger.info(
                f"gRPC GetMemoryContext request received for "
                f"conversation={request.conversation_id} user={request.user_id}"
            )

            query_vector = None
            if request.query:
                try:
                    recent = []
                    try:
                        recent = await self.context_builder.retrieval_service.get_or_hydrate_recent_messages(
                            request.conversation_id, limit=6
                        )
                    except Exception:
                        pass
                    # one usage.metered event per lookup, and only when the embedding model bills tokens
                    async with metered_job(
                        "memory.lookup",
                        f"memory.lookup:{uuid.uuid4()}",
                        request.user_id,
                        request.conversation_id or None,
                        background=True,
                    ):
                        query_vector = await self.embedding_client.generate_embedding(
                            build_retrieval_query(request.query, recent)
                        )
                except Exception as e:
                    logger.warning(
                        f"Embedding generation failed, proceeding without semantic facts: {e}"
                    )

            result = await self.context_builder.build_context(
                user_id=request.user_id,
                conversation_id=request.conversation_id,
                query_vector=query_vector,
                ancestors=[
                    {
                        "conversation_id": a.conversation_id,
                        "upto_message_id": a.upto_message_id,
                    }
                    for a in request.ancestors
                ],
                use_graph_parents=False,
                query_text=request.query or None,
            )

            total_tokens = fit_context_to_budget(result, int(request.max_tokens or 0))

            return memory_pb2.GetMemoryContextResponse(
                short_term_messages=_messages_to_proto(
                    result.get("short_term_messages", [])
                ),
                retrieved_history=_messages_to_proto(
                    result.get("retrieved_history", [])
                ),
                anchors=[
                    memory_pb2.Anchor(
                        kind=a["kind"],
                        text=a["text"],
                        source_message_id=a.get("source_message_id") or "",
                    )
                    for a in result.get("anchors", [])
                ],
                medium_summary=result.get("current_summary") or "",
                long_term_facts=_facts_to_proto(result.get("relevant_facts", [])),
                semantic_snippets=[],
                total_tokens=total_tokens,
                request_id=trace_id,
                summary_version=int(
                    (result.get("summary_meta") or {}).get("summary_version") or 0
                ),
                summary_through_message_id=str(
                    (result.get("summary_meta") or {}).get("through_message_id") or ""
                ),
                ancestor_summaries=[
                    memory_pb2.AncestorSummary(
                        conversation_id=a["conversation_id"],
                        summary=a["summary"],
                        covers_through_message_id=a["covers_through_message_id"],
                        summary_version=a["summary_version"],
                    )
                    for a in result.get("ancestor_summaries", [])
                ],
            )
        except Exception as e:
            logger.error(f"gRPC GetMemoryContext failed: {e}")
            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details(str(e))
            raise
        finally:
            clear_log_context()

    async def GetShortTermMemory(self, request, context):
        trace_id = _extract_trace_id(context)
        set_log_context(trace_id=trace_id, conversation_id=request.conversation_id)
        try:
            logger.info(
                f"gRPC GetShortTermMemory request received for conversation={request.conversation_id}"
            )

            messages = await self.context_builder.retrieval_service.get_or_hydrate_recent_messages(
                request.conversation_id,
                limit=request.limit or 20,
            )

            # the stores return the window newest-first; callers read history oldest-first
            return memory_pb2.GetShortTermMemoryResponse(
                messages=_messages_to_proto(sorted(messages, key=message_key)),
                total_tokens=0,
                request_id=trace_id,
            )
        except Exception as e:
            logger.error(f"gRPC GetShortTermMemory failed: {e}")
            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details(str(e))
            raise
        finally:
            clear_log_context()
