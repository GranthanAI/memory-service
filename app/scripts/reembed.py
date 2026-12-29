"""Re-embed every ACTIVE fact into MILVUS_COLLECTION_NAME with the configured embedding model.

    python -m app.scripts.reembed --dry-run   # counts only: no embedding call, no write
    python -m app.scripts.reembed

Needed once when a system WITH data changes embedding model (an empty system needs nothing). Set the new
VECTOR_DIMENSION, EMBEDDING_MODEL_NAME, EMBEDDING_MODEL_VERSION and MILVUS_COLLECTION_NAME first, point at an
embedding-service that already serves the new model, and stop memory-service (a running one writes elsewhere).

Facts are read from Cassandra (the source of truth) and only inserted into Milvus: nothing is dropped or
altered. Resumable: a fact already in the target collection is skipped, so just run it again after a failure.
The cost is the operator's: no usage.metered event is published; the billed tokens are printed.
"""

import argparse
import asyncio
import json
import logging
from typing import Any, Dict, Iterable, Iterator, List

from pymilvus import Collection, utility

from app.clients.embedding_client import EmbeddingMismatchError, GRPCEmbeddingClient
from app.core.config import settings
from app.repositories.milvus_repository import MilvusRepository

logger = logging.getLogger("memory_service.scripts.reembed")

QUERY = (
    "SELECT user_id, category, fact_id, conversation_id, statement, importance, "
    "fact_version, created_at, status FROM user_facts"
)
BATCH = 100
ATTEMPTS = 5


def active_facts(rows: Iterable[Any]) -> Iterator[Dict[str, Any]]:
    for row in rows:
        fact = row if isinstance(row, dict) else row._asdict()
        # NULL status = written before facts had one
        if (fact.get("status") or "ACTIVE") == "ACTIVE" and fact.get("statement"):
            yield fact


def batches(items: Iterable, size: int) -> Iterator[list]:
    batch: list = []
    for item in items:
        batch.append(item)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


def present(collection, ids: List[str]) -> set:
    """Which of `ids` the target already holds. Aborts if they were written for another model."""
    if collection is None:
        return set()
    rows = collection.query(
        expr=f"fact_id in {json.dumps(ids)}",
        output_fields=["fact_id", "embedding_ver"],
        consistency_level="Strong",
    )
    for row in rows:
        if row.get("embedding_ver") != settings.EMBEDDING_MODEL_VERSION:
            raise EmbeddingMismatchError(
                f"the target collection holds vectors of version '{row.get('embedding_ver')}', not "
                f"'{settings.EMBEDDING_MODEL_VERSION}': set MILVUS_COLLECTION_NAME to the NEW collection"
            )
    return {row["fact_id"] for row in rows}


async def embed(client, text: str, sleep=asyncio.sleep) -> List[float]:
    for attempt in range(ATTEMPTS):
        try:
            return await client.generate_embedding(text)
        except EmbeddingMismatchError:
            raise
        except Exception as exc:
            if attempt == ATTEMPTS - 1:
                raise
            logger.warning(f"embedding failed ({type(exc).__name__}); retrying")
            await sleep(2**attempt)
    raise AssertionError("unreachable")


async def reembed(rows, repo, collection, client, dry_run: bool) -> Dict[str, int]:
    """`repo` is None on a dry run (nothing may be created or written)."""
    stats = {
        "active": 0,
        "already_there": 0,
        "to_embed": 0,
        "written": 0,
        "characters": 0,
    }
    for batch in batches(active_facts(rows), BATCH):
        ids = [str(f["fact_id"]) for f in batch]
        done = present(collection, ids)
        todo = [f for f in batch if str(f["fact_id"]) not in done]
        stats["active"] += len(batch)
        stats["already_there"] += len(batch) - len(todo)
        stats["to_embed"] += len(todo)
        stats["characters"] += sum(len(f["statement"]) for f in todo)
        if dry_run or not todo:
            continue
        records = []
        for fact in todo:
            created = fact.get("created_at")
            records.append(
                {
                    "fact_id": str(fact["fact_id"]),
                    "user_id": fact["user_id"],
                    "conversation_id": fact.get("conversation_id") or "",
                    "category": fact["category"],
                    "statement": fact["statement"],
                    "importance": fact.get("importance"),
                    "fact_version": fact.get("fact_version"),
                    "embedding_ver": settings.EMBEDDING_MODEL_VERSION,
                    "created_at": created.timestamp() if created else None,
                    "vector": await embed(client, fact["statement"]),
                }
            )
        repo.insert_facts(records)
        stats["written"] += len(records)
        logger.info(f"re-embed progress: {stats}")
    return stats


async def run(dry_run: bool) -> Dict[str, int]:
    from app.db.cassandra import connect_cassandra, disconnect_cassandra, get_session
    from app.db.milvus import connect_milvus, disconnect_milvus

    connect_cassandra()
    connect_milvus(settings.MILVUS_HOST, settings.MILVUS_PORT)
    client = GRPCEmbeddingClient(
        f"{settings.LLM_SERVICE_HOST}:{settings.LLM_SERVICE_PORT}", 1
    )
    client.system_calls = True
    try:
        name = settings.MILVUS_COLLECTION_NAME
        repo = None
        if not dry_run:
            repo = MilvusRepository()  # creates it, or checks its dimension
            collection = repo.collection
            await client.connect()
        elif utility.has_collection(name):
            collection = Collection(name)
            collection.load()
        else:
            collection = None
        stats = await reembed(
            get_session().execute(QUERY), repo, collection, client, dry_run
        )
        stats["billed_tokens"] = client.tokens_used
        return stats
    finally:
        if not dry_run:
            await client.close()
        disconnect_milvus()
        disconnect_cassandra()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true", help="count, change nothing")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    stats = asyncio.run(run(args.dry_run))
    print(
        f"collection={settings.MILVUS_COLLECTION_NAME} model={settings.EMBEDDING_MODEL_NAME} "
        f"dimension={settings.VECTOR_DIMENSION} dry_run={args.dry_run} {stats}"
    )


if __name__ == "__main__":
    main()
