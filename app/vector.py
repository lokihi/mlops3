import os
import re
import uuid

COLLECTION = os.getenv("QDRANT_COLLECTION", "nimbusdesk_knowledge_v1")


def embed(text):
    if not os.getenv("OPENAI_API_KEY"):
        return None
    from openai import OpenAI
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"], timeout=15)
    result = client.embeddings.create(model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"), input=text)
    return result.data[0].embedding


def index_documents(documents):
    from qdrant_client import QdrantClient, models
    client = QdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333"))
    if not client.collection_exists(COLLECTION):
        client.create_collection(COLLECTION, vectors_config=models.VectorParams(size=1536, distance=models.Distance.COSINE))
    points = []
    current_ids = {doc["document_id"] for doc in documents if doc.get("status") == "current"}
    for doc in documents:
        if doc.get("status") != "current":
            continue
        client.delete(COLLECTION, points_selector=models.FilterSelector(filter=models.Filter(
            must=[models.FieldCondition(key="document_id", match=models.MatchValue(value=doc["document_id"]))])), wait=True)
        chunks = [x.strip() for x in re.split(r"(?<=[.!?])\s+", doc["text"]) if x.strip()]
        for i, chunk in enumerate(chunks or [doc["text"]]):
            vector = embed(doc["title"] + " " + chunk)
            if vector is None:
                continue
            points.append(models.PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc['document_id']}:{doc['version']}:{i}")),
                vector=vector, payload={"document_id": doc["document_id"], "version": doc["version"],
                "chunk_id": f"{doc['document_id']}-v{doc['version']}-{i}", "scope": doc["scope"],
                "tenant_id": doc.get("tenant_id"), "title": doc["title"], "text": chunk, "status": doc["status"]}))
    # Remove vectors for documents that no longer have a current version.
    existing = client.scroll(COLLECTION, limit=10000, with_payload=True, with_vectors=False)[0]
    for point in existing:
        if point.payload.get("document_id") not in current_ids:
            client.delete(COLLECTION, points=[point.id], wait=True)
    if points:
        client.upsert(COLLECTION, points=points, wait=True)
    return len(points)


def search_vectors(query, user, limit=4):
    if not os.getenv("OPENAI_API_KEY"):
        return []
    from qdrant_client import QdrantClient, models
    vector = embed(query)
    client = QdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333"), timeout=3)
    if not client.collection_exists(COLLECTION):
        return []
    visible = [models.FieldCondition(key="scope", match=models.MatchValue(value="public")),
        models.Filter(must=[models.FieldCondition(key="scope", match=models.MatchValue(value="tenant")),
            models.FieldCondition(key="tenant_id", match=models.MatchValue(value=user["tenant_id"]))])]
    if user["role"] == "operator":
        visible.append(models.Filter(must=[models.FieldCondition(key="scope", match=models.MatchValue(value="operator")),
            models.FieldCondition(key="tenant_id", match=models.MatchValue(value=user["tenant_id"]))]))
    query_filter = models.Filter(must=[models.FieldCondition(key="status", match=models.MatchValue(value="current"))], should=visible)
    hits = client.search(COLLECTION, query_vector=vector, query_filter=query_filter, limit=limit)
    return [{**hit.payload, "score": round(hit.score, 4)} for hit in hits]


MEMORY_COLLECTION = os.getenv("QDRANT_MEMORY_COLLECTION", "nimbusdesk_memory_v1")


def _memory_client():
    from qdrant_client import QdrantClient
    return QdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333"), timeout=3)


def upsert_memory(memory_id, user_id, version, fact):
    from qdrant_client import models
    vector = embed(fact)
    if vector is None:
        return False
    client = _memory_client()
    if not client.collection_exists(MEMORY_COLLECTION):
        client.create_collection(MEMORY_COLLECTION, vectors_config=models.VectorParams(size=1536, distance=models.Distance.COSINE))
    client.upsert(MEMORY_COLLECTION, points=[models.PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL, memory_id)), vector=vector,
        payload={"memory_id": memory_id, "user_id": user_id, "version": version})], wait=True)
    return True


def search_memories(query, user_id, limit=3):
    if not os.getenv("OPENAI_API_KEY"):
        return []
    from qdrant_client import models
    client = _memory_client()
    if not client.collection_exists(MEMORY_COLLECTION):
        return []
    vector = embed(query)
    hits = client.search(MEMORY_COLLECTION, query_vector=vector,
        query_filter=models.Filter(must=[models.FieldCondition(key="user_id", match=models.MatchValue(value=user_id))]),
        limit=limit)
    return [{**hit.payload, "score": hit.score} for hit in hits]


def rebuild_memory_index(rows):
    from qdrant_client import models
    client = _memory_client()
    if client.collection_exists(MEMORY_COLLECTION):
        client.delete_collection(MEMORY_COLLECTION)
    client.create_collection(MEMORY_COLLECTION, vectors_config=models.VectorParams(size=1536, distance=models.Distance.COSINE))
    points = []
    for row in rows:
        vector = embed(row["fact"])
        if vector is not None:
            points.append(models.PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL, row["id"])), vector=vector,
                payload={"memory_id": row["id"], "user_id": row["user_id"], "version": row["version"]}))
    if points:
        client.upsert(MEMORY_COLLECTION, points=points, wait=True)
    return len(points)
