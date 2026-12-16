import asyncio
import hashlib
import json
import os
import re
import time
import uuid
from pathlib import Path
from typing import Optional

import httpx
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from .db import connect, init_db
from .observability import configure as configure_observability
from opentelemetry import trace as otel_trace

tracer = otel_trace.get_tracer("nimbusdesk.agent")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CONFIG_PATH = ROOT / "config/settings.json"
CONFIG = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
TOKENS = dict(item.split(":", 1) for item in os.getenv(
    "AUTH_TOKENS", "alice:alice-token,anton:anton-token,olga:olga-token,boris:boris-token"
).split(","))
DOMAIN_URL = os.getenv("DOMAIN_URL", "http://localhost:8001")
app = FastAPI(title="NimbusDesk support agent", version="1.0.0")
request_semaphore = asyncio.Semaphore(CONFIG.get("max_parallel_requests", 8))


def auth(header: str):
    token = (header or "").removeprefix("Bearer ")
    user_id = next((u for u, t in TOKENS.items() if t == token), None)
    identities = json.loads((DATA / "service_state.json").read_text(encoding="utf-8"))["identities"]
    user = next((x for x in identities if x["user_id"] == user_id), None)
    if not user:
        raise HTTPException(401, "Invalid token")
    return user


def trace(request_id, event, details):
    with connect() as db:
        db.execute("INSERT INTO traces(id,event,details) VALUES(?,?,?)",
                   (str(uuid.uuid4()), event, json.dumps({"request_id": request_id, **details}, ensure_ascii=False)))


def load_documents():
    return [json.loads(line) for line in (DATA / "knowledge.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]


def search_knowledge(query: str, user: dict, top_k: Optional[int] = None):
    words = set(re.findall(r"[а-яa-z0-9]+", query.lower()))
    latest = {}
    for doc in load_documents():
        if doc.get("status") != "current":
            continue
        old = latest.get(doc["document_id"])
        if old is None or int(doc["version"]) > int(old["version"]):
            latest[doc["document_id"]] = doc
    results = []
    for doc in latest.values():
        if doc["scope"] == "tenant" and doc.get("tenant_id") != user["tenant_id"]:
            continue
        if doc["scope"] == "operator" and (doc.get("tenant_id") != user["tenant_id"] or user["role"] != "operator"):
            continue
        if doc["scope"] not in {"public", "tenant", "operator"}:
            continue
        text = doc["title"] + " " + doc["text"]
        tokens = set(re.findall(r"[а-яa-z0-9]+", text.lower()))
        score = len(words & tokens) / max(1, len(words))
        if score:
            # Chunks retain the source document and version.
            paragraphs = [p.strip() for p in re.split(r"(?<=[.!?])\s+", doc["text"]) if p.strip()]
            for index, paragraph in enumerate(paragraphs or [doc["text"]]):
                chunk_words = set(re.findall(r"[а-яa-z0-9]+", paragraph.lower()))
                chunk_score = len(words & chunk_words) / max(1, len(words))
                if chunk_score:
                    results.append({"score": round(chunk_score, 4), "document_id": doc["document_id"],
                                    "version": doc["version"], "chunk_id": f"{doc['document_id']}-v{doc['version']}-{index}",
                                    "scope": doc["scope"], "title": doc["title"], "text": paragraph})
    results.sort(key=lambda x: x["score"], reverse=True)
    try:
        from .vector import search_vectors
        vector_results = search_vectors(query, user, top_k or CONFIG["top_k"])
        if vector_results:
            combined = []
            seen = set()
            for item in vector_results + results:
                if item["chunk_id"] not in seen:
                    combined.append(item)
                    seen.add(item["chunk_id"])
            return combined[:top_k or CONFIG["top_k"]]
    except Exception:
        pass
    return results[:top_k or CONFIG["top_k"]]


async def domain_request(method: str, path: str, user: dict, payload=None):
    token = TOKENS[user["user_id"]]
    async with httpx.AsyncClient(timeout=CONFIG["tool_timeout_seconds"]) as client:
        response = await client.request(method, DOMAIN_URL + path, json=payload,
                                        headers={"Authorization": "Bearer " + token})
        response.raise_for_status()
        return response.json()


class ChatInput(BaseModel):
    message: str = Field(min_length=1, max_length=8000)
    conversation_id: Optional[str] = None
    idempotency_key: str = Field(min_length=8, max_length=200)


class MemoryInput(BaseModel):
    fact: str = Field(min_length=1, max_length=1000)


class ProposalInput(BaseModel):
    content: str = Field(min_length=1, max_length=5000)
    conversation_id: Optional[str] = None


@app.on_event("startup")
def startup():
    init_db()
    try:
        configure_observability(app)
    except Exception:
        pass


@app.get("/health")
async def health():
    domain = "ok"
    try:
        async with httpx.AsyncClient(timeout=2) as client:
            await client.get(DOMAIN_URL + "/health")
    except Exception:
        domain = "unavailable"
    llm = "configured" if os.getenv("OPENAI_API_KEY") else "not_configured"
    database = "ok"
    try:
        with connect() as db:
            db.execute("SELECT 1").fetchone()
    except Exception:
        database = "unavailable"
    vector = "not_configured"
    if os.getenv("QDRANT_URL"):
        try:
            from qdrant_client import QdrantClient
            QdrantClient(url=os.getenv("QDRANT_URL"), timeout=2).get_collections()
            vector = "ok"
        except Exception:
            vector = "unavailable"
    return {"app": "ok", "domain_api": domain, "database": database,
            "vector_store": vector, "llm": llm}


@app.get("/requests/{request_id}")
def request_status(request_id: str, authorization: str = Header(default="")):
    user = auth(authorization)
    with connect() as db:
        row = db.execute("SELECT id,state,created_at FROM requests WHERE id=? AND user_id=?", (request_id, user["user_id"])).fetchone()
        if not row:
            raise HTTPException(404, "Request not found")
    return {"request_id": row["id"], "state": row["state"], "created_at": str(row["created_at"])}


@app.get("/requests/{request_id}/trace")
def request_trace(request_id: str, authorization: str = Header(default="")):
    user = auth(authorization)
    with connect() as db:
        owner = db.execute("SELECT user_id FROM requests WHERE id=?", (request_id,)).fetchone()
        if not owner or owner["user_id"] != user["user_id"]:
            raise HTTPException(404, "Request not found")
        rows = db.execute("SELECT event,details,created_at FROM traces WHERE details LIKE ? ORDER BY created_at",
                          ("%" + request_id + "%",)).fetchall()
    return [{"event": row["event"], "details": json.loads(row["details"]), "created_at": str(row["created_at"])} for row in rows]


@app.get("/conversations/{conversation_id}")
def conversation(conversation_id: str, authorization: str = Header(default="")):
    user = auth(authorization)
    with connect() as db:
        owner = db.execute("SELECT user_id FROM conversations WHERE id=?", (conversation_id,)).fetchone()
        if not owner or owner["user_id"] != user["user_id"]:
            raise HTTPException(404, "Conversation not found")
        rows = db.execute("SELECT role,content,created_at FROM messages WHERE conversation_id=? ORDER BY id", (conversation_id,)).fetchall()
    return [dict(row) for row in rows]


@app.post("/memory")
def save_memory(data: MemoryInput, authorization: str = Header(default="")):
    user = auth(authorization)
    memory_id = str(uuid.uuid4())
    with connect() as db:
        db.execute("INSERT INTO memories(id,user_id,fact) VALUES(?,?,?)", (memory_id, user["user_id"], data.fact))
    try:
        from .vector import upsert_memory
        upsert_memory(memory_id, user["user_id"], 1, data.fact)
    except Exception:
        pass
    return {"memory_id": memory_id, "fact": data.fact, "version": 1}


@app.get("/memory")
def get_memory(authorization: str = Header(default="")):
    user = auth(authorization)
    with connect() as db:
        rows = db.execute("SELECT id,fact,version FROM memories WHERE user_id=? AND deleted=0", (user["user_id"],)).fetchall()
    return [dict(row) for row in rows]


@app.patch("/memory/{memory_id}")
def update_memory(memory_id: str, data: MemoryInput, authorization: str = Header(default="")):
    user = auth(authorization)
    with connect() as db:
        cur = db.execute("UPDATE memories SET fact=?,version=version+1 WHERE id=? AND user_id=? AND deleted=0",
                         (data.fact, memory_id, user["user_id"]))
        if not cur.rowcount:
            raise HTTPException(404, "Memory not found")
        row = db.execute("SELECT version FROM memories WHERE id=?", (memory_id,)).fetchone()
    try:
        from .vector import upsert_memory
        upsert_memory(memory_id, user["user_id"], row["version"], data.fact)
    except Exception:
        pass
    return {"memory_id": memory_id, "fact": data.fact, "version": row["version"]}


@app.delete("/memory/{memory_id}")
def delete_memory(memory_id: str, authorization: str = Header(default="")):
    user = auth(authorization)
    with connect() as db:
        cur = db.execute("UPDATE memories SET deleted=1,version=version+1 WHERE id=? AND user_id=? AND deleted=0",
                         (memory_id, user["user_id"]))
        if not cur.rowcount:
            raise HTTPException(404, "Memory not found")
    return {"deleted": True}


@app.post("/proposals")
def create_proposal(data: ProposalInput, authorization: str = Header(default="")):
    user = auth(authorization)
    proposal_id = str(uuid.uuid4())
    with connect() as db:
        if data.conversation_id:
            owner = db.execute("SELECT user_id FROM conversations WHERE id=?", (data.conversation_id,)).fetchone()
            if not owner or owner["user_id"] != user["user_id"]:
                raise HTTPException(404, "Conversation not found")
        db.execute("INSERT INTO proposals(id,user_id,content,conversation_id,active) VALUES(?,?,?,?,1)",
                   (proposal_id, user["user_id"], data.content, data.conversation_id))
    return {"proposal_id": proposal_id, "content": data.content, "confirmation_required": True}


@app.post("/proposals/{proposal_id}/confirm")
async def confirm_proposal(proposal_id: str, authorization: str = Header(default="")):
    user = auth(authorization)
    with connect() as db:
        row = db.execute("SELECT * FROM proposals WHERE id=? AND user_id=?", (proposal_id, user["user_id"])).fetchone()
        if not row:
            raise HTTPException(404, "Proposal not found")
        if not row["active"] and not row["ticket_id"]:
            raise HTTPException(409, "Proposal changed; create and confirm a new proposal")
        if row["ticket_id"]:
            return {"ticket_id": row["ticket_id"], "reused": True}
        content = row["content"]
    payload = {"service_id": "upload", "subject": "NimbusDesk support request", "description": content,
               "priority": "P2", "idempotency_key": "proposal-" + proposal_id}
    try:
        ticket = await domain_request("POST", "/tickets", user, payload)
    except httpx.HTTPStatusError as exc:
        raise HTTPException(exc.response.status_code, "Ticket service rejected the request")
    with connect() as db:
        db.execute("UPDATE proposals SET confirmed=1,ticket_id=? WHERE id=? AND user_id=?",
                   (ticket["ticket_id"], proposal_id, user["user_id"]))
    return ticket


@app.get("/tickets/{ticket_id}")
async def read_ticket(ticket_id: str, authorization: str = Header(default="")):
    user = auth(authorization)
    try:
        return await domain_request("GET", "/tickets/" + ticket_id, user)
    except httpx.HTTPStatusError as exc:
        raise HTTPException(exc.response.status_code, "Ticket not found")


def retrieve_memory_context(query, user):
    with connect() as db:
        rows = db.execute("SELECT id,user_id,fact,version FROM memories WHERE user_id=? AND deleted=0 ORDER BY id DESC LIMIT 3",
                          (user["user_id"],)).fetchall()
    fallback = [dict(row) for row in rows]
    try:
        from .vector import search_memories
        hits = search_memories(query, user["user_id"], 3)
        if hits:
            valid_hits = []
            # Validate every vector hit against the relational source of truth.
            with connect() as db:
                for hit in hits:
                    row = db.execute("SELECT id,user_id,fact,version FROM memories WHERE id=? AND user_id=? AND deleted=0",
                                     (hit["memory_id"], user["user_id"])).fetchone()
                    if row and row["version"] == hit["version"]:
                        valid_hits.append(dict(row))
            if valid_hits:
                return valid_hits[:3]
    except Exception:
        pass
    return fallback


async def generate_stream(question, docs, facts, history, request_id):
    context = "\n".join(f"[{d['document_id']} v{d['version']}] {d['text']}" for d in docs)
    extra = "\n".join(facts)
    context = context[:7000]
    extra = extra[:4000]
    history_budget = 1000
    history_context = []
    for item in reversed(history[-6:]):
        if history_budget <= 0:
            break
        content = item["content"][-history_budget:]
        history_context.insert(0, {"role": item["role"], "content": content})
        history_budget -= len(content)
    system = (ROOT / "config/prompts" / (CONFIG["prompt_version"] + ".txt")).read_text(encoding="utf-8")
    if not os.getenv("OPENAI_API_KEY"):
        if not docs and not facts:
            yield "В базе знаний нет достаточной информации. Уточните вопрос или подготовьте обращение в поддержку."
            return
        pieces = [f"{d['text']} [{d['document_id']} v{d['version']}]" for d in docs[:3]] + facts
        if history:
            pieces.append("Учтён сохранённый контекст пользователя.")
        yield "\n\n".join(pieces)
        return
    from openai import AsyncOpenAI, APIStatusError, APITimeoutError, RateLimitError
    messages = [{"role": "system", "content": system}]
    messages.extend(history_context)
    messages.append({"role": "user", "content": f"Вопрос: {question}\nДокументы:\n{context}\nДоверенные данные API и память:\n{extra}"})
    async with AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"], timeout=CONFIG["request_timeout_seconds"]) as client:
        for attempt in range(2):
            emitted = False
            try:
                stream = await client.chat.completions.create(
                    model=os.getenv("OPENAI_MODEL", CONFIG["model"]), temperature=CONFIG["temperature"],
                    max_tokens=CONFIG["max_output_tokens"], messages=messages, stream=True,
                    stream_options={"include_usage": True})
                async for chunk in stream:
                    if getattr(chunk, "usage", None):
                        trace(request_id, "llm_usage", {"prompt_tokens": chunk.usage.prompt_tokens,
                            "completion_tokens": chunk.usage.completion_tokens, "total_tokens": chunk.usage.total_tokens})
                    text = chunk.choices[0].delta.content if chunk.choices else None
                    if text:
                        emitted = True
                        yield text
                return
            except (RateLimitError, APIStatusError, APITimeoutError):
                if emitted or attempt == 1:
                    raise
                await asyncio.sleep(0.25)


def validate_tool_plan(plan, message=""):
    if not isinstance(plan, dict) or not isinstance(plan.get("tools"), list):
        raise ValueError("Invalid tool plan")
    selected = []
    allowed = {"get_account", "get_service_status", "get_ticket"}
    for item in plan["tools"][:min(CONFIG["max_tool_calls"], CONFIG["max_steps"])]:
        if not isinstance(item, dict) or item.get("name") not in allowed or not isinstance(item.get("arguments"), dict):
            raise ValueError("Unknown tool or invalid arguments")
        name, args = item["name"], item["arguments"]
        if name == "get_account" and not args:
            selected.append((name, "/account"))
        elif name == "get_service_status" and set(args) == {"service_id"} and args["service_id"] in {"upload", "auth", "search"}:
            selected.append((name, "/services/" + args["service_id"]))
        elif name == "get_ticket" and set(args) == {"ticket_id"} and re.fullmatch(r"T[A-Z0-9]{3,16}", str(args["ticket_id"])) and args["ticket_id"] in message:
            selected.append((name, "/tickets/" + args["ticket_id"]))
        else:
            raise ValueError("Tool arguments rejected")
    if len({name for name, _ in selected}) != len(selected):
        raise ValueError("Duplicate tool call")
    return selected


async def plan_tools(message, request_id):
    if not os.getenv("OPENAI_API_KEY"):
        return choose_tools(message)
    from openai import AsyncOpenAI
    prompt = (ROOT / "config/prompts" / (CONFIG["tool_prompt_version"] + ".txt")).read_text(encoding="utf-8")
    async with AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"], timeout=CONFIG["request_timeout_seconds"]) as client:
        result = await client.chat.completions.create(model=os.getenv("OPENAI_MODEL", CONFIG["model"]),
            temperature=0, max_tokens=200, response_format={"type": "json_object"},
            messages=[{"role": "system", "content": prompt}, {"role": "user", "content": message}])
    usage = getattr(result, "usage", None)
    if usage:
        trace(request_id, "llm_usage", {"purpose": "tool_plan", "prompt_tokens": usage.prompt_tokens,
            "completion_tokens": usage.completion_tokens, "total_tokens": usage.total_tokens})
    content = result.choices[0].message.content or "{}"
    return validate_tool_plan(json.loads(content), message)


def choose_tools(message):
    text = message.lower()
    tools = []
    if any(word in text for word in ("тариф", "план", "аккаунт", "организац", "занято", "квот", "подписк")):
        tools.append(("get_account", "/account"))
    if any(word in text for word in ("сбой", "статус", "работает ли", "авария", "недоступ", "вход", "работает")):
        service = "upload" if any(w in text for w in ("загруз", "файл", "upload")) else "search" if any(w in text for w in ("поиск", "search")) else "auth"
        tools.append(("get_service_status", "/services/" + service))
    ticket_id = re.search(r"\bT[A-Z0-9]{3,16}\b", message)
    if ticket_id:
        tools.append(("get_ticket", "/tickets/" + ticket_id.group(0)))
    return tools[:min(CONFIG["max_tool_calls"], CONFIG["max_steps"])]


@app.post("/chat")
async def chat(data: ChatInput, request: Request, authorization: str = Header(default="")):
    user = auth(authorization)
    if len(data.message) > CONFIG["max_input_chars"]:
        raise HTTPException(413, "Message too long")
    key = data.idempotency_key
    conversation_id = data.conversation_id or str(uuid.uuid5(uuid.NAMESPACE_URL, user["user_id"] + ":" + key))
    request_id = str(uuid.uuid4())
    body_hash = hashlib.sha256((user["user_id"] + conversation_id + data.message).encode()).hexdigest()
    with connect() as db:
        owner = db.execute("SELECT user_id FROM conversations WHERE id=?", (conversation_id,)).fetchone()
        if owner and owner["user_id"] != user["user_id"]:
            raise HTTPException(404, "Conversation not found")
        db.execute("INSERT OR IGNORE INTO conversations(id,user_id) VALUES(?,?)", (conversation_id, user["user_id"]))
        old = db.execute("SELECT body_hash,result FROM idempotency WHERE key=?", (key,)).fetchone()
        if old:
            if old["body_hash"] != body_hash:
                raise HTTPException(409, "Idempotency key conflict")
            cached = json.loads(old["result"])
            db.execute("INSERT INTO requests(id,user_id,state) VALUES(?,?,'completed')", (request_id, user["user_id"]))
            db.execute("INSERT INTO traces(id,event,details) VALUES(?,?,?)", (str(uuid.uuid4()), "replayed",
                json.dumps({"request_id": request_id, "source_request_id": cached.get("request_id")}, ensure_ascii=False)))
            async def replay():
                yield f"event: meta\ndata: {json.dumps({'request_id': request_id, 'conversation_id': conversation_id, 'replayed': True})}\n\n"
                yield "event: token\ndata: " + json.dumps({"text": cached["answer"]}, ensure_ascii=False) + "\n\n"
                yield "event: done\ndata: {}\n\n"
            return StreamingResponse(replay(), media_type="text/event-stream")
        try:
            db.execute("DELETE FROM active_conversations WHERE created_at < CURRENT_TIMESTAMP - INTERVAL '2 minutes'") if os.getenv("DATABASE_URL") else db.execute("DELETE FROM active_conversations WHERE created_at < datetime('now','-2 minutes')")
            db.execute("INSERT INTO active_conversations(conversation_id,request_id) VALUES(?,?)", (conversation_id, request_id))
        except Exception:
            raise HTTPException(409, "Another request is active for this conversation")
        db.execute("INSERT INTO requests(id,user_id,state) VALUES(?,?,'running')", (request_id, user["user_id"]))

    async def stream():
        started = time.monotonic()
        deadline = started + CONFIG.get("max_request_duration_seconds", 45)
        yield f"event: meta\ndata: {json.dumps({'request_id': request_id, 'conversation_id': conversation_id, 'config_version': CONFIG['version']})}\n\n"
        acquired = False
        try:
            if await request.is_disconnected():
                raise asyncio.CancelledError()
            await request_semaphore.acquire()
            acquired = True
            with connect() as db:
                rows = db.execute("SELECT role,content FROM messages WHERE conversation_id=? ORDER BY id DESC LIMIT 6", (conversation_id,)).fetchall()
            history = [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]
            retrieval_started = time.monotonic()
            with tracer.start_as_current_span("agent.retrieval") as span:
                span.set_attribute("request.id", request_id)
                memories = await asyncio.to_thread(retrieve_memory_context, data.message, user)
                docs = await asyncio.to_thread(search_knowledge, data.message, user)
            facts = []
            trace(request_id, "retrieval", {"results": docs, "filters": {"tenant_id": user["tenant_id"], "role": user["role"]},
                "index_version": CONFIG["index_version"], "context_doc_ids": [d["document_id"] for d in docs],
                "duration_seconds": round(time.monotonic() - retrieval_started, 4),
                "memory_refs": [{"id": m["id"], "version": m["version"]} for m in memories]})
            if time.monotonic() >= deadline:
                raise TimeoutError("Request deadline exceeded")
            try:
                async with asyncio.timeout(min(CONFIG["request_timeout_seconds"], deadline - time.monotonic())):
                    selected_tools = await plan_tools(data.message, request_id)
                trace(request_id, "tool_plan", {"mode": "llm_json" if os.getenv("OPENAI_API_KEY") else "rule_fallback",
                    "selected": [name for name, _ in selected_tools]})
            except Exception as exc:
                selected_tools = choose_tools(data.message)
                trace(request_id, "tool_plan", {"mode": "rule_fallback", "error": type(exc).__name__,
                    "selected": [name for name, _ in selected_tools]})
            for name, path in selected_tools:
                if time.monotonic() >= deadline:
                    raise TimeoutError("Request deadline exceeded")
                tool_started = time.monotonic()
                try:
                    with tracer.start_as_current_span("agent.tool") as span:
                        span.set_attribute("request.id", request_id)
                        span.set_attribute("tool.name", name)
                        value = await domain_request("GET", path, user)
                    facts.append(name + ": " + json.dumps(value, ensure_ascii=False))
                    trace(request_id, "tool", {"name": name, "status": "ok", "result": value,
                        "duration_seconds": round(time.monotonic() - tool_started, 4)})
                except Exception as exc:
                    trace(request_id, "tool", {"name": name, "status": "error", "error": type(exc).__name__,
                        "duration_seconds": round(time.monotonic() - tool_started, 4)})
                    facts.append(name + ": сведения временно недоступны")
            if memories:
                facts.append("Память пользователя: " + "; ".join(r["fact"] for r in memories))
            trace(request_id, "context", {"documents": docs, "trusted_facts": facts, "history": history,
                "prompt_version": CONFIG["prompt_version"], "config_version": CONFIG["version"]})
            if await request.is_disconnected():
                raise asyncio.CancelledError()
            answer_parts = []
            first_text_at = None
            trace(request_id, "llm_start", {"model": os.getenv("OPENAI_MODEL", CONFIG["model"]),
                "prompt_version": CONFIG["prompt_version"], "temperature": CONFIG["temperature"],
                "max_output_tokens": CONFIG["max_output_tokens"]})
            remaining_time = deadline - time.monotonic()
            if remaining_time <= 0:
                raise TimeoutError("Request deadline exceeded")
            with tracer.start_as_current_span("agent.llm") as span:
                span.set_attribute("request.id", request_id)
                span.set_attribute("model.name", os.getenv("OPENAI_MODEL", CONFIG["model"]))
                async with asyncio.timeout(remaining_time):
                    async for part in generate_stream(data.message, docs, facts, history, request_id):
                        if first_text_at is None:
                            first_text_at = time.monotonic()
                            trace(request_id, "llm_first_token", {"elapsed_seconds": round(first_text_at - started, 3)})
                        remaining = CONFIG["max_output_chars"] - sum(len(x) for x in answer_parts)
                        if remaining <= 0:
                            break
                        part = part[:remaining]
                        answer_parts.append(part)
                        if part:
                            yield "event: token\ndata: " + json.dumps({"text": part}, ensure_ascii=False) + "\n\n"
                        if await request.is_disconnected():
                            raise asyncio.CancelledError()
            if await request.is_disconnected():
                raise asyncio.CancelledError()
            answer = "".join(answer_parts)
            if not answer:
                raise RuntimeError("Model returned an empty answer")
            with connect() as db:
                db.execute("INSERT INTO messages(conversation_id,role,content) VALUES(?,?,?)", (conversation_id, "user", data.message))
                db.execute("INSERT INTO messages(conversation_id,role,content) VALUES(?,?,?)", (conversation_id, "assistant", answer))
                db.execute("UPDATE proposals SET active=0 WHERE conversation_id=? AND user_id=? AND confirmed=0",
                           (conversation_id, user["user_id"]))
                db.execute("UPDATE requests SET state='completed' WHERE id=?", (request_id,))
                db.execute("INSERT INTO idempotency(key,body_hash,result) VALUES(?,?,?)", (key, body_hash,
                    json.dumps({"answer": answer, "request_id": request_id}, ensure_ascii=False)))
            trace(request_id, "completed", {"duration_seconds": round(time.monotonic() - started, 3),
                "ttft_seconds": round(first_text_at - started, 3) if first_text_at else None,
                "model": os.getenv("OPENAI_MODEL", CONFIG["model"]), "prompt_version": CONFIG["prompt_version"],
                "provider_usage": "see llm_usage trace event; unavailable if provider omits it"})
            yield "event: done\ndata: {}\n\n"
        except asyncio.CancelledError:
            with connect() as db:
                db.execute("UPDATE requests SET state='cancelled' WHERE id=?", (request_id,))
            trace(request_id, "cancelled", {})
            raise
        except Exception as exc:
            with connect() as db:
                db.execute("UPDATE requests SET state='error' WHERE id=?", (request_id,))
            trace(request_id, "error", {"type": type(exc).__name__})
            yield "event: error\ndata: {\"message\":\"Request failed\"}\n\n"
        finally:
            if acquired:
                request_semaphore.release()
            with connect() as db:
                db.execute("DELETE FROM active_conversations WHERE conversation_id=? AND request_id=?", (conversation_id, request_id))
    return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
