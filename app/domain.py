import hashlib
import json
import os
import sqlite3
import uuid
from contextlib import contextmanager
from pathlib import Path
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field
from .observability import configure as configure_observability

ROOT = Path(__file__).resolve().parents[1]
STATE_FILE = Path(os.getenv("STATE_FILE", ROOT / "data/service_state.json"))
DB_FILE = Path(os.getenv("DOMAIN_DB", ROOT / "data/domain.db"))
TOKENS = dict(item.split(":", 1) for item in os.getenv(
    "AUTH_TOKENS", "alice:alice-token,anton:anton-token,olga:olga-token,boris:boris-token"
).split(","))
app = FastAPI(title="NimbusDesk domain API")


@app.on_event("startup")
def startup():
    try:
        configure_observability(app)
    except Exception:
        pass


@contextmanager
def db():
    DB_FILE.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_FILE, timeout=20)
    conn.row_factory = sqlite3.Row
    conn.execute("CREATE TABLE IF NOT EXISTS tickets (ticket_id TEXT PRIMARY KEY, user_id TEXT, tenant_id TEXT, payload TEXT)")
    conn.execute("CREATE TABLE IF NOT EXISTS idempotency (key TEXT PRIMARY KEY, body_hash TEXT NOT NULL, result TEXT NOT NULL)")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def identity(authorization):
    token = (authorization or "").removeprefix("Bearer ")
    user_id = next((u for u, t in TOKENS.items() if t == token), None)
    state = json.loads(STATE_FILE.read_text(encoding="utf-8"))
    user = next((x for x in state["identities"] if x["user_id"] == user_id), None)
    if not user:
        raise HTTPException(401, "Invalid token")
    return user, state


@app.get("/health")
def health():
    return {"status": "ok", "storage": "persistent"}


@app.get("/account")
def get_account(authorization: str = Header(default="")):
    user, state = identity(authorization)
    return next(x for x in state["accounts"] if x["tenant_id"] == user["tenant_id"])


@app.get("/services/{service_id}")
def get_service(service_id: str, authorization: str = Header(default="")):
    user, state = identity(authorization)
    if service_id not in {"upload", "auth", "search"}:
        raise HTTPException(400, "Unknown service")
    account = next(x for x in state["accounts"] if x["tenant_id"] == user["tenant_id"])
    item = next((x for x in state["service_statuses"] if x["service_id"] == service_id and x["region"] == account["region"]), None)
    if not item:
        raise HTTPException(404, "Service status not found")
    return item


@app.get("/tickets/{ticket_id}")
def get_ticket(ticket_id: str, authorization: str = Header(default="")):
    user, state = identity(authorization)
    with db() as conn:
        row = conn.execute("SELECT payload FROM tickets WHERE ticket_id=?", (ticket_id,)).fetchone()
    item = json.loads(row["payload"]) if row else next((x for x in state["tickets"] if x["ticket_id"] == ticket_id), None)
    if not item or item["tenant_id"] != user["tenant_id"] or (user["role"] != "operator" and item["user_id"] != user["user_id"]):
        raise HTTPException(404, "Ticket not found")
    return item


class TicketInput(BaseModel):
    service_id: str
    subject: str = Field(min_length=1, max_length=200)
    description: str = Field(min_length=1, max_length=5000)
    priority: str = "P2"
    idempotency_key: str = Field(min_length=8, max_length=200)


@app.post("/tickets")
def create_ticket(data: TicketInput, authorization: str = Header(default="")):
    user, state = identity(authorization)
    if data.service_id not in {x["service_id"] for x in state["service_statuses"]}:
        raise HTTPException(400, "Unknown service")
    if data.priority not in {"P1", "P2", "P3"}:
        raise HTTPException(400, "Invalid priority")
    body = {"user_id": user["user_id"], "tenant_id": user["tenant_id"], **data.model_dump(exclude={"idempotency_key"})}
    body_hash = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    with db() as conn:
        conn.execute("BEGIN IMMEDIATE")
        old = conn.execute("SELECT body_hash,result FROM idempotency WHERE key=?", (data.idempotency_key,)).fetchone()
        if old:
            if old["body_hash"] != body_hash:
                raise HTTPException(409, "Idempotency key conflict")
            return json.loads(old["result"])
        result = {"ticket_id": "T" + uuid.uuid4().hex[:8].upper(), **body, "status": "open"}
        encoded = json.dumps(result, ensure_ascii=False)
        conn.execute("INSERT INTO tickets VALUES(?,?,?,?)", (result["ticket_id"], user["user_id"], user["tenant_id"], encoded))
        conn.execute("INSERT INTO idempotency VALUES(?,?,?)", (data.idempotency_key, body_hash, encoded))
    return result
