import os
import sqlite3
from pathlib import Path

DATABASE_URL = os.getenv("DATABASE_URL", "")
DB_PATH = os.getenv("DB_PATH", "data/app.db")


class PostgresConnection:
    def __init__(self, conn):
        self.conn = conn

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type:
            self.conn.rollback()
        else:
            self.conn.commit()
        self.conn.close()

    def execute(self, query, params=()):
        query = query.replace("INSERT OR IGNORE INTO", "INSERT INTO").replace("?", "%s")
        if "INSERT INTO conversations" in query and "ON CONFLICT" not in query:
            query = query.rstrip().rstrip(";") + " ON CONFLICT(id) DO NOTHING"
        cur = self.conn.cursor()
        cur.execute(query, params)
        return cur


class SQLiteConnection:
    def __init__(self, conn):
        self.conn = conn

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type:
            self.conn.rollback()
        else:
            self.conn.commit()
        self.conn.close()

    def execute(self, query, params=()):
        return self.conn.execute(query, params)

    def executescript(self, script):
        return self.conn.executescript(script)


def connect():
    if DATABASE_URL:
        import psycopg
        from psycopg.rows import dict_row
        return PostgresConnection(psycopg.connect(DATABASE_URL, row_factory=dict_row))
    Path(DB_PATH).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=20)
    conn.row_factory = sqlite3.Row
    return SQLiteConnection(conn)


def init_db():
    if DATABASE_URL:
        with connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY, user_id TEXT NOT NULL, created_at TIMESTAMPTZ DEFAULT NOW())""")
            db.execute("""CREATE TABLE IF NOT EXISTS messages (
                id BIGSERIAL PRIMARY KEY, conversation_id TEXT NOT NULL, role TEXT NOT NULL,
                content TEXT NOT NULL, created_at TIMESTAMPTZ DEFAULT NOW())""")
            db.execute("""CREATE TABLE IF NOT EXISTS memories (
                id TEXT PRIMARY KEY, user_id TEXT NOT NULL, fact TEXT NOT NULL,
                version INTEGER NOT NULL DEFAULT 1, deleted INTEGER NOT NULL DEFAULT 0)""")
            db.execute("""CREATE TABLE IF NOT EXISTS proposals (
                id TEXT PRIMARY KEY, user_id TEXT NOT NULL, content TEXT NOT NULL,
                confirmed INTEGER NOT NULL DEFAULT 0, ticket_id TEXT,
                conversation_id TEXT, active INTEGER NOT NULL DEFAULT 1)""")
            db.execute("ALTER TABLE proposals ADD COLUMN IF NOT EXISTS conversation_id TEXT")
            db.execute("ALTER TABLE proposals ADD COLUMN IF NOT EXISTS active INTEGER NOT NULL DEFAULT 1")
            db.execute("""CREATE TABLE IF NOT EXISTS requests (
                id TEXT PRIMARY KEY, user_id TEXT NOT NULL, state TEXT NOT NULL,
                created_at TIMESTAMPTZ DEFAULT NOW())""")
            db.execute("""CREATE TABLE IF NOT EXISTS idempotency (
                key TEXT PRIMARY KEY, body_hash TEXT NOT NULL, result TEXT NOT NULL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS traces (
                id TEXT PRIMARY KEY, event TEXT NOT NULL, details TEXT NOT NULL,
                created_at TIMESTAMPTZ DEFAULT NOW())""")
            db.execute("CREATE TABLE IF NOT EXISTS active_conversations (conversation_id TEXT PRIMARY KEY, request_id TEXT NOT NULL, created_at TIMESTAMPTZ DEFAULT NOW())")
            db.execute("CREATE INDEX IF NOT EXISTS idx_messages_conversation ON messages(conversation_id,id)")
            db.execute("CREATE INDEX IF NOT EXISTS idx_memories_owner ON memories(user_id,deleted)")
        return
    with connect() as db:
        db.executescript("""
        CREATE TABLE IF NOT EXISTS conversations (id TEXT PRIMARY KEY, user_id TEXT NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
        CREATE TABLE IF NOT EXISTS messages (id INTEGER PRIMARY KEY AUTOINCREMENT, conversation_id TEXT NOT NULL, role TEXT NOT NULL, content TEXT NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
        CREATE TABLE IF NOT EXISTS memories (id TEXT PRIMARY KEY, user_id TEXT NOT NULL, fact TEXT NOT NULL, version INTEGER NOT NULL DEFAULT 1, deleted INTEGER NOT NULL DEFAULT 0);
        CREATE TABLE IF NOT EXISTS proposals (id TEXT PRIMARY KEY, user_id TEXT NOT NULL, content TEXT NOT NULL, confirmed INTEGER NOT NULL DEFAULT 0, ticket_id TEXT, conversation_id TEXT, active INTEGER NOT NULL DEFAULT 1);
        CREATE TABLE IF NOT EXISTS requests (id TEXT PRIMARY KEY, user_id TEXT NOT NULL, state TEXT NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
        CREATE TABLE IF NOT EXISTS idempotency (key TEXT PRIMARY KEY, body_hash TEXT NOT NULL, result TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS traces (id TEXT PRIMARY KEY, event TEXT NOT NULL, details TEXT NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
        CREATE TABLE IF NOT EXISTS active_conversations (conversation_id TEXT PRIMARY KEY, request_id TEXT NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
        CREATE INDEX IF NOT EXISTS idx_messages_conversation ON messages(conversation_id,id);
        CREATE INDEX IF NOT EXISTS idx_memories_owner ON memories(user_id,deleted);
        """)
        proposal_columns = {row[1] for row in db.execute("PRAGMA table_info(proposals)").fetchall()}
        if "conversation_id" not in proposal_columns:
            db.execute("ALTER TABLE proposals ADD COLUMN conversation_id TEXT")
        if "active" not in proposal_columns:
            db.execute("ALTER TABLE proposals ADD COLUMN active INTEGER NOT NULL DEFAULT 1")
