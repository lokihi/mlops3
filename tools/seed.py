import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    for name in ("knowledge.jsonl", "service_state.json", "cases_dev.jsonl", "cases_eval.jsonl", "cases_custom.jsonl"):
        path = ROOT / "data" / name
        if not path.exists():
            raise SystemExit(f"Missing fixture: {path}")
    if not os.getenv("OPENAI_API_KEY"):
        print("Fixtures are present. No embedding key: lexical retrieval will be used.")
        return
    documents = [json.loads(line) for line in (ROOT / "data/knowledge.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    from app.vector import index_documents, rebuild_memory_index
    from app.db import connect, init_db
    init_db()
    count = index_documents(documents)
    with connect() as db:
        memories = [dict(row) for row in db.execute("SELECT id,user_id,fact,version FROM memories WHERE deleted=0").fetchall()]
    memory_count = rebuild_memory_index(memories)
    print(f"Seed complete: {count} current document chunks and {memory_count} active memory vectors.")
    print("Existing conversations, tickets and runtime state were preserved.")


if __name__ == "__main__":
    main()
