import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]

def main():
    if not __import__('os').getenv('OPENAI_API_KEY'):
        print('OPENAI_API_KEY is not set; vector indexing skipped. Lexical fallback remains available.')
        return
    from app.vector import index_documents
    docs = [json.loads(line) for line in (ROOT / 'data/knowledge.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    count = index_documents(docs)
    print(f'Indexed {count} current document chunks.')
    from app.db import connect
    with connect() as db:
        rows = db.execute("SELECT id,user_id,fact,version FROM memories WHERE deleted=0").fetchall()
    from app.vector import rebuild_memory_index
    print(f'Rebuilt {rebuild_memory_index([dict(row) for row in rows])} memory vectors.')

if __name__ == '__main__':
    main()
