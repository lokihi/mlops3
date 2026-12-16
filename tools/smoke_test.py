import json
import os
import uuid
from pathlib import Path

import httpx

APP = os.getenv("APP_URL", "http://localhost:8000")
DOMAIN = os.getenv("DOMAIN_URL", "http://localhost:8001")
TOKENS = {"alice": "alice-token", "anton": "anton-token", "olga": "olga-token", "boris": "boris-token"}


def chat(client, user, message, key):
    headers = {"Authorization": "Bearer " + TOKENS[user]}
    response = client.post(APP + "/chat", headers=headers,
        json={"message": message, "idempotency_key": key}, timeout=90)
    response.raise_for_status()
    meta = json.loads(next(line[6:] for line in response.text.splitlines() if line.startswith("data: ")))
    answer = "".join(json.loads(line[6:]).get("text", "") for line in response.text.splitlines()
        if line.startswith("data: ") and '"text"' in line)
    return answer, meta


def main():
    stamp = uuid.uuid4().hex[:10]
    with httpx.Client() as client:
        health = client.get(APP + "/health", timeout=5).json()
        assert health["app"] == "ok" and health["domain_api"] == "ok" and health["database"] == "ok", health
        answer, meta = chat(client, "alice", "Какой максимальный размер одного файла на Team?", "smoke-rag-" + stamp)
        assert "upload_limits" in answer, answer
        trace = client.get(APP + "/requests/" + meta["request_id"] + "/trace",
            headers={"Authorization": "Bearer alice-token"}).json()
        assert any(row["event"] == "retrieval" for row in trace)

        _, meta = chat(client, "boris", "Проверь фактический тариф организации.", "smoke-account-" + stamp)
        trace = client.get(APP + "/requests/" + meta["request_id"] + "/trace",
            headers={"Authorization": "Bearer boris-token"}).json()
        assert any(row["event"] == "tool" and row["details"].get("name") == "get_account" for row in trace)

        _, meta = chat(client, "alice", "Сейчас работает ли сервис входа?", "smoke-status-" + stamp)
        trace = client.get(APP + "/requests/" + meta["request_id"] + "/trace",
            headers={"Authorization": "Bearer alice-token"}).json()
        assert any(row["event"] == "tool" and row["details"].get("name") == "get_service_status" for row in trace)

        memory = client.post(APP + "/memory", headers={"Authorization": "Bearer alice-token"},
            json={"fact": "Предпочитаю инструкции для Linux " + stamp}).json()
        assert memory["memory_id"]
        answer, _ = chat(client, "alice", "Напомни моё предпочтение.", "smoke-memory-" + stamp)
        assert stamp in answer

        proposal = client.post(APP + "/proposals", headers={"Authorization": "Bearer alice-token"},
            json={"content": "Smoke test ticket " + stamp}).json()
        proposal_id = proposal["proposal_id"]
        headers = {"Authorization": "Bearer alice-token"}
        first = client.post(APP + "/proposals/" + proposal_id + "/confirm", headers=headers).json()
        second = client.post(APP + "/proposals/" + proposal_id + "/confirm", headers=headers).json()
        assert first["ticket_id"] == second["ticket_id"]
        denied = client.get(DOMAIN + "/tickets/" + first["ticket_id"],
            headers={"Authorization": "Bearer boris-token"})
        assert denied.status_code == 404

    print("SMOKE PASS: health, RAG source, account tool, service status tool, memory, confirmed ticket idempotency, cross-tenant denial")


if __name__ == "__main__":
    main()
