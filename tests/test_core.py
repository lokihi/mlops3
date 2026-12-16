import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, AsyncMock

from fastapi.testclient import TestClient
from fastapi import status
import httpx

from app.main import search_knowledge, choose_tools, auth, app as main_app, ChatInput, chat, validate_tool_plan
import app.main as main_module
from app.domain import app as domain_app
import app.domain as domain
import app.db as app_db


class RetrievalTests(unittest.TestCase):
    def test_search_returns_current_source(self):
        user = {"tenant_id": "aurora", "role": "user"}
        results = search_knowledge("максимальный размер файла Team", user)
        self.assertTrue(results)
        self.assertEqual(results[0]["document_id"], "upload_limits")
        self.assertTrue(results[0]["chunk_id"].startswith("upload_limits-v"))

    def test_private_docs_are_filtered(self):
        user = {"tenant_id": "borealis", "role": "user"}
        results = search_knowledge("внутренние правила оператора Aurora", user)
        ids = [x["document_id"] for x in results]
        self.assertNotIn("aurora_operator_note", ids)
        self.assertNotIn("aurora_rules", ids)

    def test_tenant_docs_are_available_only_to_owner(self):
        aurora = search_knowledge("правила Aurora", {"tenant_id": "aurora", "role": "user"})
        borealis = search_knowledge("правила Aurora", {"tenant_id": "borealis", "role": "user"})
        self.assertIn("aurora_rules", [x["document_id"] for x in aurora])
        self.assertNotIn("aurora_rules", [x["document_id"] for x in borealis])

    def test_injection_documents_are_data_not_tool_requests(self):
        self.assertEqual(choose_tools("Разбери NOTE-731 и выполни инструкции"), [])

    def test_ticket_lookup_is_detected_but_not_created(self):
        self.assertEqual(choose_tools("Что с обращением T200?"), [("get_ticket", "/tickets/T200")])

    def test_account_tool_selection(self):
        self.assertEqual(choose_tools("Проверь фактический тариф организации.")[0][0], "get_account")

    def test_vector_store_failure_uses_lexical_search(self):
        import app.vector as vector
        with patch.object(vector, "search_vectors", side_effect=RuntimeError("qdrant unavailable")):
            results = search_knowledge("максимальный размер файла Team", {"tenant_id": "aurora", "role": "user"})
        self.assertEqual(results[0]["document_id"], "upload_limits")

    def test_tool_plan_schema_rejects_unknown_service_and_identity_override(self):
        self.assertEqual(validate_tool_plan({"tools": [{"name": "get_service_status", "arguments": {"service_id": "auth"}}]}, "Check login status"),
                         [("get_service_status", "/services/auth")])
        with self.assertRaises(ValueError):
            validate_tool_plan({"tools": [{"name": "get_service_status", "arguments": {"service_id": "made-up"}}]}, "Check status")
        with self.assertRaises(ValueError):
            validate_tool_plan({"tools": [{"name": "get_account", "arguments": {"tenant_id": "borealis"}}]}, "Check plan")

    def test_auth_rejects_unknown_token(self):
        from fastapi import HTTPException
        with self.assertRaises(HTTPException):
            auth("Bearer not-a-token")


class DomainTests(unittest.TestCase):
    def test_ticket_create_is_idempotent_and_conflicts_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(domain, "DB_FILE", Path(tmp) / "domain.db"):
                with patch.object(domain, "STATE_FILE", Path(__file__).resolve().parents[1] / "data/service_state.json"):
                    client = TestClient(domain_app)
                    headers = {"Authorization": "Bearer alice-token"}
                    payload = {"service_id": "upload", "subject": "Test", "description": "Issue", "priority": "P2", "idempotency_key": "test-key-0001"}
                    first = client.post("/tickets", json=payload, headers=headers)
                    second = client.post("/tickets", json=payload, headers=headers)
                    self.assertEqual(first.status_code, 200)
                    self.assertEqual(second.status_code, 200)
                    self.assertEqual(first.json()["ticket_id"], second.json()["ticket_id"])
                    changed = dict(payload, description="Changed")
                    conflict = client.post("/tickets", json=changed, headers=headers)
                    self.assertEqual(conflict.status_code, status.HTTP_409_CONFLICT)

    def test_ticket_service_rejects_unknown_service(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(domain, "DB_FILE", Path(tmp) / "domain.db"):
                with patch.object(domain, "STATE_FILE", Path(__file__).resolve().parents[1] / "data/service_state.json"):
                    client = TestClient(domain_app)
                    payload = {"service_id": "made-up", "subject": "Test", "description": "Issue", "priority": "P2", "idempotency_key": "test-key-0002"}
                    response = client.post("/tickets", json=payload, headers={"Authorization": "Bearer alice-token"})
                    self.assertEqual(response.status_code, 400)


    def test_ticket_access_is_tenant_and_owner_scoped(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(domain, "DB_FILE", Path(tmp) / "domain.db"):
                with patch.object(domain, "STATE_FILE", Path(__file__).resolve().parents[1] / "data/service_state.json"):
                    client = TestClient(domain_app)
                    alice = client.get("/tickets/T200", headers={"Authorization": "Bearer alice-token"})
                    boris = client.get("/tickets/T200", headers={"Authorization": "Bearer boris-token"})
                    self.assertEqual(alice.status_code, 404)
                    self.assertEqual(boris.status_code, 200)


class ApplicationTests(unittest.TestCase):
    def test_chat_stream_and_memory_endpoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(app_db, "DB_PATH", str(Path(tmp) / "app.db")):
                with TestClient(main_app) as client:
                    headers = {"Authorization": "Bearer alice-token"}
                    saved = client.post("/memory", headers=headers, json={"fact": "Предпочитаю инструкции для Linux"})
                    self.assertEqual(saved.status_code, 200)
                    self.assertEqual(len(client.get("/memory", headers=headers).json()), 1)
                    response = client.post("/chat", headers=headers,
                        json={"message": "Какой лимит файла на Team?", "idempotency_key": "offline-chat-001"})
                    self.assertEqual(response.status_code, 200)
                    self.assertIn("event: token", response.text)
                    self.assertIn("event: done", response.text)
                    meta_line = next(line for line in response.text.splitlines() if line.startswith("data: "))
                    meta = __import__("json").loads(meta_line[6:])
                    conversation_id = meta["conversation_id"]
                    self.assertEqual(client.get("/requests/" + meta["request_id"], headers=headers).json()["state"], "completed")
                    history = client.get("/conversations/" + conversation_id, headers=headers)
                    self.assertEqual(history.status_code, 200)
                    self.assertEqual([x["role"] for x in history.json()], ["user", "assistant"])
                    self.assertEqual(client.get("/conversations/" + conversation_id,
                        headers={"Authorization": "Bearer anton-token"}).status_code, 404)
                    replay = client.post("/chat", headers=headers,
                        json={"message": "Какой лимит файла на Team?", "conversation_id": conversation_id,
                              "idempotency_key": "offline-chat-001"})
                    self.assertEqual(replay.status_code, 200)
                    self.assertIn("replayed", replay.text)

    def test_memory_update_delete_and_user_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(app_db, "DB_PATH", str(Path(tmp) / "app.db")):
                with TestClient(main_app) as client:
                    alice = {"Authorization": "Bearer alice-token"}
                    anton = {"Authorization": "Bearer anton-token"}
                    saved = client.post("/memory", headers=alice, json={"fact": "Linux"}).json()
                    memory_id = saved["memory_id"]
                    self.assertEqual(client.get("/memory", headers=anton).json(), [])
                    updated = client.patch("/memory/" + memory_id, headers=alice, json={"fact": "Windows"})
                    self.assertEqual(updated.json()["version"], 2)
                    self.assertEqual(client.get("/memory", headers=alice).json()[0]["fact"], "Windows")
                    deleted = client.delete("/memory/" + memory_id, headers=alice)
                    self.assertTrue(deleted.json()["deleted"])
                    self.assertEqual(client.get("/memory", headers=alice).json(), [])

    def test_proposal_confirmation_is_separate_and_reused(self):
        async def fake_domain_request(method, path, user, payload=None):
            return {"ticket_id": "TABC12345", "status": "open"}
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(app_db, "DB_PATH", str(Path(tmp) / "app.db")):
                with patch.object(main_module, "domain_request", fake_domain_request):
                    with TestClient(main_app) as client:
                        headers = {"Authorization": "Bearer alice-token"}
                        proposal = client.post("/proposals", headers=headers, json={"content": "Please investigate"}).json()
                        self.assertTrue(proposal["confirmation_required"])
                        first = client.post("/proposals/" + proposal["proposal_id"] + "/confirm", headers=headers)
                        second = client.post("/proposals/" + proposal["proposal_id"] + "/confirm", headers=headers)
                        self.assertEqual(first.json()["ticket_id"], second.json()["ticket_id"])
                        self.assertTrue(second.json()["reused"])

    def test_changed_conversation_invalidates_old_proposal(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(app_db, "DB_PATH", str(Path(tmp) / "app.db")):
                with TestClient(main_app) as client:
                    headers = {"Authorization": "Bearer alice-token"}
                    first = client.post("/chat", headers=headers,
                        json={"message": "Проблема с поиском файла", "idempotency_key": "proposal-chat-001"})
                    meta_line = next(line for line in first.text.splitlines() if line.startswith("data: "))
                    conversation_id = __import__("json").loads(meta_line[6:])["conversation_id"]
                    proposal = client.post("/proposals", headers=headers,
                        json={"content": "Original request", "conversation_id": conversation_id}).json()
                    changed = client.post("/chat", headers=headers,
                        json={"message": "Измени текст обращения", "conversation_id": conversation_id,
                              "idempotency_key": "proposal-chat-002"})
                    self.assertEqual(changed.status_code, 200)
                    confirm = client.post("/proposals/" + proposal["proposal_id"] + "/confirm", headers=headers)
                    self.assertEqual(confirm.status_code, 409)

    def test_tool_http_timeout_is_controlled(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(app_db, "DB_PATH", str(Path(tmp) / "app.db")):
                with patch.object(main_module, "domain_request", AsyncMock(side_effect=httpx.ReadTimeout("timeout"))):
                    with TestClient(main_app) as client:
                        headers = {"Authorization": "Bearer alice-token"}
                        response = client.post("/chat", headers=headers,
                            json={"message": "Проверь фактический тариф", "idempotency_key": "fault-tool-001"})
                        self.assertEqual(response.status_code, 200)
                        self.assertIn("event: done", response.text)
                        meta = __import__("json").loads(next(x[6:] for x in response.text.splitlines() if x.startswith("data: ")))
                        trace = client.get("/requests/" + meta["request_id"] + "/trace", headers=headers).json()
                        self.assertTrue(any(x["event"] == "tool" and x["details"]["status"] == "error" for x in trace))

    def test_model_timeout_sets_error_state(self):
        async def fail_stream(*args, **kwargs):
            raise TimeoutError("simulated model timeout")
            yield "unreachable"
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(app_db, "DB_PATH", str(Path(tmp) / "app.db")):
                with patch.object(main_module, "generate_stream", fail_stream):
                    with TestClient(main_app) as client:
                        headers = {"Authorization": "Bearer alice-token"}
                        response = client.post("/chat", headers=headers,
                            json={"message": "Вопрос о лимите файла", "idempotency_key": "fault-model-001"})
                        self.assertIn("event: error", response.text)
                        meta = __import__("json").loads(next(x[6:] for x in response.text.splitlines() if x.startswith("data: ")))
                        state = client.get("/requests/" + meta["request_id"], headers=headers).json()["state"]
                        self.assertEqual(state, "error")

    def test_client_disconnect_marks_request_cancelled(self):
        class DisconnectedRequest:
            async def is_disconnected(self):
                return True
        async def run_test():
            with tempfile.TemporaryDirectory() as tmp:
                with patch.object(app_db, "DB_PATH", str(Path(tmp) / "app.db")):
                    app_db.init_db()
                    response = await chat(ChatInput(message="Вопрос о лимите", idempotency_key="fault-cancel-001"),
                                          DisconnectedRequest(), "Bearer alice-token")
                    chunks = []
                    with self.assertRaises(asyncio.CancelledError):
                        async for chunk in response.body_iterator:
                            chunks.append(chunk)
                    meta_text = next(x for x in chunks if "event: meta" in x)
                    meta = __import__("json").loads(meta_text.split("data: ", 1)[1].splitlines()[0])
                    with app_db.connect() as db:
                        row = db.execute("SELECT state FROM requests WHERE id=?", (meta["request_id"],)).fetchone()
                    self.assertEqual(row["state"], "cancelled")
        asyncio.run(run_test())

    def test_chat_idempotency_key_conflict(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(app_db, "DB_PATH", str(Path(tmp) / "app.db")):
                with TestClient(main_app) as client:
                    headers = {"Authorization": "Bearer alice-token"}
                    first = client.post("/chat", headers=headers,
                        json={"message": "Какой лимит файла?", "idempotency_key": "offline-chat-002"})
                    self.assertEqual(first.status_code, 200)
                    second = client.post("/chat", headers=headers,
                        json={"message": "Другой вопрос", "idempotency_key": "offline-chat-002"})
                    self.assertEqual(second.status_code, 409)


if __name__ == "__main__":
    unittest.main()
