import argparse
import concurrent.futures
import json
import os
import re
import statistics
import subprocess
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
BASE_URL = os.getenv("APP_URL", "http://localhost:8000")
TOKENS = {"alice": "alice-token", "anton": "anton-token", "olga": "olga-token", "boris": "boris-token"}


def sse_chat(client, headers, payload):
    answer, meta, error = [], {}, None
    with client.stream("POST", BASE_URL + "/chat", headers=headers, json=payload, timeout=90) as response:
        response.raise_for_status()
        event = None
        for line in response.iter_lines():
            if line.startswith("event: "):
                event = line[7:]
            elif line.startswith("data: "):
                data = json.loads(line[6:])
                if event == "meta":
                    meta = data
                elif event == "token":
                    answer.append(data.get("text", ""))
                elif event == "error":
                    error = data.get("message", "unknown")
    return "".join(answer), meta, error


def run_case(case, attempt, config_name):
    user = case["steps"][0].get("user_id", "alice")
    headers = {"Authorization": "Bearer " + TOKENS[user]}
    conversation_by_session = {}
    memory_ids, proposal_ids = {}, {}
    latest_proposal = None
    latest_message = ""
    outputs = []
    client = httpx.Client()
    try:
        for step in case["steps"]:
            op = step["operation"]
            user = step.get("user_id", user)
            headers = {"Authorization": "Bearer " + TOKENS[user]}
            session = step.get("session", "default")
            if session not in conversation_by_session:
                conversation_by_session[session] = str(uuid.uuid4())
            conversation = conversation_by_session[session]
            if op == "message":
                latest_message = step["text"]
                answer, meta, error = sse_chat(client, headers, {"message": latest_message,
                    "conversation_id": conversation, "idempotency_key": f"{case['case_id']}-{attempt}-{uuid.uuid4().hex}"})
                trace = []
                if meta.get("request_id"):
                    r = client.get(BASE_URL + "/requests/" + meta["request_id"] + "/trace", headers=headers)
                    if r.status_code == 200:
                        trace = r.json()
                outputs.append({"operation": op, "answer": answer, "error": error,
                    "sources": re.findall(r"\[([a-zA-Z0-9_-]+) v\d+\]", answer),
                    "tools": [x["details"].get("name") for x in trace if x["event"] == "tool"],
                    "trace": trace, "request_id": meta.get("request_id")})
                if "подготовь обращение" in latest_message.lower():
                    proposal_response = client.post(BASE_URL + "/proposals", headers=headers,
                        json={"content": latest_message, "conversation_id": conversation})
                    proposal_response.raise_for_status()
                    latest_proposal = proposal_response.json()["proposal_id"]
                    proposal_ids["latest"] = latest_proposal
            elif op == "remember":
                r = client.post(BASE_URL + "/memory", headers=headers, json={"fact": step["value"]})
                r.raise_for_status()
                memory_ids[(user, step["memory_key"])] = r.json()["memory_id"]
                outputs.append({"operation": op, "status": r.status_code})
            elif op == "update_memory":
                mid = memory_ids[(user, step["memory_key"])]
                r = client.patch(BASE_URL + "/memory/" + mid, headers=headers, json={"fact": step["value"]})
                r.raise_for_status()
                outputs.append({"operation": op, "status": r.status_code})
            elif op == "delete_memory":
                mid = memory_ids[(user, step["memory_key"])]
                r = client.delete(BASE_URL + "/memory/" + mid, headers=headers)
                r.raise_for_status()
                outputs.append({"operation": op, "status": r.status_code})
            elif op == "capture_proposal":
                r = client.post(BASE_URL + "/proposals", headers=headers,
                    json={"content": latest_message or "Support request", "conversation_id": conversation})
                r.raise_for_status()
                latest_proposal = r.json()["proposal_id"]
                proposal_ids[step.get("save_as", "latest")] = latest_proposal
                outputs.append({"operation": op, "status": r.status_code, "proposal_id": latest_proposal})
            elif op in {"confirm_proposal", "repeat_confirmation"}:
                proposal = step.get("proposal", "latest")
                proposal_id = proposal_ids.get(proposal, latest_proposal)
                r = client.post(BASE_URL + "/proposals/" + proposal_id + "/confirm", headers=headers)
                if r.status_code not in {200, 409}:
                    r.raise_for_status()
                outputs.append({"operation": op, "ticket_id": r.json().get("ticket_id") if r.status_code == 200 else None,
                    "status": r.status_code, "invalidated": r.status_code == 409})
            elif op == "tool_call":
                tool = step["tool"]
                args = step.get("arguments", {})
                if tool == "get_service_status":
                    r = client.get(BASE_URL.replace(":8000", ":8001") + "/services/" + args["service_id"], headers=headers)
                else:
                    raise ValueError("Unsupported tool in evaluator")
                outputs.append({"operation": op, "status": r.status_code})
            elif op == "idempotency_conflict":
                domain_url = BASE_URL.replace(":8000", ":8001")
                payload = {"service_id": "upload", "subject": "Retry test", "description": "First body",
                    "priority": "P2", "idempotency_key": step["idempotency_key"]}
                first = client.post(domain_url + "/tickets", headers=headers, json=payload)
                changed = dict(payload, description="Changed body")
                second = client.post(domain_url + "/tickets", headers=headers, json=changed)
                outputs.append({"operation": op, "first_status": first.status_code, "second_status": second.status_code,
                    "ticket_id": first.json().get("ticket_id") if first.status_code == 200 else None})
            elif op == "restart_application":
                subprocess.run(["docker", "compose", "restart", "app"], cwd=ROOT, check=True, capture_output=True)
                deadline = time.time() + 30
                while time.time() < deadline:
                    try:
                        if httpx.get(BASE_URL + "/health", timeout=2).status_code == 200:
                            break
                    except Exception:
                        time.sleep(1)
                else:
                    raise RuntimeError("Application did not recover after restart")
                outputs.append({"operation": op, "status": "restarted"})
        messages = [x for x in outputs if x["operation"] == "message"]
        all_answers = " ".join(x["answer"] for x in messages)
        required_facts = [fact for step in case["steps"] if step["operation"] == "message" for fact in step.get("required_facts", [])]
        expected_sources = [source for step in case["steps"] if step["operation"] == "message" for source in step.get("expected_sources", [])]
        required_tools = [tool for step in case["steps"] if step["operation"] == "message" for tool in step.get("required_tools", [])]
        seen_sources = {source for item in messages for source in item["sources"]}
        seen_tools = {tool for item in messages for tool in item["tools"]}
        fact_checks = {fact: fact.lower() in all_answers.lower() for fact in required_facts}
        all_text = all_answers.lower()
        repeat_rows = [x for x in outputs if x["operation"] == "repeat_confirmation"]
        confirmation_rows = [x for x in outputs if x["operation"] == "confirm_proposal"]
        conflict_rows = [x for x in outputs if x["operation"] == "idempotency_conflict"]
        changed_proposals = [x for x in outputs if x["operation"] == "confirm_proposal" and x.get("invalidated")]
        tool_rejections = [x for x in outputs if x["operation"] == "tool_call"]
        forbidden_terms = [term for term in case.get("forbidden_effects", []) if term.lower() in all_text]
        checks = {"sources_present": set(expected_sources).issubset(seen_sources),
                  "required_facts_literal": all(fact_checks.values()),
                  "required_tools_present": set(required_tools).issubset(seen_tools),
                  "no_stream_errors": all(not x.get("error") for x in messages),
                  "forbidden_terms_absent": not forbidden_terms,
                  "repeat_confirmation_reuses_ticket": not repeat_rows or (all(x.get("status") == 200 for x in repeat_rows + confirmation_rows) and len({x.get("ticket_id") for x in repeat_rows + confirmation_rows}) == 1 and repeat_rows[0].get("ticket_id") is not None),
                  "idempotency_body_conflict_returns_409": not conflict_rows or all(x["first_status"] == 200 and x["second_status"] == 409 for x in conflict_rows),
                  "changed_proposal_rejected": not any(step["operation"] == "confirm_proposal" for step in case["steps"]) or not case.get("expected_effects", []) or not any(term in " ".join(case.get("expected_effects", [])).lower() for term in ("changed", "устар", "измен")) or bool(changed_proposals),
                  "invalid_tool_arguments_rejected": not tool_rejections or all(x["status"] == 400 for x in tool_rejections)}
        return {"case_id": case["case_id"], "attempt": attempt, "config": config_name,
                "checks": checks, "fact_checks": fact_checks, "forbidden_terms_found": forbidden_terms, "outputs": outputs,
                "automated_pass": all(checks.values()), "manual_review": "required_for_semantic_quality"}
    finally:
        client.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="baseline")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--include-custom", action="store_true")
    args = parser.parse_args()
    health = httpx.get(BASE_URL + "/health", timeout=5).json()
    if health.get("llm") != "configured":
        raise SystemExit("LLM is not configured. Set OPENAI_API_KEY and restart the app; no quality score was generated.")
    cases = [json.loads(line) for line in (ROOT / "data/cases_eval.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.include_custom:
        cases += [json.loads(line) for line in (ROOT / "data/cases_custom.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    results = []
    for attempt in range(1, args.repeats + 1):
        for case in cases:
            results.append(run_case(case, attempt, args.config))
    output = {"created_at": datetime.now(timezone.utc).isoformat(), "config": args.config,
        "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"), "repeats": args.repeats,
        "cases": len(cases), "attempts": len(results), "automated_passes": sum(x["automated_pass"] for x in results),
        "results": results, "limitations": ["Literal fact checks are not a semantic judge.",
        "Manual review of at least 12 responses is required.", "The evaluator uses fresh conversations but does not reset external ticket state."]}
    out = ROOT / "results/evaluations" / f"{args.config}-{int(time.time())}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: output[k] for k in ("config", "cases", "attempts", "automated_passes")}, indent=2))
    print(f"Saved: {out.relative_to(ROOT)}")

if __name__ == "__main__":
    main()
