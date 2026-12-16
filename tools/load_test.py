import argparse
import concurrent.futures
import json
import math
import os
import statistics
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
BASE_URL = os.getenv("APP_URL", "http://localhost:8000")
TOKENS = ["alice-token", "anton-token", "boris-token", "olga-token"]
PROMPTS = [
    "Какой максимальный размер одного файла на Team?",
    "На какой срок хранится корзина на Business?",
    "Проверь фактический тариф нашей организации.",
    "Сейчас работает ли сервис входа?",
]


def percentile(values, p):
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(len(ordered) * p) - 1))
    return round(ordered[index], 4)


def one(index, config):
    prompt = PROMPTS[index % len(PROMPTS)]
    token = TOKENS[index % len(TOKENS)]
    started = time.perf_counter()
    first_text = None
    answer_chars = 0
    request_id = None
    prompt_tokens = completion_tokens = 0
    error = None
    headers = {"Authorization": "Bearer " + token}
    try:
        with httpx.stream("POST", BASE_URL + "/chat", headers=headers,
            json={"message": prompt, "idempotency_key": f"load-{config}-{index}-{uuid.uuid4().hex}"}, timeout=90) as response:
            response.raise_for_status()
            event = None
            for line in response.iter_lines():
                if line.startswith("event: "):
                    event = line[7:]
                elif line.startswith("data: "):
                    data = json.loads(line[6:])
                    if event == "meta":
                        request_id = data.get("request_id")
                    elif event == "token":
                        if first_text is None:
                            first_text = time.perf_counter() - started
                        answer_chars += len(data.get("text", ""))
        if request_id:
            trace = httpx.get(BASE_URL + "/requests/" + request_id + "/trace", headers=headers, timeout=5)
            if trace.status_code == 200:
                for item in trace.json():
                    if item["event"] == "llm_usage":
                        prompt_tokens += item["details"].get("prompt_tokens", 0)
                        completion_tokens += item["details"].get("completion_tokens", 0)
    except Exception as exc:
        error = type(exc).__name__
    total = time.perf_counter() - started
    return {"index": index, "request_id": request_id, "ttft_seconds": first_text, "total_seconds": total,
            "success": error is None and answer_chars > 0, "answer_chars": answer_chars,
            "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens, "error": error}


def run_level(concurrency, count, config):
    # Warm-up is separate and excluded from the measured sample.
    warmup = one(9000 + concurrency, config)
    started = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        rows = list(pool.map(lambda i: one(i, config), range(count)))
    wall = time.perf_counter() - started
    ttft = [x["ttft_seconds"] for x in rows if x["ttft_seconds"] is not None]
    durations = [x["total_seconds"] for x in rows]
    successes = sum(x["success"] for x in rows)
    return {"concurrency": concurrency, "requests": count, "successes": successes,
        "errors": count - successes, "success_rate": round(successes / count, 4),
        "ttft_p50_seconds": percentile(ttft, .50), "ttft_p95_seconds": percentile(ttft, .95),
        "duration_p50_seconds": percentile(durations, .50), "duration_p95_seconds": percentile(durations, .95),
        "throughput_requests_per_second": round(count / wall, 4), "wall_seconds": round(wall, 4),
        "prompt_tokens": sum(x["prompt_tokens"] for x in rows),
        "completion_tokens": sum(x["completion_tokens"] for x in rows),
        "requests_with_usage": sum(bool(x["prompt_tokens"] or x["completion_tokens"]) for x in rows),
        "estimated_cost_usd": None, "warmup": warmup, "samples": rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="baseline")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--requests", type=int, default=30)
    parser.add_argument("--all-levels", action="store_true")
    args = parser.parse_args()
    levels = [1, 4, 8] if args.all_levels else [args.concurrency]
    result = {"created_at": datetime.now(timezone.utc).isoformat(), "config": args.config,
        "provider": os.getenv("OPENAI_MODEL", "extractive-fallback"),
        "provider_key_configured": bool(os.getenv("OPENAI_API_KEY")),
        "requests_per_level": args.requests,
        "note": "Fallback mode measures infrastructure only; real-provider performance requires OPENAI_API_KEY.",
        "levels": [run_level(level, args.requests, args.config) for level in levels]}
    out = ROOT / "results/load" / f"load-{args.config}-{int(time.time())}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"config": args.config, "levels": [{k: v for k, v in row.items() if k != "samples"} for row in result["levels"]]}, indent=2))
    print(f"Saved: {out.relative_to(ROOT)}")

if __name__ == "__main__":
    main()
