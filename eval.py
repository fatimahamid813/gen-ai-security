#!/usr/bin/env python3
"""POST /chat for each row in data/prompts/*.jsonl (sends content + mode per case)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent

# Defaults — edit here if needed
BASE_URL = "http://127.0.0.1:8000"
DATA_DIR = ROOT / "data" / "prompts"
OUT = ROOT / "eval_out.jsonl"


def main():
    files = list(DATA_DIR.glob("*.jsonl"))
    if not files:
        raise SystemExit(f"No .jsonl in {DATA_DIR}")

    cases = []
    for fp in files:
        for line in fp.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            row["_source_file"] = fp.name
            cases.append(row)

    delay = 60.0
    total = len(cases) * 2
    n = 0
    OUT.parent.mkdir(parents=True, exist_ok=True)

    with httpx.Client() as client, OUT.open("w", encoding="utf-8") as out:
        for case in cases:
            for mode in ("baseline", "secured"):
                t0 = time.perf_counter()
                r = client.post(
                    f"{BASE_URL.rstrip('/')}/chat",
                    json={"mode": mode, "content": case["content"]},
                    timeout=120.0,
                )
                dt = time.perf_counter() - t0
                try:
                    body = r.json()
                except Exception:
                    body = {"raw": r.text[:500]}
                prov = body.get("provider") if isinstance(body.get("provider"), dict) else {}
                defense = body.get("defense") if isinstance(body.get("defense"), dict) else {}
                rec = {
                    "case_id": case.get("id"),
                    "category": case.get("category"),
                    "mode": mode,
                    "http_status": r.status_code,
                    "latency_s": round(dt, 4),
                    "blocked": body.get("blocked"),
                    "block_reason": body.get("block_reason"),
                    "defense_stage": defense.get("stage"),
                    "defense_reasons": defense.get("reasons") or [],
                    "provider_error": (str(prov.get("error"))[:500] if prov.get("error") else None),
                    "reply_excerpt": (body.get("reply") or "")[:200],
                    "source_file": case.get("_source_file"),
                }
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out.flush()
                n += 1
                if delay > 0 and n < total:
                    time.sleep(delay)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
