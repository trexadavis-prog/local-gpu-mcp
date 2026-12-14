#!/usr/bin/env python3
from __future__ import annotations

import json
import subprocess
import urllib.request
from local_jev import LocalJev, Q


def unload_all() -> None:
    for m in ["jev-local", "qwen2.5-coder:3b", "qwen2.5-coder:7b", "qwen2.5-coder:14b"]:
        req = urllib.request.Request(
            "http://127.0.0.1:11434/api/generate",
            data=json.dumps({"model": m, "keep_alive": 0}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            urllib.request.urlopen(req).read()
        except Exception:
            pass


def get_system_stats() -> tuple[str, str]:
    ps_out = subprocess.check_output(["ollama", "ps"], text=True).strip()
    free_out = subprocess.check_output(["free", "-h"], text=True).strip()
    return ps_out, free_out


def main() -> None:
    tricky_state = {
        "file": "wallet_transfer.py",
        "code": (
            "async def transfer(db, sender_id, receiver_id, amount):\n"
            "    bal = await db.get_balance(sender_id)\n"
            "    if bal >= amount:\n"
            "        await asyncio.sleep(0.01)  # audit log flush\n"
            "        await db.set_balance(sender_id, bal - amount)\n"
            "        rec_bal = await db.get_balance(receiver_id)\n"
            "        await db.set_balance(receiver_id, rec_bal + amount)\n"
            "        return True\n"
            "    return False"
        ),
    }

    questions = {
        "has_concurrency_bug": Q.boolean(
            "Does this async function contain a race condition / TOCTOU double-spend bug?"
        ),
        "bug_category": Q.choice(
            "Specific defect category",
            [
                "race_condition_toctou",
                "sql_injection",
                "memory_leak",
                "deadlock",
                "no_bug",
            ],
        ),
        "merge_decision": Q.choice(
            "Pull request merge gate verdict",
            ["block_merge", "approve_with_nit", "auto_approve"],
        ),
        "severity": Q.score(
            "Financial risk severity from 1 (safe) to 5 (critical double-spend)", 1, 5
        ),
    }

    for model in ["qwen2.5-coder:3b", "qwen2.5-coder:7b", "qwen2.5-coder:14b"]:
        unload_all()
        jev = LocalJev(model=model, keep_alive="5m")
        # 1st call: cold load + warmup
        cold_res = jev.decide(state=tricky_state, questions=questions)
        # 2nd call: warm inference latency
        warm_res = jev.decide(state=tricky_state, questions=questions)
        ps_out, free_out = get_system_stats()

        print(f"==================================================")
        print(f"MODEL: {model}")
        print(f"Cold Load + Inference: {cold_res.latency_ms:.1f} ms")
        print(f"Warm Decision Latency: {warm_res.latency_ms:.1f} ms")
        print("--- ollama ps ---")
        print(ps_out)
        print("--- free -h ---")
        print(free_out)
        print("--- Decisions ---")
        print(json.dumps(warm_res.to_dict()["decisions"], indent=2))


if __name__ == "__main__":
    main()
