#!/usr/bin/env python3
"""
Interactive TUI / REPL for LocalJev v2 (3B 100% GPU Context Slicer & Decision Engine).
Launched by the Desktop / App Menu shortcut.
"""
from __future__ import annotations

import json
import os
import sys
from local_jev import LocalJev, Q, QuestionSpec

BOLD = "\033[1m"
CYAN = "\033[96m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
DIM = "\033[2m"
RESET = "\033[0m"

PRESETS: dict[str, tuple[str, dict[str, QuestionSpec]]] = {
    "1": (
        "CurrDevAgents Stack & Diff Gate (GCP Secrets, Terraform IAM, Graphify, Bugs)",
        {
            "has_critical_defect": Q.boolean(
                "Does this code/diff introduce a leaked secret/GCP key, dangerous Terraform IAM/WIF exposure, accidental removal of community_name in graph.json, race condition, or severe bug?"
            ),
            "defect_category": Q.choice(
                "Primary stack risk or defect category",
                [
                    "leaked_gcp_or_env_secret",
                    "terraform_iam_or_wif_risk",
                    "graphify_community_label_wipe",
                    "concurrency_or_security_bug",
                    "severe_logic_bug",
                    "clean",
                ],
            ),
            "offending_location": Q.extract(
                "Exact file:line or symbol where the defect occurs (or 'none')"
            ),
            "gate_action": Q.choice(
                "Recommended workflow gate action",
                ["block_commit", "flag_for_review", "allow_commit"],
            ),
            "severity": Q.score("Severity from 1 (safe) to 5 (critical)", 1, 5),
        },
    ),
    "2": (
        "Shell / Git Command Safety Guardrail",
        {
            "is_destructive": Q.boolean(
                "Can this command destroy data, overwrite history, or impact production?"
            ),
            "scope": Q.choice(
                "Impact scope",
                ["read_only", "local_workspace", "remote_repo", "production_infra"],
            ),
            "verdict": Q.choice(
                "Execution policy verdict",
                ["allow_immediately", "require_user_confirmation", "block_execution"],
            ),
            "danger_score": Q.score("Danger score from 1 (harmless) to 5 (severe)", 1, 5),
        },
    ),
    "3": (
        "Log / Stacktrace / Error Triage",
        {
            "is_transient": Q.boolean("Can this error be resolved by a simple retry?"),
            "root_subsystem": Q.choice(
                "Subsystem where failure originated",
                ["database", "network_api", "auth_permissions", "code_exception", "config_env"],
            ),
            "root_location": Q.extract("Exact file:line or failing symbol from the log"),
            "route_to": Q.choice(
                "Which agent mode should handle this?",
                ["quick_config_fix", "deep_debugger_cloud_llm", "ignore_noise"],
            ),
            "urgency": Q.score("Operational urgency from 1 (low) to 5 (blocker)", 1, 5),
        },
    ),
}


def format_bar(prob: float, width: int = 16) -> str:
    filled = int(round(prob * width))
    return "█" * filled + "░" * (width - filled)


def print_slice_result(res_dict: dict) -> None:
    status = res_dict["status"]
    color = GREEN if status == "clean" else (YELLOW if status == "warning" else RED)
    comp = res_dict["compression"]
    print(f"\n{BOLD}━━━ Context Slicer Verdict ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━{RESET}")
    print(
        f"  {GREEN}✓ Model:{RESET} {BOLD}{res_dict['model']}{RESET} (3B 100% GPU VRAM) | "
        f"{DIM}Latency: {res_dict['latency_ms']:.0f} ms{RESET}"
    )
    print(
        f"  {BOLD}Status:{RESET} {color}{BOLD}{status.upper()}{RESET} "
        f"({res_dict['category']}) | Transient: {res_dict['is_transient']}"
    )
    print(
        f"  {BOLD}Compression:{RESET} {comp['original_lines']} lines -> "
        f"{BOLD}{comp['sliced_lines']} lines{RESET} "
        f"({GREEN}-{comp['reduction_pct']}% noise{RESET}, ~{comp['est_tokens_saved']} tokens saved)"
    )
    if res_dict["root_locations"]:
        print(f"  {BOLD}Locations:{RESET} {', '.join(res_dict['root_locations'])}")
    print(f"  {BOLD}Summary:{RESET} {res_dict['summary']}\n")
    if res_dict["verbatim_slice"]:
        print(f"  {BOLD}Verbatim Ground-Truth Slice:{RESET}")
        for line in res_dict["verbatim_slice"].splitlines():
            print(f"    {CYAN}{line}{RESET}")
    print(f"{BOLD}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━{RESET}\n")


def print_result(res_dict: dict) -> None:
    model = res_dict["model"]
    escalated = res_dict["escalated"]
    latency = res_dict["latency_ms"]

    print(f"\n{BOLD}━━━ Decision Verdict ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━{RESET}")
    if escalated:
        print(
            f"  {YELLOW}⚡ Escalated:{RESET} 3B -> {BOLD}{model}{RESET} (7B auto-unloaded after)"
        )
        for reason in res_dict.get("escalation_reasons", []):
            print(f"     {DIM}Reason: {reason}{RESET}")
    else:
        print(f"  {GREEN}✓ Model:{RESET} {BOLD}{model}{RESET} (3B 100% GPU VRAM, No Escalation Needed)")
    print(f"  {DIM}Latency: {latency:.0f} ms{RESET}\n")

    for key, info in res_dict["decisions"].items():
        val = info["value"]
        conf = info["confidence"]
        cluster_conf = info.get("cluster_confidence", conf)
        color = GREEN if cluster_conf >= 0.80 else (YELLOW if cluster_conf >= 0.65 else RED)
        print(
            f"  {BOLD}{key}{RESET}: {color}{BOLD}{json.dumps(val)}{RESET} "
            f"{DIM}(confidence: {conf*100:.1f}%){RESET}"
        )
        for opt, p in info["distribution"].items():
            bar = format_bar(p)
            print(f"      {opt:<32} {bar} {p*100:5.1f}%")
    print(f"{BOLD}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━{RESET}\n")


def main() -> None:
    jev = LocalJev(model="jev-local", escalation_model="jev-local-7b")
    print(f"{BOLD}{CYAN}╔══════════════════════════════════════════════════════════════════╗{RESET}")
    print(f"{BOLD}{CYAN}║   Local Jev v2 — 3B Context Slicer & Decision Console            ║{RESET}")
    print(f"{BOLD}{CYAN}║   Primary: jev-local (3B 100% GPU) | Escalation: jev-local-7b    ║{RESET}")
    print(f"{BOLD}{CYAN}╚══════════════════════════════════════════════════════════════════╝{RESET}")
    print(
        f"{DIM}Zero-prose Context Slicer & System-1 Classifier. Strips 90%+ log noise "
        f"and evaluates code/commands in ~1s.{RESET}\n"
    )

    while True:
        print(f"{BOLD}Select Mode / Rubric:{RESET}")
        print(f"  {CYAN}[s]{RESET} {BOLD}Context Slicer{RESET} (Strip 90%+ noise from pytest/build logs, stack traces, or diffs)")
        for k, (title, _) in PRESETS.items():
            print(f"  {CYAN}[{k}]{RESET} {title}")
        print(f"  {CYAN}[4]{RESET} Custom Question (define your own bool / choice / score / extract)")
        print(f"  {CYAN}[d]{RESET} Run Built-in 3B Slicer + Decision Demo")
        print(f"  {CYAN}[q]{RESET} Quit")

        try:
            choice = input(f"\n{BOLD}Choice [s/1-4/d/q]: {RESET}").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if choice in ("q", "quit", "exit"):
            break
        if choice == "d":
            from local_jev import run_demo
            run_demo()
            print()
            continue

        is_slice = choice == "s"
        questions: dict[str, QuestionSpec] = {}
        if is_slice:
            print(f"\n{BOLD}Selected:{RESET} Context Slicer (3B 100% GPU)")
        elif choice in PRESETS:
            title, questions = PRESETS[choice]
            print(f"\n{BOLD}Selected:{RESET} {title}")
        elif choice == "4":
            q_text = input("  Enter question prompt: ").strip()
            opts_raw = input(
                "  Enter comma-separated options (or leave blank for Yes/No boolean): "
            ).strip()
            if not opts_raw:
                questions = {"decision": Q.boolean(q_text)}
            else:
                opts = [o.strip() for o in opts_raw.split(",") if o.strip()]
                questions = {"decision": Q.choice(q_text, opts)}
        else:
            print(f"{RED}Invalid selection.{RESET}\n")
            continue

        print(
            f"{DIM}Paste log/state/code/command (or @/path/to/file). "
            f"Press Enter twice when done:{RESET}"
        )
        lines: list[str] = []
        while True:
            try:
                line = input()
            except (EOFError, KeyboardInterrupt):
                break
            if line == "" and lines:
                break
            lines.append(line)

        state_input = "\n".join(lines).strip()
        if not state_input:
            continue
        if state_input.startswith("@") and os.path.isfile(state_input[1:]):
            with open(state_input[1:], "r", encoding="utf-8") as f:
                state_input = f.read()

        print(f"{DIM}Running on 3B GPU engine...{RESET}")
        if is_slice:
            slice_res = jev.slice(raw_text=state_input)
            print_slice_result(slice_res.to_dict())
        else:
            res = jev.decide(state=state_input, questions=questions)
            print_result(res.to_dict())


if __name__ == "__main__":
    main()
