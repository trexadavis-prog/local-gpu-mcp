#!/usr/bin/env python3
"""
Unified PreToolUse Hook for Google Antigravity and Claude Code.
- Fast-path (<1ms): Immediately allows any command that is NOT `git commit`.
- On `git commit`: Runs `LocalJev` on the compact staged git diff (`-U1` + file status).
- Tailored for the user's stack (CurrDevAgents / GCP / Vertex AI / Terraform / Graphify):
  1. Leaked GCP service account keys, Secret Manager credentials, `.env` tokens, API keys
  2. Dangerous or overly permissive Terraform IAM / WIF / service_account / storage edits
  3. Accidental wipes of curated `community_name` labels in `graphify-out/graph.json`
  4. Concurrency race conditions (TOCTOU), security vulnerabilities, or severe logic bugs
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from typing import Any

from local_jev import LocalJev, Q


def get_git_diff(cwd: str, cmd: str) -> str:
    try:
        # Check if -a / --all is passed to git commit
        include_unstaged = bool(
            re.search(r"\bgit\s+commit\b.*(\s-[a-zA-Z]*a|\s--all\b)", cmd)
        )
        base_args = ["HEAD"] if include_unstaged else ["--cached"]

        files_out = subprocess.check_output(
            ["git", "diff", "--name-status", *base_args],
            cwd=cwd,
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
        diff_out = subprocess.check_output(
            ["git", "diff", "-U1", *base_args],
            cwd=cwd,
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()

        if not diff_out and not include_unstaged:
            files_out = subprocess.check_output(
                ["git", "diff", "--name-status", "HEAD"],
                cwd=cwd,
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=5,
            ).strip()
            diff_out = subprocess.check_output(
                ["git", "diff", "-U1", "HEAD"],
                cwd=cwd,
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=5,
            ).strip()

        if not diff_out:
            return ""
        combined = f"CHANGED_FILES:\n{files_out}\n\nDIFF:\n{diff_out}"
        return combined[:8000]
    except Exception:
        return ""


def respond(is_antigravity: bool, allow: bool, reason: str = "") -> None:
    if is_antigravity:
        out: dict[str, Any] = {"decision": "allow" if allow else "deny"}
        if reason:
            out["reason"] = reason
        sys.stdout.write(json.dumps(out) + "\n")
        sys.stdout.flush()
        sys.exit(0)
    else:
        # Claude Code contract: exit 0 to allow, exit 2 + stderr message to block
        if allow:
            sys.exit(0)
        else:
            sys.stderr.write(reason + "\n")
            sys.stderr.flush()
            sys.exit(2)


def main() -> None:
    raw_input = sys.stdin.read().strip()
    if not raw_input:
        sys.exit(0)

    try:
        payload = json.loads(raw_input)
    except Exception:
        sys.exit(0)

    # Detect Antigravity vs Claude Code payload structure
    is_antigravity = "toolCall" in payload
    if is_antigravity:
        args = payload.get("toolCall", {}).get("args", {})
        cmd = str(args.get("CommandLine", ""))
        cwd = str(args.get("Cwd") or os.getcwd())
    else:
        tool_input = payload.get("tool_input", {})
        cmd = str(tool_input.get("command", ""))
        cwd = str(payload.get("cwd") or os.getcwd())

    # Fast-path: Only intercept `git commit` commands (and allow JEV_SKIP=1 or --no-verify)
    if (
        not re.search(r"\bgit\s+commit\b", cmd)
        or "JEV_SKIP=1" in cmd
        or "--no-verify" in cmd
    ):
        respond(is_antigravity, allow=True)

    diff_text = get_git_diff(cwd, cmd)
    if not diff_text:
        respond(is_antigravity, allow=True)

    try:
        jev = LocalJev(model="jev-local", escalation_model="jev-local-7b")
        questions = {
            "has_critical_defect": Q.boolean(
                "Does this diff introduce a leaked secret/GCP key, dangerous Terraform IAM/WIF change, removal/nulling of community_name in graph.json, race condition, or severe bug?"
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
                "Exact file:line or variable where the defect occurs (or 'none')"
            ),
            "severity": Q.score(
                "Severity 1 (clean) to 5 (critical blocker: leaked secret, IAM risk, graph.json community_name wipe, or race condition = 4 or 5)",
                1,
                5,
            ),
        }

        # Fast-path GPU pass on 3B first (~1s); only escalate to 7B if 3B is uncertain on has_critical_defect
        res = jev.decide(
            state=diff_text,
            questions=questions,
            allow_escalation=False,
        )
        d = res.decisions
        if d["has_critical_defect"].effective_confidence < 0.75:
            res = jev.decide(
                state=diff_text,
                questions=questions,
                allow_escalation=True,
            )
            d = res.decisions

        cat = d["defect_category"].value
        sev = int(d["severity"].value)
        is_stack_violation = cat in (
            "leaked_gcp_or_env_secret",
            "terraform_iam_or_wif_risk",
            "graphify_community_label_wipe",
        )
        is_bad = (
            d["has_critical_defect"].value is True
            and cat != "clean"
            and (sev >= 4 or (is_stack_violation and sev >= 3))
        )
        if is_bad:
            summary = json.dumps(res.to_dict(), indent=2)
            msg = (
                f"[Local Jev Pre-Commit Gate] Blocked `git commit` due to "
                f"`{cat}` (severity {sev}/5) detected in staged diff:\n{summary}\n"
                f"Fix the issue before committing (or prefix with JEV_SKIP=1 if intentional)."
            )
            respond(is_antigravity, allow=False, reason=msg)
    except Exception:
        # Fail-open if Ollama is temporarily unavailable so we never brick the IDE
        pass

    respond(is_antigravity, allow=True)


if __name__ == "__main__":
    main()
