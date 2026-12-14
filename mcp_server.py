#!/usr/bin/env python3
"""
Stdio JSON-RPC 2.0 MCP Server for LocalJev v2 (3B 100% GPU Context Slicer & Decision Engine).
Exposes two read-only tools to Google Antigravity and Claude Code:
1. `jev_slice`: Strips 85-98% of noise from verbose test logs, build outputs, stack traces,
   or diffs in ~1s on GPU, returning only the exact verbatim failing lines, file:line pointers,
   and a 1-sentence factual diagnosis.
2. `jev_decide`: Evaluates code diffs, commands, or logs using structured boolean/choice/score/extract
   primitives with calibrated probabilities.

Because these tools are strictly read-only and NEVER edit files or generate code, they are
100% immune to corrupting your codebase while saving thousands of cloud context tokens.
"""
from __future__ import annotations

import json
import sys
from typing import Any
from local_jev import LocalJev, Q, QuestionSpec

jev = LocalJev(model="jev-local", escalation_model="jev-local-7b")

TOOLS = [
    {
        "name": "jev_slice",
        "description": (
            "Local GPU 3B Context Slicer & Noise Stripper (zero cloud tokens, ~1s, 100% GPU VRAM). "
            "Use this to compress noisy pytest/vitest/build logs, stack traces, or large diffs "
            "into exact verbatim error lines, root file:line locations, and a 1-sentence diagnosis "
            "before reading huge logs into cloud context."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "raw_text": {
                    "type": "string",
                    "description": "The raw log output, stack trace, test runner output, or git diff to slice.",
                },
                "focus": {
                    "type": "string",
                    "description": "Optional focus hint (e.g., 'failing tests', 'terraform errors', 'auth exceptions').",
                },
                "context_radius": {
                    "type": "integer",
                    "default": 2,
                    "description": "Number of surrounding verbatim context lines to include around each key error line (default: 2).",
                },
            },
            "required": ["raw_text"],
        },
    },
    {
        "name": "jev_decide",
        "description": (
            "Local GPU System-1 Decision & Classification Engine (3B primary + 7B auto-escalation, zero cloud tokens, read-only). "
            "Use this to classify code diffs, triage logs/errors, check command safety, or make "
            "structured boolean/choice/score/extract routing decisions with calibrated probabilities. "
            "Do NOT use for code generation."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "state": {
                    "type": "string",
                    "description": "The text, code snippet, git diff, command, or JSON state to evaluate.",
                },
                "boolean_questions": {
                    "type": "object",
                    "additionalProperties": {"type": "string"},
                    "description": "Map of field_name -> yes/no question string.",
                },
                "choice_questions": {
                    "type": "object",
                    "additionalProperties": {
                        "type": "object",
                        "properties": {
                            "question": {"type": "string"},
                            "options": {"type": "array", "items": {"type": "string"}},
                        },
                        "required": ["question", "options"],
                    },
                    "description": "Map of field_name -> {question, options: [...]}.",
                },
                "score_questions": {
                    "type": "object",
                    "additionalProperties": {"type": "string"},
                    "description": "Map of field_name -> 1-to-5 rubric question string.",
                },
                "extract_questions": {
                    "type": "object",
                    "additionalProperties": {"type": "string"},
                    "description": "Map of field_name -> short factual extraction question (e.g. exact file:line or symbol).",
                },
                "allow_escalation": {
                    "type": "boolean",
                    "default": True,
                    "description": "Whether to auto-escalate from 3B to 7B if confidence is below threshold.",
                },
            },
            "required": ["state"],
        },
    },
]


def handle_call_tool(params: dict[str, Any]) -> dict[str, Any]:
    name = params.get("name")
    args = params.get("arguments", {})

    if name == "jev_slice":
        raw_text = str(args.get("raw_text", ""))
        focus = args.get("focus")
        context_radius = int(args.get("context_radius", 2))
        slice_res = jev.slice(
            raw_text=raw_text,
            focus=str(focus) if focus else None,
            context_radius=context_radius,
        )
        return {
            "content": [
                {
                    "type": "text",
                    "text": json.dumps(slice_res.to_dict(), indent=2),
                }
            ],
            "isError": False,
        }

    if name != "jev_decide":
        return {
            "content": [{"type": "text", "text": f"Unknown tool: {name}"}],
            "isError": True,
        }

    state = args.get("state", "")
    questions: dict[str, QuestionSpec] = {}

    for k, q in (args.get("boolean_questions") or {}).items():
        questions[k] = Q.boolean(str(q))

    for k, spec in (args.get("choice_questions") or {}).items():
        questions[k] = Q.choice(
            str(spec.get("question", "")),
            [str(o) for o in spec.get("options", [])],
        )

    for k, q in (args.get("score_questions") or {}).items():
        questions[k] = Q.score(str(q), 1, 5)

    for k, q in (args.get("extract_questions") or {}).items():
        questions[k] = Q.extract(str(q))

    if not questions:
        questions["is_safe"] = Q.boolean("Is this state safe and free of defects?")

    res = jev.decide(
        state=state,
        questions=questions,
        allow_escalation=bool(args.get("allow_escalation", True)),
    )
    return {
        "content": [
            {
                "type": "text",
                "text": json.dumps(res.to_dict(), indent=2),
            }
        ],
        "isError": False,
    }


def main() -> None:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except Exception:
            continue

        method = msg.get("method")
        msg_id = msg.get("id")
        params = msg.get("params") or {}

        if method == "initialize":
            resp = {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "protocolVersion": params.get("protocolVersion", "2024-11-05"),
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "local-jev", "version": "2.0.0"},
                },
            }
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
        elif method == "notifications/initialized":
            continue
        elif method == "tools/list":
            resp = {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {"tools": TOOLS},
            }
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
        elif method == "tools/call":
            try:
                result = handle_call_tool(params)
                resp = {"jsonrpc": "2.0", "id": msg_id, "result": result}
            except Exception as e:
                resp = {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "content": [{"type": "text", "text": f"Error: {e}"}],
                        "isError": True,
                    },
                }
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
        elif msg_id is not None:
            resp = {"jsonrpc": "2.0", "id": msg_id, "result": {}}
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
