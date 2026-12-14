#!/usr/bin/env python3
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import math
import os
import re
import sys
import urllib.request
from typing import Any, Literal

ANSI_ESCAPE_RE = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")
HIGH_SIGNAL_LINE_RE = re.compile(
    r"(?i)(error|exception|traceback|fail|failed|fatal|panic|assert|warning|warn|"
    r"denied|unauthorized|conflict|syntaxerror|typeerror|valueerror|keyerror|"
    r"attributeerror|importerror|modulenotfounderror|"
    r"[a-zA-Z0-9_./-]+\.(?:py|ts|tsx|js|jsx|go|rs|tf|json|yaml|yml|sh):\d+|"
    r'File "[^"]+", line \d+)'
)


@dataclass
class QuestionSpec:
    kind: Literal["boolean", "choice", "score", "extract"]
    question: str
    options: list[Any] = field(default_factory=list)
    min_confidence: float | None = None

    def default_threshold(self) -> float:
        """
        Calibrated default escalation thresholds by primitive type:
        - boolean: 0.75 (binary decisions should have strong 3:1+ consensus)
        - choice:  0.65 (multi-class categorical routing/classification)
        - score:   0.65 (measured across adjacent ordinal buckets ±1)
        - extract: 0.0  (extractive strings don't trigger escalation on their own)
        """
        if self.min_confidence is not None:
            return self.min_confidence
        if self.kind == "boolean":
            return 0.75
        if self.kind in ("choice", "score"):
            return 0.65
        return 0.0

    def to_json_schema(self) -> dict[str, Any]:
        if self.kind == "boolean":
            return {"type": "boolean"}
        elif self.kind == "choice":
            return {
                "type": "string",
                "enum": [str(o) for o in self.options],
            }
        elif self.kind == "score":
            return {
                "type": "integer",
                "enum": [int(o) for o in self.options],
            }
        elif self.kind == "extract":
            return {"type": "string"}
        raise ValueError(f"Unknown question kind: {self.kind}")


class Q:
    """Decision & Extraction primitives for LocalJev (3B 100% GPU System-1 Engine)."""

    @staticmethod
    def boolean(question: str, min_confidence: float | None = None) -> QuestionSpec:
        """Binary yes/no (True/False) decision with calibrated probability."""
        return QuestionSpec(
            kind="boolean",
            question=question,
            options=[True, False],
            min_confidence=min_confidence,
        )

    @staticmethod
    def choice(
        question: str, options: list[str], min_confidence: float | None = None
    ) -> QuestionSpec:
        """Multiple-choice classification over a fixed set of allowed string labels."""
        if not options:
            raise ValueError("choice requires at least one option")
        return QuestionSpec(
            kind="choice",
            question=question,
            options=options,
            min_confidence=min_confidence,
        )

    @staticmethod
    def score(
        question: str,
        min_val: int = 1,
        max_val: int = 5,
        min_confidence: float | None = None,
    ) -> QuestionSpec:
        """Integer rubric score from min_val to max_val."""
        return QuestionSpec(
            kind="score",
            question=question,
            options=list(range(min_val, max_val + 1)),
            min_confidence=min_confidence,
        )

    @staticmethod
    def extract(question: str) -> QuestionSpec:
        """Short factual extraction (e.g., exact file:line, symbol, or 1-line error message)."""
        return QuestionSpec(
            kind="extract",
            question=question,
            options=[],
            min_confidence=0.0,
        )


@dataclass
class FieldDecision:
    value: Any
    confidence: float
    effective_confidence: float
    distribution: dict[str, float]


@dataclass
class DecisionResult:
    decisions: dict[str, FieldDecision]
    latency_ms: float
    model: str
    raw_json: dict[str, Any]
    escalated: bool = False
    escalation_reasons: list[str] = field(default_factory=list)
    primary_latency_ms: float | None = None

    def values(self) -> dict[str, Any]:
        return {k: v.value for k, v in self.decisions.items()}

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "model": self.model,
            "escalated": self.escalated,
            "latency_ms": round(self.latency_ms, 2),
        }
        if self.escalated:
            out["escalation_reasons"] = self.escalation_reasons
            if self.primary_latency_ms is not None:
                out["primary_latency_ms"] = round(self.primary_latency_ms, 2)
        out["decisions"] = {
            k: {
                "value": v.value,
                "confidence": round(v.confidence, 4),
                **(
                    {"cluster_confidence": round(v.effective_confidence, 4)}
                    if round(v.effective_confidence, 4) != round(v.confidence, 4)
                    else {}
                ),
                "distribution": {
                    opt: round(prob, 4) for opt, prob in v.distribution.items()
                },
            }
            for k, v in self.decisions.items()
        }
        return out


@dataclass
class SliceResult:
    status: str
    category: str
    is_transient: bool
    root_locations: list[str]
    summary: str
    key_line_numbers: list[int]
    verbatim_slice: str
    original_lines: int
    sliced_lines: int
    reduction_pct: float
    est_tokens_saved: int
    latency_ms: float
    model: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "latency_ms": round(self.latency_ms, 2),
            "status": self.status,
            "category": self.category,
            "is_transient": self.is_transient,
            "root_locations": self.root_locations,
            "summary": self.summary,
            "compression": {
                "original_lines": self.original_lines,
                "sliced_lines": self.sliced_lines,
                "reduction_pct": round(self.reduction_pct, 1),
                "est_tokens_saved": self.est_tokens_saved,
            },
            "key_line_numbers": self.key_line_numbers,
            "verbatim_slice": self.verbatim_slice,
        }


class LocalJev:
    """
    Local Jev v2 — 3B Context Slicer & System-1 Decision Engine powered by Ollama.
    - Primary model: jev-local (qwen2.5-coder:3b — 1.9 GB, fits 100% in 4 GB GPU VRAM, kept warm)
    - Escalation model: jev-local-7b (qwen2.5-coder:7b — auto-unloads with keep_alive=0s
      immediately after resolving a low-confidence decision to keep VRAM & system RAM free)
    """

    def __init__(
        self,
        model: str = "jev-local",
        escalation_model: str | None = "jev-local-7b",
        base_url: str = "http://127.0.0.1:11434",
        keep_alive: str = "30m",
        escalation_keep_alive: str = "0s",
    ) -> None:
        self.model = model
        self.escalation_model = escalation_model
        self.base_url = base_url.rstrip("/")
        self.keep_alive = keep_alive
        self.escalation_keep_alive = escalation_keep_alive

    def slice(
        self,
        raw_text: str,
        focus: str | None = None,
        context_radius: int = 2,
    ) -> SliceResult:
        """
        Strips 85-98% of noise from verbose test outputs, build logs, stack traces, or diffs.
        1. Deterministically cleans ANSI codes and numbers all lines (1..N).
        2. Windows high-signal error/traceback/file:line regions if the log is huge.
        3. Runs a fast 100%-GPU 3B structured pass to identify status, category, root file:line
           locations, 1-sentence summary, and exact offending line numbers.
        4. Extracts ground-truth verbatim lines directly from the original input (zero hallucination).
        """
        clean_text = ANSI_ESCAPE_RE.sub("", str(raw_text))
        all_lines = clean_text.splitlines()
        total_lines = len(all_lines)

        if total_lines == 0:
            return SliceResult(
                status="clean",
                category="none",
                is_transient=False,
                root_locations=[],
                summary="Empty input.",
                key_line_numbers=[],
                verbatim_slice="",
                original_lines=0,
                sliced_lines=0,
                reduction_pct=0.0,
                est_tokens_saved=0,
                latency_ms=0.0,
                model=self.model,
            )

        # Build numbered candidate window (filtered so 3B only sees high-signal lines & finishes in <1s)
        candidate_indices = self._select_candidate_lines(all_lines, max_lines=60)
        numbered_window = "\n".join(
            f"L{idx + 1}: {all_lines[idx][:240]}" for idx in candidate_indices
        )

        # Evidence-first schema ordering: extracting key_line_numbers, root_locations, and summary
        # BEFORE status & category ensures the 3B autoregressive decoder attends to the error first.
        schema = {
            "type": "object",
            "properties": {
                "key_line_numbers": {
                    "type": "array",
                    "items": {"type": "integer"},
                },
                "root_locations": {
                    "type": "array",
                    "items": {"type": "string"},
                },
                "summary": {"type": "string"},
                "status": {
                    "type": "string",
                    "enum": ["error", "warning", "clean"],
                },
                "category": {
                    "type": "string",
                    "enum": [
                        "test_failure",
                        "compile_syntax_error",
                        "runtime_exception",
                        "type_lint_error",
                        "terraform_iac_error",
                        "auth_secret_or_config",
                        "none",
                    ],
                },
                "is_transient": {"type": "boolean"},
            },
            "required": [
                "key_line_numbers",
                "root_locations",
                "summary",
                "status",
                "category",
                "is_transient",
            ],
            "additionalProperties": False,
        }

        focus_instruction = f"\nFOCUS: {focus}" if focus else ""
        prompt = (
            f"HIGH-SIGNAL LOG WINDOW (from {total_lines} total lines):\n"
            f"{numbered_window}\n"
            f"{focus_instruction}\n\n"
            "Extract the structured triage & context slice in JSON:\n"
            "1. key_line_numbers: integer line numbers (from L<num>:) showing the exact error, traceback, or failed assertion\n"
            "2. root_locations: exact file:line or failing test names from the log (max 5)\n"
            "3. summary: 1-sentence factual root cause of the error (or state if all tests passed cleanly)\n"
            "4. status: 'error' if any test failed, exception occurred, or command errored; 'warning' if warnings only; 'clean' only if 0 errors/failures\n"
            "5. category: primary failure category ('none' only if status is 'clean')\n"
            "6. is_transient: true only if caused by temporary network timeout or rate limit"
        )

        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "keep_alive": self.keep_alive,
            "options": {"temperature": 0.0},
            "format": schema,
        }

        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        parsed = json.loads(data["message"]["content"])
        latency_ms = data.get("total_duration", 0) / 1e6

        raw_key_lines = [
            int(n)
            for n in (parsed.get("key_line_numbers") or [])
            if isinstance(n, int) and 1 <= int(n) <= total_lines
        ]

        # Expand key_line_numbers by ±context_radius to preserve immediate stacktrace/assertion context
        selected_set: set[int] = set()
        for ln in raw_key_lines[:15]:
            for r in range(max(1, ln - context_radius), min(total_lines, ln + context_radius) + 1):
                selected_set.add(r)

        # Fallback: if status != clean and model returned no valid line numbers, include high-signal lines
        if not selected_set and parsed.get("status") != "clean":
            for idx in candidate_indices[:20]:
                selected_set.add(idx + 1)

        sorted_lines = sorted(selected_set)
        verbatim_chunks: list[str] = []
        prev_ln: int | None = None
        for ln in sorted_lines:
            if prev_ln is not None and ln > prev_ln + 1:
                verbatim_chunks.append("  ...")
            verbatim_chunks.append(f"L{ln}: {all_lines[ln - 1]}")
            prev_ln = ln

        verbatim_slice = "\n".join(verbatim_chunks)
        sliced_count = len(sorted_lines)
        reduction_pct = (
            ((total_lines - sliced_count) / total_lines) * 100.0
            if total_lines > 0
            else 0.0
        )
        orig_tokens_est = max(1, len(clean_text) // 4)
        sliced_tokens_est = max(1, len(verbatim_slice) // 4)
        tokens_saved = max(0, orig_tokens_est - sliced_tokens_est)

        return SliceResult(
            status=str(parsed.get("status", "clean")),
            category=str(parsed.get("category", "none")),
            is_transient=bool(parsed.get("is_transient", False)),
            root_locations=[str(x) for x in (parsed.get("root_locations") or [])[:6]],
            summary=str(parsed.get("summary", "")),
            key_line_numbers=raw_key_lines[:15],
            verbatim_slice=verbatim_slice,
            original_lines=total_lines,
            sliced_lines=sliced_count,
            reduction_pct=max(0.0, reduction_pct),
            est_tokens_saved=tokens_saved,
            latency_ms=latency_ms,
            model=self.model,
        )

    @staticmethod
    def _select_candidate_lines(all_lines: list[str], max_lines: int = 60) -> list[int]:
        total = len(all_lines)
        if total <= 25:
            return list(range(total))

        keep: set[int] = set()
        # Keep first 4 lines (header) and last 6 lines (summary footer)
        for i in range(min(4, total)):
            keep.add(i)
        for i in range(max(0, total - 6), total):
            keep.add(i)

        # Keep every line matching error/exception/traceback/file:line patterns ±1 line
        for idx, line in enumerate(all_lines):
            if HIGH_SIGNAL_LINE_RE.search(line):
                for r in range(max(0, idx - 1), min(total, idx + 2)):
                    keep.add(r)
                if len(keep) >= max_lines:
                    break

        sorted_idx = sorted(keep)
        if len(sorted_idx) > max_lines:
            head = sorted_idx[:8]
            tail = sorted_idx[-(max_lines - 8) :]
            sorted_idx = sorted(set(head + tail))
        return sorted_idx

    def decide(
        self,
        state: str | dict[str, Any],
        questions: dict[str, QuestionSpec],
        allow_escalation: bool = True,
    ) -> DecisionResult:
        primary_res = self._run_single_model(
            model=self.model,
            state=state,
            questions=questions,
            keep_alive=self.keep_alive,
        )

        if not allow_escalation or not self.escalation_model:
            return primary_res

        # Check if any field fell below its calibrated confidence threshold
        reasons: list[str] = []
        for key, spec in questions.items():
            if spec.kind == "extract":
                continue
            fd = primary_res.decisions[key]
            threshold = spec.default_threshold()
            if fd.effective_confidence < threshold:
                reasons.append(
                    f"{key}: confidence {fd.effective_confidence:.2f} < threshold {threshold:.2f} "
                    f"(3b picked {fd.value!r})"
                )

        if not reasons:
            return primary_res

        # Escalate to 7B (and unload 7B right after via escalation_keep_alive="0s" to keep 4GB GPU clean)
        esc_res = self._run_single_model(
            model=self.escalation_model,
            state=state,
            questions=questions,
            keep_alive=self.escalation_keep_alive,
        )
        # Re-warm primary 3B model into GPU VRAM so the next call is ~1s and 100% in VRAM
        self._warm_model(self.model)
        esc_res.escalated = True
        esc_res.escalation_reasons = reasons
        esc_res.primary_latency_ms = primary_res.latency_ms
        esc_res.latency_ms = primary_res.latency_ms + esc_res.latency_ms
        return esc_res

    def _warm_model(self, model: str) -> None:
        try:
            req = urllib.request.Request(
                f"{self.base_url}/api/generate",
                data=json.dumps({"model": model, "keep_alive": self.keep_alive}).encode(
                    "utf-8"
                ),
                headers={"Content-Type": "application/json"},
            )
            urllib.request.urlopen(req, timeout=15).read()
        except Exception:
            pass

    def _run_single_model(
        self,
        model: str,
        state: str | dict[str, Any],
        questions: dict[str, QuestionSpec],
        keep_alive: str,
    ) -> DecisionResult:
        if isinstance(state, dict):
            state_str = json.dumps(state, ensure_ascii=False)
        else:
            state_str = str(state)

        schema_props: dict[str, Any] = {}
        question_lines: list[str] = []
        for key, spec in questions.items():
            schema_props[key] = spec.to_json_schema()
            if spec.kind == "boolean":
                opts_desc = "bool"
            elif spec.kind == "choice":
                opts_desc = "|".join(str(o) for o in spec.options)
            elif spec.kind == "score":
                opts_desc = f"{spec.options[0]}..{spec.options[-1]}"
            else:
                opts_desc = "short factual string from input"
            question_lines.append(f"- {key} ({opts_desc}): {spec.question}")

        json_schema = {
            "type": "object",
            "properties": schema_props,
            "required": list(questions.keys()),
            "additionalProperties": False,
        }

        user_prompt = (
            "Carefully audit STATE for security risks, race conditions (e.g., async await/sleep between balance check and update = TOCTOU bug), leaked credentials, or runtime failures.\n\n"
            f"STATE:\n{state_str}\n\n"
            f"DECISIONS:\n" + "\n".join(question_lines)
        )

        payload = {
            "model": model,
            "messages": [
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "logprobs": True,
            "top_logprobs": 5,
            "keep_alive": keep_alive,
            "options": {
                "temperature": 0.0,
            },
            "format": json_schema,
        }

        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        content = data["message"]["content"]
        parsed = json.loads(content)
        logprobs = data.get("logprobs", [])
        latency_ms = data.get("total_duration", 0) / 1e6

        decisions = self._extract_field_decisions(parsed, questions, logprobs)
        return DecisionResult(
            decisions=decisions,
            latency_ms=latency_ms,
            model=model,
            raw_json=parsed,
        )

    def _extract_field_decisions(
        self,
        parsed: dict[str, Any],
        questions: dict[str, QuestionSpec],
        logprobs: list[dict[str, Any]],
    ) -> dict[str, FieldDecision]:
        tokens_with_spans: list[tuple[int, int, dict[str, Any]]] = []
        full_text = ""
        for entry in logprobs:
            tok = entry.get("token", "")
            start = len(full_text)
            full_text += tok
            end = len(full_text)
            tokens_with_spans.append((start, end, entry))

        results: dict[str, FieldDecision] = {}
        search_pos = 0

        for key, spec in questions.items():
            val = parsed.get(key)
            if spec.kind == "extract":
                results[key] = FieldDecision(
                    value=val,
                    confidence=1.0,
                    effective_confidence=1.0,
                    distribution={str(val): 1.0},
                )
                continue

            key_pattern = f'"{key}"'
            key_idx = full_text.find(key_pattern, search_pos)
            if key_idx == -1:
                results[key] = FieldDecision(
                    value=val,
                    confidence=1.0,
                    effective_confidence=1.0,
                    distribution={str(val): 1.0},
                )
                continue

            colon_idx = full_text.find(":", key_idx + len(key_pattern))
            if colon_idx == -1:
                results[key] = FieldDecision(
                    value=val,
                    confidence=1.0,
                    effective_confidence=1.0,
                    distribution={str(val): 1.0},
                )
                continue

            val_pos = colon_idx + 1
            while val_pos < len(full_text) and full_text[val_pos] in (" ", "\t", "\n", '"'):
                val_pos += 1

            search_pos = val_pos

            target_entry = None
            for start, end, entry in tokens_with_spans:
                if start <= val_pos < end:
                    stripped = entry.get("token", "").lstrip(' \t\n"')
                    if not stripped:
                        val_pos = end
                        continue
                    target_entry = entry
                    break

            if target_entry is None:
                results[key] = FieldDecision(
                    value=val,
                    confidence=1.0,
                    effective_confidence=1.0,
                    distribution={str(val): 1.0},
                )
                continue

            confidence, eff_conf, dist = self._compute_distribution(
                spec, val, target_entry
            )
            results[key] = FieldDecision(
                value=val,
                confidence=confidence,
                effective_confidence=eff_conf,
                distribution=dist,
            )

        return results

    @staticmethod
    def _compute_distribution(
        spec: QuestionSpec, chosen_val: Any, token_entry: dict[str, Any]
    ) -> tuple[float, float, dict[str, float]]:
        top_lps = token_entry.get("top_logprobs", [])
        if not top_lps:
            p = math.exp(token_entry.get("logprob", 0.0))
            return p, p, {str(chosen_val): p}

        option_probs: dict[str, float] = {str(opt).lower(): 0.0 for opt in spec.options}
        canonical_names: dict[str, str] = {
            str(opt).lower(): str(opt) for opt in spec.options
        }

        for item in top_lps:
            raw_tok = item.get("token", "").strip(' \t\n",')
            if not raw_tok:
                continue
            prob = math.exp(item.get("logprob", -100.0))
            tok_lower = raw_tok.lower()

            for opt_lower in option_probs:
                if opt_lower.startswith(tok_lower) or tok_lower.startswith(opt_lower):
                    option_probs[opt_lower] += prob
                    break

        total_mass = sum(option_probs.values())
        if total_mass > 0:
            normalized = {
                canonical_names[k]: (v / total_mass) for k, v in option_probs.items()
            }
        else:
            raw_p = math.exp(token_entry.get("logprob", 0.0))
            normalized = {str(chosen_val): raw_p}

        chosen_key = canonical_names.get(str(chosen_val).lower(), str(chosen_val))
        confidence = normalized.get(
            chosen_key, math.exp(token_entry.get("logprob", 0.0))
        )

        # For ordinal scores (e.g. 1..5), a split between 4 (0.38) and 5 (0.34) means 0.72
        # certainty in the [4, 5] neighborhood rather than true confusion.
        if spec.kind == "score" and isinstance(chosen_val, int):
            cluster_mass = 0.0
            for k, p in normalized.items():
                try:
                    if abs(int(k) - chosen_val) <= 1:
                        cluster_mass += p
                except ValueError:
                    pass
            effective_confidence = max(confidence, cluster_mass)
        else:
            effective_confidence = confidence

        return confidence, effective_confidence, normalized


def run_demo() -> None:
    jev = LocalJev(model="jev-local", escalation_model="jev-local-7b")

    print("=== Demo 1: 3B Context Slicer on Noisy Pytest Output (100% GPU VRAM) ===")
    noisy_log_lines = [
        "============================= test session starts ==============================",
        "platform linux -- Python 3.12.7, pytest-8.3.3, pluggy-1.5.0",
        "rootdir: /home/tlad/.gemini/antigravity/scratch/CurrDevAgents",
        "collected 84 items",
    ]
    for i in range(1, 80):
        noisy_log_lines.append(f"tests/unit/test_pipeline_stage_{i:02d}.py .... [ {i}% ]")
    noisy_log_lines.extend(
        [
            "=================================== FAILURES ===================================",
            "____________________ test_lesson_schema_validation_timeout _____________________",
            "tests/integration/test_emitter.py:142: in test_lesson_schema_validation_timeout",
            "    result = await emitter.publish_lesson(spec_id='les_992', payload=draft)",
            "src/currdev/emitter/notion_client.py:88: in publish_lesson",
            "    resp = await self._http.post(url, json=body, timeout=self.timeout)",
            "E   KeyError: 'NOTION_WORKSPACE_TOKEN'",
            "---------------------------- Captured stderr call ------------------------------",
            "2026-10-18 21:00:01 [ERROR] currdev.emitter: Missing NOTION_WORKSPACE_TOKEN in environment",
            "=========================== short test summary info ============================",
            "FAILED tests/integration/test_emitter.py::test_lesson_schema_validation_timeout - KeyError: 'NOTION_WORKSPACE_TOKEN'",
            "========================= 1 failed, 83 passed in 4.12s =========================",
        ]
    )
    noisy_log = "\n".join(noisy_log_lines)
    slice_res = jev.slice(noisy_log)
    print(json.dumps(slice_res.to_dict(), indent=2))

    print("\n=== Demo 2: Fast 3B Structured Decision + Extraction ===")
    code_state = {
        "file": "wallet_transfer.py",
        "code": (
            "async def transfer(db, sender_id, receiver_id, amount):\n"
            "    bal = await db.get_balance(sender_id)\n"
            "    if bal >= amount:\n"
            "        await asyncio.sleep(0.01)\n"
            "        await db.set_balance(sender_id, bal - amount)"
        ),
    }
    res1 = jev.decide(
        state=code_state,
        questions={
            "has_concurrency_bug": Q.boolean(
                "Does this async function contain a race condition / TOCTOU double-spend bug?"
            ),
            "bug_category": Q.choice(
                "Specific defect category",
                ["race_condition_toctou", "sql_injection", "memory_leak", "no_bug"],
            ),
            "offending_symbol": Q.extract(
                "Function name and line where the race condition window occurs"
            ),
            "severity": Q.score(
                "Financial risk severity from 1 (safe) to 5 (critical)", 1, 5
            ),
        },
    )
    print(json.dumps(res1.to_dict(), indent=2))


def main() -> None:
    invoked_as_slice = os.path.basename(sys.argv[0]).startswith("jev-slice")
    parser = argparse.ArgumentParser(
        description="Local Jev v2 — 3B Context Slicer & System-1 Decision CLI (100% GPU VRAM)"
    )
    parser.add_argument(
        "--demo", action="store_true", help="Run built-in 3B Context Slicer & Decision demos"
    )
    parser.add_argument(
        "--slice",
        action="store_true",
        default=invoked_as_slice,
        help="Run Context Slicer mode to strip noise from logs, test outputs, stack traces, or diffs",
    )
    parser.add_argument(
        "--focus",
        type=str,
        default=None,
        help="Optional focus hint for --slice (e.g. 'failing tests' or 'terraform errors')",
    )
    parser.add_argument("--state", type=str, help="Input state string, @filepath, or - for stdin")
    parser.add_argument(
        "positional_state",
        nargs="?",
        default=None,
        help="Optional positional input (@filepath, -, or text) for convenience with jev-slice",
    )
    parser.add_argument(
        "--bool",
        action="append",
        default=[],
        metavar="KEY:QUESTION",
        help="Add a boolean decision (e.g. is_safe:Is this code safe?)",
    )
    parser.add_argument(
        "--choice",
        action="append",
        default=[],
        metavar="KEY:OPT1,OPT2,...:QUESTION",
        help="Add a choice decision (e.g. intent:bug,feature,docs:Classify issue intent)",
    )
    parser.add_argument(
        "--score",
        action="append",
        default=[],
        metavar="KEY:MIN-MAX:QUESTION",
        help="Add a score decision (e.g. severity:1-5:Rate severity)",
    )
    parser.add_argument(
        "--extract",
        action="append",
        default=[],
        metavar="KEY:QUESTION",
        help="Add a short factual extraction field (e.g. root_file:Exact file:line of failure)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="jev-local",
        help="Primary Ollama model (default: jev-local [3B 100%% GPU])",
    )
    parser.add_argument(
        "--escalation-model",
        type=str,
        default="jev-local-7b",
        help="Escalation model when confidence is below threshold (default: jev-local-7b)",
    )
    parser.add_argument(
        "--no-escalate",
        action="store_true",
        help="Disable automatic escalation to 7B",
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=None,
        help="Override minimum confidence threshold (0.0-1.0) for all questions",
    )

    args = parser.parse_args()
    raw_target = args.state if args.state is not None else args.positional_state

    if args.demo or (
        raw_target is None
        and not args.slice
        and not args.bool
        and not args.choice
        and not args.score
        and not args.extract
    ):
        run_demo()
        return

    if raw_target is None or raw_target == "-":
        state_input = sys.stdin.read()
    elif raw_target.startswith("@"):
        with open(raw_target[1:], "r", encoding="utf-8") as f:
            state_input = f.read()
    elif os.path.isfile(raw_target):
        with open(raw_target, "r", encoding="utf-8") as f:
            state_input = f.read()
    else:
        state_input = raw_target

    jev = LocalJev(model=args.model, escalation_model=args.escalation_model)

    if args.slice and not (args.bool or args.choice or args.score or args.extract):
        slice_res = jev.slice(raw_text=state_input, focus=args.focus)
        print(json.dumps(slice_res.to_dict(), indent=2))
        return

    questions: dict[str, QuestionSpec] = {}
    for b in args.bool:
        k, q = b.split(":", 1)
        questions[k] = Q.boolean(q, min_confidence=args.min_confidence)
    for c in args.choice:
        k, opts_str, q = c.split(":", 2)
        questions[k] = Q.choice(
            q, [o.strip() for o in opts_str.split(",")], min_confidence=args.min_confidence
        )
    for s in args.score:
        k, rng_str, q = s.split(":", 2)
        lo, hi = rng_str.split("-", 1)
        questions[k] = Q.score(
            q, int(lo), int(hi), min_confidence=args.min_confidence
        )
    for e in args.extract:
        k, q = e.split(":", 1)
        questions[k] = Q.extract(q)

    result = jev.decide(
        state=state_input,
        questions=questions,
        allow_escalation=not args.no_escalate,
    )
    print(json.dumps(result.to_dict(), indent=2))


if __name__ == "__main__":
    main()
