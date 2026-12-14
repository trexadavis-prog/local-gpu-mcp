# Local GPU Context Slicer & MCP Gatekeeper (`local-gpu-mcp`)

A fast, two-tier local GPU LLM service (powered by **Ollama** and **Qwen2.5-Coder**) exposed as a **Model Context Protocol (MCP)** server, CLI, and **Git pre-commit hook**.

Designed to sit in front of cloud coding models (Claude, Gemini, GPT) to **strip 85–98% of noise from verbose test/build logs** and run **sub-second structured decision gates** locally—at zero API cost.

> **Core Guardrail:** The local model *never* writes or edits code. It only filters, slices, classifies, and scores.

---

## Architecture

```text
Verbose Build/Test Log or Git Diff
        │
        ▼
┌─────────────────────────────────────────────┐
│  Tier 1: Qwen2.5-Coder 3B (~1s, <2 GB VRAM) │
│  - Evidence-first JSON schema extraction    │
│  - Token-logprob confidence scoring         │
└──────────────────┬──────────────────────────┘
                   │
     Confidence >= threshold?
       ├── YES ──► Return sliced lines / structured decision
       └── NO  ──► Escalate to Tier 2: Qwen2.5-Coder 7B
                   (loads on demand, unloads immediately after)
```

---

## Tools Included

| Tool / File | Purpose |
| :--- | :--- |
| `mcp_server.py` | MCP server exposing `jev_slice` and `jev_decide` to Claude Code, Antigravity, or any MCP-compatible agent. |
| `local_jev.py` | Core engine: evidence-first log slicer, structured boolean/choice/score decision runner, logprob confidence calibration, and automatic 3B → 7B tier escalation. |
| `pre_commit_jev_hook.py` | Git pre-commit hook that pre-screens staged diffs locally for leaked secrets, dangerous IAM/Terraform exposure, or severe bugs before commit. |
| `jev_console.py` | Interactive terminal console for testing slicing and decision gates on local logs and diffs. |
| `benchmark_tiers.py` | Latency, accuracy, and VRAM benchmarking harness across 3B, 7B, and 14B local tiers. |
| `Modelfile*` | Tuned Ollama Modelfiles for the 3B, 7B, and 14B tiers. |

---

## Key Capabilities

- **Context Slicing (`jev_slice`):** Accepts raw `pytest`, `terraform`, `dotnet`, or `npm` output, identifies exact failing line numbers (`L<num>:`) with configurable surrounding context, extracts root file locations, and reports exact noise-reduction % and estimated tokens saved.
- **Structured Decision Gates (`jev_decide`):** Runs deterministic JSON-schema boolean, multiple-choice, and 1–5 rating checks on code diffs or shell commands with token-level confidence scoring.
- **Zero-Idle-VRAM Escalation:** Keeps the lightweight 3B model fast and resident while loading/unloading the 7B escalation tier strictly on demand.

---

## Quick Start

### Prerequisites
- Python 3.10+
- [Ollama](https://ollama.com/) running locally with `qwen2.5-coder:3b` and `qwen2.5-coder:7b`

### Build the Tuned Ollama Models
```bash
ollama create jev-3b -f Modelfile
ollama create jev-7b -f Modelfile.7b
```

### Run the MCP Server
```bash
python3 mcp_server.py
```

### Run the Interactive Console or Tier Benchmarks
```bash
python3 jev_console.py
python3 benchmark_tiers.py
```

---

## Author
**Trex Davis** — AI Solutions Builder & Product Manager  
[LinkedIn](https://www.linkedin.com/in/trex-d) • [GitHub](https://github.com/trexadavis-prog)
