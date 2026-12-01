# AGENTS.md — PatchPilot Engineering Guide

## Project Brief
PatchPilot is an agentic software engineering system that takes a GitHub issue + repository, locates relevant code via hybrid RAG, writes a minimal fix inside an isolated sandbox, validates tests, runs a rubric-based reviewer agent, and opens a PR after explicit human approval. It must be measurable on a SWE-bench Lite subset.

## Architecture
`Issue -> Planner -> Retriever (RAG) -> Coder <-> Sandbox (tests) -> Reviewer -> (reject: back to Coder, max 2 rounds) / (approve: human approval gate -> open PR)`

- **Planner** (`patchpilot/agents/planner.py`): Issue -> structured JSON (`hypothesis`, `steps`, `search_queries`, `target_files_hint`).
- **Retriever** (`patchpilot/retrieval/`): `tree-sitter` function/class chunking, hybrid BM25 + dense vector search (RRF), reranking. Exposed as `search_code`.
- **Coder** (`patchpilot/agents/coder.py`): Edits code strictly via tool calls: `read_file`, `edit_file`, `grep`, `search_code`, `run_tests`, `git_diff`. Max 15 steps per attempt, with repeated-action (loop) detection.
- **Sandbox** (`patchpilot/tools/sandbox.py`, `docker/sandbox.Dockerfile`): Docker container running tests on a clean repo copy with no network, CPU/memory/PID limits, read-only rootfs, non-root user, and hard timeout.
- **Reviewer** (`patchpilot/agents/reviewer.py`): Independent LLM call grading tests pass, minimal diff, no unrelated changes, and issue match. Returns structured `approve`/`reject` with reasons.
- **Orchestrator** (`patchpilot/graph/`): Resumable LangGraph state machine.
- **Tool layer** (`patchpilot/tools/mcp_server.py`): MCP server wrapping all agent tools.
- **Observability** (`patchpilot/observability.py`): Langfuse tracing of every LLM and tool call (with local JSONL mirror when Langfuse keys are absent), tracking tokens, cost, and latency per run.

## Engineering Rules
1. Work in approved phases. After each phase, stop, present a walkthrough artifact with real test results, and wait for approval.
2. Write unit/integration tests for every module.
3. Explain non-obvious design choices briefly in docstrings.
4. Keep code simple and readable — small functions over clever abstractions. Every file in `agents/` and `graph/` must be easy to explain line by line.
5. Configure models per agent via environment variables (default provider: Gemini via `google-genai` SDK). Never hardcode API keys; use `.env` and keep `.env.example` up to date.
6. Log every step; **no silent failures**.

## Hard Security Rules
- **Sandbox isolation:** The Docker sandbox must NEVER have network access (`--network=none`) or access to host credentials (`~/.ssh`, `.env`, `GITHUB_TOKEN`, `.git/config` auth tokens).
- **No unapproved pushes:** NEVER push to GitHub or open a PR without an explicit human approval step.
- **Dockerfile lock:** NEVER modify `docker/sandbox.Dockerfile` security settings without asking the user first.
- **Path confinement:** All file and grep tools must resolve paths and verify `target.is_relative_to(repo_root)`.

## Selected Defaults (from approved plan)
- Embeddings: Gemini API (`gemini-embedding-001`)
- Vector store: Local Qdrant (`QdrantClient(path=...)`)
- Reranker: LLM listwise reranker (configurable)
- Sandbox repo isolation: Host creates clean credential-stripped repo copy, bind-mounted into `--network=none` container
- MCP transport: `stdio` subprocess
- LangGraph checkpointer: SQLite
- SWE-bench Lite host: local ARM64 for Phases 1–3; `x86_64` Linux VM recommended for Phase 4 harness runs
