# PatchPilot

An agentic software engineering system that takes a GitHub issue + repository, retrieves relevant code via hybrid RAG, writes a minimal fix inside an isolated Docker sandbox, runs tests, critiques the diff with an independent rubric-based reviewer, and opens a GitHub PR **only after explicit human approval**.

---

## Architecture

```mermaid
flowchart LR
    Issue["GitHub Issue + Repo"] --> Planner["Planner (JSON)"]
    Planner --> Retriever["Hybrid RAG (BM25 + Vector + RRF)"]
    Retriever --> Coder["Coder (max 15 steps + Loop Guard)"]
    Coder <-->|"MCP Tool Layer"| Sandbox["Docker Sandbox (--network=none)"]
    Coder --> Reviewer["Rubric Reviewer"]
    Reviewer -->|"Reject (max 2 rounds)"| Coder
    Reviewer -->|"Approve"| Gate{"Human Approval Gate"}
    Gate -->|"Approved"| PR["Open GitHub PR"]
    Gate -->|"Rejected"| Stop["Stop / Keep Diff"]
```

| Component | Module | Responsibility |
| --- | --- | --- |
| **Planner** | [`patchpilot/agents/planner.py`](patchpilot/agents/planner.py) | Converts issue into Pydantic-validated JSON (`hypothesis`, `steps`, `search_queries`, `target_files_hint`). |
| **Retriever** | [`patchpilot/retrieval/`](patchpilot/retrieval/) | `tree-sitter` function/class chunking (with explicit stdlib/window fallbacks), BM25 + local Qdrant cosine index, RRF fusion, optional LLM listwise reranker (`search_code`). |
| **Coder** | [`patchpilot/agents/coder.py`](patchpilot/agents/coder.py) | Tool-only editing loop (`read_file`, `edit_file`, `grep`, `search_code`, `run_tests`, `git_diff`), max 15 steps, repeated-action loop detection. |
| **Sandbox** | [`patchpilot/tools/sandbox.py`](patchpilot/tools/sandbox.py), [`docker/sandbox.Dockerfile`](docker/sandbox.Dockerfile) | Disposable non-root Docker container with `--network=none`, `--read-only`, `--cap-drop=ALL`, CPU/RAM/PID limits, and timeout kill. |
| **Reviewer** | [`patchpilot/agents/reviewer.py`](patchpilot/agents/reviewer.py) | Independent LLM grading `tests_pass`, `diff_minimal`, `no_unrelated_changes`, `matches_issue`. Deterministically forces `reject` if tests fail or diff is empty. |
| **Orchestrator** | [`patchpilot/graph/workflow.py`](patchpilot/graph/workflow.py) | Resumable LangGraph state machine (`SqliteSaver` or stdlib `SQLiteStateStore` fallback), max 2 retry rounds, hard pause at `awaiting_human_approval`. |
| **Tool Layer** | [`patchpilot/tools/mcp_server.py`](patchpilot/tools/mcp_server.py) | MCP `stdio` server dispatcher wrapping all allowed tools with strict path confinement and call logging. |
| **Observability** | [`patchpilot/observability.py`](patchpilot/observability.py) | Langfuse tracing mirrored to local JSONL with token counts, estimated USD cost, and latency per call. |
| **PR Gate** | [`patchpilot/tools/github_pr.py`](patchpilot/tools/github_pr.py) | Branch/commit/push + GitHub REST PR creation strictly gated by `approved=True` and non-empty `approval_actor`. |
| **App** | [`patchpilot/app/api.py`](patchpilot/app/api.py), [`patchpilot/app/ui.py`](patchpilot/app/ui.py) | FastAPI backend + polished Streamlit UI (pipeline bar, tabs, **Load Demo Run**, human approval PR form). |

---

## Security Model

- **Zero network / zero secrets in sandbox:** Clean credential-stripped clone mounted into `--network=none`, `--read-only`, `--cap-drop=ALL`, `--security-opt=no-new-privileges`, `--user 1000:1000`. Mounts containing `.env` or broad host directories are refused.
- **Strict path confinement:** `read_file`, `edit_file`, and `grep` resolve symlinks and verify `target.is_relative_to(repo_root)`.
- **No unapproved pushes:** `open_github_pr` raises `ApprovalRequiredError` (`403` in FastAPI) unless explicit human approval (`approved=True` + non-empty `actor`) is provided. Push auth uses a transient HTTP header — tokens are never written to `.git/config`.
- **No silent failures:** Every LLM call, tool call, fallback parser, and workflow transition is logged loudly.

---

## Quickstart

```bash
# 1. Create virtual environment & install dependencies
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,rag,graph,app]"

# 2. Configure environment variables
cp .env.example .env
# Add GEMINI_API_KEY (and optional LANGFUSE_* / GITHUB_TOKEN)

# 3. Build the hardened sandbox image (requires Docker Desktop running)
docker build -f docker/sandbox.Dockerfile -t patchpilot-sandbox:latest .

# 4. Run tests
pytest -v

# 5. Launch the Streamlit demo UI (includes offline "Load Demo Run (toy_repo)" button!)
streamlit run patchpilot/app/ui.py

# 6. Or launch the FastAPI backend
uvicorn patchpilot.app.api:app --reload
```

### Run Retrieval Evaluation (20 labeled issues)
```bash
python3 -m patchpilot.evals.retrieval_eval \
  --dataset patchpilot/evals/retrieval_dataset.example.jsonl \
  --embedder gemini --mode hybrid
```

### Run SWE-bench Lite Ablations (30-task subset)
```bash
# Pipeline dry run (offline):
python3 -m patchpilot.evals.run_swebench --ablation all --limit 30 --dry-run

# Live run (requires GEMINI_API_KEY, Docker, and `pip install datasets`; x86_64 Linux VM recommended):
python3 -m patchpilot.evals.run_swebench --ablation all --limit 30
```

---

## Evaluation Results

### Phase 2 — Code Retrieval (`20` labeled issues, live `gemini-embedding-001` + `tree-sitter` + local Qdrant)

Measured with real `tree-sitter-python` chunking (`303` repo chunks: `296` AST, `7` line-window), `rank_bm25`, local `QdrantClient`, and `gemini-embedding-001` (`768` dims, L2-normalized, cached in `.qdrant/eval_gemini`):

| Mode | File `hit@1` | File `hit@5` | File `MRR` | Symbol `hit@1` | Symbol `hit@5` | Symbol `MRR` | Avg Latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25` (`rank_bm25`) | 75.00% | 95.00% | 0.8417 | 70.00% | 90.00% | 0.7833 | 0.39 ms |
| `dense` (`gemini-embedding-001`) | 65.00% | 100.00% | 0.8250 | 65.00% | 100.00% | 0.8250 | 540.09 ms |
| **`hybrid` (RRF, `k=60`)** | **90.00%** | **100.00%** | **0.9333** | **85.00%** | **100.00%** | **0.9083** | 461.73 ms |

*Hybrid RRF improves `hit@1` by **+15 pp** (file) / **+15 pp** (symbol) over BM25 and **+25 pp** (file) / **+20 pp** (symbol) over dense-only, reaching **100% `hit@5`** at both file and symbol granularity. (Earlier offline `hashing-baseline` run scored `75%` / `60%` hybrid `hit@1`.)*

### Phase 4 — SWE-bench Lite Subset (`30` tasks) Ablations

*Live benchmark numbers are pending `GEMINI_API_KEY` configuration and a running Docker / `x86_64` Linux evaluation host (no synthetic numbers reported). Run `python3 -m patchpilot.evals.run_swebench --ablation all --limit 30` to populate `patchpilot/evals/results/swebench_lite.md`.*

| Ablation | Tasks | Resolved | Avg `hit@5` | Avg Cost | Med Cost | Avg Time | Avg Steps | Avg Retries |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `single_no_rag` | 30 | pending | n/a | pending | pending | pending | pending | pending |
| `single_rag` | 30 | pending | pending | pending | pending | pending | pending | pending |
| `multi_no_rag` | 30 | pending | n/a | pending | pending | pending | pending | pending |
| `multi_rag` | 30 | pending | pending | pending | pending | pending | pending | pending |

---

## Repository Layout

```text
patchpilot/
  agents/      planner.py coder.py reviewer.py
  retrieval/   chunker.py index.py search.py
  tools/       fs_tools.py sandbox.py git_tools.py github_pr.py mcp_server.py
  graph/       workflow.py state.py
  evals/       retrieval_eval.py run_swebench.py metrics.py results/
  app/         api.py ui.py
  config.py llm.py observability.py
docker/        sandbox.Dockerfile
tests/
AGENTS.md README.md pyproject.toml .env.example
```