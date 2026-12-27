"""Typed state schema shared across all PatchPilot workflow nodes."""

from __future__ import annotations

from typing import Any, Literal, TypedDict

WorkflowStatus = Literal[
    "running",
    "awaiting_human_approval",
    "rejected_max_rounds",
    "loop_detected",
    "max_steps_reached",
]


class PatchPilotState(TypedDict, total=False):
    """Serializable state persisted between nodes and checkpoints."""

    # Inputs
    run_id: str
    issue: str
    repo_root: str
    use_rag: bool
    max_steps: int
    max_review_rounds: int

    # Planner output
    plan: dict[str, Any]

    # Retriever output
    retrieved_chunks: list[dict[str, Any]]

    # Coder loop output (latest attempt)
    attempt: int
    coder_status: str
    coder_steps_taken: int
    coder_message: str
    diff: str
    changed_files: list[str]
    tests_passed: bool | None
    loop_detected: bool

    # Reviewer history & latest feedback
    review_rounds_used: int
    reviews: list[dict[str, Any]]
    review_feedback: str

    # Final gate & workflow status
    status: WorkflowStatus
    human_approved: bool | None
    metrics: dict[str, Any]


def initial_state(
    *,
    run_id: str,
    issue: str,
    repo_root: str,
    use_rag: bool = True,
    max_steps: int = 15,
    max_review_rounds: int = 2,
) -> PatchPilotState:
    """Create a clean starting state dictionary for a new workflow run."""
    return PatchPilotState(
        run_id=run_id,
        issue=issue,
        repo_root=repo_root,
        use_rag=use_rag,
        max_steps=max_steps,
        max_review_rounds=max_review_rounds,
        retrieved_chunks=[],
        attempt=0,
        review_rounds_used=0,
        reviews=[],
        review_feedback="",
        diff="",
        changed_files=[],
        tests_passed=None,
        loop_detected=False,
        status="running",
        human_approved=None,
    )

