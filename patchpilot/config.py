"""Environment-driven configuration for PatchPilot.

Design choice: Centralize all model names, agent limits, and sandbox limits in a
single Pydantic Settings object so nothing is hardcoded across agents or tools.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

AgentRole = Literal["planner", "coder", "reviewer", "reranker"]


class Settings(BaseSettings):
    """Typed runtime settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- LLM provider & per-agent models ---
    llm_provider: Literal["gemini"] = "gemini"
    gemini_api_key: str = Field(default="", repr=False)

    planner_model: str = "gemini-helium"
    coder_model: str = "gemini-4-neon"
    reviewer_model: str = "gemini-helium"
    reranker_model: str = "gemini-3.5-flash-lite"
    embedding_model: str = "gemini-embedding-001"
    embedding_dim: int = 768

    # --- Agent guardrails ---
    coder_max_steps: int = Field(default=15, ge=1, le=100)
    max_review_rounds: int = Field(default=2, ge=0, le=5)
    loop_repeat_threshold: int = Field(default=2, ge=2, le=10)

    # --- Sandbox security & resource limits ---
    sandbox_image: str = "patchpilot-sandbox:latest"
    sandbox_timeout_seconds: int = Field(default=60, ge=1, le=600)
    sandbox_memory_limit: str = "1g"
    sandbox_cpus: float = Field(default=1.0, gt=0.0, le=16.0)
    sandbox_pids_limit: int = Field(default=128, ge=16, le=4096)
    sandbox_tmpfs_mb: int = Field(default=256, ge=16, le=4096)

    # --- Observability ---
    langfuse_public_key: str = Field(default="", repr=False)
    langfuse_secret_key: str = Field(default="", repr=False)
    langfuse_host: str = "https://cloud.langfuse.com"
    trace_log_dir: Path = Path(".patchpilot_traces")

    # --- Retrieval & GitHub (Phases 2 & 4) ---
    qdrant_path: Path = Path(".qdrant")
    github_token: str = Field(default="", repr=False)

    def model_for_agent(self, role: AgentRole) -> str:
        """Return the configured model name for a specific agent role."""
        return {
            "planner": self.planner_model,
            "coder": self.coder_model,
            "reviewer": self.reviewer_model,
            "reranker": self.reranker_model,
        }[role]

    @property
    def langfuse_enabled(self) -> bool:
        """True only when both Langfuse API keys are present."""
        return bool(self.langfuse_public_key and self.langfuse_secret_key)


def load_settings() -> Settings:
    """Load settings fresh from the current environment and `.env` file."""
    return Settings()
