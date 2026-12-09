"""Hardened Docker sandbox for executing repository tests safely.

Design choice: Keep `build_docker_run_cmd` a pure function so every security
flag (`--network=none`, `--read-only`, `--cap-drop=ALL`, CPU/RAM/PID limits,
non-root UID) can be unit-tested even when the Docker daemon is stopped. On
timeout we explicitly `docker kill` the named container so nothing leaks.
"""

from __future__ import annotations

import logging
import subprocess
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

logger = logging.getLogger("patchpilot.sandbox")

MAX_OUTPUT_CHARS = 8000


@dataclass(frozen=True)
class SandboxConfig:
    """Resource and security limits for a sandbox container."""

    image: str = "patchpilot-sandbox:latest"
    timeout_seconds: int = 60
    memory_limit: str = "1g"
    cpus: float = 1.0
    pids_limit: int = 128
    tmpfs_mb: int = 256
    user: str = "1000:1000"


@dataclass(frozen=True)
class TestResult:
    """Normalized output returned from a sandbox test execution."""

    ok: bool
    passed: bool
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool
    duration_seconds: float
    backend: str = "docker"

    def to_tool_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "passed": self.passed,
            "exit_code": self.exit_code,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "timed_out": self.timed_out,
            "duration_seconds": round(self.duration_seconds, 3),
            "backend": self.backend,
        }


class SandboxRunner(Protocol):
    """Protocol for executing tests against a repository directory."""

    def run_tests(self, repo_root: Path, test_args: list[str] | None = None) -> TestResult: ...


def _truncate(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    half = limit // 2
    return f"{text[:half]}\n...[truncated {len(text) - limit} chars]...\n{text[-half:]}"


def is_docker_available() -> tuple[bool, str]:
    """Check whether the Docker CLI can talk to a running daemon."""
    try:
        proc = subprocess.run(
            ["docker", "info", "--format", "{{.ServerVersion}}"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except FileNotFoundError:
        return False, "docker CLI not found on PATH"
    except subprocess.TimeoutExpired:
        return False, "docker info timed out"

    if proc.returncode != 0:
        msg = proc.stderr.strip() or proc.stdout.strip() or "docker daemon unavailable"
        return False, msg
    return True, proc.stdout.strip()


def _validate_mount_source(repo_root: Path) -> Path:
    """Refuse to mount paths containing `.env` or suspiciously broad roots."""
    resolved = repo_root.resolve()
    if resolved == Path("/") or resolved == Path.home().resolve():
        raise ValueError(f"Refusing to mount broad host directory into sandbox: {resolved}")
    env_file = resolved / ".env"
    if env_file.exists():
        raise ValueError(
            f"Refusing to mount {resolved}: contains a .env file that must not enter the sandbox."
        )
    return resolved


def build_docker_run_cmd(
    repo_root: Path,
    command: list[str],
    config: SandboxConfig,
    container_name: str,
) -> list[str]:
    """Construct a hardened `docker run` command with zero network and strict limits."""
    mount_src = _validate_mount_source(repo_root)
    return [
        "docker",
        "run",
        "--rm",
        "--name",
        container_name,
        "--network=none",
        "--read-only",
        "--tmpfs",
        f"/tmp:rw,noexec,nosuid,size={config.tmpfs_mb}m",
        f"--cpus={config.cpus}",
        f"--memory={config.memory_limit}",
        f"--memory-swap={config.memory_limit}",
        f"--pids-limit={config.pids_limit}",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--user",
        config.user,
        "-e",
        "HOME=/tmp",
        "-e",
        "PYTHONDONTWRITEBYTECODE=1",
        "-v",
        f"{mount_src}:/workspace:rw",
        "-w",
        "/workspace",
        config.image,
        *command,
    ]


class DockerSandbox:
    """Executes `pytest` inside a disposable, networkless Docker container."""

    def __init__(self, config: SandboxConfig | None = None) -> None:
        self.config = config or SandboxConfig()

    def run_command(self, repo_root: Path, command: list[str]) -> TestResult:
        """Run an arbitrary command inside the locked-down sandbox container."""
        container_name = f"patchpilot-sbx-{uuid.uuid4().hex[:12]}"
        cmd = build_docker_run_cmd(repo_root, command, self.config, container_name)
        logger.info("Running sandbox container %s: %s", container_name, " ".join(command))
        start = time.monotonic()
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.config.timeout_seconds,
                check=False,
            )
            duration = time.monotonic() - start
            passed = proc.returncode == 0
            return TestResult(
                ok=True,
                passed=passed,
                exit_code=proc.returncode,
                stdout=_truncate(proc.stdout),
                stderr=_truncate(proc.stderr),
                timed_out=False,
                duration_seconds=duration,
                backend="docker",
            )
        except subprocess.TimeoutExpired as exc:
            duration = time.monotonic() - start
            logger.warning(
                "Sandbox container %s timed out after %ss; killing container.",
                container_name,
                self.config.timeout_seconds,
            )
            self._force_kill(container_name)
            stdout = exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            stderr = exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            return TestResult(
                ok=False,
                passed=False,
                exit_code=-1,
                stdout=_truncate(stdout),
                stderr=_truncate(f"{stderr}\nTimed out after {self.config.timeout_seconds}s".strip()),
                timed_out=True,
                duration_seconds=duration,
                backend="docker",
            )
        except FileNotFoundError:
            return TestResult(
                ok=False,
                passed=False,
                exit_code=-1,
                stdout="",
                stderr="docker CLI not found on PATH",
                timed_out=False,
                duration_seconds=time.monotonic() - start,
                backend="docker",
            )

    def _force_kill(self, container_name: str) -> None:
        try:
            subprocess.run(
                ["docker", "kill", container_name],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
        except Exception as exc:
            logger.error("Failed to kill timed-out container %s: %s", container_name, exc)

    def run_tests(self, repo_root: Path, test_args: list[str] | None = None) -> TestResult:
        """Run pytest inside the Docker sandbox."""
        cmd = ["pytest", *(test_args if test_args else ["-q"])]
        return self.run_command(repo_root, cmd)
