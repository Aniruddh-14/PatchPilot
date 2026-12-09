"""Tests for Docker sandbox security flags and live container isolation."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from patchpilot.tools.sandbox import (
    DockerSandbox,
    SandboxConfig,
    build_docker_run_cmd,
    is_docker_available,
)

FIXTURE_TOY_REPO = Path(__file__).parent / "fixtures" / "toy_repo"


def test_build_docker_run_cmd_enforces_hardening_flags(tmp_path: Path) -> None:
    cfg = SandboxConfig(
        image="patchpilot-sandbox:latest",
        memory_limit="512m",
        cpus=0.5,
        pids_limit=64,
        tmpfs_mb=128,
        user="1000:1000",
    )
    cmd = build_docker_run_cmd(tmp_path, ["pytest", "-q"], cfg, container_name="sbx-test")

    assert "--network=none" in cmd
    assert "--read-only" in cmd
    assert "--cap-drop=ALL" in cmd
    assert "--security-opt=no-new-privileges" in cmd
    assert "--rm" in cmd
    assert "--cpus=0.5" in cmd
    assert "--memory=512m" in cmd
    assert "--memory-swap=512m" in cmd
    assert "--pids-limit=64" in cmd
    assert cmd[cmd.index("--user") + 1] == "1000:1000"
    assert "/tmp:rw,noexec,nosuid,size=128m" in cmd
    assert cmd[-2:] == ["pytest", "-q"]


def test_build_docker_run_cmd_refuses_env_file_in_mount(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("GEMINI_API_KEY=secret\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"\.env"):
        build_docker_run_cmd(tmp_path, ["pytest"], SandboxConfig(), container_name="sbx-env")


def test_build_docker_run_cmd_refuses_home_dir() -> None:
    with pytest.raises(ValueError, match="broad host directory"):
        build_docker_run_cmd(Path.home(), ["pytest"], SandboxConfig(), container_name="sbx-home")


@pytest.mark.docker
def test_live_docker_sandbox_runs_tests_and_blocks_network(tmp_path: Path) -> None:
    available, reason = is_docker_available()
    if not available:
        pytest.skip(f"Docker daemon not running: {reason}")

    repo_copy = tmp_path / "toy_repo"
    shutil.copytree(FIXTURE_TOY_REPO, repo_copy)

    sandbox = DockerSandbox(SandboxConfig(timeout_seconds=30))
    res = sandbox.run_tests(repo_copy)
    if "Unable to find image" in res.stderr:
        pytest.skip("Build docker/sandbox.Dockerfile as patchpilot-sandbox:latest first.")

    # Planted bug must fail inside the sandbox initially.
    assert res.ok is True
    assert res.passed is False

    # Confirm network is truly disabled inside the sandbox.
    net_res = sandbox.run_command(
        repo_copy,
        [
            "python3",
            "-c",
            "import socket; socket.create_connection(('1.1.1.1', 53), timeout=2)",
        ],
    )
    assert net_res.passed is False


@pytest.mark.docker
def test_live_docker_sandbox_enforces_timeout(tmp_path: Path) -> None:
    available, reason = is_docker_available()
    if not available:
        pytest.skip(f"Docker daemon not running: {reason}")

    sandbox = DockerSandbox(SandboxConfig(timeout_seconds=2))
    res = sandbox.run_command(tmp_path, ["python3", "-c", "import time; time.sleep(10)"])
    if "Unable to find image" in res.stderr:
        pytest.skip("Build docker/sandbox.Dockerfile as patchpilot-sandbox:latest first.")

    assert res.timed_out is True
    assert res.passed is False
