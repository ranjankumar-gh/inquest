"""Chapter 12: the local sandbox `execute` runs in, and the backends around it.

`DockerSandbox` is the harness's `BaseSandbox` over one Docker container per run:
no network, a read-only root, user 65534, no capabilities, CPU, memory and pid
limits, and an empty environment for every command (`env -i` with a PATH). The
profile's uploads (the incident's metrics) are copied in read-only at their bundle
paths before the first command; the container is removed when the run ends. It
needs the Docker engine and nothing else: no account, no Python package.

The image is pinned by digest, so every run measures the same userland.

`StateSandbox` is the default backend the authority arm runs on: files stay in the
graph's state as they did before Chapter 12, and only `execute` goes to the
container. `PrefixedState` serves a state route (`/incident/`, `/skills/`) with the
keys the bundle was seeded under, so a permission rule may name the route: on a
default that can execute, the harness accepts rules only under a route.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from deepagents.backends import StateBackend
from deepagents.backends.protocol import (
    ExecuteResponse,
    FileDownloadResponse,
    FileUploadResponse,
    SandboxBackendProtocol,
)
from deepagents.backends.sandbox import BaseSandbox

# python:3.13-slim, linux/amd64, pulled 2026-11-18: a small official image, the Debian
# slim variant, with the python3 the harness's own sandbox file operations call, and the
# stdlib csv and json a metrics script needs. Nothing is installed in it.
IMAGE = "python@sha256:e48f59cdba69a3cbd9ed2cf0f348d90d45a8d350d98134cf1070bc106ee9ed90"
PATH = "/usr/local/bin:/usr/bin:/bin"
OUTPUT_LIMIT = 20_000


class SandboxError(RuntimeError):
    """The container could not be started or reached."""


def docker_available() -> bool:
    """True when a Docker engine answers `docker info`. INQUEST_NO_DOCKER=1 says no,
    to run the suite and the drill as a machine without Docker would."""
    if os.environ.get("INQUEST_NO_DOCKER") == "1" or shutil.which("docker") is None:
        return False
    try:
        done = subprocess.run(
            ["docker", "info", "--format", "{{.ServerVersion}}"],
            capture_output=True, text=True, timeout=20, check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return done.returncode == 0


@dataclass(frozen=True)
class SandboxProfile:
    """What one container may hold and do. Every field is a `docker run` flag."""

    name: str = "metrics"
    image: str = IMAGE
    network: str = "none"
    read_only: bool = True
    user: str = "65534:65534"
    memory: str = "256m"
    cpus: str = "1"
    pids: int = 64
    timeout: int = 60
    env: Mapping[str, str] = field(default_factory=dict)
    uploads: tuple[str, ...] = ("/incident/metrics/",)

    @classmethod
    def from_policy(cls, name: str, data: Mapping[str, Any]) -> SandboxProfile:
        return cls(
            name=name,
            image=str(data.get("image", IMAGE)),
            network=str(data.get("network", "none")),
            read_only=bool(data.get("read_only", True)),
            user=str(data.get("user", "65534:65534")),
            memory=str(data.get("memory", "256m")),
            cpus=str(data.get("cpus", "1")),
            pids=int(data.get("pids", 64)),
            timeout=int(data.get("timeout", 60)),
            env={str(k): str(v) for k, v in (data.get("env") or {}).items()},
            uploads=tuple(str(u) for u in data.get("uploads") or ()),
        )

    def mounts(self) -> list[str]:
        """The tmpfs mounts: /tmp for the user, one root-owned mount per upload's top
        directory, so a read-only root can still hold the uploads."""
        tops = sorted({"/" + u.strip("/").split("/")[0] for u in self.uploads})
        return ["/tmp:rw,size=64m,mode=1777", *[f"{t}:rw,size=32m,mode=755" for t in tops]]

    def run_args(self, container: str) -> list[str]:
        args = [
            "docker", "run", "-d", "--rm", "--name", container,
            "--network", self.network, "--user", self.user,
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "--pids-limit", str(self.pids), "--memory", self.memory, "--cpus", self.cpus,
        ]
        if self.read_only:
            args.append("--read-only")
        for mount in self.mounts():
            args += ["--tmpfs", mount]
        for key, value in sorted(self.env.items()):
            args += ["-e", f"{key}={value}"]
        return [*args, self.image, "sleep", "infinity"]

    def describe(self) -> str:
        return (
            f"{self.name}: {self.image.split('@')[0]}@{self.image.split(':')[-1][:12]}, "
            f"network {self.network}, {'read-only root' if self.read_only else 'writable root'}, "
            f"user {self.user}, {self.memory}, {self.cpus} CPU, {self.pids} pids, "
            f"{self.timeout}s a command, env {dict(self.env) or 'empty'}, "
            f"uploads {', '.join(self.uploads) or 'none'}"
        )


def _docker(args: Sequence[str], *, stdin: bytes | None = None, timeout: float = 60) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(list(args), input=stdin, capture_output=True, timeout=timeout, check=False)


class DockerSandbox(BaseSandbox):
    """One container per run, started on first use and removed by `close`. FILES
    ({bundle path: text}) are the run's bundle; the profile's uploads choose which of
    them enter the container."""

    def __init__(self, profile: SandboxProfile, files: Mapping[str, str] | None = None,
                 name: str | None = None) -> None:
        self.profile = profile
        self.files = dict(files or {})
        # Chapter 15: a durable run names its container after its thread, so the
        # process that resumes it can find the one a kill left running.
        self.container = name or f"inquest-{profile.name}-{uuid.uuid4().hex[:10]}"
        self.started = False
        self.commands: list[str] = []

    @property
    def id(self) -> str:
        return self.container

    def _ensure(self) -> None:
        if self.started:
            return
        done = _docker(self.profile.run_args(self.container), timeout=120)
        if done.returncode != 0:
            raise SandboxError(done.stderr.decode("utf-8", "replace").strip()[:300])
        self.started = True
        wanted = [
            (path, text.encode("utf-8")) for path, text in sorted(self.files.items())
            if any(path.startswith(u) for u in self.profile.uploads)
        ]
        for path, data in wanted:
            self._put(path, data, user="0", mode="444")

    def _put(self, path: str, data: bytes, *, user: str | None = None, mode: str | None = None) -> str | None:
        parent = path.rsplit("/", 1)[0] or "/"
        script = f'mkdir -p "{parent}" && cat > "{path}"' + (f' && chmod {mode} "{path}"' if mode else "")
        args = ["docker", "exec", "-i"] + (["-u", user] if user else []) + [self.container, "sh", "-c", script]
        done = _docker(args, stdin=data)
        return None if done.returncode == 0 else done.stderr.decode("utf-8", "replace").strip()[:200]

    def execute(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:
        self._ensure()
        self.commands.append(command)
        limit = timeout if timeout else self.profile.timeout
        env = ["env", "-i", f"PATH={PATH}", "HOME=/tmp"] + [
            f"{k}={v}" for k, v in sorted(self.profile.env.items())
        ]
        try:
            done = _docker(
                ["docker", "exec", "-w", "/tmp", self.container, *env,
                 "sh", "-c", command],
                timeout=limit + 5,
            )
        except subprocess.TimeoutExpired:
            late = f"Error: command timed out after {limit}s"
            return ExecuteResponse(output=late, exit_code=124, truncated=False)
        output = (done.stdout + done.stderr).decode("utf-8", "replace")
        truncated = len(output) > OUTPUT_LIMIT
        return ExecuteResponse(
            output=output[:OUTPUT_LIMIT], exit_code=done.returncode, truncated=truncated
        )

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        self._ensure()
        out = []
        for path, data in files:
            error = self._put(path, data)
            out.append(FileUploadResponse(path=path, error="permission_denied" if error else None))
        return out

    def download_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        self._ensure()
        out = []
        for path in paths:
            done = _docker(["docker", "exec", self.container, "cat", path])
            out.append(
                FileDownloadResponse(path=path, content=done.stdout, error=None)
                if done.returncode == 0
                else FileDownloadResponse(path=path, content=None, error="file_not_found")
            )
        return out

    def close(self) -> None:
        if self.started:
            _docker(["docker", "rm", "-f", self.container], timeout=60)
            self.started = False


class PrefixedState(StateBackend):
    """A state route that keeps the keys the bundle was seeded under: the composite
    strips PREFIX before calling a route, and this puts it back."""

    def __init__(self, prefix: str) -> None:
        super().__init__()
        self.prefix = "/" + prefix.strip("/")

    def _read_files(self) -> dict[str, Any]:
        n = len(self.prefix)
        return {k[n:]: v for k, v in super()._read_files().items() if k.startswith(self.prefix + "/")}

    def _send_files_update(self, update: dict[str, Any]) -> None:
        super()._send_files_update({self.prefix + k: v for k, v in update.items()})


class RoutedState(StateBackend):
    """The default backend's files in state, as before Chapter 12, minus the keys a
    PrefixedState route serves, so nothing is listed twice."""

    def __init__(self, routed: Sequence[str] = ()) -> None:
        super().__init__()
        self.routed = tuple("/" + p.strip("/") + "/" for p in routed)

    def _read_files(self) -> dict[str, Any]:
        return {k: v for k, v in super()._read_files().items() if not k.startswith(self.routed)}


class StateSandbox(RoutedState, SandboxBackendProtocol):
    """The authority arm's default backend when an agent may execute: files in state
    (RoutedState), and `execute` in SANDBOX. The harness then treats the default as
    one that can run commands, so every permission rule must sit under a route."""

    def __init__(self, sandbox: SandboxBackendProtocol, routed: Sequence[str] = ()) -> None:
        super().__init__(routed)
        self.sandbox = sandbox

    @property
    def id(self) -> str:
        return self.sandbox.id

    def execute(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:
        return self.sandbox.execute(command, timeout=timeout)
