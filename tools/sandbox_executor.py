import asyncio
from dataclasses import dataclass
import hashlib
import io
import logging
import os
from pathlib import Path, PurePosixPath
import stat
import tarfile
import tempfile
from typing import Any

from config.config import Config, SandboxMode
from utils.paths import resolve_path

logger = logging.getLogger(__name__)

MAX_COMMAND_OUTPUT_BYTES = 100 * 1024
# shortcut: 100 MiB of included files, raise or stream archives for larger workspaces.
MAX_E2B_WORKSPACE_BYTES = 100 * 1024 * 1024
E2B_WORKSPACE_PATH = "/workspace"
E2B_UPLOAD_PATH = "/tmp/coder-workspace.tar.gz"
E2B_DOWNLOAD_PATH = "/tmp/coder-result.tar.gz"
EXCLUDED_DIRECTORIES = {
    ".aws",
    ".azure",
    ".git",
    ".gnupg",
    ".hg",
    ".mypy_cache",
    ".nox",
    ".pytest_cache",
    ".ruff_cache",
    ".ssh",
    ".svn",
    ".tox",
    ".venv",
    "__pycache__",
    "build",
    "dist",
    "node_modules",
    "venv",
}
EXCLUDED_FILES = {
    ".npmrc",
    ".pypirc",
    "auth.json",
    "service-account.json",
    "token.json",
}
EXCLUDED_SUFFIXES = {".crt", ".key", ".p12", ".pem", ".pfx"}


class SandboxUnavailableError(RuntimeError):
    pass


class WorkspaceSyncError(RuntimeError):
    pass


@dataclass
class CommandExecutionResult:
    stdout: str
    stderr: str
    exit_code: int | None
    timed_out: bool = False
    notice: str | None = None
    truncated: bool = False


class SandboxExecutor:
    def __init__(self, config: Config):
        self.config = config
        self._e2b_sandbox: Any | None = None

    async def execute(
        self,
        command: str,
        workspace: Path,
        cwd: Path,
        timeout: int,
    ) -> CommandExecutionResult:
        mode = self.config.sandbox.mode
        if mode == SandboxMode.HOST:
            return await self._execute_host(command, cwd, timeout)

        try:
            if mode == SandboxMode.DOCKER:
                return await self._execute_docker(command, workspace, cwd, timeout)
            if mode == SandboxMode.E2B:
                return await self._execute_e2b(command, workspace, cwd, timeout)
        except SandboxUnavailableError as error:
            if not self.config.sandbox.fallback_to_host:
                raise

            notice = (
                f"Sandbox unavailable ({error}); running this command on the host "
                "because fallback_to_host is enabled."
            )
            logger.warning(notice)
            result = await self._execute_host(command, cwd, timeout)
            result.notice = notice
            return result

        raise ValueError(f"Unsupported sandbox mode: {mode}")

    async def close(self) -> None:
        if self._e2b_sandbox is not None:
            await self._e2b_sandbox.kill()
            self._e2b_sandbox = None

    async def _execute_host(
        self,
        command: str,
        cwd: Path,
        timeout: int,
    ) -> CommandExecutionResult:
        import signal
        import sys

        env = self._build_host_environment()
        if sys.platform == "win32":
            shell_command = ["cmd.exe", "/c", command]
        else:
            shell_command = ["/bin/bash", "-c", command]

        process = await asyncio.create_subprocess_exec(
            *shell_command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=cwd,
            env=env,
            start_new_session=True,
        )

        try:
            stdout_data, stderr_data = await asyncio.wait_for(
                process.communicate(),
                timeout=timeout,
            )
        except asyncio.TimeoutError:
            if sys.platform != "win32":
                os.killpg(os.getpgid(process.pid), signal.SIGKILL)
            else:
                process.kill()
            await process.wait()
            return CommandExecutionResult(
                stdout="",
                stderr=f"Command timed out after {timeout}s",
                exit_code=process.returncode,
                timed_out=True,
            )

        stdout, stdout_truncated = _limit_output(stdout_data)
        stderr, stderr_truncated = _limit_output(stderr_data)
        return CommandExecutionResult(
            stdout=stdout,
            stderr=stderr,
            exit_code=process.returncode,
            truncated=stdout_truncated or stderr_truncated,
        )

    async def _execute_docker(
        self,
        command: str,
        workspace: Path,
        cwd: Path,
        timeout: int,
    ) -> CommandExecutionResult:
        try:
            import docker
        except ImportError as error:
            raise SandboxUnavailableError(
                "Docker support is not installed; install the declared requirements."
            ) from error

        client = None
        try:
            client = docker.from_env()
            await asyncio.to_thread(client.ping)
        except docker.errors.DockerException as error:
            if client is not None:
                await asyncio.to_thread(client.close)
            raise SandboxUnavailableError(
                f"Docker Engine is not available: {error}"
            ) from error

        container = None
        try:
            relative_cwd = cwd.relative_to(workspace).as_posix()
            workdir = E2B_WORKSPACE_PATH
            if relative_cwd != ".":
                workdir = f"{workdir}/{relative_cwd}"
            user = _docker_user()
            try:
                container = await asyncio.to_thread(
                    client.containers.create,
                    image=self.config.sandbox.docker_image,
                    command=["/bin/sh", "-c", command],
                    working_dir=workdir,
                    user=user,
                    environment={"HOME": "/tmp", "TMPDIR": "/tmp"},
                    volumes={
                        str(workspace): {
                            "bind": E2B_WORKSPACE_PATH,
                            "mode": "rw",
                        }
                    },
                    network_disabled=not self.config.sandbox.allow_network_access,
                    read_only=True,
                    tmpfs={"/tmp": "rw,noexec,nosuid,size=256m"},
                    mem_limit="2g",
                    nano_cpus=1_000_000_000,
                    pids_limit=128,
                    cap_drop=["ALL"],
                    security_opt=["no-new-privileges"],
                    init=True,
                    detach=True,
                )
                await asyncio.to_thread(container.start)
            except docker.errors.DockerException as error:
                raise SandboxUnavailableError(
                    f"Could not start Docker sandbox: {error}"
                ) from error

            wait_task = asyncio.create_task(asyncio.to_thread(container.wait))
            try:
                status = await asyncio.wait_for(
                    asyncio.shield(wait_task),
                    timeout=timeout,
                )
            except asyncio.TimeoutError:
                await asyncio.to_thread(container.kill)
                await asyncio.gather(wait_task, return_exceptions=True)
                return CommandExecutionResult(
                    stdout="",
                    stderr=f"Command timed out after {timeout}s",
                    exit_code=None,
                    timed_out=True,
                )

            stdout_data = await asyncio.to_thread(
                _read_docker_logs, container, True
            )
            stderr_data = await asyncio.to_thread(
                _read_docker_logs, container, False
            )
            stdout, stdout_truncated = _limit_output(stdout_data)
            stderr, stderr_truncated = _limit_output(stderr_data)
            return CommandExecutionResult(
                stdout=stdout,
                stderr=stderr,
                exit_code=status.get("StatusCode", 1),
                truncated=stdout_truncated or stderr_truncated,
            )
        finally:
            if container is not None:
                await asyncio.to_thread(container.remove, force=True)
            await asyncio.to_thread(client.close)

    async def _execute_e2b(
        self,
        command: str,
        workspace: Path,
        cwd: Path,
        timeout: int,
    ) -> CommandExecutionResult:
        if not self.config.e2b_api_key:
            raise SandboxUnavailableError(
                "E2B_API_KEY is not set; provide it or enable host fallback."
            )

        archive, baseline = _pack_workspace(workspace)
        try:
            sandbox = await self._get_e2b_sandbox()
            await sandbox.files.write(E2B_UPLOAD_PATH, archive)
            prepare_result = await sandbox.commands.run(
                _E2B_PREPARE_COMMAND,
                cwd="/",
                timeout=60,
            )
            if prepare_result.exit_code != 0:
                raise SandboxUnavailableError(
                    "E2B could not prepare the uploaded workspace: "
                    f"{prepare_result.stderr}"
                )
        except SandboxUnavailableError:
            await self._discard_e2b_sandbox()
            raise
        except Exception as error:
            await self._discard_e2b_sandbox()
            raise SandboxUnavailableError(
                f"E2B sandbox could not be created or initialized: {error}"
            ) from error

        remote_cwd = E2B_WORKSPACE_PATH
        relative_cwd = cwd.relative_to(workspace).as_posix()
        if relative_cwd != ".":
            remote_cwd = f"{remote_cwd}/{relative_cwd}"

        try:
            result = await sandbox.commands.run(
                command,
                cwd=remote_cwd,
                timeout=timeout,
            )
        except Exception as error:
            raise RuntimeError(
                "E2B command outcome is unknown; host fallback was not attempted "
                f"to avoid running a command twice: {error}"
            ) from error

        try:
            download_result = await sandbox.commands.run(
                _E2B_ARCHIVE_COMMAND,
                cwd="/",
                timeout=60,
            )
            if download_result.exit_code != 0:
                raise WorkspaceSyncError(
                    f"Could not archive E2B workspace: {download_result.stderr}"
                )
            remote_archive = await sandbox.files.read(
                E2B_DOWNLOAD_PATH,
                format="bytes",
            )
            if not isinstance(remote_archive, bytes):
                raise WorkspaceSyncError(
                    "E2B returned a non-binary workspace archive."
                )
            remote_files = _unpack_workspace(remote_archive)
            _apply_workspace_changes(workspace, baseline, remote_files)
        except WorkspaceSyncError:
            raise
        except Exception as error:
            raise WorkspaceSyncError(
                "The E2B command completed, but its workspace changes could not "
                f"be synchronized back: {error}"
            ) from error

        stdout, stdout_truncated = _limit_output(_as_bytes(result.stdout))
        stderr, stderr_truncated = _limit_output(_as_bytes(result.stderr))
        return CommandExecutionResult(
            stdout=stdout,
            stderr=stderr,
            exit_code=result.exit_code,
            truncated=stdout_truncated or stderr_truncated,
        )

    async def _get_e2b_sandbox(self) -> Any:
        if self._e2b_sandbox is None:
            try:
                from e2b import AsyncSandbox
            except ImportError as error:
                raise SandboxUnavailableError(
                    "E2B support is not installed; install the declared requirements."
                ) from error

            try:
                self._e2b_sandbox = await AsyncSandbox.create(
                    api_key=self.config.e2b_api_key,
                    network={
                        "allow_internet_access": (
                            self.config.sandbox.allow_network_access
                        )
                    },
                )
            except Exception as error:
                raise SandboxUnavailableError(
                    f"Could not create E2B sandbox: {error}"
                ) from error
        return self._e2b_sandbox

    async def _discard_e2b_sandbox(self) -> None:
        if self._e2b_sandbox is not None:
            sandbox = self._e2b_sandbox
            self._e2b_sandbox = None
            await sandbox.kill()

    def _build_host_environment(self) -> dict[str, str]:
        import fnmatch

        env = os.environ.copy()
        policy = self.config.shell_environment
        if not policy.ignore_default_excludes:
            for pattern in policy.exclude_patterns:
                for name in list(env):
                    if fnmatch.fnmatch(name.upper(), pattern.upper()):
                        del env[name]
        env.update(policy.set_vars)
        return env


_E2B_PREPARE_COMMAND = (
    "python -c \"import os,shutil,tarfile; "
    "shutil.rmtree('/workspace',ignore_errors=True); "
    "os.makedirs('/workspace'); "
    f"tarfile.open('{E2B_UPLOAD_PATH}','r:gz').extractall('/workspace')\""
)

_E2B_ARCHIVE_COMMAND = (
    "python -c \"import tarfile; "
    f"tarfile.open('{E2B_DOWNLOAD_PATH}','w:gz').add('{E2B_WORKSPACE_PATH}',"
    "arcname='.',recursive=True)\""
)


def _docker_user() -> str:
    if hasattr(os, "getuid") and hasattr(os, "getgid"):
        return f"{os.getuid()}:{os.getgid()}"
    return "1000:1000"


def _read_docker_logs(container: Any, stdout: bool) -> bytes:
    chunks = []
    size = 0
    for chunk in container.logs(stdout=stdout, stderr=not stdout, stream=True):
        remaining = MAX_COMMAND_OUTPUT_BYTES + 1 - size
        chunks.append(chunk[:remaining])
        size += len(chunks[-1])
        if size > MAX_COMMAND_OUTPUT_BYTES:
            break
    return b"".join(chunks)


def _limit_output(data: bytes) -> tuple[str, bool]:
    truncated = len(data) > MAX_COMMAND_OUTPUT_BYTES
    if truncated:
        data = data[:MAX_COMMAND_OUTPUT_BYTES]
    output = data.decode("utf-8", errors="replace")
    if truncated:
        output += "\n... [output truncated]"
    return output, truncated


def _as_bytes(value: str | bytes | None) -> bytes:
    if value is None:
        return b""
    if isinstance(value, bytes):
        return value
    return value.encode("utf-8")


def _is_excluded(relative_path: PurePosixPath) -> bool:
    parts = [part.lower() for part in relative_path.parts]
    if any(part in EXCLUDED_DIRECTORIES for part in parts):
        return True

    name = relative_path.name.lower()
    if name in EXCLUDED_FILES or name == ".env" or name.startswith(".env."):
        return True
    if name.startswith("credentials") or name.startswith("id_rsa"):
        return True
    if Path(name).suffix in EXCLUDED_SUFFIXES:
        return True
    return False


def _pack_workspace(workspace: Path) -> tuple[bytes, dict[str, str]]:
    workspace = workspace.resolve()
    archive_buffer = io.BytesIO()
    baseline: dict[str, str] = {}
    total_bytes = 0

    with tarfile.open(fileobj=archive_buffer, mode="w:gz") as archive:
        for root, directories, filenames in os.walk(workspace, followlinks=False):
            root_path = Path(root)
            directories[:] = [
                name
                for name in directories
                if name.lower() not in EXCLUDED_DIRECTORIES
                and not (root_path / name).is_symlink()
            ]
            for filename in filenames:
                path = root_path / filename
                relative = path.relative_to(workspace)
                archive_name = PurePosixPath(*relative.parts)
                if path.is_symlink() or _is_excluded(archive_name):
                    continue
                data = path.read_bytes()
                total_bytes += len(data)
                if total_bytes > MAX_E2B_WORKSPACE_BYTES:
                    raise WorkspaceSyncError(
                        "E2B workspace exceeds the 100 MiB included-file limit."
                    )
                info = tarfile.TarInfo(archive_name.as_posix())
                info.mode = stat.S_IMODE(path.stat().st_mode)
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))
                baseline[archive_name.as_posix()] = hashlib.sha256(data).hexdigest()

    return archive_buffer.getvalue(), baseline


def _unpack_workspace(archive_data: bytes) -> dict[str, tuple[bytes, int]]:
    files = {}
    with tarfile.open(fileobj=io.BytesIO(archive_data), mode="r:gz") as archive:
        for member in archive:
            relative = PurePosixPath(member.name)
            if relative.is_absolute() or ".." in relative.parts:
                raise WorkspaceSyncError(
                    f"E2B returned a path outside the workspace: {member.name}"
                )
            if member.isdir():
                continue
            if not member.isfile():
                raise WorkspaceSyncError(
                    f"E2B returned an unsupported file type: {member.name}"
                )
            if _is_excluded(relative):
                continue

            extracted = archive.extractfile(member)
            if extracted is None:
                raise WorkspaceSyncError(
                    f"Could not read E2B workspace file: {member.name}"
                )
            files[relative.as_posix()] = (extracted.read(), member.mode)
    return files


def _snapshot_hashes(workspace: Path) -> dict[str, str]:
    files = {}
    for root, directories, filenames in os.walk(workspace, followlinks=False):
        root_path = Path(root)
        directories[:] = [
            name
            for name in directories
            if name.lower() not in EXCLUDED_DIRECTORIES
            and not (root_path / name).is_symlink()
        ]
        for filename in filenames:
            path = root_path / filename
            relative = PurePosixPath(*path.relative_to(workspace).parts)
            if path.is_symlink() or _is_excluded(relative):
                continue
            files[relative.as_posix()] = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
    return files


def _apply_workspace_changes(
    workspace: Path,
    baseline: dict[str, str],
    remote_files: dict[str, tuple[bytes, int]],
) -> None:
    current = _snapshot_hashes(workspace)
    remote_hashes = {
        name: hashlib.sha256(data).hexdigest()
        for name, (data, _) in remote_files.items()
    }
    changed = {
        name
        for name in baseline.keys() | remote_hashes.keys()
        if baseline.get(name) != remote_hashes.get(name)
    }

    conflicts = [
        name
        for name in changed
        if current.get(name) != baseline.get(name)
        and current.get(name) != remote_hashes.get(name)
    ]
    if conflicts:
        raise WorkspaceSyncError(
            "Local files changed during the E2B command; no remote changes were "
            f"applied: {', '.join(sorted(conflicts)[:10])}"
        )

    for name in changed:
        target = resolve_path(workspace, name, workspace_only=True)
        remote_entry = remote_files.get(name)
        if remote_entry is None:
            if target.is_file():
                target.unlink()
            continue

        data, mode = remote_entry
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=target.parent,
            prefix=f".{target.name}.",
            delete=False,
        ) as staged:
            staged.write(data)
            staged_path = Path(staged.name)
        os.replace(staged_path, target)
        os.chmod(target, mode & 0o777)
