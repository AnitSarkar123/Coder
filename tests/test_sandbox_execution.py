import io
import os
from pathlib import Path, PurePosixPath
import tarfile
import tempfile
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from config.config import Config, SandboxConfig, SandboxMode
from tools.sandbox_executor import (
    SandboxExecutor,
    SandboxUnavailableError,
    WorkspaceSyncError,
    _E2B_ARCHIVE_COMMAND,
    _E2B_PREPARE_COMMAND,
    _pack_workspace,
    _unpack_workspace,
)
from utils.paths import WorkspacePathError, resolve_path


class FakeE2BSandbox:
    def __init__(self):
        self.uploaded_archive = b""
        self.downloaded_archive = b""
        self.remote_files = {}
        self.killed = False
        self.files = SimpleNamespace(
            write=self.write_file,
            read=self.read_file,
        )
        self.commands = SimpleNamespace(run=self.run_command)

    async def write_file(self, path, data):
        self.uploaded_archive = data

    async def read_file(self, path, format="text"):
        if format != "bytes":
            raise AssertionError("Workspace archives must be read as bytes")
        return self.downloaded_archive

    async def run_command(self, command, cwd="/", timeout=60):
        if command == _E2B_PREPARE_COMMAND:
            self.remote_files = _unpack_workspace(self.uploaded_archive)
            return SimpleNamespace(exit_code=0, stdout="", stderr="")
        if command == _E2B_ARCHIVE_COMMAND:
            self.downloaded_archive = _pack_fake_remote(self.remote_files)
            return SimpleNamespace(exit_code=0, stdout="", stderr="")

        self.remote_files["created-by-e2b.txt"] = (b"remote edit\n", 0o644)
        return SimpleNamespace(exit_code=0, stdout="command ran", stderr="")

    async def kill(self):
        self.killed = True


def _pack_fake_remote(files):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name, (content, mode) in files.items():
            info = tarfile.TarInfo(PurePosixPath(name).as_posix())
            info.size = len(content)
            info.mode = mode
            archive.addfile(info, io.BytesIO(content))
    return buffer.getvalue()


class TestSandboxConfigurationAndPaths(unittest.TestCase):
    def test_host_execution_and_no_fallback_are_the_defaults(self):
        config = Config()

        self.assertEqual(config.sandbox.mode, SandboxMode.HOST)
        self.assertFalse(config.sandbox.fallback_to_host)

    def test_sandboxed_file_paths_cannot_escape_the_workspace(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory) / "workspace"
            workspace.mkdir()

            with self.assertRaises(WorkspacePathError):
                resolve_path(workspace, "../outside.txt", workspace_only=True)

            self.assertEqual(
                resolve_path(workspace, "../outside.txt"),
                workspace.resolve() / "../outside.txt",
            )

    def test_e2b_archive_excludes_secrets_and_generated_directories(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            (workspace / "app.py").write_text("print('ok')\n", encoding="utf-8")
            (workspace / ".env").write_text("API_KEY=not-uploaded\n", encoding="utf-8")
            (workspace / "node_modules").mkdir()
            (workspace / "node_modules" / "large.js").write_text(
                "not uploaded", encoding="utf-8"
            )

            archive_data, baseline = _pack_workspace(workspace)
            files = _unpack_workspace(archive_data)

            self.assertEqual(set(baseline), {"app.py"})
            self.assertEqual(set(files), {"app.py"})

    def test_e2b_archive_rejects_parent_paths(self):
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
            info = tarfile.TarInfo("../outside.txt")
            content = b"outside"
            info.size = len(content)
            archive.addfile(info, io.BytesIO(content))

        with self.assertRaises(WorkspaceSyncError):
            _unpack_workspace(buffer.getvalue())


class TestSandboxExecutor(unittest.IsolatedAsyncioTestCase):
    async def test_docker_runs_with_workspace_only_and_restricted_container_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            container_options = {}

            class Container:
                def start(self):
                    pass

                def wait(self):
                    return {"StatusCode": 0}

                def logs(self, stdout, stderr, stream):
                    return iter([b"command ran\n"] if stdout else [])

                def remove(self, force):
                    pass

            container = Container()

            class Containers:
                def create(self, **kwargs):
                    container_options.update(kwargs)
                    return container

            class Client:
                containers = Containers()

                def ping(self):
                    pass

                def close(self):
                    pass

            docker_module = ModuleType("docker")
            docker_module.from_env = lambda: Client()
            docker_module.errors = SimpleNamespace(
                DockerException=type("DockerException", (Exception,), {})
            )
            config = Config(sandbox=SandboxConfig(mode=SandboxMode.DOCKER))

            with patch.dict("sys.modules", {"docker": docker_module}):
                result = await SandboxExecutor(config).execute(
                    "echo test",
                    workspace,
                    workspace,
                    5,
                )

        self.assertEqual(result.stdout, "command ran\n")
        self.assertEqual(
            container_options["volumes"],
            {
                str(workspace): {
                    "bind": "/workspace",
                    "mode": "rw",
                }
            },
        )
        self.assertTrue(container_options["network_disabled"])
        self.assertTrue(container_options["read_only"])
        self.assertEqual(container_options["cap_drop"], ["ALL"])
        self.assertIn("no-new-privileges", container_options["security_opt"])

    async def test_e2b_syncs_remote_edits_back_and_closes_sandbox(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            (workspace / "source.py").write_text(
                "print('local')\n",
                encoding="utf-8",
            )
            config = Config(
                cwd=workspace,
                sandbox=SandboxConfig(mode=SandboxMode.E2B),
            )
            sandbox = FakeE2BSandbox()
            module = ModuleType("e2b")

            class AsyncSandbox:
                @staticmethod
                async def create(**kwargs):
                    self.assertFalse(kwargs["network"]["allow_internet_access"])
                    return sandbox

            module.AsyncSandbox = AsyncSandbox
            with patch.dict(os.environ, {"E2B_API_KEY": "test-key"}):
                with patch.dict("sys.modules", {"e2b": module}):
                    executor = SandboxExecutor(config)
                    result = await executor.execute(
                        "run tests",
                        workspace,
                        workspace,
                        10,
                    )
                    await executor.close()

            self.assertEqual(result.stdout, "command ran")
            self.assertEqual(
                (workspace / "created-by-e2b.txt").read_text(encoding="utf-8"),
                "remote edit\n",
            )
            self.assertTrue(sandbox.killed)

    async def test_missing_e2b_key_fails_closed_by_default(self):
        config = Config(sandbox=SandboxConfig(mode=SandboxMode.E2B))
        executor = SandboxExecutor(config)

        with patch.dict(os.environ, {"E2B_API_KEY": ""}):
            with self.assertRaises(SandboxUnavailableError):
                await executor.execute("echo no", Path.cwd(), Path.cwd(), 1)

    async def test_missing_e2b_key_uses_host_only_when_enabled(self):
        config = Config(
            sandbox=SandboxConfig(
                mode=SandboxMode.E2B,
                fallback_to_host=True,
            )
        )
        executor = SandboxExecutor(config)

        with patch.dict(os.environ, {"E2B_API_KEY": ""}):
            result = await executor.execute("echo fallback", Path.cwd(), Path.cwd(), 5)

        self.assertEqual(result.exit_code, 0)
        self.assertIn("fallback", result.stdout)
        self.assertIn("running this command on the host", result.notice)


if __name__ == "__main__":
    unittest.main()
