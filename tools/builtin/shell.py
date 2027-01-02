from pathlib import Path

from pydantic import BaseModel, Field

from config.config import Config, SandboxMode
from tools.base import Tool, ToolConfirmation, ToolInvocation, ToolKind, ToolResult
from tools.sandbox_executor import (
    SandboxExecutor,
    SandboxUnavailableError,
    WorkspaceSyncError,
)
from utils.paths import WorkspacePathError, resolve_path

BLOCKED_COMMANDS = {
    "rm -rf /",
    "rm -rf ~",
    "rm -rf /*",
    "dd if=/dev/zero",
    "dd if=/dev/random",
    "mkfs",
    "fdisk",
    "parted",
    ":(){ :|:& };:",
    "chmod 777 /",
    "chmod -R 777",
    "shutdown",
    "reboot",
    "halt",
    "poweroff",
    "init 0",
    "init 6",
}


class ShellParams(BaseModel):
    command: str = Field(..., description="The shell command to execute")
    timeout: int = Field(
        120, ge=1, le=600, description="Timeout in seconds (default: 120)"
    )
    cwd: str | None = Field(None, description="Working directory for the command")


class ShellTool(Tool):
    name = "shell"
    kind = ToolKind.SHELL
    description = "Execute a shell command. Use this for running system commands, scripts and CLI tools."
    schema = ShellParams

    def __init__(self, config: Config):
        super().__init__(config)
        self.executor = SandboxExecutor(config)

    async def get_confirmation(
        self, invocation: ToolInvocation
    ) -> ToolConfirmation | None:
        params = ShellParams(**invocation.params)

        for blocked in BLOCKED_COMMANDS:
            if blocked in params.command:
                return ToolConfirmation(
                    tool_name=self.name,
                    params=invocation.params,
                    description=f"Execute (BLOCKED): {params.command}",
                    command=params.command,
                    is_dangerous=True,
                )

        return ToolConfirmation(
            tool_name=self.name,
            params=invocation.params,
            description=f"Execute: {params.command}",
            command=params.command,
            is_dangerous=False,
        )

    async def execute(self, invocation: ToolInvocation) -> ToolResult:
        params = ShellParams(**invocation.params)
        command = params.command.lower().strip()
        if any(blocked in command for blocked in BLOCKED_COMMANDS):
            return ToolResult.error_result(
                f"Command blocked for safety: {params.command}",
                metadata={"blocked": True},
            )

        workspace = Path(invocation.cwd).resolve()
        requested_cwd = params.cwd or "."
        try:
            cwd = resolve_path(
                workspace,
                requested_cwd,
                workspace_only=self.config.sandbox.mode != SandboxMode.HOST,
            )
        except WorkspacePathError as error:
            return ToolResult.error_result(str(error))

        if not cwd.exists() or not cwd.is_dir():
            return ToolResult.error_result(f"Working directory doesn't exist: {cwd}")

        try:
            result = await self.executor.execute(
                params.command,
                workspace,
                cwd,
                params.timeout,
            )
        except (SandboxUnavailableError, WorkspaceSyncError) as error:
            return ToolResult.error_result(str(error))

        output = result.stdout
        if result.stderr:
            output += ("\n--- stderr ---\n" if output else "") + result.stderr
        if result.exit_code not in (None, 0) and not result.timed_out:
            output += f"\nExit code: {result.exit_code}"
        if result.notice:
            output = f"{result.notice}\n{output}"

        if result.timed_out:
            return ToolResult.error_result(
                result.stderr,
                output=output,
                metadata={"fallback_to_host": bool(result.notice)},
            )

        return ToolResult(
            success=result.exit_code == 0,
            output=output,
            error=result.stderr if result.exit_code != 0 else None,
            exit_code=result.exit_code,
            truncated=result.truncated,
            metadata={"fallback_to_host": bool(result.notice)},
        )

    async def close(self) -> None:
        await self.executor.close()
