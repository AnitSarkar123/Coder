import asyncio
import difflib
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Literal
from config.config import Config
from tools.base import Tool, ToolConfirmation, ToolInvocation, ToolKind, ToolResult
from dataclasses import dataclass
from pydantic import BaseModel, Field, model_validator

READ_ONLY_TOOLS = ["read_file", "grep", "glob", "list_dir"]
ISOLATED_EDIT_TOOLS = READ_ONLY_TOOLS + ["edit", "write_file", "apply_patch"]
WORKSPACE_EXCLUDED_ENTRIES = {
    ".git",
    ".venv",
    "venv",
    "env",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "build",
    "dist",
}
MAX_PATCH_CHARS = 100_000


class SubagentParams(BaseModel):
    goal: str = Field(
        ..., description="The specific task or goal for the subagent to accomplish"
    )


class ParallelSubagentTask(BaseModel):
    profile: Literal[
        "codebase_investigator",
        "code_reviewer",
        "implementer",
        "test_engineer",
        "documentation",
        "custom",
    ] = Field(
        ...,
        description=(
            "Existing specialist profile, or custom to define an ad-hoc specialist"
        ),
    )
    goal: str = Field(
        ...,
        min_length=1,
        description="A focused investigation independent from the other task",
    )
    custom_name: str | None = Field(
        None,
        min_length=1,
        max_length=60,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9 _-]*$",
        description="Required display name when profile is custom",
    )
    custom_instructions: str | None = Field(
        None,
        min_length=1,
        max_length=2000,
        description="Required specialty instructions when profile is custom",
    )

    @model_validator(mode="after")
    def validate_custom_profile(self) -> "ParallelSubagentTask":
        if self.profile == "custom":
            if not self.custom_name or not self.custom_name.strip():
                raise ValueError("custom_name is required for a custom profile")
            if not self.custom_instructions or not self.custom_instructions.strip():
                raise ValueError(
                    "custom_instructions are required for a custom profile"
                )
        elif self.custom_name is not None or self.custom_instructions is not None:
            raise ValueError(
                "custom_name and custom_instructions are only valid for a custom profile"
            )
        return self


class ParallelSubagentsParams(BaseModel):
    tasks: list[ParallelSubagentTask] = Field(
        ...,
        min_length=1,
        max_length=3,
        description=(
            "One to three independent tasks. Writable agents work in isolated "
            "copies and return diffs for the parent to review and apply."
        ),
    )


@dataclass
class SubagentDefinition:
    name: str
    description: str
    goal_prompt: str
    allowed_tools: list[str] | None = None
    max_turns: int = 20
    timeout_seconds: float = 600
    isolated_workspace: bool = False


class SubagentTool(Tool):
    def __init__(self, config: Config, definition: SubagentDefinition):
        super().__init__(config)
        self.definition = definition

    @property
    def name(self) -> str:
        return f"subagent_{self.definition.name}"

    @property
    def description(self) -> str:
        return f"subagent_{self.definition.description}"

    schema = SubagentParams

    def is_mutating(self, params: dict[str, Any]) -> bool:
        return True

    async def execute(self, invocation: ToolInvocation) -> ToolResult:
        params = SubagentParams(**invocation.params)
        if not params.goal:
            return ToolResult.error_result("No goal specified for sub-agent")

        if not self.definition.isolated_workspace:
            return await self._run_subagent(params.goal, invocation.cwd)

        try:
            with tempfile.TemporaryDirectory(prefix="ai-agent-worker-") as temp_dir:
                workspace = Path(temp_dir) / "workspace"
                shutil.copytree(
                    Path(invocation.cwd).resolve(),
                    workspace,
                    ignore=self._ignore_workspace_entries,
                )
                before = self._snapshot_workspace(workspace)
                result = await self._run_subagent(params.goal, workspace)
                after = self._snapshot_workspace(workspace)
                patch = self._build_workspace_patch(before, after)
                output = result.output
                if patch:
                    output += (
                        "\n\nChanges from isolated workspace "
                        "(review and apply in parent):\n"
                        + patch
                    )
                else:
                    output += "\n\nNo workspace changes were produced."

                metadata = {
                    **result.metadata,
                    "isolated_workspace": True,
                    "changed_files": self._changed_workspace_files(before, after),
                }
                if result.success:
                    return ToolResult.success_result(output, metadata=metadata)
                return ToolResult.error_result(
                    result.error or "Subagent task failed",
                    output=output,
                    metadata=metadata,
                )
        except Exception as e:
            return ToolResult.error_result(
                f"Isolated subagent workspace failed: {e}",
                metadata={"isolated_workspace": True},
            )

    @staticmethod
    def _ignore_workspace_entries(directory: str, names: list[str]) -> set[str]:
        ignored = set()
        for name in names:
            path = Path(directory) / name
            if (
                name in WORKSPACE_EXCLUDED_ENTRIES
                or name == ".env"
                or name.startswith(".env.")
                or path.is_symlink()
            ):
                ignored.add(name)
        return ignored

    @classmethod
    def _snapshot_workspace(cls, workspace: Path) -> dict[str, bytes]:
        files: dict[str, bytes] = {}
        for root, dirs, filenames in os.walk(workspace, followlinks=False):
            ignored_dirs = cls._ignore_workspace_entries(root, dirs)
            dirs[:] = sorted(name for name in dirs if name not in ignored_dirs)
            for name in filenames:
                path = Path(root) / name
                if name in cls._ignore_workspace_entries(root, [name]):
                    continue
                files[str(path.relative_to(workspace))] = path.read_bytes()
        return files

    @staticmethod
    def _changed_workspace_files(
        before: dict[str, bytes],
        after: dict[str, bytes],
    ) -> list[str]:
        return sorted(
            path
            for path in before.keys() | after.keys()
            if before.get(path) != after.get(path)
        )

    @classmethod
    def _build_workspace_patch(
        cls,
        before: dict[str, bytes],
        after: dict[str, bytes],
    ) -> str:
        sections = []
        for path in cls._changed_workspace_files(before, after):
            old_bytes = before.get(path, b"")
            new_bytes = after.get(path, b"")
            try:
                old_text = old_bytes.decode("utf-8")
                new_text = new_bytes.decode("utf-8")
            except UnicodeDecodeError as e:
                raise ValueError(f"Worker changed a non-UTF-8 file: {path}") from e

            diff = "".join(
                difflib.unified_diff(
                    old_text.splitlines(keepends=True),
                    new_text.splitlines(keepends=True),
                    fromfile=f"a/{path}" if path in before else "/dev/null",
                    tofile=f"b/{path}" if path in after else "/dev/null",
                )
            )
            if diff:
                sections.append(diff)

        patch = "".join(sections)
        if len(patch) > MAX_PATCH_CHARS:
            raise ValueError(
                f"Worker patch exceeds the {MAX_PATCH_CHARS}-character limit"
            )
        return patch

    def _workspace_confirmation_callback(
        self,
        workspace: Path,
    ):
        workspace = workspace.resolve()

        def approve(confirmation: ToolConfirmation) -> bool:
            if confirmation.command or not confirmation.affected_paths:
                return False
            try:
                return all(
                    path.resolve().is_relative_to(workspace)
                    for path in confirmation.affected_paths
                )
            except (OSError, RuntimeError):
                return False

        return approve

    async def _run_subagent(self, goal: str, cwd: Path) -> ToolResult:
        from agent.agent import Agent
        from agent.events import AgentEventType

        config_dict = self.config.to_dict()
        config_dict["cwd"] = str(cwd)
        config_dict["max_turns"] = self.definition.max_turns
        config_dict["mcp_servers"] = {}
        config_dict["discover_custom_tools"] = False
        config_dict["hooks_enabled"] = False
        config_dict["hooks"] = []
        if "jev_router" in config_dict:
            config_dict["jev_router"]["enabled"] = False
        if self.definition.allowed_tools:
            config_dict["allowed_tools"] = self.definition.allowed_tools

        subagent_config = Config(**config_dict)

        prompt = f"""You are a specialized sub-agent with a specific task to complete.

        {self.definition.goal_prompt}

        YOUR TASK:
        {goal}

        IMPORTANT:
        - Focus only on completing the specified task
        - Do not engage in unrelated actions
        - Once you have completed the task or have the answer, provide your final response
        - Be concise and direct in your output
        """

        confirmation_callback = (
            self._workspace_confirmation_callback(cwd)
            if self.definition.isolated_workspace
            else None
        )
        tool_calls = []
        final_response = None
        error = None
        terminate_response = "goal"

        try:
            async with Agent(
                subagent_config,
                confirmation_callback=confirmation_callback,
            ) as agent:
                async def consume_events():
                    nonlocal terminate_response, final_response, error
                    async for event in agent.run(prompt):
                        if event.type == AgentEventType.TOOL_CALL_START:
                            tool_calls.append(event.data.get("name"))
                        elif event.type == AgentEventType.TEXT_COMPLETE:
                            final_response = event.data.get("content")
                        elif event.type == AgentEventType.AGENT_END:
                            if final_response is None:
                                final_response = event.data.get("response")
                        elif event.type == AgentEventType.AGENT_ERROR:
                            terminate_response = "error"
                            error = event.data.get("error", "Unknown")
                            final_response = f"Sub-agent error: {error}"
                            break

                try:
                    await asyncio.wait_for(
                        consume_events(),
                        timeout=self.definition.timeout_seconds,
                    )
                except asyncio.TimeoutError:
                    terminate_response = "timeout"
                    error = "Sub-agent timed out"
                    final_response = error
        except Exception as e:
            terminate_response = "error"
            error = str(e)
            final_response = f"Sub-agent failed: {e}"

        result = f"""Sub-agent '{self.definition.name}' completed. 
        Termination: {terminate_response}
        Tools called: {', '.join(tool_calls) if tool_calls else 'None'}

        Result:
        {final_response or 'No response'}
        """

        if error:
            return ToolResult.error_result(result)

        return ToolResult.success_result(result)


CODEBASE_INVESTIGATOR = SubagentDefinition(
    name="codebase_investigator",
    description="Investigates the codebase to answer questions about code structure, patterns, and implementations",
    goal_prompt="""You are a codebase investigation specialist.
Your job is to explore and understand code to answer questions.
Use read_file, grep, glob, and list_dir to investigate.
Do NOT modify any files.""",
    allowed_tools=READ_ONLY_TOOLS,
)

CODE_REVIEWER = SubagentDefinition(
    name="code_reviewer",
    description="Reviews code changes and provides feedback on quality, bugs, and improvements",
    goal_prompt="""You are a code review specialist.
Your job is to review code and provide constructive feedback.
Look for bugs, code smells, security issues, and improvement opportunities.
Use read_file, list_dir, grep and glob to examine the code.
Do NOT modify any files.""",
    allowed_tools=READ_ONLY_TOOLS,
    max_turns=10,
    timeout_seconds=300,
)

IMPLEMENTER = SubagentDefinition(
    name="implementer",
    description="Implements a focused code change in an isolated workspace and returns a diff",
    goal_prompt="""You are an implementation specialist.
Implement only the assigned, self-contained change in your isolated workspace.
Use read_file, grep, glob, list_dir, edit, write_file, and apply_patch.
Do not use shell, network, or external tools. The parent reviews and applies your diff.""",
    allowed_tools=ISOLATED_EDIT_TOOLS,
    max_turns=20,
    timeout_seconds=600,
    isolated_workspace=True,
)

TEST_ENGINEER = SubagentDefinition(
    name="test_engineer",
    description="Adds or improves focused tests in an isolated workspace and returns a diff",
    goal_prompt="""You are a test engineering specialist.
Inspect the existing test patterns and add or improve focused tests for the assigned change.
Use read_file, grep, glob, list_dir, edit, write_file, and apply_patch.
Do not use shell, network, or external tools. The parent reviews and applies your diff;
the parent will run tests.""",
    allowed_tools=ISOLATED_EDIT_TOOLS,
    max_turns=15,
    timeout_seconds=450,
    isolated_workspace=True,
)

DOCUMENTATION_WRITER = SubagentDefinition(
    name="documentation",
    description="Updates directly relevant project documentation in an isolated workspace and returns a diff",
    goal_prompt="""You are a documentation specialist.
Update only documentation directly relevant to the assigned change.
Use read_file, grep, glob, list_dir, edit, write_file, and apply_patch.
Do not use shell, network, or external tools. The parent reviews and applies your diff.""",
    allowed_tools=ISOLATED_EDIT_TOOLS,
    max_turns=12,
    timeout_seconds=300,
    isolated_workspace=True,
)


def get_default_subagent_definitions() -> list[SubagentDefinition]:
    return [
        CODEBASE_INVESTIGATOR,
        CODE_REVIEWER,
        IMPLEMENTER,
        TEST_ENGINEER,
        DOCUMENTATION_WRITER,
    ]


def create_custom_subagent_definition(
    task: ParallelSubagentTask,
) -> SubagentDefinition:
    if task.profile != "custom" or not task.custom_name or not task.custom_instructions:
        raise ValueError("A custom task requires a name and instructions")

    return SubagentDefinition(
        name=task.custom_name,
        description=f"Ad-hoc specialist: {task.custom_name}",
        goal_prompt=(
            f"You are a specialist in {task.custom_name}.\n"
            f"{task.custom_instructions}\n"
            "Work only in the isolated workspace. You may use read_file, grep, glob, "
            "list_dir, edit, write_file, and apply_patch. Do not use shell, network, "
            "MCP, or custom tools."
        ),
        allowed_tools=ISOLATED_EDIT_TOOLS,
        max_turns=15,
        timeout_seconds=450,
        isolated_workspace=True,
    )


class ParallelSubagentsTool(Tool):
    name = "parallel_subagents"
    description = (
        "Automatically delegate up to three independent tasks to specialized agents "
        "and receive their results together. Use only when tasks can safely proceed "
        "in parallel. Profiles: codebase_investigator (read-only research), "
        "code_reviewer (read-only review), implementer, test_engineer, and "
        "documentation. Use profile=custom with custom_name and custom_instructions "
        "to define an ad-hoc specialist. All writable profiles, including custom "
        "ones, work in separate temporary copies and return diffs; the parent "
        "reviews and applies all changes. They cannot run shell commands or access "
        "MCP/custom tools."
    )
    kind = ToolKind.READ
    schema = ParallelSubagentsParams

    async def execute(self, invocation: ToolInvocation) -> ToolResult:
        params = ParallelSubagentsParams(**invocation.params)
        definitions = {
            definition.name: definition
            for definition in get_default_subagent_definitions()
        }

        async def run_task(task: ParallelSubagentTask) -> ToolResult:
            if task.profile == "custom":
                definition = create_custom_subagent_definition(task)
            else:
                definition = definitions[task.profile]

            subagent = SubagentTool(self.config, definition)
            return await subagent.execute(
                ToolInvocation(
                    params={"goal": task.goal},
                    cwd=invocation.cwd,
                )
            )

        results = await asyncio.gather(
            *(run_task(task) for task in params.tasks),
            return_exceptions=True,
        )

        output_sections = []
        failures = 0
        for index, (task, result) in enumerate(zip(params.tasks, results), start=1):
            if isinstance(result, BaseException):
                failures += 1
                status = "failed"
                output = f"Subagent raised {type(result).__name__}: {result}"
            else:
                status = "completed" if result.success else "failed"
                failures += not result.success
                output = result.to_model_output()

            task_label = (
                f"custom:{task.custom_name}"
                if task.profile == "custom"
                else task.profile
            )
            output_sections.append(
                f"## Task {index}: {task_label} ({status})\n{output}"
            )

        combined_output = "\n\n".join(output_sections)
        metadata = {
            "tasks": len(params.tasks),
            "failed": failures,
        }
        if failures:
            return ToolResult.error_result(
                f"{failures} of {len(params.tasks)} subagent task(s) failed",
                output=combined_output,
                metadata=metadata,
            )

        return ToolResult.success_result(combined_output, metadata=metadata)