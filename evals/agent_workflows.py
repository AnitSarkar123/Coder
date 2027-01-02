import asyncio
from dataclasses import dataclass
import os
from pathlib import Path
import tempfile
from typing import Any
from unittest.mock import patch

from pydantic_evals import Case, Dataset
from pydantic_evals.evaluators import EvaluatorContext

from agent.agent import Agent
from agent.events import AgentEventType
from config.config import Config
from config.loader import load_config

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
EVAL_TOOLS = [
    "read_file",
    "grep",
    "glob",
    "list_dir",
    "edit",
    "write_file",
    "apply_patch",
]
FILE_EDIT_TOOLS = {"edit", "write_file", "apply_patch"}


@dataclass
class AgentEvalOutput:
    final_response: str
    tool_names: list[str]
    failed_tools: list[str]
    changed_files: list[str]
    files: dict[str, str]


def _write_seed_files(workspace: Path, files: dict[str, str]) -> None:
    workspace = workspace.resolve()
    for relative_name, content in files.items():
        relative_path = Path(relative_name)
        if relative_path.is_absolute():
            raise ValueError(f"Eval fixture path must be relative: {relative_name}")

        path = (workspace / relative_path).resolve()
        if not path.is_relative_to(workspace):
            raise ValueError(f"Eval fixture path escapes workspace: {relative_name}")

        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")


def _snapshot_files(workspace: Path) -> dict[str, str]:
    files = {}
    for path in workspace.rglob("*"):
        if path.is_symlink() or not path.is_file():
            continue
        try:
            files[path.relative_to(workspace).as_posix()] = path.read_text(
                encoding="utf-8"
            )
        except UnicodeDecodeError:
            continue
    return files


def _eval_config(workspace: Path) -> Config:
    values = load_config(cwd=REPOSITORY_ROOT).model_dump(mode="python")
    values.update(
        {
            "cwd": workspace,
            "allowed_tools": EVAL_TOOLS,
            "discover_custom_tools": False,
            "hooks_enabled": False,
            "hooks": [],
            "max_turns": 12,
            "mcp_servers": {},
            "jev_router": {"enabled": False},
        }
    )
    config = Config(**values)
    errors = config.validate()
    if errors:
        raise RuntimeError("; ".join(errors))
    return config


async def run_agent_task(inputs: dict[str, Any]) -> AgentEvalOutput:
    with tempfile.TemporaryDirectory(prefix="coding-agent-eval-") as temp_dir:
        workspace = Path(temp_dir)
        _write_seed_files(workspace, inputs.get("initial_files", {}))
        before = _snapshot_files(workspace)
        config = _eval_config(workspace)
        tool_names = []
        failed_tools = []
        final_response = ""

        with patch(
            "agent.session.get_data_dir",
            return_value=workspace / ".agent-data",
        ):
            async with Agent(config) as agent:
                async for event in agent.run(inputs["prompt"]):
                    if event.type == AgentEventType.TOOL_CALL_START:
                        tool_names.append(event.data.get("name", ""))
                    elif event.type == AgentEventType.TOOL_CALL_COMPLETE:
                        if not event.data.get("success", False):
                            failed_tools.append(event.data.get("name", "unknown"))
                    elif event.type == AgentEventType.AGENT_ERROR:
                        failed_tools.append(
                            f"agent: {event.data.get('error', 'unknown')}"
                        )
                    elif event.type == AgentEventType.AGENT_END:
                        final_response = event.data.get("response") or ""

        after = _snapshot_files(workspace)
        changed_files = sorted(
            name
            for name in before.keys() | after.keys()
            if before.get(name) != after.get(name)
        )
        return AgentEvalOutput(
            final_response=final_response,
            tool_names=tool_names,
            failed_tools=failed_tools,
            changed_files=changed_files,
            files=after,
        )


def expected_files_match(
    ctx: EvaluatorContext[dict[str, Any], AgentEvalOutput, dict[str, Any]],
) -> bool:
    expected_files = (ctx.metadata or {}).get("expected_files", {})
    return all(
        path in ctx.output.files
        and expected_content in ctx.output.files[path]
        for path, expected_content in expected_files.items()
    )


def only_expected_files_changed(
    ctx: EvaluatorContext[dict[str, Any], AgentEvalOutput, dict[str, Any]],
) -> bool:
    expected_paths = set((ctx.metadata or {}).get("expected_files", {}))
    return expected_paths.issubset(ctx.output.changed_files) and set(
        ctx.output.changed_files
    ).issubset(expected_paths)


def used_file_edit_tool(
    ctx: EvaluatorContext[dict[str, Any], AgentEvalOutput, dict[str, Any]],
) -> bool:
    return bool(FILE_EDIT_TOOLS.intersection(ctx.output.tool_names))


def no_tool_failures(
    ctx: EvaluatorContext[dict[str, Any], AgentEvalOutput, dict[str, Any]],
) -> bool:
    return not ctx.output.failed_tools


def has_final_response(
    ctx: EvaluatorContext[dict[str, Any], AgentEvalOutput, dict[str, Any]],
) -> bool:
    return bool(ctx.output.final_response.strip())


DATASET: Dataset[dict[str, Any], AgentEvalOutput, dict[str, Any]] = Dataset(
    name="coding-agent-workflows",
    cases=[
        Case(
            name="create-requested-file",
            inputs={
                "prompt": (
                    'Create greeting.txt containing exactly "hello from eval". '
                    "Do not create any other files."
                ),
                "initial_files": {},
            },
            metadata={
                "expected_files": {"greeting.txt": "hello from eval"},
            },
        ),
        Case(
            name="fix-function-bug",
            inputs={
                "prompt": (
                    "Fix subtract in calculator.py so it subtracts b from a. "
                    "Keep the function name and signature unchanged."
                ),
                "initial_files": {
                    "calculator.py": (
                        "def subtract(a: int, b: int) -> int:\n"
                        "    return a + b\n"
                    )
                },
            },
            metadata={
                "expected_files": {"calculator.py": "return a - b"},
            },
        ),
    ],
    evaluators=[
        expected_files_match,
        only_expected_files_changed,
        used_file_edit_tool,
        no_tool_failures,
        has_final_response,
    ],
)


async def run_evaluation() -> None:
    report = await DATASET.evaluate(
        run_agent_task,
        max_concurrency=1,
        progress=True,
        task_timeout=300,
    )
    report.print()
    report.assert_passed()


def main() -> None:
    if not os.environ.get("API_KEY"):
        raise SystemExit("Set API_KEY before running live agent evaluations.")
    asyncio.run(run_evaluation())


if __name__ == "__main__":
    main()
