import asyncio
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

from pydantic import ValidationError

from agent.events import AgentEvent
from config.config import ApprovalPolicy, Config
from tools.base import ToolConfirmation, ToolInvocation, ToolResult
from safety.approval import ApprovalContext, ApprovalDecision, ApprovalManager
from tools.subagents import (
    ParallelSubagentsParams,
    ParallelSubagentsTool,
    SubagentDefinition,
    SubagentTool,
    create_custom_subagent_definition,
    get_default_subagent_definitions,
)


class TestParallelSubagents(unittest.IsolatedAsyncioTestCase):
    def test_input_is_bounded_and_profiles_are_fixed(self):
        with self.assertRaises(ValidationError):
            ParallelSubagentsParams(
                tasks=[
                    {"profile": "codebase_investigator", "goal": f"task {index}"}
                    for index in range(4)
                ]
            )

        with self.assertRaises(ValidationError):
            ParallelSubagentsParams(
                tasks=[{"profile": "shell", "goal": "run a command"}]
            )

        with self.assertRaises(ValidationError):
            ParallelSubagentsParams(
                tasks=[{"profile": "custom", "goal": "parse code"}]
            )

        with self.assertRaises(ValidationError):
            ParallelSubagentsParams(
                tasks=[
                    {
                        "profile": "implementer",
                        "goal": "parse code",
                        "custom_name": "Parser expert",
                        "custom_instructions": "Support language grammar",
                    }
                ]
            )

        custom = ParallelSubagentsParams(
            tasks=[
                {
                    "profile": "custom",
                    "goal": "Implement the Rust parser",
                    "custom_name": "Rust parser expert",
                    "custom_instructions": "Focus on Rust syntax parsing.",
                }
            ]
        )
        self.assertEqual(custom.tasks[0].custom_name, "Rust parser expert")
        custom_definition = create_custom_subagent_definition(custom.tasks[0])
        self.assertTrue(custom_definition.isolated_workspace)
        self.assertEqual(
            set(custom_definition.allowed_tools or []),
            {
                "read_file",
                "grep",
                "glob",
                "list_dir",
                "edit",
                "write_file",
                "apply_patch",
            },
        )
        self.assertNotIn("shell", custom_definition.allowed_tools or [])

        definitions = get_default_subagent_definitions()
        for definition in definitions[:2]:
            self.assertEqual(
                set(definition.allowed_tools or []),
                {"read_file", "grep", "glob", "list_dir"},
            )
            self.assertFalse(definition.isolated_workspace)
        for definition in definitions[2:]:
            self.assertTrue(definition.isolated_workspace)
            self.assertNotIn("shell", definition.allowed_tools or [])
            self.assertNotIn("web_fetch", definition.allowed_tools or [])

    async def test_tasks_run_concurrently_and_results_are_combined(self):
        active = 0
        maximum_active = 0
        profiles = []

        async def fake_execute(subagent, invocation):
            nonlocal active, maximum_active
            active += 1
            maximum_active = max(maximum_active, active)
            profiles.append(subagent.definition.name)
            await asyncio.sleep(0)
            active -= 1
            return ToolResult.success_result(invocation.params["goal"])

        tool = ParallelSubagentsTool(Config())
        params = {
            "tasks": [
                {
                    "profile": "codebase_investigator",
                    "goal": "Trace the configuration flow",
                },
                {
                    "profile": "code_reviewer",
                    "goal": "Review tool validation",
                },
                {
                    "profile": "test_engineer",
                    "goal": "Inspect missing test coverage",
                },
            ]
        }

        with patch.object(SubagentTool, "execute", fake_execute):
            result = await tool.execute(
                ToolInvocation(params=params, cwd=Path.cwd())
            )

        self.assertTrue(result.success)
        self.assertEqual(maximum_active, 3)
        self.assertEqual(
            profiles,
            ["codebase_investigator", "code_reviewer", "test_engineer"],
        )
        self.assertIn("Trace the configuration flow", result.output)
        self.assertIn("Review tool validation", result.output)
        self.assertIn("Inspect missing test coverage", result.output)
        self.assertFalse(tool.is_mutating(params))

    async def test_custom_profile_is_created_with_only_isolated_edit_tools(self):
        definitions = []

        async def fake_execute(subagent, invocation):
            definitions.append(subagent.definition)
            return ToolResult.success_result("custom task done")

        tool = ParallelSubagentsTool(Config())
        params = {
            "tasks": [
                {
                    "profile": "custom",
                    "custom_name": "Rust parser expert",
                    "custom_instructions": "Focus on Rust syntax parsing.",
                    "goal": "Implement Rust parsing support.",
                }
            ]
        }

        with patch.object(SubagentTool, "execute", fake_execute):
            result = await tool.execute(
                ToolInvocation(params=params, cwd=Path.cwd())
            )

        self.assertTrue(result.success)
        self.assertEqual(definitions[0].name, "Rust parser expert")
        self.assertTrue(definitions[0].isolated_workspace)
        self.assertEqual(
            set(definitions[0].allowed_tools or []),
            {"read_file", "grep", "glob", "list_dir", "edit", "write_file", "apply_patch"},
        )
        self.assertNotIn("shell", definitions[0].allowed_tools or [])
        self.assertIn("custom:Rust parser expert", result.output)

    async def test_partial_failures_are_reported_with_other_results(self):
        async def fake_execute(subagent, invocation):
            if "fail" in invocation.params["goal"]:
                return ToolResult.error_result("investigation failed")
            return ToolResult.success_result("investigation completed")

        tool = ParallelSubagentsTool(Config())
        params = {
            "tasks": [
                {"profile": "codebase_investigator", "goal": "succeed"},
                {"profile": "code_reviewer", "goal": "fail"},
            ]
        }

        with patch.object(SubagentTool, "execute", fake_execute):
            result = await tool.execute(
                ToolInvocation(params=params, cwd=Path.cwd())
            )

        self.assertFalse(result.success)
        self.assertEqual(result.metadata, {"tasks": 2, "failed": 1})
        self.assertIn("investigation completed", result.output)
        self.assertIn("investigation failed", result.output)
        self.assertIn("1 of 2 subagent task(s) failed", result.error)

    async def test_unexpected_child_exception_is_reported(self):
        async def fake_execute(subagent, invocation):
            raise RuntimeError("child crashed")

        tool = ParallelSubagentsTool(Config())
        params = {
            "tasks": [
                {"profile": "codebase_investigator", "goal": "inspect"},
            ]
        }

        with patch.object(SubagentTool, "execute", fake_execute):
            result = await tool.execute(
                ToolInvocation(params=params, cwd=Path.cwd())
            )

        self.assertFalse(result.success)
        self.assertIn("RuntimeError: child crashed", result.output)
        self.assertEqual(result.metadata, {"tasks": 1, "failed": 1})

    async def test_writable_worker_returns_diff_without_touching_parent_workspace(self):
        child_configs = []

        class FakeAgent:
            def __init__(self, config, confirmation_callback=None):
                self.config = config
                self.confirmation_callback = confirmation_callback
                child_configs.append(config)

            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc_val, exc_tb):
                return None

            async def run(self, prompt):
                (self.config.cwd / "sample.py").write_text(
                    "updated\n",
                    encoding="utf-8",
                )
                yield AgentEvent.text_complete("Updated sample")
                yield AgentEvent.agent_end("Finished")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "sample.py"
            source.write_text("original\n", encoding="utf-8")
            tool = SubagentTool(
                Config(cwd=root),
                next(
                    definition
                    for definition in get_default_subagent_definitions()
                    if definition.name == "implementer"
                ),
            )

            agent_module = ModuleType("agent.agent")
            agent_module.Agent = FakeAgent
            with patch.dict("sys.modules", {"agent.agent": agent_module}):
                result = await tool.execute(
                    ToolInvocation(
                        params={"goal": "Update sample.py"},
                        cwd=root,
                    )
                )

        self.assertTrue(result.success)
        self.assertEqual(source.read_text(encoding="utf-8"), "original\n")
        self.assertIn("-original", result.output)
        self.assertIn("+updated", result.output)
        self.assertEqual(result.metadata["changed_files"], ["sample.py"])
        self.assertNotEqual(child_configs[0].cwd, root)
        self.assertEqual(child_configs[0].mcp_servers, {})
        self.assertFalse(child_configs[0].discover_custom_tools)
        self.assertFalse(child_configs[0].hooks_enabled)
        self.assertEqual(child_configs[0].hooks, [])
        self.assertFalse(child_configs[0].jev_router.enabled)
        self.assertNotIn("shell", child_configs[0].allowed_tools)

    async def test_worker_timeout_is_reported_as_failure(self):
        class FakeAgent:
            def __init__(self, config, confirmation_callback=None):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc_val, exc_tb):
                return None

            async def run(self, prompt):
                await asyncio.sleep(1)
                yield AgentEvent.text_complete("Too late")

        tool = SubagentTool(
            Config(),
            SubagentDefinition(
                name="timeout_test",
                description="test timeout handling",
                goal_prompt="test",
                timeout_seconds=0.01,
            ),
        )

        agent_module = ModuleType("agent.agent")
        agent_module.Agent = FakeAgent
        with patch.dict("sys.modules", {"agent.agent": agent_module}):
            result = await tool._run_subagent("wait", Path.cwd())

        self.assertFalse(result.success)
        self.assertIn("timed out", result.error.lower())

    def test_isolated_write_confirmation_rejects_parent_escape(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "workspace"
            root.mkdir()
            tool = SubagentTool(
                Config(cwd=root),
                SubagentDefinition(
                    name="test",
                    description="test",
                    goal_prompt="test",
                    isolated_workspace=True,
                ),
            )
            callback = tool._workspace_confirmation_callback(root)
            self.assertFalse(
                callback(
                    ToolConfirmation(
                        tool_name="edit",
                        params={},
                        description="outside",
                        affected_paths=[root / ".." / "outside.txt"],
                    )
                )
            )

    async def test_approval_manager_canonicalizes_paths_before_allowing_writes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "workspace"
            root.mkdir()
            path = root / ".." / "outside.txt"
            manager = ApprovalManager(ApprovalPolicy.ON_REQUEST, root)
            decision = await manager.check_approval(
                ApprovalContext(
                    tool_name="edit",
                    params={},
                    is_mutating=True,
                    affected_paths=[path],
                )
            )

        self.assertEqual(decision, ApprovalDecision.NEEDS_CONFIRMATION)


if __name__ == "__main__":
    unittest.main()
