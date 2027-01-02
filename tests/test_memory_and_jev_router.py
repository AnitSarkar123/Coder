import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from agent.agent import Agent
from agent.tool_router import JevToolRouter
from config.config import Config
from tools.base import Tool, ToolInvocation
from tools.builtin.memory import MemoryTool


class TestMemoryTool(unittest.IsolatedAsyncioTestCase):
    async def test_short_term_memory_is_session_local_and_long_term_is_persistent(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch(
                "tools.builtin.memory.get_data_dir",
                return_value=Path(directory),
            ):
                tool = MemoryTool(Config())
                invocation_cwd = Config().cwd

                result = await tool.execute(
                    ToolInvocation(
                        params={
                            "action": "set",
                            "scope": "short_term",
                            "key": "task",
                            "value": "in progress",
                        },
                        cwd=invocation_cwd,
                    )
                )
                self.assertTrue(result.success)

                read_result = await tool.execute(
                    ToolInvocation(
                        params={
                            "action": "get",
                            "scope": "short_term",
                            "key": "task",
                        },
                        cwd=invocation_cwd,
                    )
                )
                self.assertIn("in progress", read_result.output)

                other_session_tool = MemoryTool(Config())
                isolated_result = await other_session_tool.execute(
                    ToolInvocation(
                        params={
                            "action": "get",
                            "scope": "short_term",
                            "key": "task",
                        },
                        cwd=invocation_cwd,
                    )
                )
                self.assertFalse(isolated_result.metadata["found"])

                await tool.execute(
                    ToolInvocation(
                        params={
                            "action": "set",
                            "key": "preference",
                            "value": "concise",
                        },
                        cwd=invocation_cwd,
                    )
                )
                persistent_result = await MemoryTool(Config()).execute(
                    ToolInvocation(
                        params={"action": "get", "key": "preference"},
                        cwd=invocation_cwd,
                    )
                )
                self.assertIn("concise", persistent_result.output)


class TestJevToolRouter(unittest.IsolatedAsyncioTestCase):
    class DummyTool(Tool):
        def __init__(self, name: str, description: str):
            self.name = name
            self.description = description

        @property
        def schema(self):
            return {"type": "object", "properties": {}}

        async def execute(self, invocation):
            raise NotImplementedError

    async def test_selection_is_intersected_with_available_tools(self):
        config = Config(
            jev_router={"enabled": True, "base_url": "https://gateway.test/v1"}
        )
        tools = [
            self.DummyTool("read_file", "Read a file"),
            self.DummyTool("shell", "Run a command"),
        ]
        completion_response = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=json.dumps({"tools": ["shell", "unknown"]})
                    )
                )
            ]
        )
        fake_client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=AsyncMock(return_value=completion_response)
                )
            )
        )
        with patch.dict(os.environ, {"JEV_API_KEY": "test-key"}), patch(
            "agent.tool_router.AsyncOpenAI", return_value=fake_client
        ):
            selected = await JevToolRouter(config).select_tools(
                "run a command", tools
            )

        self.assertEqual(selected, ["shell"])

    async def test_unavailable_router_returns_none_for_existing_selection_fallback(self):
        config = Config(
            jev_router={"enabled": True, "base_url": "https://gateway.test/v1"}
        )
        with patch.dict(os.environ, {}, clear=True):
            selected = await JevToolRouter(config).select_tools(
                "read a file",
                [self.DummyTool("read_file", "Read a file")],
            )

        self.assertIsNone(selected)

    async def test_memory_scope_uses_only_the_current_request(self):
        config = Config(
            jev_router={"enabled": True, "base_url": "https://gateway.test/v1"}
        )
        completion_response = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=json.dumps({"scope": "short_term"})
                    )
                )
            ]
        )
        create = AsyncMock(return_value=completion_response)
        fake_client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=create)
            )
        )
        request = "Keep this task note only for this session."
        with patch.dict(os.environ, {"JEV_API_KEY": "test-key"}), patch(
            "agent.tool_router.AsyncOpenAI", return_value=fake_client
        ):
            scope = await JevToolRouter(config).classify_memory_scope(request)

        request_payload = json.loads(create.call_args.kwargs["messages"][1]["content"])
        self.assertEqual(scope, "short_term")
        self.assertEqual(request_payload, {"request": request})


class TestAgentMemoryScopeSelection(unittest.IsolatedAsyncioTestCase):
    async def test_jev_fills_scope_only_when_the_llm_omits_it(self):
        agent = Agent.__new__(Agent)
        classifier = AsyncMock(return_value="short_term")
        agent.session = SimpleNamespace(
            tool_router=SimpleNamespace(classify_memory_scope=classifier)
        )
        arguments = {"action": "set", "key": "task", "value": "current"}

        resolved = await agent._prepare_tool_arguments(
            "memory",
            arguments,
            "Keep this only for the current task.",
        )

        self.assertEqual(resolved["scope"], "short_term")
        self.assertNotIn("scope", arguments)
        classifier.assert_awaited_once_with("Keep this only for the current task.")

    async def test_explicit_llm_scope_is_kept_without_calling_jev(self):
        agent = Agent.__new__(Agent)
        classifier = AsyncMock(return_value="short_term")
        agent.session = SimpleNamespace(
            tool_router=SimpleNamespace(classify_memory_scope=classifier)
        )
        arguments = {
            "action": "set",
            "scope": "long_term",
            "key": "preference",
            "value": "concise",
        }

        resolved = await agent._prepare_tool_arguments(
            "memory",
            arguments,
            "Remember that I prefer concise answers.",
        )

        self.assertEqual(resolved["scope"], "long_term")
        classifier.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
