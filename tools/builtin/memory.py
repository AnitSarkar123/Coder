import json
import uuid
from typing import Literal

from config.config import Config
from config.loader import get_data_dir
from tools.base import Tool, ToolInvocation, ToolKind, ToolResult
from pydantic import BaseModel, Field


class MemoryParams(BaseModel):
    action: str = Field(
        ..., description="Action: 'set', 'get', 'delete', 'list', or 'clear'"
    )
    scope: Literal["short_term", "long_term"] = Field(
        "long_term",
        description="Use short_term for facts kept only in this session; "
        "use long_term only for durable preferences or facts intended for future "
        "sessions. Choose a scope explicitly when setting a memory. If omitted, "
        "the existing long_term default is retained.",
    )
    key: str | None = Field(
        None, description="Memory key (required for `set`, `get`, or `delete`)"
    )
    value: str | None = Field(None, description="Value to store (required for `set`)")


class MemoryTool(Tool):
    name = "memory"
    description = (
        "Store and retrieve short-term session facts or persistent long-term "
        "user preferences and notes. Choose scope='short_term' for facts that "
        "should be discarded when this session ends, or 'long_term' for facts "
        "that should persist across sessions. Choose short_term when unsure. "
        "Supports set, get, delete, list, and clear actions."
    )
    kind = ToolKind.MEMORY
    schema = MemoryParams

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self._short_term_entries: dict[str, str] = {}

    def _load_memory(self) -> dict:
        data_dir = get_data_dir()
        data_dir.mkdir(parents=True, exist_ok=True)
        path = data_dir / "user_memory.json"

        if not path.exists():
            return {"entries": {}}

        try:
            content = path.read_text(encoding="utf-8")
            return json.loads(content)
        except Exception:
            return {"entries": {}}

    def _save_memory(self, memory: dict) -> None:
        data_dir = get_data_dir()
        data_dir.mkdir(parents=True, exist_ok=True)
        path = data_dir / "user_memory.json"

        path.write_text(json.dumps(memory, indent=2, ensure_ascii=False))

    async def execute(self, invocation: ToolInvocation) -> ToolResult:
        params = MemoryParams(**invocation.params)
        action = params.action.lower()
        if action not in {"set", "get", "delete", "list", "clear"}:
            return ToolResult.error_result(f"Unknown action: {params.action}")

        if params.scope == "short_term":
            entries = self._short_term_entries
            memory = None
        else:
            memory = self._load_memory()
            entries = memory.setdefault("entries", {})

        if action == "set":
            if not params.key or not params.value:
                return ToolResult.error_result(
                    "`key` and `value` are required for 'set' action"
                )
            entries[params.key] = params.value
            if memory is not None:
                self._save_memory(memory)

            return ToolResult.success_result(
                f"Set {params.scope.replace('_', '-')} memory: {params.key}",
                metadata={"scope": params.scope},
            )
        elif action == "get":
            if not params.key:
                return ToolResult.error_result("`key` required for 'get' action")

            if params.key not in entries:
                return ToolResult.success_result(
                    f"Memory not found ({params.scope.replace('_', '-')})"
                    f": {params.key}",
                    metadata={"found": False, "scope": params.scope},
                )
            return ToolResult.success_result(
                f"Memory found ({params.scope.replace('_', '-')})"
                f": {params.key}: {entries[params.key]}",
                metadata={"found": True, "scope": params.scope},
            )
        elif action == "delete":
            if not params.key:
                return ToolResult.error_result("`key` required for 'delete' action")
            if params.key not in entries:
                return ToolResult.success_result(
                    f"Memory not found ({params.scope.replace('_', '-')})"
                    f": {params.key}",
                    metadata={"found": False, "scope": params.scope},
                )

            del entries[params.key]
            if memory is not None:
                self._save_memory(memory)

            return ToolResult.success_result(
                f"Deleted {params.scope.replace('_', '-')} memory: {params.key}",
                metadata={"scope": params.scope},
            )
        elif action == "list":
            if not entries:
                return ToolResult.success_result(
                    f"No {params.scope.replace('_', '-')} memories stored",
                    metadata={"found": False, "scope": params.scope},
                )
            lines = [f"Stored {params.scope.replace('_', '-')} memories:"]
            for key, value in sorted(entries.items()):
                lines.append(f"  {key}: {value}")

            return ToolResult.success_result(
                "\n".join(lines),
                metadata={"found": True, "scope": params.scope},
            )
        elif action == "clear":
            count = len(entries)
            entries.clear()
            if memory is not None:
                self._save_memory(memory)
            return ToolResult.success_result(
                f"Cleared {count} {params.scope.replace('_', '-')} memory entries",
                metadata={"scope": params.scope},
            )