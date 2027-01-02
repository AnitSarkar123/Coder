from pathlib import Path

from pydantic import BaseModel, Field

from config.config import Config
from tools.base import Tool, ToolInvocation, ToolKind, ToolResult
from tools.skill_catalog import SkillError, load_skill


class LoadSkillParams(BaseModel):
    name: str = Field(
        ...,
        min_length=1,
        max_length=64,
        pattern=r"^[a-z0-9]+(?:-[a-z0-9]+)*$",
        description="Exact name of an available project skill",
    )


class LoadSkillTool(Tool):
    name = "load_skill"
    description = (
        "Load the full instructions for a relevant installed skill by its exact name. "
        "Only reads SKILL.md; it does not execute skill scripts."
    )
    kind = ToolKind.READ
    schema = LoadSkillParams

    async def execute(self, invocation: ToolInvocation) -> ToolResult:
        params = LoadSkillParams(**invocation.params)
        try:
            skill = load_skill(Path(invocation.cwd), params.name)
        except SkillError as error:
            return ToolResult.error_result(str(error))

        return ToolResult.success_result(
            f"# Loaded skill: {skill.name}\n\n"
            f"Description: {skill.description}\n\n"
            f"{skill.instructions}",
            metadata={"skill_name": skill.name},
        )
