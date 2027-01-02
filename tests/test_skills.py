import tempfile
from pathlib import Path
import unittest

from config.config import Config
from prompts.system import get_system_prompt
from tools.base import ToolInvocation
from tools.builtin.load_skill import LoadSkillTool


class TestSkills(unittest.IsolatedAsyncioTestCase):
    async def test_skill_is_listed_then_loaded_only_on_demand(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            skill_file = workspace / ".agents" / "skills" / "sample-skill" / "SKILL.md"
            skill_file.parent.mkdir(parents=True)
            skill_file.write_text(
                "---\n"
                "name: sample-skill\n"
                "description: Guidance for sample tasks.\n"
                "---\n"
                "Follow the sample workflow.\n",
                encoding="utf-8",
            )

            config = Config(cwd=workspace)
            tool = LoadSkillTool(config)
            prompt = get_system_prompt(config, tools=[tool])

            self.assertIn("sample-skill: Guidance for sample tasks.", prompt)
            self.assertNotIn("Follow the sample workflow.", prompt)
            self.assertIn(
                "When a task would materially benefit from specialized guidance",
                prompt,
            )
            self.assertIn("wait for\nexplicit approval", prompt)

            result = await tool.execute(
                ToolInvocation(params={"name": "sample-skill"}, cwd=workspace)
            )

            self.assertTrue(result.success)
            self.assertIn("Follow the sample workflow.", result.output)

    async def test_skill_names_cannot_escape_the_project_catalog(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            tool = LoadSkillTool(Config(cwd=workspace))

            self.assertTrue(
                tool.validate_params({"name": "../outside"})  # invalid by schema
            )
            result = await tool.execute(
                ToolInvocation(params={"name": "missing-skill"}, cwd=workspace)
            )

            self.assertFalse(result.success)
            self.assertEqual(result.error, "Skill not found: missing-skill")


if __name__ == "__main__":
    unittest.main()
