import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from evals.agent_workflows import (
    expected_files_match,
    has_final_response,
    no_tool_failures,
    only_expected_files_changed,
    used_file_edit_tool,
    _write_seed_files,
)


class TestAgentEvalScoring(unittest.TestCase):
    def test_file_evaluators_check_expected_content_and_only_expected_changes(self):
        context = SimpleNamespace(
            metadata={"expected_files": {"greeting.txt": "hello"}},
            output=SimpleNamespace(
                files={"greeting.txt": "hello from eval"},
                changed_files=["greeting.txt"],
                tool_names=["write_file"],
                failed_tools=[],
                final_response="Created greeting.txt.",
            ),
        )

        self.assertTrue(expected_files_match(context))
        self.assertTrue(only_expected_files_changed(context))
        self.assertTrue(used_file_edit_tool(context))
        self.assertTrue(no_tool_failures(context))
        self.assertTrue(has_final_response(context))

    def test_unexpected_changes_and_tool_failures_fail_the_eval_checks(self):
        context = SimpleNamespace(
            metadata={"expected_files": {"greeting.txt": "hello"}},
            output=SimpleNamespace(
                files={"greeting.txt": "hello"},
                changed_files=["greeting.txt", "extra.txt"],
                tool_names=["read_file"],
                failed_tools=["write_file"],
                final_response="",
            ),
        )

        self.assertTrue(expected_files_match(context))
        self.assertFalse(only_expected_files_changed(context))
        self.assertFalse(used_file_edit_tool(context))
        self.assertFalse(no_tool_failures(context))
        self.assertFalse(has_final_response(context))

    def test_seed_files_cannot_escape_temporary_workspace(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                _write_seed_files(Path(directory), {"../outside.txt": "no"})


if __name__ == "__main__":
    unittest.main()
