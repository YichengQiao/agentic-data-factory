import importlib.util
import json
from pathlib import Path
import unittest

P = Path(__file__).parents[1] / "scripts/import_public_agentic.py"
SPEC = importlib.util.spec_from_file_location("import_public_agentic", P)
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def mock_row():
    return {
        "uuid": "a1234567-ab12-4bcd-9012-abcdefabcdef",
        "used_in": ["Super-3.5-VL"],
        "messages": [
            {"role": "system", "content": ""},
            {"role": "user", "content": "What's the weather in Albany today?"},
            {"role": "assistant", "content": "", "reasoning_content": "removed",
             "tool_calls": [{"id": "call-1", "type": "function",
                             "function": {"name": "current_weather", "arguments": '{"city":"Albany"}'}}]},
            {"role": "tool", "tool_call_id": "call-1", "content": '{"weather":"clear","temperature_c":10}'},
            {"role": "assistant", "content": "Albany is currently clear with a temperature of 10°C.",
             "reasoning_content": "removed again", "tool_calls": []},
        ],
        "tools": [{"type": "function", "function": {"name": "current_weather", "description": "Read mock weather.",
                                                     "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}],
    }


def normalize(row, split="tool_calling"):
    return mod.normalize_row(row, source_split=split, raw_index=1,
                             raw_sha256=mod.sha256(mod.canonical(row).encode()))


class TestPublicImport(unittest.TestCase):
    def test_allowed_static_not_replay_verified(self):
        result = normalize(mock_row())
        self.assertEqual(result["metadata"]["source"], "public_teacher_static")
        self.assertFalse(result["metadata"]["replay_verified"])
        self.assertFalse(result["metadata"]["verified"])
        self.assertEqual(result["metadata"]["split"], "train")
        self.assertEqual(result["metadata"]["family"], "public_weather_lookup")
        self.assertNotIn("reasoning_content", mod.canonical(result["messages"]))
        self.assertNotIn("removed", mod.canonical(result["messages"]))
        self.assertEqual([m["role"] for m in result["messages"]], ["user", "assistant", "tool", "assistant"])

    def test_tool_allowlist_includes_distractors(self):
        row = mock_row()
        row["tools"].append({"type": "function", "function": {"name": "arbitrary_unapproved_tool",
               "parameters": {"type": "object", "properties": {}}}})
        with self.assertRaisesRegex(mod.Reject, "tool_outside_positive_allowlist"):
            normalize(row)

    def test_invalid_arguments(self):
        row = mock_row()
        row["messages"][2]["tool_calls"][0]["function"]["arguments"] = '{"city":42}'
        with self.assertRaisesRegex(mod.Reject, "invalid_tool_arguments"):
            normalize(row)

    def test_excluded_public_text_and_eval(self):
        row = mock_row()
        row["messages"][1]["content"] = "Weather in my city, email me at test@example.com."
        with self.assertRaisesRegex(mod.Reject, "excluded_pii_pattern"):
            normalize(row)
        row = mock_row()
        row["messages"][-1]["content"] = "<think>private</think>clear weather"
        with self.assertRaisesRegex(mod.Reject, "excluded_sensitive_topic"):
            normalize(row)
        with self.assertRaisesRegex(mod.Reject, "not_public_sft_split"):
            normalize(mock_row(), split="test")

    def test_schema_remote_refs_not_loaded(self):
        row = mock_row()
        row["tools"][0]["function"]["parameters"]["properties"]["city"] = {"$ref": "#/definitions/a"}
        with self.assertRaisesRegex(mod.Reject, "schema_reference"):
            normalize(row)

    def test_failure_and_broken_call_links(self):
        row = mock_row()
        row["messages"][-1]["content"] = "I was unable to retrieve the weather."
        with self.assertRaisesRegex(mod.Reject, "reported_failure"):
            normalize(row)
        row = mock_row()
        row["messages"][3]["tool_call_id"] = "not-call"
        with self.assertRaisesRegex(mod.Reject, "invalid_trajectory_structure"):
            normalize(row)


if __name__ == "__main__":
    unittest.main()
