import json
from pathlib import Path
import tempfile
import unittest

from agentic_factory.profile import (
    DatasetError, convert_file, profile_datasets, rl_prompt_row, to_swift, to_trl
)


def make_row(tid="task-01", split="train", group="group-01", prompt="读取模拟设备的电量"):
    tool = {"type": "function", "function": {
        "name": "get_energy", "description": "Mock energy reader",
        "parameters": {"type": "object", "properties": {"device": {"type": "string"}}}
    }}
    return {
        "metadata": {"id": tid, "split": split, "group_id": group, "family": "energy",
                     "source": "synthetic_reference_policy", "expected": "NOT_EXPORTED"},
        "tools": [tool],
        "messages": [
            {"role": "system", "content": "只使用模拟工具"},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "get_energy", "arguments": '{"device":"d1"}'}},
                {"id": "c2", "type": "function", "function": {"name": "get_energy", "arguments": {"device": "d2"}}}
            ]},
            # OpenAI transport may deliver parallel tool results in a different order.
            {"role": "tool", "tool_call_id": "c2", "content": '{"value":2}'},
            {"role": "tool", "tool_call_id": "c1", "content": '{"value":1}'},
            {"role": "assistant", "content": '{"sum":3}'}
        ]
    }


def rl_row(row):
    return {
        "id": row["metadata"]["id"], "split": row["metadata"]["split"],
        "family": row["metadata"]["family"], "group_id": row["metadata"]["group_id"],
        "prompt": row["messages"][1]["content"], "tools": row["tools"],
        "initial_state": {"flag": "PRIVATE_VALUE"}, "expected": {"result": 3},
        "reference_steps": [{"name": "get_energy"}]
    }


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


class TestProfile(unittest.TestCase):
    def test_trl_adapter(self):
        entry = to_trl(make_row())
        self.assertEqual(set(entry), {"messages", "tools"})
        calls = entry["messages"][2]["tool_calls"]
        self.assertEqual(calls[0]["function"]["arguments"], {"device": "d1"})
        self.assertEqual(entry["messages"][3]["name"], "get_energy")

    def test_swift_adapter_parallels(self):
        result = to_swift(make_row())
        self.assertIsInstance(result["tools"], str)
        self.assertEqual([msg["role"] for msg in result["messages"]],
                         ["system", "user", "tool_call", "tool_call", "tool_response", "tool_response", "assistant"])
        self.assertEqual(json.loads(result["messages"][4]["content"]), {"value": 1})
        self.assertEqual(json.loads(result["messages"][5]["content"]), {"value": 2})

    def test_bad_trajectory(self):
        row = make_row()
        row["messages"].pop(4)
        with self.assertRaises(DatasetError):
            to_trl(row)
        row = make_row()
        row["messages"][3]["tool_call_id"] = "nonexistent"
        with self.assertRaises(DatasetError):
            to_swift(row)
        row = make_row()
        row["messages"][2]["tool_calls"][0]["function"]["name"] = "undeclared"
        with self.assertRaises(DatasetError):
            to_trl(row)

    def test_rl_private_fields_never_exported(self):
        task = rl_row(make_row())
        public = rl_prompt_row(task)
        self.assertEqual(set(public), {"prompt", "task_id", "tools"})
        self.assertNotIn("PRIVATE_VALUE", json.dumps(public))
        task["prompt"] = [{"role": "user", "content": "task"}, {"role": "assistant", "content": "hidden answer"}]
        with self.assertRaises(DatasetError):
            rl_prompt_row(task)

    def test_cross_dataset_leakage(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "sft.jsonl", Path(tmp) / "rl.jsonl"
            write_jsonl(a, [make_row()])
            write_jsonl(b, [rl_row(make_row("task-02", "dev", "group-01", "另一项任务"))])
            r = profile_datasets([a], [b])
            self.assertFalse(r["ok"])
            self.assertIn("group_id", r["errors"][0]["message"])
            write_jsonl(b, [rl_row(make_row("task-02", "test", "group-02"))])
            r = profile_datasets([a], [b])
            self.assertFalse(r["ok"])
            self.assertIn("exact user prompt", r["errors"][0]["message"])

    def test_good_profile_and_conversion(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b, out = Path(tmp) / "sft.jsonl", Path(tmp) / "rl.jsonl", Path(tmp) / "export.jsonl"
            train = make_row()
            dev = make_row("task-02", "dev", "group-02", "对比昨日用量")
            write_jsonl(a, [train, dev])
            write_jsonl(b, [rl_row(train), rl_row(dev)])
            r = profile_datasets([a], [b], context_limit=1)
            self.assertTrue(r["ok"], r)
            self.assertEqual(r["sft"]["splits"]["train"]["tool_calls"]["sum"], 2)
            self.assertEqual(r["sft"]["splits"]["train"]["rows_over_context_limit"], 1)
            self.assertEqual(convert_file(a, out, "swift", split="train"), 1)
            self.assertEqual(len(out.read_text().splitlines()), 1)
            self.assertNotIn("NOT_EXPORTED", out.read_text())
            with self.assertRaises(FileExistsError):
                convert_file(a, out, "swift")
            write_jsonl(a, [train, make_row("task-03", "test", "group-01")])
            with self.assertRaises(DatasetError):
                convert_file(a, Path(tmp)/"bad.jsonl", "trl")

    def test_no_tool_and_malformed(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = Path(tmp)/"sft.jsonl"
            row = make_row()
            row["tools"] = []
            row["messages"] = row["messages"][:2] + [{"role": "assistant", "content": '{"clarification":"哪个设备?"}'}]
            write_jsonl(a, [row])
            report = profile_datasets([a])
            self.assertTrue(report["ok"], report)
            self.assertEqual(report["sft"]["splits"]["train"]["no_tool_rows"], 1)
            a.write_text(a.read_text() + "invalid\n")
            report = profile_datasets([a])
            self.assertFalse(report["ok"])
            self.assertEqual(report["error_count"], 1)


if __name__ == "__main__":
    unittest.main()
