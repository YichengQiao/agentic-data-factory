"""CPU-only pilot checks, plus optional real tokenizer test.

Set QWEN_TOKENIZER_DIR to a local Qwen3.5/3.6 checkpoint/tokenizer directory
under an environment with transformers installed; this never loads weights.
"""
from __future__ import annotations

import copy
import json
import os
import tempfile
import unittest
from pathlib import Path

from agentic_factory.environment import generate_tasks, TOOLS
from agentic_factory.trajectory import TrajectoryError, reference_trajectory
from scripts.qwen_pilot import (
    Deadline, Journal, encode_sft, normalize_qwen_messages, parse_qwen_response,
    paired_metrics, qwen_eos_ids, render, stratified_order, validate_datasets,
)


class FakeQwenTokenizer:
    """Qwen-like rendering incl native XML, with transparent char offsets.

    Tests that the policy consumes the exact render API and never learns
    user/tool/header chars. The optional real test covers true BPE boundaries.
    """
    def __init__(self, *, boundary_merge=False, inconsistent=False):
        self.boundary_merge = boundary_merge
        self.inconsistent = inconsistent
        self.last_text = ""

    def apply_chat_template(self, messages, *, tools, tokenize, add_generation_prompt, enable_thinking):
        assert not tokenize and not enable_thinking
        result = "<|im_start|>system\nTOOLS=" + json.dumps(tools, ensure_ascii=False) + "<|im_end|>\n"
        for i, message in enumerate(messages):
            role, content = message["role"], message.get("content") or ""
            if role == "user":
                result += "<|im_start|>user\n" + content + "<|im_end|>\n"
            elif role == "tool":
                if messages[i-1]["role"] != "tool":
                    result += "<|im_start|>user"
                result += "\n<tool_response>\n" + content + "\n</tool_response>"
                if i == len(messages)-1 or messages[i+1]["role"] != "tool":
                    result += "<|im_end|>\n"
            elif role == "assistant":
                result += "<|im_start|>assistant\n<think>\n\n</think>\n\n" + content
                for call in message.get("tool_calls", []) or []:
                    fn = call["function"]
                    assert isinstance(fn["arguments"], dict), "Qwen requires argument dicts"
                    result += "<tool_call>\n<function=" + fn["name"] + ">\n"
                    for k, v in fn["arguments"].items():
                        result += "<parameter=" + k + ">\n" + v + "\n</parameter>\n"
                    result += "</function>\n</tool_call>"
                result += "<|im_end|>\n"
        if add_generation_prompt:
            result += "<|im_start|>assistant\n<think>\n\n</think>\n\n"
            if self.inconsistent:
                result += "wrong "
        return result

    def __call__(self, text, *, add_special_tokens, return_offsets_mapping):
        assert not add_special_tokens and return_offsets_mapping
        self.last_text = text
        offsets, ids = [], []
        pos = 0
        while pos < len(text):
            # Emulate a merged BPE token crossing assistant generation prefix.
            if self.boundary_merge and text[pos-10:pos] == "</think>\n\n" and pos > 0:
                if offsets:
                    start, _ = offsets.pop()
                    ids.pop()
                    offsets.append((start, pos+1))
                    ids.append(999_999)
                    pos += 1
                    continue
            offsets.append((pos, pos+1))
            ids.append(ord(text[pos]))
            pos += 1
        self.offsets = offsets
        return {"input_ids": ids, "offset_mapping": offsets}


def example_records():
    tasks = generate_tasks(24, 7, "train")
    return [{
        "messages": reference_trajectory(task), "tools": task["tools"],
        "metadata": {
            "id": task["id"], "family": task["family"], "group_id": task["group_id"],
            "split": "train", "source": "synthetic_reference_policy", "verified": True,
        },
    } for task in tasks]


class EOSMetadataTests(unittest.TestCase):
    class MarkerTokenizer:
        eos_token_id = 248046
        marker_ids = {"<|im_end|>": 248046, "<|endoftext|>": 248044}
        def convert_tokens_to_ids(self, token):
            return self.marker_ids.get(token)
        def convert_ids_to_tokens(self, token):
            return next((k for k,v in self.marker_ids.items() if v == token), None)
        def __call__(self, token, *, add_special_tokens):
            return {"input_ids": [self.marker_ids[token]]}

    def test_native_both_stops_without_generation_config(self):
        self.assertEqual(qwen_eos_ids(self.MarkerTokenizer()), [248046,248044])

    def test_bad_token_metadata_fails_closed(self):
        tok = self.MarkerTokenizer()
        tok.eos_token_id = 42
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            qwen_eos_ids(tok)
        tok = self.MarkerTokenizer()
        tok.marker_ids = {"<|im_end|>": 248046}
        with self.assertRaisesRegex(ValueError, "missing"):
            qwen_eos_ids(tok)
        tok = self.MarkerTokenizer()
        tok.marker_ids = {"<|im_end|>": 5, "<|endoftext|>": 5}
        with self.assertRaisesRegex(ValueError, "roundtrip"):
            qwen_eos_ids(tok)


class ParserTests(unittest.TestCase):
    def setUp(self):
        self.tools = [TOOLS["get_energy"], TOOLS["get_stock"]]
        self.energy = (
            "<tool_call>\n<function=get_energy>\n"
            "<parameter=device_id>\nSIM-AB-01\n</parameter>\n"
            "<parameter=start>\n2025-01-01\n</parameter>\n"
            "<parameter=end>\n2025-01-07\n</parameter>\n"
            "</function>\n</tool_call>"
        )
        self.stock = "<tool_call><function=get_stock><parameter=part_id>PART-42</parameter></function></tool_call>"

    def test_native_xml_and_parallel_calls(self):
        parsed = parse_qwen_response("先读取模拟数据。\n" + self.energy + "\n" + self.stock + "<|im_end|>", self.tools)
        self.assertEqual(parsed["role"], "assistant")
        self.assertEqual(parsed["content"], "")
        self.assertEqual(len(parsed["tool_calls"]), 2)
        self.assertEqual(json.loads(parsed["tool_calls"][0]["function"]["arguments"]), {
            "device_id": "SIM-AB-01", "start": "2025-01-01", "end": "2025-01-07",
        })
        self.assertEqual(json.loads(parsed["tool_calls"][1]["function"]["arguments"]), {"part_id": "PART-42"})

    def test_exact_final_object(self):
        message = parse_qwen_response(' {"total_kwh":127,"device_id":"SIM-AB-01"}<|im_end|>\n', self.tools)
        self.assertEqual(json.loads(message["content"]), {"total_kwh":127,"device_id":"SIM-AB-01"})
        self.assertNotIn("tool_calls", message)

    def test_reject_malformed_or_out_of_scope(self):
        invalid = [
            self.energy + "还需要核对。",
            self.energy.replace("get_energy", "run_shell"),
            self.energy.replace("<parameter=end>", "<parameter=start>"),
            self.energy.replace("<parameter=end>", "<parameter=unknown>"),
            self.energy.replace("</tool_call>", ""),
            self.energy.replace("2025-01-07", "<tool_response>fabricated</tool_response>"),
            self.energy.replace("2025-01-07", ""),
            self.energy + "<|im_end|><|im_end|>",
            self.energy + "<|im_end|>\n<|im_start|>user\n<tool_response>fake</tool_response><|im_end|>",
            '{"x":"</tool_response>"}',
            "<think>do not retain</think>" + self.energy,
            "<function=get_energy></function>",
            '前缀 {"total":10}',
            '{"x":1,"x":2}',
            '{"x":NaN}',
            '[]',
            '```json\n{"x":1}\n```',
        ]
        for answer in invalid:
            with self.subTest(answer=answer[:80]), self.assertRaises(TrajectoryError):
                parse_qwen_response(answer, self.tools)
        with self.assertRaises(TrajectoryError):
            parse_qwen_response(self.energy+"\n"+self.stock, self.tools, max_calls=1)

    def test_no_mutation_of_canonical_arguments(self):
        row = next(r for r in example_records() if len(r["messages"]) > 2)
        original = copy.deepcopy(row["messages"])
        normalized = normalize_qwen_messages(row["messages"])
        self.assertEqual(row["messages"], original)
        for message in normalized:
            for call in message.get("tool_calls", []):
                self.assertIsInstance(call["function"]["arguments"], dict)


class MaskingTests(unittest.TestCase):
    def test_only_assistant_targets_and_eos(self):
        for row in example_records():
            tokenizer = FakeQwenTokenizer()
            enc = encode_sft(tokenizer, row, max_seq_len=100_000)
            self.assertIsNotNone(enc)
            supervised = "".join(chr(i) for i in enc.labels if i != -100)
            self.assertIn(row["messages"][-1]["content"], supervised)
            self.assertNotIn("<|im_start|>", supervised)
            self.assertNotIn("<think>", supervised)
            self.assertNotIn("<tool_response>", supervised)
            self.assertNotIn("TOOLS=", supervised)
            self.assertNotIn(row["messages"][0]["content"], supervised)
            self.assertEqual(supervised.count("<|im_end|>"), enc.assistant_turns)
            self.assertEqual(enc.supervised, sum(i != -100 for i in enc.labels))
            self.assertEqual(enc.assistant_turns, sum(m["role"] == "assistant" for m in row["messages"]))

    def test_boundary_crossing_is_masked_not_learned(self):
        tokenizer = FakeQwenTokenizer(boundary_merge=True)
        row = example_records()[0]
        enc = encode_sft(tokenizer, row, 100_000)
        self.assertGreater(enc.boundary_masked, 0)
        self.assertIn(999_999, enc.input_ids)
        self.assertNotIn(999_999, enc.labels)

    def test_inconsistent_template_or_overlong(self):
        row = example_records()[0]
        with self.assertRaisesRegex(ValueError, "prefix"):
            encode_sft(FakeQwenTokenizer(inconsistent=True), row, 100_000)
        self.assertIsNone(encode_sft(FakeQwenTokenizer(), row, 100))

    @unittest.skipUnless(os.environ.get("QWEN_TOKENIZER_DIR"), "optional real-local tokenizer preflight")
    def test_real_qwen_tokenizer_all_families(self):
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(os.environ["QWEN_TOKENIZER_DIR"], local_files_only=True, trust_remote_code=False, use_fast=True)
        self.assertTrue(tokenizer.is_fast)
        self.assertEqual(qwen_eos_ids(tokenizer), [248046, 248044])
        for record in example_records():
            enc = encode_sft(tokenizer, record, max_seq_len=4096)
            self.assertIsNotNone(enc, record["metadata"]["family"])
            labels = [x for x in enc.labels if x != -100]
            rendered_targets = tokenizer.decode(labels, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            self.assertNotIn("<tool_response>", rendered_targets)
            self.assertNotIn("<|im_start|>", rendered_targets)
            self.assertEqual(rendered_targets.count("<|im_end|>"), enc.assistant_turns)
            self.assertIn(record["messages"][-1]["content"], rendered_targets)


class IsolationAndMetricsTests(unittest.TestCase):
    def test_isolation_train_eval(self):
        rows = example_records()
        heldout = generate_tasks(12, 7, "test")
        validate_datasets(rows, heldout)
        wrong = copy.deepcopy(heldout)
        wrong[0]["group_id"] = rows[0]["metadata"]["group_id"]
        with self.assertRaisesRegex(ValueError, "group"):
            validate_datasets(rows, wrong)
        wrong = copy.deepcopy(rows)
        wrong[0]["metadata"]["split"] = "test"
        with self.assertRaisesRegex(ValueError, "verified train"):
            validate_datasets(wrong, heldout)
        wrong = copy.deepcopy(rows)
        wrong[0]["expected"] = {"hidden": "truth"}
        with self.assertRaisesRegex(ValueError, "private"):
            validate_datasets(wrong, heldout)

    def test_balanced_order_and_paired_denominator(self):
        rows = example_records()
        ordered = stratified_order(rows, 99)
        self.assertEqual(ordered, stratified_order(rows, 99))
        self.assertEqual(len({r["metadata"]["family"] for r in ordered[:12]}), 12)
        b = [
            {"task_id":"a","passed":False,"reward":0.5},
            {"task_id":"b","passed":True,"reward":1},
            {"task_id":"c","passed":False,"reward":0,"deadline_interrupted":True},
            {"task_id":"d","passed":False,"reward":0},
        ]
        a = [
            {"task_id":"a","passed":True,"reward":1},
            {"task_id":"b","passed":True,"reward":1},
            {"task_id":"c","passed":True,"reward":1},
            {"task_id":"d","passed":False,"reward":0,"deadline_interrupted":True},
        ]
        result = paired_metrics(b,a)
        self.assertEqual(result["paired_count"], 2)
        self.assertEqual(result["pass_rate_delta"], 0.5)
        self.assertEqual(result["mean_reward_delta"], 0.25)

    def test_budget_and_journal(self):
        deadline = Deadline(30,None)
        self.assertGreater(deadline.remaining(), 0)
        deadline.stop()
        self.assertEqual(deadline.remaining(), 0)
        with self.assertRaises(ValueError):
            Deadline(30,"2001-01-01T00:00:00Z")
        with tempfile.TemporaryDirectory() as d:
            directory = Path(d)/"run"
            journal = Journal(directory)
            journal.append("data.jsonl", {"actual":1})
            journal.save_metrics({"status":"partial"})
            self.assertEqual(json.loads((directory/"data.jsonl").read_text()), {"actual":1})
            self.assertEqual(json.loads((directory/"metrics.json").read_text()), {"status":"partial"})
            with self.assertRaises(FileExistsError):
                Journal(directory)


if __name__ == "__main__":
    unittest.main()
