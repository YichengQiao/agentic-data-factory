"""Callback-only tests: no inference server, credentials, or remote APIs."""
from copy import deepcopy
import time
import unittest
from unittest.mock import patch

from agentic_factory.environment import generate_tasks
from agentic_factory.model_runner import (
    AdapterError,
    MODEL_DATA_SOURCE,
    RUNNER_VERSION,
    run_task,
    verified_model_row,
)
from agentic_factory.trajectory import reference_trajectory


class FakeResponder:
    """A test fixture that follows one preconstructed synthetic trace.

    This fake is used only to check the harness protocol. It is not model
    inference, a model-quality benchmark, or a teacher data source.
    """
    def __init__(self, task):
        reference = reference_trajectory(task)
        self.responses = [deepcopy(m) for m in reference if m["role"] == "assistant"]
        self.public = []
        self.tools = []

    def __call__(self, messages, tools):
        self.public.append(deepcopy(messages))
        self.tools.append(deepcopy(tools))
        return self.responses.pop(0)


class ModelRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.examples = {task["family"]: task for task in generate_tasks(24, 23, "train")}

    def example(self, family):
        return deepcopy(self.examples[family])

    def test_fake_callback_roundtrip_all_families(self):
        self.assertEqual(len(self.examples), 12)
        for family, task in self.examples.items():
            with self.subTest(family=family):
                original = deepcopy(task)
                fake = FakeResponder(task)
                result = run_task(task, fake)
                self.assertEqual(result["status"], "passed", result)
                self.assertTrue(result["passed"])
                self.assertEqual(result["reward"], 1)
                self.assertEqual(result["runner_version"], RUNNER_VERSION)
                self.assertEqual(result["messages"], reference_trajectory(task))
                self.assertEqual(task, original)
                for context, tools in zip(fake.public, fake.tools):
                    self.assertEqual(context[0], {"role": "user", "content": task["prompt"]})
                    self.assertEqual(tools, task["tools"])
                    self.assertEqual(context, result["messages"][:len(context)])
                    self.assertNotIn("expected", context[0])
                    self.assertNotIn("initial_state", context[0])
                    self.assertNotIn("reference_steps", context[0])
                    self.assertNotIn("verify_state", context[0])

    def test_callback_cannot_mutate_live_context(self):
        task = self.example("energy_compare")
        fake = FakeResponder(task)
        original = deepcopy(task)

        def mutating(messages, tools):
            answer = fake(messages, tools)
            messages[0]["content"] = "modified callback copy"
            messages.append({"role": "assistant", "content": "modified callback copy"})
            tools.clear()
            return answer

        result = run_task(task, mutating)
        self.assertTrue(result["passed"], result)
        self.assertEqual(result["messages"], reference_trajectory(task))
        self.assertEqual(task, original)

    def test_missing_call_ids_and_dict_arguments_normalize(self):
        import json
        task = self.example("energy_summary")
        fake = FakeResponder(task)

        def normalize_input(messages, tools):
            answer = fake(messages, tools)
            if answer.get("tool_calls"):
                for call in answer["tool_calls"]:
                    del call["id"]
                    call["function"]["arguments"] = json.loads(call["function"]["arguments"])
            return answer

        result = run_task(task, normalize_input)
        self.assertTrue(result["passed"], result)
        self.assertEqual(result["messages"], reference_trajectory(task))

    def test_parallel_batch(self):
        task = self.example("energy_compare")
        fake = FakeResponder(task)
        fake.responses[1]["tool_calls"].extend(fake.responses.pop(2)["tool_calls"])
        result = run_task(task, fake)
        self.assertTrue(result["passed"], result)
        self.assertEqual(result["tool_calls"], 3)
        self.assertEqual(result["turns"], 3)

    def test_fault_recovery_outputs_generated_by_environment(self):
        import json
        task = self.example("error_recovery")
        fake = FakeResponder(task)
        result = run_task(task, fake)
        self.assertTrue(result["passed"], result)
        outputs = [json.loads(m["content"]) for m in result["messages"] if m["role"] == "tool"]
        self.assertFalse(outputs[0]["ok"])
        self.assertTrue(outputs[1]["ok"])

    def test_bad_final_answer_is_rejected_with_verification(self):
        task = self.example("energy_summary")
        fake = FakeResponder(task)
        fake.responses[-1]["content"] = "{}"
        result = run_task(task, fake)
        self.assertEqual(result["status"], "rejected")
        self.assertFalse(result["passed"])
        self.assertLess(result["reward"], 1)
        self.assertIsNotNone(result["verification"])
        self.assertTrue(result["verification"]["checks"]["trace_integrity"])

    def test_unknown_tool_rejected_without_output(self):
        task = self.example("energy_summary")
        fake = FakeResponder(task)
        fake.responses[0]["tool_calls"][0]["function"]["name"] = "undeclared_function"
        result = run_task(task, fake)
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["tool_calls"], 0)
        self.assertEqual(result["reward"], 0)
        self.assertEqual(len(result["messages"]), 1)
        self.assertIsNone(result["verification"])

    def test_invalid_parallel_batch_executes_no_calls(self):
        task = self.example("energy_compare")
        fake = FakeResponder(task)
        invalid = deepcopy(fake.responses[1]["tool_calls"][0])
        invalid["function"]["arguments"] = '{"device_id":"x","device_id":"y"}'
        fake.responses[0]["tool_calls"].append(invalid)
        result = run_task(task, fake)
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["tool_calls"], 0)
        self.assertEqual(len(result["messages"]), 1)

    def test_hallucinated_tool_result_not_accepted(self):
        task = self.example("energy_summary")
        for forged in (
            {"role": "tool", "name": "get_energy", "content": '{"ok":true}'},
            {"role": "assistant", "content": None, "tool_results": [{"ok": True}]},
            {"role": "assistant", "content": "{}", "reasoning_content": "excluded"},
        ):
            with self.subTest(forged=forged):
                result = run_task(task, lambda messages, tools: forged)
                self.assertEqual(result["status"], "error")
                self.assertEqual(result["reward"], 0)
                self.assertEqual(result["tool_calls"], 0)
                self.assertEqual(len(result["messages"]), 1)

    def test_duplicate_call_id_rejected_on_subsequent_turn(self):
        task = self.example("energy_compare")
        fake = FakeResponder(task)
        fake.responses[1]["tool_calls"][0]["id"] = fake.responses[0]["tool_calls"][0]["id"]
        result = run_task(task, fake)
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["tool_calls"], 1)
        self.assertEqual(len(result["messages"]), 3)

    def test_no_supplied_raw_engine_error_text(self):
        task = self.example("energy_summary")
        def raises(messages, tools):
            raise RuntimeError("private callback diagnostics")
        result = run_task(task, raises)
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["errors"], ["responder failed: RuntimeError"])
        self.assertEqual(result["reward"], 0)

    def test_tool_budget_rejects_whole_batch(self):
        task = self.example("energy_compare")
        fake = FakeResponder(task)
        fake.responses[0]["tool_calls"].append(fake.responses[1]["tool_calls"][0])
        result = run_task(task, fake, max_tool_calls=1)
        self.assertEqual(result["status"], "limit")
        self.assertEqual(result["tool_calls"], 0)
        self.assertIsNone(result["verification"])
        self.assertEqual(len(result["messages"]), 1)

    def test_turn_budget_leaves_incomplete_trace_unimportable(self):
        task = self.example("energy_summary")
        fake = FakeResponder(task)
        result = run_task(task, fake, max_turns=1)
        self.assertEqual(result["status"], "limit")
        self.assertEqual(result["tool_calls"], 1)
        self.assertEqual(result["messages"][-1]["role"], "tool")
        self.assertIsNone(result["verification"])
        self.assertFalse(result["passed"])
        self.assertEqual(result["reward"], 0)

    def test_deadline_before_inference(self):
        task = self.example("energy_summary")
        fake = FakeResponder(task)
        result = run_task(task, fake, deadline_monotonic=time.monotonic()-1)
        self.assertEqual(result["status"], "limit")
        self.assertEqual(result["turns"], 0)
        self.assertEqual(len(fake.public), 0)
        self.assertEqual(result["tool_calls"], 0)

    def test_deadline_after_callback_discards_candidate(self):
        task = self.example("energy_summary")
        fake = FakeResponder(task)
        with patch("agentic_factory.model_runner.time.monotonic", side_effect=[0.0, 2.0]):
            result = run_task(task, fake, deadline_monotonic=1.0)
        self.assertEqual(result["status"], "limit")
        self.assertEqual(result["turns"], 1)
        self.assertEqual(result["tool_calls"], 0)
        self.assertEqual(len(result["messages"]), 1)

    def test_no_tool_tasks_allow_zero_call_budget(self):
        task = self.example("no_tool")
        result = run_task(task, FakeResponder(task), max_tool_calls=0)
        self.assertTrue(result["passed"], result)
        self.assertEqual(result["turns"], 1)
        self.assertEqual(result["tool_calls"], 0)

    def test_invalid_runtime_limits_fail_early(self):
        task = self.example("energy_summary")
        for args in ({"max_turns": 0}, {"max_turns": True}, {"max_turns": 34},
                     {"max_tool_calls": -1}, {"max_tool_calls": 33},
                     {"deadline_monotonic": float("inf")}, {"deadline_monotonic": True}):
            with self.subTest(args=args):
                with self.assertRaises(ValueError):
                    run_task(task, FakeResponder(task), **args)


class VerifiedImportTests(unittest.TestCase):
    def setUp(self):
        self.task = generate_tasks(12, 16, "train")[0]
        self.result = run_task(self.task, FakeResponder(self.task))
        self.provenance = {
            "source": "local_open_weight_model", "model_id": "fixture-local",
            "model_revision": "test-only", "license": "test fixture",
            "training_use_authorized": True,
        }

    def test_import_has_distinct_model_provenance(self):
        self.provenance["private_diagnostics"] = "must not be copied"
        row = verified_model_row(self.task, self.result, self.provenance)
        self.assertEqual(set(row), {"messages", "tools", "metadata"})
        self.assertEqual(row["metadata"]["source"], MODEL_DATA_SOURCE)
        self.assertTrue(row["metadata"]["model"]["training_use_authorized"])
        self.assertNotIn("private_diagnostics", row["metadata"]["model"])
        self.assertEqual(row["messages"], self.result["messages"])
        self.assertEqual(row["tools"], self.task["tools"])

    def test_train_rights_must_be_explicit(self):
        for updates in ({"training_use_authorized": False}, {"training_use_authorized": 1},
                        {"source": "unknown_provider"}, {"model_revision": ""}):
            with self.subTest(updates=updates):
                provenance = dict(self.provenance, **updates)
                with self.assertRaises(AdapterError):
                    verified_model_row(self.task, self.result, provenance)

    def test_fresh_replay_rejects_forged_success(self):
        self.result["messages"][-1]["content"] = '{"bogus":true}'
        self.result["passed"] = True
        self.result["reward"] = 1
        with self.assertRaisesRegex(AdapterError, "fresh replay"):
            verified_model_row(self.task, self.result, self.provenance)

    def test_non_train_split_is_not_importable(self):
        for split in ("dev", "test"):
            task = generate_tasks(1, 21, split)[0]
            result = run_task(task, FakeResponder(task))
            self.assertTrue(result["passed"])
            with self.assertRaisesRegex(AdapterError, "train-split"):
                verified_model_row(task, result, self.provenance)

    def test_mismatching_episode_identity_rejected(self):
        self.result["task_id"] = "another-task"
        with self.assertRaisesRegex(AdapterError, "belong"):
            verified_model_row(self.task, self.result, self.provenance)


if __name__ == "__main__":
    unittest.main()
