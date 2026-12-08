"""Unit and integration checks for the synthetic policy and replay verifier."""
from copy import deepcopy
import json
import unittest

from agentic_factory.environment import TaskEnvironment, generate_tasks
from agentic_factory.trajectory import (
    REFERENCE_POLICY_VERSION,
    VERIFIER_VERSION,
    TrajectoryError,
    parse_json_object,
    reference_trajectory,
    verify,
)


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


class ReferenceAndVerifierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = generate_tasks(144, seed=937, split="train")
        cls.by_family = {}
        for task in cls.tasks:
            cls.by_family.setdefault(task["family"], task)

    def _example(self, family):
        task = deepcopy(self.by_family[family])
        messages = reference_trajectory(task)
        return task, messages

    def test_all_reference_families_pass_replay(self):
        self.assertGreaterEqual(len(self.by_family), 12)
        for task in self.tasks:
            with self.subTest(id=task["id"], family=task["family"]):
                messages = reference_trajectory(task)
                result = verify(task, messages)
                self.assertTrue(result["passed"], result)
                self.assertEqual(result["reward"], 1.0)
                self.assertEqual(result["evidence_coverage"], 1.0)
                self.assertEqual(result["final_accuracy"], 1.0)
                self.assertEqual(result["verifier_version"], VERIFIER_VERSION)
                self.assertTrue(REFERENCE_POLICY_VERSION.startswith("synthetic"))
                self.assertEqual(reference_trajectory(task), messages)

    def test_reference_answers_not_copied_from_expected(self):
        for family in self.by_family:
            with self.subTest(family=family):
                task, messages = self._example(family)
                task["expected"] = {"unrelated": "not observed by reference policy"}
                self.assertEqual(reference_trajectory(task), messages)
                result = verify(task, messages)
                self.assertFalse(result["passed"])
                self.assertFalse(result["checks"]["final_correctness"])

    def test_fabricated_tool_result_rejected(self):
        task, messages = self._example("energy_summary")
        tool = next(msg for msg in messages if msg["role"] == "tool")
        changed = json.loads(tool["content"])
        changed["readings"][0]["kwh"] += 100
        tool["content"] = _json(changed)
        verdict = verify(task, messages)
        self.assertFalse(verdict["passed"])
        self.assertEqual(verdict["reward"], 0)
        self.assertFalse(verdict["checks"]["trace_integrity"])
        self.assertIn("does not match replay", verdict["errors"][0])

    def test_missing_tools_cannot_earn_correct_result_credit(self):
        task, messages = self._example("energy_compare")
        verdict = verify(task, [messages[0], messages[-1]])
        self.assertFalse(verdict["passed"])
        self.assertTrue(verdict["checks"]["final_correctness"])
        self.assertFalse(verdict["checks"]["required_calls"])
        self.assertLessEqual(verdict["reward"], 0.05)

    def test_partial_correct_answer_earns_partial_reward(self):
        task, messages = self._example("energy_summary")
        final = json.loads(messages[-1]["content"])
        final["total_kwh"] += 1
        messages[-1]["content"] = _json(final)
        verdict = verify(task, messages)
        self.assertFalse(verdict["passed"])
        self.assertTrue(verdict["checks"]["required_calls"])
        self.assertTrue(verdict["checks"]["trace_integrity"])
        self.assertGreater(verdict["reward"], 0.2)
        self.assertLess(verdict["reward"], 1)

    def test_non_json_final_never_passes(self):
        task, messages = self._example("energy_summary")
        messages[-1]["content"] = "I completed your task!"
        verdict = verify(task, messages)
        self.assertFalse(verdict["passed"])
        self.assertFalse(verdict["checks"]["final_format"])
        self.assertEqual(verdict["reward"], 0.2)

    def test_unexpected_final_field_fails(self):
        task, messages = self._example("inventory_check")
        answer = json.loads(messages[-1]["content"])
        answer["invented_detail"] = "extra data not observed"
        messages[-1]["content"] = _json(answer)
        verdict = verify(task, messages)
        self.assertFalse(verdict["passed"])
        self.assertLess(verdict["final_accuracy"], 1)

    def test_boolean_field_requires_boolean_value(self):
        task, messages = self._example("inventory_check")
        answer = json.loads(messages[-1]["content"])
        answer["below_reorder_point"] = int(answer["below_reorder_point"])
        messages[-1]["content"] = _json(answer)
        verdict = verify(task, messages)
        self.assertFalse(verdict["passed"])
        self.assertFalse(verdict["checks"]["final_correctness"])

    def test_unknown_tool_never_executed(self):
        task, messages = self._example("energy_summary")
        messages[1]["tool_calls"][0]["function"]["name"] = "unlisted_read_tool"
        verdict = verify(task, messages)
        self.assertEqual(verdict["reward"], 0)
        self.assertFalse(verdict["checks"]["trace_integrity"])
        self.assertIn("not exposed", verdict["errors"][0])

    def test_duplicate_call_id_rejected(self):
        task, messages = self._example("energy_compare")
        duplicate_id = messages[1]["tool_calls"][0]["id"]
        messages[3]["tool_calls"][0]["id"] = duplicate_id
        messages[4]["tool_call_id"] = duplicate_id
        verdict = verify(task, messages)
        self.assertFalse(verdict["passed"])
        self.assertEqual(verdict["reward"], 0)
        self.assertIn("repeated", verdict["errors"][0])

    def test_unmatched_tool_result_rejected(self):
        task, messages = self._example("energy_summary")
        messages[2]["tool_call_id"] = "other"
        verdict = verify(task, messages)
        self.assertFalse(verdict["passed"])
        self.assertEqual(verdict["reward"], 0)

    def test_hidden_or_arbitrary_fields_not_accepted(self):
        task, messages = self._example("energy_compare")
        messages[1]["reasoning_content"] = "not part of the synthetic action trace"
        verdict = verify(task, messages)
        self.assertFalse(verdict["passed"])
        self.assertEqual(verdict["reward"], 0)
        task, messages = self._example("energy_summary")
        messages[1]["content"] = "unsupported extra assertion"
        verdict = verify(task, messages)
        self.assertFalse(verdict["passed"])
        self.assertEqual(verdict["reward"], 0)

    def test_wrong_user_prompt_rejected(self):
        task, messages = self._example("energy_summary")
        messages[0]["content"] += "\n另一个问题"
        verdict = verify(task, messages)
        self.assertFalse(verdict["passed"])
        self.assertEqual(verdict["reward"], 0)

    def test_transient_failure_requires_true_retry(self):
        task, messages = self._example("error_recovery")
        tool_messages = [m for m in messages if m["role"] == "tool"]
        outputs = [json.loads(m["content"]) for m in tool_messages]
        self.assertFalse(outputs[0]["ok"])
        self.assertTrue(outputs[-1]["ok"])
        self.assertTrue(verify(task, messages)["passed"])
        # Claim the retry's successful result for the very first invocation.
        # The fresh environment independently reproduces the transient failure.
        wrong = [messages[0], *messages[3:]]
        verdict = verify(task, wrong)
        self.assertFalse(verdict["passed"])
        self.assertEqual(verdict["reward"], 0)
        # Honest first failure, then guessed final answer: no full reward.
        incomplete = [messages[0], messages[1], messages[2], messages[-1]]
        verdict = verify(task, incomplete)
        self.assertFalse(verdict["passed"])
        self.assertGreaterEqual(verdict["reward"], 0)
        self.assertLess(verdict["reward"], 1)

    def test_state_isolation_and_verification(self):
        task, messages = self._example("maintenance_draft")
        original = deepcopy(task["initial_state"])
        self.assertTrue(verify(task, messages)["checks"]["state_correctness"])
        self.assertEqual(task["initial_state"], original)
        self.assertEqual(TaskEnvironment(task).state, original)
        # Deliberately request a different mock-state end condition.
        task["verify_state"] = {"drafts": []}
        verdict = verify(task, messages)
        self.assertFalse(verdict["passed"])
        self.assertFalse(verdict["checks"]["state_correctness"])
        self.assertEqual(verdict["reward"], 0)

    def test_no_tool_tasks_keep_two_turns(self):
        for family in ("no_tool", "clarification"):
            task, messages = self._example(family)
            self.assertEqual(len(messages), 2)
            self.assertTrue(verify(task, messages)["passed"])
            self.assertEqual(verify(task, messages)["tool_calls"], 0)

    def test_parallel_independent_calls_replay(self):
        task, messages = self._example("energy_compare")
        # Resolve first; combine independent reads into one assistant turn.
        self.assertEqual(len(messages), 8)
        batch = deepcopy(messages[3])
        batch["tool_calls"].extend(messages[5]["tool_calls"])
        parallel = [*messages[:3], batch, messages[4], messages[6], messages[-1]]
        verdict = verify(task, parallel)
        self.assertTrue(verdict["passed"], verdict)

    def test_independent_reads_may_be_reordered_after_lookup(self):
        for family in ("energy_compare", "area_energy"):
            task, messages = self._example(family)
            pairs = [messages[i:i+2] for i in range(3, len(messages)-1, 2)]
            reordered = [*messages[:3], *(m for pair in reversed(pairs) for m in pair), messages[-1]]
            verdict = verify(task, reordered)
            self.assertTrue(verdict["passed"], verdict)

    def test_dependent_reads_before_lookup_do_not_pass(self):
        for family in ("energy_compare", "area_energy"):
            task, messages = self._example(family)
            # All genuine read results but the required entity discovery is
            # delayed until after the entity-dependent evidence collection.
            reordered = [messages[0], *messages[3:-1], *messages[1:3], messages[-1]]
            verdict = verify(task, reordered)
            self.assertTrue(verdict["checks"]["trace_integrity"])
            self.assertFalse(verdict["checks"]["required_calls"])
            self.assertFalse(verdict["passed"])


class ParseJsonTests(unittest.TestCase):
    def test_valid_object(self):
        self.assertEqual(parse_json_object('{"v":[1,true,null]}'), {"v": [1, True, None]})

    def test_non_objects_rejected(self):
        for content in (None, 3, {}, "[]", "null", "true", "42", '"value"'):
            with self.subTest(content=content):
                with self.assertRaises(TrajectoryError):
                    parse_json_object(content)

    def test_duplicate_nonfinite_and_trailing_rejected(self):
        for value in ('{"x":1,"x":2}', '{"x":NaN}', '{"x":Infinity}',
                      '{"x":1e10000}', '{"x":1} {}', '{"nested":{"x":1,"x":2}}'):
            with self.subTest(value=value):
                with self.assertRaises(TrajectoryError):
                    parse_json_object(value)


if __name__ == "__main__":
    unittest.main()
