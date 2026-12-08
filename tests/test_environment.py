"""Contract, safety and edge-case checks for the offline simulator."""

import copy
import json
import unittest
from collections import Counter
from datetime import date, timedelta

from agentic_factory.environment import FAMILIES, TaskEnvironment, generate_tasks


class TaskGenerationTests(unittest.TestCase):
    def setUp(self):
        self.tasks = generate_tasks(120, seed=17, split="train")

    def test_balanced_reproducible_prefix(self):
        first = generate_tasks(24, seed=17, split="train")
        self.assertEqual(first, self.tasks[:24])
        self.assertEqual(self.tasks, generate_tasks(120, seed=17, split="train"))
        self.assertEqual(set(Counter(t["family"] for t in self.tasks).values()), {10})
        self.assertEqual(set(t["family"] for t in self.tasks), set(FAMILIES))

    def test_split_and_group_isolation(self):
        corpora = [generate_tasks(300, seed=17, split=s) for s in ("train", "dev", "test")]
        tasks = [t for corpus in corpora for t in corpus]
        for field in ("id", "group_id", "prompt"):
            self.assertEqual(len({t[field] for t in tasks}), len(tasks), field)
        device_sets = [
            {d["id"] for t in corpus for d in t["initial_state"]["devices"]}
            for corpus in corpora
        ]
        for i, values in enumerate(device_sets):
            for other in device_sets[i + 1:]:
                self.assertFalse(values & other)

    def test_json_serialization_and_schemas(self):
        for task in self.tasks:
            self.assertEqual(task, json.loads(json.dumps(task, allow_nan=False, ensure_ascii=False)))
            names = set()
            for tool in task["tools"]:
                self.assertEqual(tool["type"], "function")
                fn = tool["function"]
                self.assertNotIn(fn["name"], names)
                names.add(fn["name"])
                params = fn["parameters"]
                self.assertEqual(params["type"], "object")
                self.assertEqual(set(params["required"]), set(params["properties"]))
                self.assertIs(params["additionalProperties"], False)
            for step in task["reference_steps"]:
                self.assertIn(step["name"], names)
            self.assertEqual(task["provenance"]["synthetic"], True)

    def test_all_reference_calls_replay_and_verify_state(self):
        for split in ("train", "dev", "test"):
            for task in generate_tasks(144, seed=42, split=split):
                env = TaskEnvironment(task)
                self.assertEqual(task["reference_steps"], [
                    {"name": r["name"], "arguments": r["arguments"]}
                    for r in task["required_calls"]
                ])
                for required in task["required_calls"]:
                    result = env.call(required["name"], required["arguments"])
                    self.assertIs(result["ok"], required["success"], (task["id"], required, result))
                for field, expected in task["verify_state"].items():
                    self.assertEqual(env.state[field], expected, task["id"])

    def test_invalid_generator_args(self):
        for invalid in (-1, True, 1.5, "5"):
            with self.assertRaises(ValueError):
                generate_tasks(invalid)
        with self.assertRaises(ValueError):
            generate_tasks(12, seed=1.5)
        with self.assertRaises(ValueError):
            generate_tasks(12, split="arbitrary")
        self.assertEqual(generate_tasks(0), [])


class EnvironmentTests(unittest.TestCase):
    def setUp(self):
        self.tasks = generate_tasks(120, seed=91)
        self.by_family = {family: [t for t in self.tasks if t["family"] == family] for family in FAMILIES}

    def test_unknown_and_malformed_tools(self):
        task = self.by_family["energy_summary"][0]
        env = TaskEnvironment(task)
        step = task["reference_steps"][0]
        for name in ("os", "run_shell", "create_maintenance_draft", None, {}):
            self.assertEqual(env.call(name, {})["error"]["code"], "UNKNOWN_TOOL")
        for args in (None, [], "{}", {}, {**step["arguments"], "unknown": "x"},
                     {**step["arguments"], "device_id": 1}, {**step["arguments"], "device_id": " "}):
            self.assertEqual(env.call("get_energy", args)["error"]["code"], "INVALID_ARGUMENTS")
        original = copy.deepcopy(env.state)
        for dates in (("invalid", "2025-01-01"), ("2025-12-02", "2025-12-01"),
                      ("2025-01-01", "2026-01-01")):
            result = env.call("get_energy", {
                **step["arguments"], "start": dates[0], "end": dates[1],
            })
            self.assertEqual(result["error"]["code"], "INVALID_ARGUMENTS")
        self.assertEqual(env.state, original)

    def test_missing_energy_and_wrong_device(self):
        task = self.by_family["energy_summary"][0]
        env = TaskEnvironment(task)
        call = task["reference_steps"][0]
        args = call["arguments"]
        self.assertEqual(env.call("get_energy", {**args, "device_id": "SIM-NOT-EXIST"})["error"]["code"], "NOT_FOUND")
        outside = (date.fromisoformat(args["start"]) - timedelta(days=1)).isoformat()
        missing = env.call("get_energy", {**args, "start": outside})
        self.assertEqual(missing["error"]["code"], "MISSING_DATA")
        self.assertNotIn("readings", missing)  # Never invent zero consumption for missing observations.
        self.assertTrue(env.call("get_energy", args)["ok"])

    def test_isolation_and_copy_of_observations(self):
        task = self.by_family["energy_summary"][0]
        saved = copy.deepcopy(task)
        env1, env2 = TaskEnvironment(task), TaskEnvironment(task)
        step = task["reference_steps"][0]
        first = env1.call(**step)
        first["readings"][0]["kwh"] = -999
        self.assertNotEqual(env1.call(**step)["readings"][0]["kwh"], -999)
        env1.state["devices"][0]["id"] = "changed"
        self.assertNotEqual(env2.state["devices"][0]["id"], "changed")
        self.assertEqual(task, saved)

    def test_transient_fault_consumed_only_for_matching_call(self):
        task = self.by_family["error_recovery"][0]
        env = TaskEnvironment(task)
        step = task["reference_steps"][0]
        invalid = env.call(step["name"], {})
        self.assertEqual(invalid["error"]["code"], "INVALID_ARGUMENTS")
        first = env.call(**step)
        self.assertEqual(first["error"]["code"], "TEMPORARY_UNAVAILABLE")
        second = env.call(**step)
        self.assertTrue(second["ok"])
        self.assertEqual(second, env.call(**step))
        self.assertFalse(TaskEnvironment(task).call(**step)["ok"])

    def test_draft_scope_and_isolation(self):
        task = self.by_family["maintenance_draft"][0]
        env = TaskEnvironment(task)
        draft_step = task["reference_steps"][-1]
        args = draft_step["arguments"]
        result = env.call("create_maintenance_draft", {**args, "device_id": "SIM-WRONG"})
        self.assertEqual(result["error"]["code"], "OUT_OF_SCOPE")
        day = args["start"][:10]
        result = env.call("create_maintenance_draft", {
            **args, "start": day + "T00:00", "end": day + "T00:30",
        })
        self.assertEqual(result["error"]["code"], "OUT_OF_SCOPE")
        self.assertEqual(env.state["drafts"], [])
        actual = env.call(**draft_step)
        self.assertTrue(actual["ok"])
        self.assertEqual({k: v for k, v in actual.items() if k != "ok"}, task["expected"])
        self.assertEqual(env.state["drafts"], task["verify_state"]["drafts"])
        self.assertEqual(env.call(**draft_step), actual)  # Idempotent simulated draft.
        self.assertEqual(task["initial_state"]["drafts"], [])
        self.assertEqual(TaskEnvironment(task).state["drafts"], [])

    def test_distinct_area_devices(self):
        for task in self.by_family["area_energy"]:
            env = TaskEnvironment(task)
            first = env.call(**task["reference_steps"][0])
            self.assertTrue(first["ok"])
            self.assertTrue(all(d["area"] == task["expected"]["area"] for d in first["devices"]))
            self.assertEqual(len(first["devices"]) + 1, len(env.state["devices"]))
            observations = [env.call(**step) for step in task["reference_steps"][1:]]
            totals = {o["device_id"]: sum(r["kwh"] for r in o["readings"]) for o in observations}
            self.assertEqual(sum(totals.values()), task["expected"]["total_kwh"])
            top = min(totals, key=lambda d: (-totals[d], d))
            self.assertEqual(top, task["expected"]["highest_device_id"])

    def test_clarification_requiring_no_actions(self):
        for family in ("clarification", "no_tool"):
            for task in self.by_family[family]:
                self.assertEqual(task["reference_steps"], [])
                self.assertEqual(task["required_calls"], [])
                self.assertEqual(task["verify_state"], {"drafts": []})
        for task in self.by_family["ambiguity"]:
            env = TaskEnvironment(task)
            matches = env.call(**task["reference_steps"][0])["matches"]
            self.assertGreaterEqual(len(matches), 2)
            self.assertEqual([m["id"] for m in matches], task["expected"]["candidate_ids"])

    def test_oracle_energy_edge_cases(self):
        corpus = generate_tasks(600, seed=42)
        zero_baselines = 0
        empty_anomalies = 0
        for task in corpus:
            if task["family"] == "energy_compare":
                env = TaskEnvironment(task)
                _, current, previous = [env.call(**step) for step in task["reference_steps"]]
                cur, prev = [sum(r["kwh"] for r in p["readings"]) for p in (current, previous)]
                expected = task["expected"]
                self.assertEqual(expected["delta_kwh"], cur-prev)
                self.assertEqual(expected["change_percent"], round((cur-prev)*100/prev, 2) if prev else None)
                if not prev:
                    zero_baselines += 1
            if task["family"] == "energy_anomaly":
                env = TaskEnvironment(task)
                data = env.call(**task["reference_steps"][0])["readings"]
                threshold = task["constraints"]["threshold_kwh"]
                exceeds = [r for r in data if r["kwh"] > threshold]
                self.assertEqual(task["expected"]["dates"], [r["date"] for r in exceeds])
                self.assertEqual(task["expected"]["excess_kwh"], sum(r["kwh"] - threshold for r in exceeds))
                if not exceeds:
                    empty_anomalies += 1
        self.assertGreater(zero_baselines, 0)
        self.assertGreater(empty_anomalies, 0)


if __name__ == "__main__":
    unittest.main()
