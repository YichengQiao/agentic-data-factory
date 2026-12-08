"""V2 synthetic enterprise environment, oracle and cross-split tests."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from collections import Counter

from agentic_factory.dataset_v2 import FAMILIES, generate_tasks_v2, write_dataset
from agentic_factory.environment import TaskEnvironment, generate_tasks
from agentic_factory.environment_v2 import VERSION, TaskEnvironmentV2, calculate, environment_for_task
from agentic_factory.model_runner import run_task
from agentic_factory.reference_v2 import (
    purchase_answer, transfer_answer, efficiency_answer, warranty_answer, candidate_window,
)
from agentic_factory.trajectory import reference_trajectory, verify


class CalculatorTests(unittest.TestCase):
    def test_decimal_and_half_up(self):
        for exp, want in [
            ("0.1+0.2","0.3"), ("(28+34)*3-9/2","181.5"),
            ("round(2.345,2)","2.35"), ("round(-1.125,2)","-1.13"),
            ("round(10/3,4)","3.3333"), ("round(0.004,2)","0"), ("10/4","2.5"),
        ]:
            self.assertEqual(calculate(exp),want,exp)

    def test_reject_unbounded_or_non_numeric(self):
        for exp in ["1/0","2**40","3//2","1e9","0x11","1_000","round(1/3,7)",
                    "round(1/3,-1)","round(1,2.0)","round(1,ndigits=2)",
                    "__import__('os')","open('file')","[1,2]","(1,2)","True",
                    "1000000000000000*10","1+"*100+"1","("*80+"1"+")"*80]:
            with self.subTest(exp=exp), self.assertRaises(ValueError):
                calculate(exp)


class DatasetV2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.corpora={s:generate_tasks_v2(240,20261203,s) for s in ("train","dev","test")}
        cls.train=cls.corpora["train"]

    def choose(self,family,variant=None):
        return next(t for t in self.train if t["family"]==family and
                    (variant is None or t["provenance"]["scenario_variant"]==variant))

    def test_balanced_reproducible_disjoint_splits(self):
        self.assertEqual(self.train[:40],generate_tasks_v2(40,20261203,"train"))
        all_tasks=[x for tasks in self.corpora.values() for x in tasks]
        for field in ("id","group_id","prompt"):
            self.assertEqual(len({t[field] for t in all_tasks}),len(all_tasks),field)
        state_hashes={hashlib.sha256(json.dumps(t["initial_state"],sort_keys=True,ensure_ascii=False).encode()).hexdigest()
                      for t in all_tasks}
        self.assertEqual(len(state_hashes),len(all_tasks))
        for split,rows in self.corpora.items():
            self.assertEqual(Counter(t["family"] for t in rows),{f:30 for f in FAMILIES})
            self.assertTrue(all(t["environment_version"]==VERSION and t["split"]==split
                                and t["provenance"]["synthetic"] is True for t in rows))
            self.assertEqual(rows,json.loads(json.dumps(rows,ensure_ascii=False,allow_nan=False)))

    def test_every_reference_replays(self):
        for tasks in self.corpora.values():
            for task in tasks:
                msgs=reference_trajectory(task)
                result=verify(task,msgs)
                self.assertTrue(result["passed"],(task["id"],result))
                self.assertEqual(result["reward"],1)
                self.assertGreaterEqual(len(task["required_calls"]),1)
                self.assertTrue(all(call["name"]!="calculate" for call in task["required_calls"]))
                self.assertLessEqual(len(task["reference_steps"]),task["max_tool_calls"])

    def test_reference_answers_dont_read_expected(self):
        for family in FAMILIES:
            task=self.choose(family)
            actual=reference_trajectory(task)
            bogus=copy.deepcopy(task)
            bogus["expected"]={"wrong":123}
            self.assertEqual(actual,reference_trajectory(bogus))
            self.assertFalse(verify(bogus,actual)["passed"])

    def test_optional_calculate_and_reward_controls(self):
        task=self.choose("energy_invoice")
        messages=reference_trajectory(task)
        shortened=[]
        skip_next=False
        for msg in messages:
            if skip_next:
                skip_next=False
                self.assertEqual(msg["role"],"tool")
                continue
            if msg.get("tool_calls") and msg["tool_calls"][0]["function"]["name"]=="calculate":
                skip_next=True
                continue
            shortened.append(msg)
        self.assertLess(len(shortened),len(messages))
        self.assertTrue(verify(task,shortened)["passed"])
        guessed=[messages[0],messages[-1]]
        self.assertLess(verify(task,guessed)["reward"],0.1)
        wrong=copy.deepcopy(messages)
        final=json.loads(wrong[-1]["content"])
        final["total_cost_cents"]+=1
        wrong[-1]["content"]=json.dumps(final,ensure_ascii=False)
        result=verify(task,wrong)
        self.assertFalse(result["passed"])
        self.assertGreater(result["reward"],0)
        self.assertLess(result["reward"],1)
        forged=copy.deepcopy(messages)
        next(msg for msg in forged if msg["role"]=="tool")["content"]='{"ok":true,"matches":[]}'
        self.assertEqual(verify(task,forged)["reward"],0)

    def test_generic_runner_and_private_fields(self):
        for family in FAMILIES:
            task=self.choose(family)
            reference=reference_trajectory(task)
            turns=iter([m for m in reference if m["role"]=="assistant"])
            def respond(messages,tools):
                self.assertEqual(messages[0],{"role":"user","content":task["prompt"]})
                self.assertEqual(tools,task["tools"])
                return copy.deepcopy(next(turns))
            result=run_task(task,respond,max_turns=24,max_tool_calls=32)
            self.assertTrue(result["passed"],(family,result))

    def test_v1_dispatch_preserved(self):
        for task in generate_tasks(24,9,"train"):
            old=TaskEnvironment(task)
            dispatched=environment_for_task(task)
            self.assertIs(type(dispatched),TaskEnvironment)
            for step in task["reference_steps"]:
                self.assertEqual(old.call(**step),dispatched.call(**step))
        bad=copy.deepcopy(self.train[0])
        bad["environment_version"]="unrecognized-version"
        with self.assertRaises(ValueError):
            environment_for_task(bad)

    def test_backup_requires_actual_primary_missing(self):
        task=self.choose("meter_fallback","backup")
        env=TaskEnvironmentV2(task)
        p,b=task["reference_steps"][:2]
        self.assertEqual(env.call(**b)["error"]["code"],"BACKUP_NOT_REQUIRED")
        self.assertEqual(env.call(**p)["error"]["code"],"MISSING_DATA")
        self.assertTrue(env.call(**b)["ok"])
        self.assertEqual(env.call(**b)["source"],"backup")
        self.assertFalse(TaskEnvironmentV2(task).call(**b)["ok"])

    def test_joint_draft_prereqs_scope_and_isolation(self):
        task=self.choose("maintenance_window","draft")
        env=TaskEnvironmentV2(task)
        draft=next(s for s in task["reference_steps"] if s["name"]=="create_joint_draft")
        self.assertEqual(env.call(**draft)["error"]["code"],"PREREQUISITE")
        for step in task["reference_steps"][:-1]:
            self.assertTrue(env.call(**step)["ok"])
        wrong=copy.deepcopy(draft)
        wrong["arguments"]["team_id"]="TEAM-NOT-DECLARED"
        self.assertEqual(env.call(**wrong)["error"]["code"],"OUT_OF_SCOPE")
        result=env.call(**draft)
        self.assertTrue(result["ok"])
        self.assertEqual(result["draft_id"],task["expected"]["draft_id"])
        self.assertEqual(env.call(**draft),result)
        self.assertEqual(env.state["joint_drafts"],task["verify_state"]["joint_drafts"])
        result["draft_id"]="tampered"
        self.assertNotEqual(env.state["joint_drafts"][0]["draft_id"],"tampered")
        self.assertEqual(TaskEnvironmentV2(task).state["joint_drafts"],[])
        blocked=self.choose("maintenance_window","unavailable")
        self.assertFalse(any(s["name"]=="create_joint_draft" for s in blocked["reference_steps"]))
        self.assertEqual(blocked["verify_state"]["joint_drafts"],[])

    def test_invalid_arguments_and_unknown_tools(self):
        task=self.choose("energy_invoice")
        env=TaskEnvironmentV2(task)
        self.assertEqual(env.call("run_shell",{})["error"]["code"],"UNKNOWN_TOOL")
        self.assertEqual(env.call("calculate",{"expression":"1/0"})["error"]["code"],"INVALID_EXPRESSION")
        self.assertEqual(env.call("calculate",{"expression":1})["error"]["code"],"INVALID_ARGUMENTS")
        self.assertEqual(env.call("calculate",{"expression":"1+1","other":"x"})["error"]["code"],"INVALID_ARGUMENTS")

    def test_export_only_train_reference(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"enterprise"
            m=write_dataset(path,{"train":24,"dev":8,"test":16},123,export_reference=True)
            self.assertEqual(m["splits"]["test"]["reference_passed"],16)
            self.assertEqual(set(p.name for p in path.iterdir()),
                             {"manifest.json","rl_private_train.jsonl","rl_private_dev.jsonl","rl_private_test.jsonl","sft_train.jsonl"})
            for item in m["files"]:
                raw=(path/item["path"]).read_bytes()
                self.assertEqual(hashlib.sha256(raw).hexdigest(),item["sha256"])
                self.assertEqual(len(raw.splitlines()),item["rows"])
            for line in (path/"sft_train.jsonl").read_text().splitlines():
                row=json.loads(line)
                self.assertEqual(set(row),{"messages","tools","metadata"})
                self.assertEqual(row["metadata"]["split"],"train")
                self.assertEqual(row["metadata"]["source"],"synthetic_reference_policy")
                self.assertNotIn("expected",row)
            with self.assertRaises(FileExistsError):
                write_dataset(path,{"train":24,"dev":8,"test":16},123)


class BusinessRuleTests(unittest.TestCase):
    def test_purchase_constraints_and_cost_ties(self):
        req={"request_id":"r","quantity":9,"budget_cents":600,"max_lead_days":2}
        stock={"part_id":"p","on_hand":6,"reserved":2}
        offers=[
            {"vendor_id":"a","approved":True,"lead_days":2,"min_order":6,"available_qty":6,
             "unit_price_cents":80,"shipping_cents":20},
            {"vendor_id":"b","approved":True,"lead_days":1,"min_order":5,"available_qty":10,
             "unit_price_cents":95,"shipping_cents":25},
            {"vendor_id":"cheap-unapproved","approved":False,"lead_days":1,"min_order":5,"available_qty":100,
             "unit_price_cents":1,"shipping_cents":0},
            {"vendor_id":"insufficient","approved":True,"lead_days":1,"min_order":5,"available_qty":4,
             "unit_price_cents":1,"shipping_cents":0},
        ]
        result=purchase_answer(req,stock,offers)
        self.assertEqual(result["shortage_qty"],5)
        self.assertEqual(result["eligible_vendor_ids"],["a","b"])
        self.assertEqual(result["vendor_id"],"b")
        self.assertEqual(result["total_cost_cents"],500)
        self.assertEqual(result["budget_remaining_cents"],100)

    def test_warehouse_reserve_and_partial(self):
        req={"request_id":"r","target_warehouse_id":"target","quantity":20,"max_lead_days":2}
        rows=[
            {"warehouse_id":"target","on_hand":7,"reserved":2,"safety_stock":10,"lead_days":0,"transfer_allowed":False},
            {"warehouse_id":"a","on_hand":11,"reserved":1,"safety_stock":5,"lead_days":2,"transfer_allowed":True},
            {"warehouse_id":"b","on_hand":12,"reserved":3,"safety_stock":5,"lead_days":1,"transfer_allowed":True},
            {"warehouse_id":"late","on_hand":100,"reserved":0,"safety_stock":0,"lead_days":3,"transfer_allowed":True},
        ]
        result=transfer_answer(req,rows,"p")
        self.assertEqual(result["allocations"],[{"warehouse_id":"b","qty":4},{"warehouse_id":"a","qty":5}])
        self.assertEqual(result["remaining_shortage"],6)
        self.assertEqual(result["status"],"partial")

    def test_exact_efficiency_ratio_and_zeros(self):
        devices=[{"id":x} for x in ("a","b","c")]
        energies={x:{"readings":[{"kwh":v}]} for x,v in [("a",3),("b",4),("c",9)]}
        prod={x:{"records":[{"units":u,"rejected_units":r}]} for x,u,r in [("a",2,0),("b",3,0),("c",1,1)]}
        result=efficiency_answer("area",devices,energies,prod,"1.4")
        self.assertEqual(result["ranked_device_ids"],["b","a"])
        self.assertEqual(result["best_kwh_per_unit"],1.333)
        self.assertEqual(result["zero_output_device_ids"],["c"])
        self.assertEqual(result["over_limit_device_ids"],["a"])

    def test_overlap_and_warranty_math(self):
        ds=[{"start":"2025-01-01T09:00","end":"2025-01-01T10:30","available":True}]
        ts=[{"start":"2025-01-01T09:30","end":"2025-01-01T11:00","available":True}]
        self.assertEqual(candidate_window(ds,ts,"2025-01-01T09:45",30),
                         {"start":"2025-01-01T09:45","end":"2025-01-01T10:15"})
        self.assertIsNone(candidate_window(ds,ts,"2025-01-01T09:45",60))
        case={"case_id":"c","failure_date":"2025-01-01","category":"eligible","parts_cents":1001,"labor_cents":505}
        warranty={"start_date":"2024-01-01","end_date":"2025-01-01","covered_categories":["eligible"],
                  "parts_percent":50,"labor_percent":80,"deductible_cents":100,"cap_cents":800,
                  "required_service_category":"check"}
        result=warranty_answer(case,"d",warranty,{"records":[{"status":"completed","category":"check"}]})
        self.assertTrue(result["service_verified"])
        self.assertEqual(result["covered_cents"],800)
        self.assertEqual(result["out_of_pocket_cents"],706)


if __name__=="__main__":
    unittest.main()
