"""Standard-library-only durability and local microbatch protocol tests.

Scripted responders below are test fixtures, not model-generated teacher
training data. No model, GPU, API credentials or network calls are used.
"""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import sqlite3
import tempfile
import time
import unittest

from agentic_factory.environment import generate_tasks
from agentic_factory.factory import read_jsonl, writer_lock
from agentic_factory.teacher_collection import (
    BackendFailure, CollectionError, _Store, as_batch_backend, collect_teacher,
    deterministic_queue, export_teacher, read_exclusions, teacher_status, audit_teacher_export,
)
from agentic_factory.trajectory import reference_trajectory, verify


PROVENANCE = {"source": "local_open_weight_model", "training_use_authorized": True,
              "model_id": "test-fixture-only", "model_revision": "mock-v1", "license": "fixture",
              "backend_id": "fake-batch-test", "sampling_policy": "scripted test only"}


class FixtureBatchBackend:
    def __init__(self, tasks):
        self.refs = {task["prompt"]: reference_trajectory(task) for task in tasks}
        self.tools = {task["prompt"]: task["tools"] for task in tasks}
        self.first_turns = Counter()
        self.batch_sizes = []
        self.invalid = []
        self.failures = {}
        self.rejected = set()
        self.forged = set()

    def __call__(self, requests, deadline):
        self.batch_sizes.append(len(requests))
        result = []
        for request in requests:
            if set(request) != {"messages", "tools"}:
                self.invalid.append("private request keys")
            messages = request["messages"]
            prompt = messages[0]["content"]
            if len(messages) == 1:
                self.first_turns[prompt] += 1
            if prompt in self.failures:
                result.append(self.failures[prompt])
                continue
            if prompt in self.rejected:
                result.append({"role": "assistant", "content": '{"invalid_test_only":true}'})
                continue
            if prompt in self.forged:
                result.append({"role": "tool", "name": "get_energy", "content": '{"ok":true}'})
                continue
            ref = self.refs[prompt]
            if request["tools"] != self.tools[prompt] or messages != ref[:len(messages)]:
                self.invalid.append("unexpected public context")
            result.append(deepcopy(ref[len(messages)]))
        return result


class DurableCollectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.tasks = generate_tasks(24, seed=123456, split="train")
        self.backend = FixtureBatchBackend(self.tasks)
        self.run = self.base / "collection"

    def collect(self, **kwargs):
        defaults = {"seed": 103, "workers": 4, "batch_size": 4, "batch_wait_ms": 50}
        defaults.update(kwargs)
        return collect_teacher(self.run, self.tasks, PROVENANCE, self.backend, **defaults)

    def test_partial_resume_and_deterministic_accepted_export(self):
        first = self.collect(max_new_attempts=9)
        self.assertEqual(first["accepted"],9)
        self.assertEqual(first["pending"],15)
        self.assertEqual(first["attempts"],9)
        self.assertFalse(first["completed"])
        self.assertTrue(any(size>1 for size in self.backend.batch_sizes))
        partial_manifest = export_teacher(self.run)
        self.assertEqual(partial_manifest["accepted"],9)
        self.assertEqual(partial_manifest["pending"],15)
        self.assertEqual(len(list(read_jsonl(self.run / "exports/sft_teacher_train.jsonl"))),9)
        # Same full task list reversed, different execution width: immutable
        # scenario order unchanged, no accepted episodes re-sampled.
        self.tasks.reverse()
        second = self.collect(workers=3,batch_size=2)
        self.assertEqual(second["accepted"],24)
        self.assertEqual(second["pending"],0)
        self.assertEqual(second["attempts"],24)
        self.assertTrue(second["completed"])
        self.assertTrue(all(count==1 for count in self.backend.first_turns.values()))
        self.assertEqual(self.backend.invalid,[])
        manifest = export_teacher(self.run)
        expected_order = [task["id"] for task in deterministic_queue(self.tasks,seed=103)]
        sft = list(read_jsonl(self.run / "exports/sft_teacher_train.jsonl"))
        private = list(read_jsonl(self.run / "exports/rl_private_train.jsonl"))
        self.assertEqual([row["metadata"]["id"] for row in sft],expected_order)
        self.assertEqual([row["id"] for row in private],expected_order)
        for row, task in zip(sft,private):
            self.assertEqual(set(row),{"messages","tools","metadata"})
            self.assertTrue(verify(task,row["messages"])["passed"])
            self.assertEqual(row["metadata"]["model"]["model_id"],PROVENANCE["model_id"])
            self.assertEqual(row["metadata"]["collection"]["config_sha256"],manifest["config_sha256"])
        status = teacher_status(self.run)
        self.assertEqual(status["accepted"],24)
        self.assertEqual(len(status["sessions"]),2)
        self.assertEqual(status["sessions"][1]["runtime"]["batch_size"],2)
        self.assertEqual(status["sessions"][0]["metrics"]["launched"],9)
        # Re-running a completed collection must make zero local model calls.
        call_count = sum(self.backend.batch_sizes)
        self.assertEqual(self.collect()["last_session"]["launched"],0)
        self.assertEqual(sum(self.backend.batch_sizes), call_count)

    def test_rejected_separate_and_infrastructure_resume(self):
        bad, failed, forged = self.tasks[:3]
        self.backend.rejected.add(bad["prompt"])
        self.backend.failures[failed["prompt"]] = BackendFailure("infrastructure")
        self.backend.forged.add(forged["prompt"])
        first = self.collect()
        self.assertEqual(first["accepted"],21)
        self.assertEqual(first["rejected"],2)
        self.assertEqual(first["pending"],1)
        self.assertEqual(first["model_outcomes"],23)
        self.assertAlmostEqual(first["pass_rate_among_model_outcomes"],21/23)
        self.backend.failures.clear()
        second = self.collect()
        self.assertEqual(second["accepted"],22)
        self.assertEqual(second["rejected"],2)
        self.assertEqual(second["attempts"],25)
        self.assertEqual(self.backend.first_turns[failed["prompt"]],2)
        self.assertEqual(self.backend.first_turns[bad["prompt"]],1)
        manifest = export_teacher(self.run)
        self.assertEqual(len(list(read_jsonl(self.run / "exports/sft_teacher_train.jsonl"))),22)
        rejected_path = self.run / "exports/rejected.jsonl"
        self.assertNotIn("invalid_test_only",rejected_path.read_text())
        self.assertEqual({row["id"] for row in read_jsonl(rejected_path)}, {bad["id"],forged["id"]})
        self.assertEqual(manifest["attempt_dispositions"]["infrastructure"],1)

    def test_infrastructure_attempt_cap_and_no_auto_spin(self):
        self.tasks = [self.tasks[0]]
        self.backend.failures[self.tasks[0]["prompt"]] = BackendFailure("infrastructure")
        first = self.collect(max_infrastructure_failures=2)
        self.assertEqual(first["status_counts"],{"retryable":1})
        self.assertEqual(first["attempts"],1)
        second = self.collect(max_infrastructure_failures=2,retry_infrastructure=False)
        self.assertEqual(second["attempts"],1)
        third = self.collect(max_infrastructure_failures=2)
        self.assertEqual(third["failed"],1)
        self.assertEqual(third["attempts"],2)
        self.assertEqual(self.collect(max_infrastructure_failures=2)["attempts"],2)
        self.assertEqual(export_teacher(self.run)["failed"],1)

    def test_deadline_interruption_not_a_model_or_infra_failure(self):
        self.tasks = [self.tasks[0]]
        self.backend.failures[self.tasks[0]["prompt"]] = BackendFailure("deadline")
        first = self.collect(max_infrastructure_failures=1)
        self.assertEqual(first["pending"],1)
        self.assertEqual(first["attempt_dispositions"],{"interrupted":1})
        self.backend.failures.clear()
        second = self.collect(max_infrastructure_failures=1)
        self.assertEqual(second["accepted"],1)
        self.assertEqual(second["attempts"],2)

    def test_elapsed_deadline_never_calls_backend(self):
        first = self.collect(deadline_monotonic=time.monotonic()-1)
        self.assertEqual(first["attempts"],0)
        self.assertEqual(first["pending"],24)
        self.assertEqual(self.backend.batch_sizes,[])

    def test_cancelled_session_reserves_no_more_jobs(self):
        stopped = False
        def cancel_after_first_batch(requests,deadline):
            nonlocal stopped
            stopped = True
            return self.backend(requests,deadline)
        first = collect_teacher(self.run,self.tasks,PROVENANCE,cancel_after_first_batch,
                                workers=4,batch_size=4,batch_wait_ms=50, cancelled=lambda:stopped)
        self.assertEqual(first["attempts"],4)
        self.assertEqual(first["accepted"],0)
        self.assertEqual(first["pending"],24)
        self.assertTrue(first["last_session"]["cancelled"])

    def test_export_manifest_independent_audit_and_tamper_detection(self):
        self.collect(max_new_attempts=3)
        manifest = export_teacher(self.run)
        checked = audit_teacher_export(self.run)
        self.assertTrue(checked["passed"],checked)
        self.assertEqual(checked["replayed_accepted"],3)
        self.assertEqual(checked["dataset_sha256"],manifest["dataset_sha256"])
        file = self.run / "exports" / "sft_teacher_train.jsonl"
        with file.open("a",encoding="utf-8") as f: f.write("{}\n")
        checked = audit_teacher_export(self.run)
        self.assertFalse(checked["passed"])
        self.assertTrue(any("hash/size mismatch" in issue for issue in checked["issues"]))
        export_teacher(self.run)
        self.assertTrue(audit_teacher_export(self.run)["passed"])

    def test_crash_running_reservation_recovered(self):
        self.collect(max_new_attempts=0)
        store = _Store(self.run)
        # Simulate exactly the committed reservation a killed process leaves.
        with writer_lock(self.run):
            db = store.connect()
            try:
                session = store.start_session(db,{"test_interruption":True})
                jobs = store.reserve_many(db,session,2)
            finally:
                db.close()
        self.assertEqual(teacher_status(self.run)["status_counts"]["running"],2)
        resumed = self.collect()
        self.assertEqual(resumed["accepted"],24)
        self.assertEqual(resumed["attempts"],26)
        self.assertEqual(resumed["last_session"]["recovered_interrupted_jobs"],2)
        self.assertEqual(resumed["attempt_dispositions"]["interrupted"],2)

    def test_changed_model_or_task_or_semantic_limits_rejected(self):
        self.collect(max_new_attempts=1)
        changed = dict(PROVENANCE,model_revision="other-revision")
        with self.assertRaisesRegex(CollectionError,"immutable"):
            collect_teacher(self.run,self.tasks,changed,self.backend,seed=103)
        with self.assertRaisesRegex(CollectionError,"immutable"):
            self.collect(max_turns=8)
        self.tasks[0]["prompt"] += " 修改"
        with self.assertRaisesRegex(CollectionError,"immutable"):
            self.collect()

    def test_export_replays_and_rejects_changed_claim(self):
        self.collect(max_new_attempts=1)
        db = sqlite3.connect(self.run / "teacher.sqlite3")
        try:
            task_id, result = db.execute("SELECT task_id,current_result FROM jobs WHERE status='accepted'").fetchone()
            altered = json.loads(result)
            altered["messages"][-1]["content"] = '{}'
            db.execute("UPDATE jobs SET current_result=? WHERE task_id=?",(json.dumps(altered),task_id))
            db.commit()
        finally:
            db.close()
        with self.assertRaises(ValueError):
            export_teacher(self.run)

    def test_single_writer_and_batch_length_failure(self):
        with writer_lock(self.run):
            with self.assertRaisesRegex(RuntimeError,"writer"):
                self.collect(max_new_attempts=1)
        first = collect_teacher(self.run,self.tasks,PROVENANCE,lambda requests,deadline:[], max_new_attempts=2)
        self.assertEqual(first["accepted"],0)
        self.assertEqual(first["status_counts"]["retryable"],2)
        self.assertEqual(first["attempts"],2)


class CollectionBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.task = generate_tasks(12, seed=777,split="train")[0]
        self.backend = FixtureBatchBackend([self.task])

    def write_exclusion(self, row):
        p = self.base / "exclude.jsonl"
        p.write_text(json.dumps(row,ensure_ascii=False)+"\n")
        return p

    def test_train_and_explicit_rights_only(self):
        for split in ("dev","test"):
            with self.assertRaisesRegex(CollectionError,"train"):
                deterministic_queue(generate_tasks(1,777,split),seed=1)
        bad = deepcopy(self.task);bad["provenance"]["synthetic"]=False
        with self.assertRaisesRegex(CollectionError,"synthetic"):
            deterministic_queue([bad],seed=1)
        with self.assertRaisesRegex(CollectionError,"authorization"):
            collect_teacher(self.base/"no",[self.task],dict(PROVENANCE,training_use_authorized=False),self.backend)
        self.assertFalse((self.base/"no").exists())

    def test_exclusion_private_state_and_seed_overlap(self):
        heldout = deepcopy(self.task)
        heldout.update(id="another-id",group_id="other-group",prompt="另一个请求",split="test")
        heldout["provenance"]["seed"] = 999
        indexes,lineage = read_exclusions([self.write_exclusion(heldout)])
        self.assertEqual(lineage[0]["rows"],1)
        with self.assertRaisesRegex(CollectionError,"by state"):
            deterministic_queue([self.task],seed=1,exclusions=indexes)
        same_seed_holdout = generate_tasks(1,seed=777,split="test")[0]
        indexes,_ = read_exclusions([self.write_exclusion(same_seed_holdout)])
        with self.assertRaisesRegex(CollectionError,"source_seed"):
            deterministic_queue([self.task],seed=1,exclusions=indexes)

    def test_excluded_sft_prompt_and_transformed_base_lineage(self):
        row = {"messages":[{"role":"user","content":self.task["prompt"]}],
               "metadata":{"id":"sft-id","group_id":"sft-group","split":"test"}}
        indexes,_ = read_exclusions([self.write_exclusion(row)])
        with self.assertRaisesRegex(CollectionError,"prompt"):
            deterministic_queue([self.task],seed=1,exclusions=indexes)
        challenge = generate_tasks(1,seed=888,split="test")[0]
        challenge["provenance"]["base_id"] = self.task["id"]
        indexes,_ = read_exclusions([self.write_exclusion(challenge)])
        with self.assertRaisesRegex(CollectionError,"by id"):
            deterministic_queue([self.task],seed=1,exclusions=indexes)

    def test_nonbatch_adapter_public_callback(self):
        ref=reference_trajectory(self.task)
        def respond(messages,tools):
            self.assertEqual(tools,self.task["tools"])
            return deepcopy(ref[len(messages)])
        result=collect_teacher(self.base/"seq",[self.task],PROVENANCE,as_batch_backend(respond))
        self.assertEqual(result["accepted"],1)
        self.assertEqual(result["last_session"]["batch_sizes"],{"1":len([m for m in ref if m["role"]=="assistant"])})

    def test_v2_enterprise_tasks_same_replay_gated_interface(self):
        from agentic_factory.dataset_v2 import generate_tasks_v2
        tasks = generate_tasks_v2(16, seed=123789, split="train")
        heldout = generate_tasks_v2(8, seed=223792, split="test")
        exclusion = self.base / "v2-heldout.jsonl"
        exclusion.write_text("".join(json.dumps(task,ensure_ascii=False)+"\n" for task in heldout),encoding="utf-8")
        run = self.base / "v2"
        backend = FixtureBatchBackend(tasks)
        result = collect_teacher(run,tasks,PROVENANCE,backend,workers=4,batch_size=4,batch_wait_ms=30,excluded_paths=[exclusion])
        self.assertEqual(result["accepted"],16,result)
        self.assertEqual(backend.invalid,[])
        manifest = export_teacher(run)
        self.assertEqual(manifest["accepted"],16)
        self.assertTrue(audit_teacher_export(run)["passed"])


if __name__=="__main__":
    unittest.main()
