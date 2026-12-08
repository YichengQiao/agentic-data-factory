"""Train-only V2 pool audit checks (CPU, temporary fixtures only)."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from agentic_factory.dataset_v2 import generate_tasks_v2
from scripts.build_v2_rl_pool import (
    Index, build_index, file_digest, fingerprints, prompt_hash, validate_new,
)


class V2PoolAuditTests(unittest.TestCase):
    def test_identity_prompt_state_and_seed_fingerprints(self):
        task=generate_tasks_v2(8,123,"train")[0]
        fp=fingerprints(task)
        self.assertEqual(fp["id"],{task["id"]})
        self.assertEqual(fp["group_id"],{task["group_id"]})
        self.assertEqual(fp["prompt_sha256"],{prompt_hash(task["prompt"])})
        self.assertEqual(fp["source_seed"],{(task["environment_version"],123)})
        self.assertEqual(fp["scenario_seed"],{123})
        self.assertEqual(len(fp["state_sha256"]),1)
        row={"metadata":{"id":task["id"],"group_id":task["group_id"]},
             "messages":[{"role":"system","content":"ignored"},
                         {"role":"user","content":"  带空格\n 查询  "},
                         {"role":"tool","content":"not a user prompt"}]}
        public=fingerprints(row)
        self.assertEqual(public["id"],fp["id"])
        self.assertEqual(public["group_id"],fp["group_id"])
        self.assertEqual(public["prompt_sha256"],{prompt_hash("带空格 查询")})
        self.assertFalse(public["state_sha256"])
        self.assertFalse(public["scenario_seed"])
        rolled={"seed":8989,"task_id":task["id"],"outcome":{"messages":[{"role":"user","content":task["prompt"]}]}}
        self.assertEqual(fingerprints(rolled)["prompt_sha256"],fp["prompt_sha256"])
        self.assertFalse(fingerprints(rolled)["scenario_seed"])  # rollout RNG is not task seed

    def test_new_collision_in_any_fingerprint_is_rejected(self):
        tasks=generate_tasks_v2(8,123,"train")
        fp=fingerprints(tasks[0])
        for field,values in fp.items():
            prior=Index()
            prior.values[field].update(values)
            with self.subTest(field=field), self.assertRaisesRegex(ValueError,field):
                validate_new(tasks,prior,123)
        result=validate_new(tasks,Index(),123)
        self.assertEqual(result["reference_replay_passed"],8)
        self.assertEqual(set(result["families"].values()),{1})
        self.assertEqual(result["unique_new"]["state_sha256"],8)

    def test_manifest_seed_and_challenge_base_identity(self):
        declaration=fingerprints({"seed":12,"source":"source"},is_manifest=True)
        self.assertEqual(declaration["source_seed"],{("source",12)})
        self.assertEqual(declaration["scenario_seed"],{12})
        challenge={"provenance":{"source":"v1","seed":34,"base_id":"base",
                                 "base_group_id":"g","base_prompt_sha256":"b"*64,
                                 "challenge_seed":56,"challenge_source":"challenge"}}
        fp=fingerprints(challenge)
        self.assertEqual(fp["id"],{"base"})
        self.assertEqual(fp["group_id"],{"g"})
        self.assertEqual(fp["prompt_sha256"],{"b"*64})
        self.assertEqual(fp["source_seed"],{("v1",34),("challenge",56)})

    def test_sqlite_rejected_pending_fixtures_are_included_readonly(self):
        task=generate_tasks_v2(8,321,"train")[0]
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/"runs"
            source=root/"old"
            source.mkdir(parents=True)
            db_path=source/"teacher.sqlite3"
            db=sqlite3.connect(db_path)
            db.execute("CREATE TABLE jobs(task TEXT,status TEXT)")
            db.execute("INSERT INTO jobs VALUES (?,?)",(json.dumps(task,ensure_ascii=False),"rejected"))
            db.commit();db.close()
            old_hash=file_digest(db_path)
            (source/"manifest.json").write_text(json.dumps({"seed":202,"source":"test"}))
            (source/"sft.jsonl").write_text(json.dumps({"metadata":{"id":"sft-id"},
                                                        "messages":[{"role":"user","content":"sft prompt"}]})+"\n")
            idx=build_index(root,root/"new",["old"])
            self.assertIn(task["id"],idx.values["id"])
            self.assertIn("sft-id",idx.values["id"])
            self.assertIn(321,idx.values["scenario_seed"])
            self.assertIn(202,idx.values["scenario_seed"])
            self.assertEqual(file_digest(db_path),old_hash)
            self.assertFalse(db_path.with_name(db_path.name+"-wal").exists())
            self.assertFalse(db_path.with_name(db_path.name+"-shm").exists())
            self.assertEqual(len(idx.files),3)
            with self.assertRaisesRegex(ValueError,"missing"):
                build_index(root,root/"new",["nonexistent"])

    def test_internal_duplicate_and_train_only(self):
        tasks=generate_tasks_v2(8,123,"train")
        dupe=copy.deepcopy(tasks)
        dupe[-1]["group_id"]=dupe[0]["group_id"]
        with self.assertRaisesRegex(ValueError,"internal pool duplicate in group_id"):
            validate_new(dupe,Index(),123)
        bad=copy.deepcopy(tasks)
        bad[-1]["split"]="test"
        with self.assertRaisesRegex(ValueError,"non-train"):
            validate_new(bad,Index(),123)


if __name__=="__main__":
    unittest.main()
