"""CPU-only fresh replay, manifest, source-balance and native-gate tests.

All model-labelled rows here are scripted *unit test fixtures* in TemporaryDirectory.
They are never exported as actual teacher data or used to train a model.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from agentic_factory.environment import generate_tasks
from agentic_factory.dataset_v2 import generate_tasks_v2
from agentic_factory.dataset_v3 import generate_tasks_v3
from agentic_factory.trajectory import reference_trajectory
from scripts import qwen_native_sft as sft
from scripts.repack_v3_parallel_references import pack_row, ELIGIBLE


def h(b):
    return hashlib.sha256(b).hexdigest()


def meta(task, teacher=False):
    data = {key: task[key] for key in ("id", "split", "group_id", "family")}
    data.update(source="local_open_weight_model" if teacher else sft.REFERENCE_SOURCE,
                verified=True)
    if teacher:
        data["model"] = {"model_id": "fixture-not-a-real-model", "model_revision": "fixture-v1",
                         "license": "Apache-2.0", "training_use_authorized": True}
    return data


def row(task, teacher=False):
    return {"messages": reference_trajectory(task), "tools": deepcopy(task["tools"]),
            "metadata": meta(task, teacher)}


def write_jsonl(path, items):
    raw = "".join(json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(",", ":"))+"\n" for x in items).encode()
    path.write_bytes(raw)
    return {"path": path.name, "rows": len(items), "bytes": len(raw), "sha256": h(raw)}


def bundle(folder, tasks, rows):
    folder.mkdir()
    train, private, manifest = (folder/"sft.jsonl", folder/"private.jsonl", folder/"manifest.json")
    m = {"files": [write_jsonl(train, rows), write_jsonl(private, tasks)]}
    manifest.write_text(json.dumps(m))
    return train, private, manifest


def private_pair(folder, tasks, singular=False):
    folder.mkdir()
    p, m = folder/"private.jsonl", folder/"manifest.json"
    entry = write_jsonl(p, tasks)
    if singular:
        n = entry.pop("rows")
        m.write_text(json.dumps({"rows": n, "file": entry}))
    else:
        m.write_text(json.dumps({"files": [entry]}))
    return p, m


class TestNativeGate(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.train = generate_tasks(24, 100, "train")
        self.v2 = generate_tasks_v2(24, 101, "train")
        self.dev = generate_tasks(12, 200, "dev")
        self.test = generate_tasks_v2(8, 300, "test")
        self.dev_pair = private_pair(self.root/"dev", self.dev)
        self.test_pair = private_pair(self.root/"test", self.test, singular=True)

    def tearDown(self):
        self.tmp.cleanup()

    def test_actual_v1_v2_replay_and_mixed_selection(self):
        ref = bundle(self.root/"v1", self.train, [row(t) for t in self.train])
        teacher = bundle(self.root/"v2", self.v2, [row(t, True) for t in self.v2])
        candidates, dev, report = sft.replay_gate([ref, teacher], [self.dev_pair], [self.test_pair])
        self.assertEqual(report["fresh_replayed_candidates"], 48)
        self.assertEqual(report["unique_by_source_class"], {"reference": 24, "teacher": 24})
        self.assertEqual(len(dev), 12)
        self.assertEqual(report["holdout_tasks_fingerprint_only"], 8)
        a, stats = sft.select_mixed(candidates, 20, .60, seed=99)
        b, _ = sft.select_mixed(candidates, 20, .60, seed=99)
        self.assertEqual([c.task["id"] for c, _ in a], [c.task["id"] for c, _ in b])
        self.assertEqual(stats["teacher_rows"], 12)
        self.assertEqual(stats["reference_rows"], 8)
        self.assertEqual(len({c.task["group_id"] for c, _ in a}), 20)
        self.assertGreaterEqual(len(stats["source_family"]), 12)

    def test_manifest_mismatch_and_row_count(self):
        ref = bundle(self.root/"ref", self.train[:1], [row(self.train[0])])
        ref[0].write_bytes(ref[0].read_bytes()+b" ")
        with self.assertRaisesRegex(sft.GateError, "hash/size mismatch"):
            sft.read_bound_jsonl(ref[0], ref[2])
        m = json.loads(ref[2].read_text())
        m["files"][0]["sha256"] = h(ref[0].read_bytes())
        m["files"][0]["bytes"] = ref[0].stat().st_size
        m["files"][0]["rows"] = 2
        ref[2].write_text(json.dumps(m))
        with self.assertRaisesRegex(sft.GateError, "row count"):
            sft.read_bound_jsonl(ref[0], ref[2])

    def test_verified_flag_alone_not_enough(self):
        task = self.v2[0]
        broken = row(task, True)
        broken["messages"][-1]["content"] = '{"fake":true}'
        ref = bundle(self.root/"bad", [task], [broken])
        with self.assertRaisesRegex(sft.GateError, "fresh replay rejected"):
            sft.replay_gate([ref], [self.dev_pair], [self.test_pair])

    def test_static_and_unauthorized_teacher_rejected(self):
        task = self.train[0]
        static = row(task)
        static["metadata"]["source"] = "public_teacher_static"
        with self.assertRaisesRegex(sft.GateError, "unsupported training source"):
            sft._validate_candidate(static, task, {}, "fixture")
        unauthorized = row(task, True)
        unauthorized["metadata"]["model"]["training_use_authorized"] = False
        with self.assertRaisesRegex(sft.GateError, "authorization"):
            sft._validate_candidate(unauthorized, task, {}, "fixture")
        wrong_hash = row(task, True)
        wrong_hash["metadata"]["collection"] = {"task_sha256": "0"*64}
        with self.assertRaisesRegex(sft.GateError, "task hash mismatch"):
            sft._validate_candidate(wrong_hash, task, {}, "fixture")

    def test_relabelled_dev_never_enters_train(self):
        t = deepcopy(self.dev[0])
        t["split"] = "train"
        bad = bundle(self.root/"relabel", [t], [row(t, True)])
        with self.assertRaisesRegex(sft.GateError, "train/holdout.*overlap"):
            sft.replay_gate([bad], [self.dev_pair], [self.test_pair])
        true_dev = self.dev[1]
        bad2 = bundle(self.root/"dev-in-train", [true_dev], [row(true_dev, True)])
        with self.assertRaisesRegex(sft.GateError, "unexpected private split"):
            sft.replay_gate([bad2], [self.dev_pair])

    def test_seed_and_prompt_leakage(self):
        t = deepcopy(self.train[0])
        t["provenance"]["seed"] = self.dev[0]["provenance"]["seed"]
        bad = bundle(self.root/"seed-leak", [t], [row(t)])
        with self.assertRaisesRegex(sft.GateError, "source_seed overlap"):
            sft.replay_gate([bad], [self.dev_pair])
        t2 = deepcopy(self.train[1])
        t2["prompt"] = self.dev[1]["prompt"]
        bad2 = bundle(self.root/"prompt-leak", [t2], [row(t2)])
        with self.assertRaisesRegex(sft.GateError, "prompt overlap"):
            sft.replay_gate([bad2], [self.dev_pair])

    def test_reserved_rl_train_pool_is_exclusion_only(self):
        reserved = private_pair(self.root/"rl-reserved", self.train[:1])
        # The RL pool is labelled train, but explicit --holdout must exclude it.
        bad = bundle(self.root/"rl-leak", self.train[:2], [row(t, True) for t in self.train[:2]])
        with self.assertRaisesRegex(sft.GateError, "train/holdout.*overlap"):
            sft.replay_gate([bad], [self.dev_pair], [reserved])

    def test_merged_collection_lineage_gate(self):
        task = self.v2[0]
        teacher = row(task, True)
        teacher["metadata"]["collection"] = {
            "task_sha256": sft._hash(task), "task_source": task["provenance"]["source"],
            "config_sha256": "a"*64, "backend_id": "fixture-backend",
        }
        lineage = {
            **teacher["metadata"]["model"], "source": "local_open_weight_model",
            "backend_id": "fixture-backend",
        }
        manifest = {"source": "mixed_verified_reference_and_authorized_open_model",
                    "sources": [{"kind": "teacher", "config_sha256": "a"*64, "model": lineage}]}
        self.assertEqual(sft._validate_candidate(teacher, task, manifest, "fixture").source_class, "teacher")
        manifest["sources"][0]["model"]["backend_id"] = "other-backend"
        with self.assertRaisesRegex(sft.GateError, "lineage differs"):
            sft._validate_candidate(teacher, task, manifest, "fixture")

    def test_exact_pair_and_dedup_prefers_teacher(self):
        ref = bundle(self.root/"ref-dup", self.train[:3], [row(t) for t in self.train[:3]])
        teacher = bundle(self.root/"teacher-dup", self.train[:1], [row(self.train[0], True)])
        candidates, _, report = sft.replay_gate([ref, teacher], [self.dev_pair])
        self.assertEqual(report["fresh_replayed_candidates"], 4)
        self.assertEqual(report["duplicate_task_ids_deduplicated"], 1)
        selected = {c.task["id"]: c.source_class for c in candidates}
        self.assertEqual(selected[self.train[0]["id"]], "teacher")
        unpaired = bundle(self.root/"unpaired", self.train[:2], [row(self.train[0])])
        with self.assertRaisesRegex(sft.GateError, "unpaired tasks"):
            sft.replay_gate([unpaired], [self.dev_pair])

    def test_overlength_fallback_without_repeats(self):
        refs = [sft.Candidate(row(t), t, "reference", "fixture") for t in self.train]
        teach = [sft.Candidate(row(t, True), t, "teacher", "fixture") for t in self.v2[:3]]
        bad_id = teach[0].task["id"]
        encoded, report = sft.select_mixed([*refs, *teach], 10, .6, 7,
            encoder=lambda r: None if r["metadata"]["id"] == bad_id else "encoded")
        self.assertEqual(report["teacher_rows"], 2)
        self.assertEqual(report["reference_rows"], 8)
        self.assertEqual(report["overlong_by_source"]["teacher"], 1)
        self.assertEqual(len({c.task["id"] for c,_ in encoded}), 10)
        with self.assertRaisesRegex(sft.GateError, "insufficient"):
            sft.select_mixed([*refs, *teach], 40, .6, 7)

    def _parallel_fixtures(self):
        # Exercise actual replay-passed independent-read reference rows. The
        # teacher-labelled candidates are scripted unit-test fixtures only.
        v3 = generate_tasks_v3(48, 9001, "train")
        refs = [sft.Candidate(pack_row(row(t), t) if t["family"] in ELIGIBLE else row(t),
                              t, "reference", "fixture") for t in v3]
        refs += [sft.Candidate(row(t), t, "reference", "fixture") for t in self.train]
        teach = [sft.Candidate(row(t, True), t, "teacher", "fixture") for t in self.v2]
        return refs, teach

    def test_parallel_quota_balanced_and_teacher_preserved(self):
        refs, teach = self._parallel_fixtures(); candidates = [*refs, *teach]
        original, _ = sft.select_mixed(candidates, 20, .60, 99)
        zero, _ = sft.select_mixed(candidates, 20, .60, 99, parallel_reference_quota=0)
        self.assertEqual([c.task["id"] for c,_ in original], [c.task["id"] for c,_ in zero])
        chosen, report = sft.select_mixed(candidates, 20, .60, 99, parallel_reference_quota=6)
        repeated, _ = sft.select_mixed(candidates, 20, .60, 99, parallel_reference_quota=6)
        self.assertEqual([c.task["id"] for c,_ in chosen], [c.task["id"] for c,_ in repeated])
        self.assertEqual([c.task["id"] for c,_ in original if c.source_class=="teacher"],
                         [c.task["id"] for c,_ in chosen if c.source_class=="teacher"])
        self.assertEqual(report["teacher_rows"], 12)
        self.assertEqual(report["reference_rows"], 8)
        self.assertEqual(report["parallel_reference_rows_reserved"], 6)
        self.assertEqual(report["parallel_reference_quota_shortfall"], 0)
        self.assertEqual(len({c.task["id"] for c,_ in chosen}),20)
        # The first six candidates in the separate deterministic reservation
        # pool have exactly two members per independent-read family, with
        # distinct branches. They survive the subsequent reference fill.
        reserved = sft._balanced_order((c for c in refs if sft._parallel_call_widths(c.row)),130)[:6]
        from collections import Counter
        self.assertEqual(Counter(c.family for c in reserved), {f:2 for f in ELIGIBLE})
        self.assertEqual(len({(c.family,c.branch) for c in reserved}), 6)
        self.assertTrue({c.task["id"] for c in reserved} <= {c.task["id"] for c,_ in chosen})
        actual_widths = [w for c,_ in chosen for w in sft._parallel_call_widths(c.row)]
        self.assertEqual(report["parallel_action_turns_selected"], len(actual_widths))
        self.assertEqual(report["parallel_call_widths"], dict(Counter(actual_widths)))

    def test_parallel_quota_capped_by_reference_capacity(self):
        refs, teach = self._parallel_fixtures()
        selected, report = sft.select_mixed([*refs, *teach], 20, .90, 99, parallel_reference_quota=6)
        self.assertEqual(report["teacher_rows"],18)
        self.assertEqual(report["parallel_reference_reservation_target"],2)
        self.assertEqual(report["parallel_reference_rows_selected"],2)
        self.assertEqual(report["parallel_reference_quota_shortfall"],4)

    def test_parallel_quota_shortfall_and_overlength_without_retry(self):
        refs, teach = self._parallel_fixtures()
        from collections import Counter
        parallel = {c.task["id"] for c in refs if sft._parallel_call_widths(c.row)}
        eligible = sorted(parallel)[:2]
        seen = Counter()
        def encode(r):
            tid = r["metadata"]["id"]
            seen[tid] += 1
            return None if tid in parallel and tid not in eligible else "encoded"
        # Teacher pool is intentionally insufficient; reference fill must
        # meet the original fallback behavior without retrying overlength rows.
        chosen, report = sft.select_mixed([*refs, *teach[:3]], 20, .60, 99,
                                         encoder=encode, parallel_reference_quota=6)
        self.assertEqual(report["teacher_rows"], 3)
        self.assertEqual(report["reference_rows"],17)
        self.assertEqual(report["parallel_reference_rows_reserved"],2)
        self.assertEqual(report["parallel_reference_quota_shortfall"],4)
        self.assertEqual(report["parallel_rows_selected"],2)
        self.assertEqual(report["overlong_by_source"]["reference"],len(parallel)-2)
        self.assertTrue(all(n==1 for n in seen.values()))
        self.assertEqual(len({c.task["id"] for c,_ in chosen}),20)

    def test_parallel_quota_invalid_and_duplicate_input(self):
        refs, teach = self._parallel_fixtures()
        for quota in (-1, 21, True):
            with self.assertRaisesRegex(sft.GateError,"parallel reference quota"):
                sft.select_mixed([*refs,*teach],20,.6,99,parallel_reference_quota=quota)
        with self.assertRaisesRegex(sft.GateError,"unique"):
            sft.select_mixed([*refs,*teach,refs[0]],20,.6,99,parallel_reference_quota=6)

    def test_teacher_parallel_does_not_satisfy_reference_reservation(self):
        refs = [sft.Candidate(row(t),t,"reference","fixture") for t in self.train]
        teach = []
        for task in generate_tasks_v3(24,9002,"train"):
            if task["family"] not in ELIGIBLE:
                continue
            # Scripted test fixture only, never written to real corpus.
            packed = pack_row(row(task),task);packed["metadata"] = meta(task,True)
            teach.append(sft.Candidate(packed,task,"teacher","fixture"))
        _, report=sft.select_mixed([*refs,*teach],20,.5,99,parallel_reference_quota=6)
        self.assertEqual(report["teacher_rows"],10)
        self.assertEqual(report["parallel_reference_rows_reserved"],0)
        self.assertEqual(report["parallel_reference_quota_shortfall"],6)
        self.assertEqual(report["parallel_rows_by_source"],{"teacher":10})


class TestNativeCheckpoint(unittest.TestCase):
    def create_fixture(self, folder):
        files = {
            "config.json": json.dumps({"model_type": "qwen3_5", "text_config": {"dtype": "bfloat16"}}).encode(),
            "tokenizer.json": b"{}",
            "tokenizer_config.json": b"{}",
            "chat_template.jinja": b"fixture template",
            "generation_config.json": b"{}",
            "model.safetensors.index.json": json.dumps({"weight_map": {"model.weight": "model-00001-of-00001.safetensors"}}).encode(),
        }
        header = json.dumps({"model.weight": {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]}}).encode()
        files["model-00001-of-00001.safetensors"] = len(header).to_bytes(8, "little") + header + b"\0\0"
        verified = []
        for name, content in files.items():
            (folder/name).write_bytes(content)
            verified.append({"name": name, "size": len(content), "sha256": h(content),
                             "publisher_sha256": h(content) if name.endswith(".safetensors") else None})
        m = {"status":"complete", "repo":sft.MODEL_REPO, "revision":sft.MODEL_REVISION,
             "license":"Apache-2.0", "bytes":sum(len(b) for b in files.values()),
             "verified_files":verified, "safetensors_tensor_dtypes":{"BF16":1},
             "tensor_count":1, "quantization_config":None}
        (folder/"verified-checkpoint.json").write_text(json.dumps(m))
        return m

    def test_native_manifest_checksum(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            self.create_fixture(folder)
            report = sft.validate_native_checkpoint(folder)
            self.assertEqual(report["verified_weight_shards"], 1)
            # Fixture is only a test of file/header integrity, never loaded.
            (folder/"tokenizer.json").write_bytes(b"[]")
            with self.assertRaisesRegex(sft.GateError, "checksum mismatch"):
                sft.validate_native_checkpoint(folder)

    def test_dtypes_and_native_source(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            m = self.create_fixture(folder)
            m["safetensors_tensor_dtypes"] = {"BF16": 2}
            m["tensor_count"] = 2
            (folder/"verified-checkpoint.json").write_text(json.dumps(m))
            with self.assertRaisesRegex(sft.GateError, "header dtypes/keys"):
                sft.validate_native_checkpoint(folder)
            m["quantization_config"] = {"quant_method":"awq"}
            (folder/"verified-checkpoint.json").write_text(json.dumps(m))
            with self.assertRaisesRegex(sft.GateError, "not the intended"):
                sft.validate_native_checkpoint(folder)

    def test_cancel_hashing_cooperatively(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            self.create_fixture(folder)
            with self.assertRaisesRegex(RuntimeError, "cooperative deadline"):
                sft.validate_native_checkpoint(folder, cancelled=lambda: True)


class TestNativeMasksAndDeadline(unittest.TestCase):
    def test_assistant_eos_and_label_checks(self):
        ids = [100, 50, 248046, 200, 60, 248046]
        enc = sft.EncodedSFT(ids, [-100, 50, 248046, -100, 60, 248046], 4, 2, 0)
        sft.validate_assistant_mask(enc, [248046, 248044], 2)
        bad_eos = sft.EncodedSFT(ids, [-100, 50, -100, -100, 60, 248046], 3, 2, 0)
        with self.assertRaisesRegex(sft.GateError, "exactly one im_end"):
            sft.validate_assistant_mask(bad_eos, [248046, 248044], 2)
        bad_label = sft.EncodedSFT(ids, [-100, 51, 248046, -100, 60, 248046], 4, 2, 0)
        with self.assertRaisesRegex(sft.GateError, "identity/count"):
            sft.validate_assistant_mask(bad_label, [248046, 248044], 2)
        with self.assertRaisesRegex(sft.GateError, "turn count"):
            sft.validate_assistant_mask(enc, [248046, 248044], 1)

    def test_reserved_training_window_shares_stop(self):
        deadline = sft.Deadline(120, None)
        window = sft.TrainingWindow(deadline, 30)
        self.assertGreater(window.remaining(), 89)
        self.assertLessEqual(window.remaining(), 90)
        self.assertGreater(deadline.remaining(), 119)
        deadline.stop()
        self.assertTrue(window.requested_stop)
        self.assertEqual(window.remaining(), 0.0)

    def _fake_training(self, folder, *, fail_call=None, stop_backward=None):
        """Fake optimizer/model protocol only; no torch import or GPU."""
        class Scalar:
            def __init__(self, value=1.0, hook=None):
                self.value,self.hook=value,hook
            def item(self): return self.value
            def detach(self): return self
            def abs(self): return self
            def max(self): return self
            def __mul__(self, scale): return Scalar(self.value*scale, self.hook)
            def backward(self):
                if self.hook: self.hook()

        class Optim:
            def __init__(self, *a, **kw): self.steps=0
            def zero_grad(self, **kw): pass
            def step(self): self.steps+=1

        class Model:
            def __init__(self):
                self.calls=0;self.config=SimpleNamespace(use_cache=False)
            def get_input_embeddings(self):
                return SimpleNamespace(weight=SimpleNamespace(device="fixture"))
            def __call__(self, **kwargs):
                self.calls+=1
                if self.calls == fail_call: raise RuntimeError("fixture training failure")
                return SimpleNamespace(loss=Scalar(.1,stop_backward))
            def named_parameters(self):
                return [("fixture.lora_B",SimpleNamespace(
                    requires_grad=True,detach=lambda:Scalar(1)))]
            def gradient_checkpointing_disable(self): pass
            def eval(self): pass
            def save_pretrained(self,path,**kw):
                path.mkdir()
                (path/"adapter_model.safetensors").write_bytes(b"fixture adapter")
                (path/"adapter_config.json").write_text("{}")

        torch = SimpleNamespace(
            optim=SimpleNamespace(AdamW=Optim),
            nn=SimpleNamespace(utils=SimpleNamespace(clip_grad_norm_=lambda *a,**kw:Scalar(1))),
            tensor=lambda value,**kw:value, long="long", ones_like=lambda ids:ids,
            isfinite=lambda x:Scalar(True),
            cuda=SimpleNamespace(empty_cache=lambda:None,device_count=lambda:0))
        args=SimpleNamespace(learning_rate=5e-5,grad_accum=1,checkpoint_every=2,
                             max_steps=3,reserve_save_seconds=.01,output_dir=folder)
        tasks=generate_tasks(3,919,"train")
        enc=sft.EncodedSFT([1,2,248046],[-100,2,248046],2,1,0)
        examples=[(sft.Candidate(row(task),task,"reference","fixture"),enc)
                  for task in tasks]
        return Model(), torch, args, examples

    def test_error_preserves_first_atomic_adapter_and_progress(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            journal=sft.Journal(root)
            model,torch,args,examples=self._fake_training(root,fail_call=2)
            with self.assertRaisesRegex(RuntimeError,"fixture training failure"):
                sft.train_native(model,[],torch,examples,args,sft.Deadline(30,None),
                                 journal,base={"repo":"fixture"},data={"rows":3})
            progress=json.loads((root/"sft-progress.json").read_text())
            self.assertEqual(progress["status"],"error")
            self.assertEqual(progress["optimizer_steps_committed"],1)
            adapter=Path(progress["latest_complete_adapter"]["path"])
            self.assertTrue((adapter/"adapter-manifest.json").is_file())
            self.assertEqual(sft.sha256_file(adapter/"adapter-manifest.json"),
                             progress["latest_complete_adapter"]["manifest_sha256"])
            self.assertFalse((root/"adapter-step-00001.tmp").exists())

    def test_signal_during_backward_does_not_commit_new_update(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            journal=sft.Journal(root)
            deadline=sft.Deadline(30,None)
            model,torch,args,examples=self._fake_training(root,stop_backward=deadline.stop)
            out=sft.train_native(model,[],torch,examples,args,deadline,journal,
                                 base={"repo":"fixture"},data={"rows":3})
            self.assertEqual(out["optimizer_steps_completed"],0)
            self.assertEqual(out["discarded_partial_microsteps"],1)
            self.assertFalse((root/"adapter-step-00001").exists())


if __name__ == "__main__":
    unittest.main()
