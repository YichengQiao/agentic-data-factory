"""CPU-only math, scheduler, and native clipped GRPO behavior tests.
Torch-dependent tests use a tiny causal token table, not model downloads/GPU.
"""
from contextlib import contextmanager
from copy import deepcopy
import importlib.util
import hashlib
import json
import math
from pathlib import Path
import signal
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from agentic_factory.environment import generate_tasks
from agentic_factory.dataset_v2 import generate_tasks_v2
from agentic_factory.grpo import SampledTurn
from agentic_factory.grpo_native import (BehaviorTurn,BehaviorEpisode,DifficultyScheduler,
    validate_train_pool,behavior_logprobs_from_scores,clipped_token_terms,sampled_token_logprobs,update_group)
from scripts.qwen_native_grpo import (parse_args,validate_native_manifest,validate_adapter_manifest,
    isolated_generation_config,_active_adapter,_consumed_task_ids,main,MODEL_REPO,MODEL_REVISION)


class NativeBoundaryTests(unittest.TestCase):
    def test_behavior_logprob_cardinality_and_finite(self):
        sample=SampledTurn((1,2),(3,4))
        self.assertEqual(BehaviorTurn(sample,(-1.,-2.)).old_logprobs,(-1.,-2.))
        for old in ((-.1,),(-.1,float("nan")),(-.1,float("inf")),(-.1,.1),(-.1,True)):
            with self.subTest(old=old):
                with self.assertRaises(ValueError):BehaviorTurn(sample,old)

    def test_train_pool_split_isolation(self):
        tasks=generate_tasks(12,seed=109,split="train")+generate_tasks_v2(8,seed=112,split="train")
        validate_train_pool(tasks)
        for invalid in (generate_tasks(1,seed=1,split="test"),generate_tasks_v2(1,seed=1,split="dev"),[tasks[0],deepcopy(tasks[0])]):
            with self.assertRaises(ValueError):validate_train_pool(invalid)

    def test_curriculum_deterministic_priority_and_no_repeats(self):
        tasks=generate_tasks(240,seed=871,split="train")
        def select(pool):
            scheduler=DifficultyScheduler(pool,seed=42,priority_families=["energy_compare"],priority_weight=6.,adaptive=True)
            rows=[]
            for _ in range(60):
                task,selection=scheduler.next();rows.append((task["id"],task["family"]))
                scheduler.observe(task["family"],[0.,1.,0.,1.] if task["family"]=="energy_compare" else [1.,1.,1.,1.])
            return rows,scheduler.summary()
        rows,summary=select(tasks)
        self.assertEqual((rows,summary),select(list(reversed(tasks))))
        self.assertEqual(len({r[0] for r in rows}),60)
        self.assertGreater(summary["energy_compare"]["complete_groups"],summary["no_tool"]["complete_groups"])
        self.assertEqual(summary["energy_compare"]["nonzero_spread_groups"],summary["energy_compare"]["complete_groups"])
        self.assertEqual(summary["no_tool"]["nonzero_spread_groups"],0)

    def test_scheduler_observe_changes_weight_based_on_train_spread(self):
        scheduler=DifficultyScheduler(generate_tasks(24,1,"train"),seed=1,adaptive=True)
        family="energy_compare";original=scheduler._weight(family)
        scheduler.observe(family,[0.,1.]);self.assertGreater(scheduler._weight(family),original)
        for _ in range(10):scheduler.observe(family,[1.,1.])
        self.assertLess(scheduler._weight(family),original)

    def test_identical_rewards_skip_without_torch(self):
        turn=BehaviorTurn(SampledTurn((0,),(1,)),(-1.,))
        episodes=[BehaviorEpisode({"task_id":"t","reward":1.},(turn,)) for _ in range(4)]
        result=update_group(object(),object(),episodes,device="cpu")
        self.assertEqual(result["reason"],"identical_rewards")
        self.assertEqual(result["optimizer_steps"],0)

    def test_different_tasks_or_missing_ref_rejected(self):
        turn=BehaviorTurn(SampledTurn((0,),(1,)),(-1.,))
        high=BehaviorEpisode({"task_id":"t","reward":1.},(turn,))
        low=BehaviorEpisode({"task_id":"other","reward":0.},(turn,))
        with self.assertRaises(ValueError):update_group(object(),object(),[high,low],device="cpu")
        with self.assertRaises(ValueError):update_group(object(),object(),[high,high],device="cpu",beta=.01)

    def test_cli_native_reference_free_defaults(self):
        args=parse_args(["--model-dir","/tmp/model","--adapter-dir","/tmp/adapter","--output-dir","/tmp/out","--rl-jsonl","/tmp/train.jsonl"])
        self.assertFalse(args.decompress_quantized)
        self.assertEqual(args.beta,0.)
        self.assertEqual(args.optimization_epochs,2)
        self.assertEqual(args.group_size,4)
        self.assertEqual(args.max_groups,32)
        self.assertEqual(args.save_every,1)
        self.assertFalse(args.rollout_no_cache)

    def test_generation_defaults_isolated_on_wrapper_and_base_and_restored(self):
        prior=SimpleNamespace(min_p=.2,suppress_tokens=[4])
        base=SimpleNamespace(generation_config=prior)
        class Wrapper:
            def get_base_model(self):return base
            def __getattr__(self,name):return getattr(base,name)
        wrapper=Wrapper();fresh=SimpleNamespace(min_p=None,suppress_tokens=None,top_k=0)
        with self.assertRaisesRegex(RuntimeError,"fixture"):
            with isolated_generation_config(wrapper,fresh):
                self.assertIsNone(wrapper.generation_config.min_p)
                self.assertIsNone(base.generation_config.suppress_tokens)
                self.assertEqual(base.generation_config.top_k,0)
                raise RuntimeError("fixture")
        self.assertIs(base.generation_config,prior)
        self.assertNotIn("generation_config",vars(wrapper))
        own=SimpleNamespace(min_p=.8);wrapper.generation_config=own
        with isolated_generation_config(wrapper,fresh):self.assertIsNone(wrapper.generation_config.min_p)
        self.assertIs(wrapper.generation_config,own);self.assertIs(base.generation_config,prior)

    def test_peft_status_rejects_irregular_or_merged_layers(self):
        state=SimpleNamespace(enabled=True,active_adapters=["default"],merged_adapters=[])
        model=SimpleNamespace(active_adapter="default",get_model_status=lambda:state)
        _active_adapter(model,"default")
        state.active_adapters="irregular"
        with self.assertRaisesRegex(RuntimeError,"irregular"):_active_adapter(model,"default")
        state.active_adapters=["default"];state.merged_adapters=["default"]
        with self.assertRaisesRegex(RuntimeError,"merged"):_active_adapter(model,"default")

    def test_consumed_checkpoint_ids_include_confirmed_not_failed_groups(self):
        source={"consumed_train_task_ids":["prior"]}
        groups=[{"task_id":"updated","optimizer_steps":2,"reason":None},
                {"task_id":"equal","optimizer_steps":0,"reason":"identical_rewards"},
                {"task_id":"zero","optimizer_steps":0,"reason":"zero_gradient"},
                {"task_id":"partial","optimizer_steps":0,"reason":"deadline_before_complete_group_update"},
                {"task_id":"mismatch","optimizer_steps":0,"reason":"behavior_logprob_max_mismatch"}]
        self.assertEqual(_consumed_task_ids(source,groups),["equal","prior","updated","zero"])


class ManifestTests(unittest.TestCase):
    """Tiny fake manifest fixtures exercise CPU-only native lineage checks."""
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.base=Path(self.tmp.name);model=self.base/"model";model.mkdir();self.model=model
        self._write(model/"config.json",{"model_type":"qwen3_5","text_config":{"dtype":"bfloat16"}})
        self._write(model/"tokenizer.json",{"fixture":True});self._write(model/"tokenizer_config.json",{})
        self._write(model/"generation_config.json",{});(model/"chat_template.jinja").write_text("fixture")
        shard="model-00001-of-00001.safetensors";self.shard=shard
        self._write(model/"model.safetensors.index.json",{"weight_map":{"w":shard}})
        hdr=json.dumps({"w":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}).encode()
        (model/shard).write_bytes(len(hdr).to_bytes(8,"little")+hdr+b"\0\0")
        entries=[]
        for f in sorted(model.iterdir()):
            entry={"name":f.name,"size":f.stat().st_size,"sha256":self._sha(f)}
            if f.name==shard:entry["publisher_sha256"]=entry["sha256"]
            entries.append(entry)
        self.manifest={"status":"complete","repo":MODEL_REPO,"revision":MODEL_REVISION,"license":"Apache-2.0",
                       "quantization_config":None,"verified_files":entries,"bytes":sum(e["size"] for e in entries),
                       "safetensors_tensor_dtypes":{"BF16":1},"tensor_count":1}
        self._write(model/"verified-checkpoint.json",self.manifest)

    @staticmethod
    def _write(path,value):path.write_text(json.dumps(value),encoding="utf-8")
    @staticmethod
    def _sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

    def _adapter(self,base):
        adapter=self.base/"adapter";adapter.mkdir()
        (adapter/"adapter_model.safetensors").write_bytes(b"fake adapter")
        self._write(adapter/"adapter_config.json",{"fixture":True})
        self.selected=self.base/"selected.jsonl";self.selected.write_text("{}\n")
        data={"path":str(self.selected),"sha256":self._sha(self.selected),"rows":1}
        files=[{"name":f.name,"bytes":f.stat().st_size,"sha256":self._sha(f)} for f in sorted(adapter.iterdir())]
        self.adapter_manifest={"base_model":base,"adapter_only":True,"optimizer_steps_completed":3,
                               "training_data":data,"files":files}
        self._write(adapter/"adapter-manifest.json",self.adapter_manifest)
        return adapter

    def test_verified_manifest_and_exact_adapter_binding(self):
        base=validate_native_manifest(self.model)
        self.assertEqual(base["safetensors_tensor_dtypes"],{"BF16":1})
        self.assertEqual(base["manifest_sha256"],self._sha(self.model/"verified-checkpoint.json"))
        adapter=self._adapter(base);info=validate_adapter_manifest(adapter,base)
        self.assertEqual(info["initial_sft_training_data"]["sha256"],self._sha(self.selected))
        self.assertEqual(info["initial_sft_adapter_sha256"],info["adapter_sha256"])
        self.assertEqual(info["initial_sft_adapter_manifest_sha256"],info["manifest_sha256"])
        self.assertFalse(info["previous_native_rl"])
        self.adapter_manifest["base_model"]={**base,"manifest_sha256":"0"*64}
        self._write(adapter/"adapter-manifest.json",self.adapter_manifest)
        with self.assertRaisesRegex(ValueError,"manifest mismatch"):validate_adapter_manifest(adapter,base)

    def test_quantized_or_wrong_repo_manifest_refused(self):
        for updates in ({"quantization_config":{"quant_method":"awq"}},{"repo":"other/model"},{"status":"partial"},{"revision":"0"*40}):
            with self.subTest(updates=updates):
                self._write(self.model/"verified-checkpoint.json",dict(self.manifest,**updates))
                with self.assertRaises(ValueError):validate_native_manifest(self.model)

    def test_actual_header_dtype_and_small_file_hash_checked(self):
        file=self.model/self.shard
        old=file.read_bytes();file.write_bytes(old.replace(b"BF16",b"F016"))
        with self.assertRaisesRegex(ValueError,"header dtypes"):validate_native_manifest(self.model)
        file.write_bytes(old)
        (self.model/"tokenizer.json").write_text("{"+" "*(len((self.model/"tokenizer.json").read_text())-1))
        with self.assertRaisesRegex(ValueError,"checksum"):validate_native_manifest(self.model)

    def test_adapter_file_tamper_rejected(self):
        base=validate_native_manifest(self.model);adapter=self._adapter(base)
        (adapter/"adapter_model.safetensors").write_bytes(b"FAKE ADAPTER")
        with self.assertRaisesRegex(ValueError,"size/hash"):validate_adapter_manifest(adapter,base)

    def test_audit_only_native_manifest_and_sft_exclusion(self):
        base=validate_native_manifest(self.model);adapter=self._adapter(base)
        sft_task=generate_tasks(1,seed=1131,split="train")[0]
        sft={"messages":[{"role":"user","content":sft_task["prompt"]}],"tools":sft_task["tools"],
             "metadata":{"id":sft_task["id"],"group_id":sft_task["group_id"],"family":sft_task["family"],"split":"train"}}
        self.selected.write_text(json.dumps(sft)+"\n",encoding="utf-8")
        self.adapter_manifest["training_data"]["sha256"]=self._sha(self.selected)
        self._write(adapter/"adapter-manifest.json",self.adapter_manifest)
        train=self.base/"rl.jsonl";tasks=generate_tasks_v2(8,seed=1132,split="train")
        train.write_text("".join(json.dumps(task)+"\n" for task in tasks),encoding="utf-8")
        out=self.base/"audit"
        opts=["--model-dir",str(self.model),"--adapter-dir",str(adapter),"--rl-jsonl",str(train),"--output-dir",str(out),"--audit-only"]
        original={s:signal.getsignal(s) for s in (signal.SIGINT,signal.SIGTERM)}
        try:
            self.assertEqual(main(opts),0)
            report=json.loads((out/"metrics.json").read_text())
            self.assertEqual(report["status"],"audit_only_passed")
            self.assertEqual(report["sft_selected_data_excluded"]["sha256"],self._sha(self.selected))
            self.assertEqual(report["task_count"],8)
            train.write_text(json.dumps(sft_task)+"\n",encoding="utf-8")
            opts[opts.index("--output-dir")+1]=str(self.base/"bad-audit")
            with self.assertRaisesRegex(ValueError,"overlaps excluded"):
                main(opts)
        finally:
            for s,handler in original.items():signal.signal(s,handler)


@unittest.skipUnless(importlib.util.find_spec("torch") is not None,"PyTorch unavailable")
class NativeTorchTests(unittest.TestCase):
    @staticmethod
    def _model(vocab=3):
        import torch
        class TinyPolicy(torch.nn.Module):
            def __init__(self):
                super().__init__();self.table=torch.nn.Parameter(torch.zeros(vocab,vocab))
                self.register_buffer("ref_table",torch.zeros(vocab,vocab));self.ref_active=False
            def forward(self,input_ids,attention_mask,use_cache,logits_to_keep=0):
                logits=(self.ref_table if self.ref_active else self.table)[input_ids]
                if logits_to_keep:logits=logits[:,-logits_to_keep:,:]
                return SimpleNamespace(logits=logits)
        return TinyPolicy()

    @staticmethod
    def _group(old=-math.log(3)):
        high=BehaviorEpisode({"task_id":"t","reward":1.},(BehaviorTurn(SampledTurn((0,),(1,)),(old,)),))
        low=BehaviorEpisode({"task_id":"t","reward":0.},(BehaviorTurn(SampledTurn((0,),(2,)),(old,)),))
        return [high,low]

    def test_actual_generation_scores_logprob(self):
        import torch
        scores=[torch.tensor([[0.,1.,2.]]),torch.tensor([[3.,-1.,.5]])]
        got=behavior_logprobs_from_scores(scores,(2,0))
        want=tuple(float(torch.log_softmax(s[0],dim=0)[i]) for s,i in zip(scores,(2,0)))
        for a,b in zip(got,want):self.assertAlmostEqual(a,b,places=6)
        with self.assertRaises(ValueError):behavior_logprobs_from_scores(scores,(2,))

    def test_clipping_gradient_correct_both_advantage_signs(self):
        import torch
        old=torch.tensor([-2.,-2.])
        new=(old+torch.log(torch.tensor([1.5,.5]))).detach().requires_grad_(True)
        pos=clipped_token_terms(new,old,1.,epsilon=.2)
        pos["loss"].sum().backward()
        self.assertEqual(float(new.grad[0]),0.)  # positive objective capped above 1.2
        self.assertLess(float(new.grad[1]),0.)  # not clipped in improving direction
        self.assertTrue(bool(pos["objective_clipped"][0]))
        new2=(old+torch.log(torch.tensor([1.5,.5]))).detach().requires_grad_(True)
        neg=clipped_token_terms(new2,old,-1.,epsilon=.2)
        neg["loss"].sum().backward()
        self.assertGreater(float(new2.grad[0]),0.)
        self.assertEqual(float(new2.grad[1]),0.) # negative objective capped below .8
        self.assertTrue(bool(neg["objective_clipped"][1]))
        self.assertTrue(bool(neg["ratio_outside"].all()))

    def test_reference_kl_detached_and_nonnegative(self):
        import torch
        old=torch.tensor([-1.,-2.]);new=torch.tensor([-1.2,-1.7],requires_grad=True)
        ref=torch.tensor([-1.,-2.],requires_grad=True)
        terms=clipped_token_terms(new,old,0.,beta=.1,reference_logprobs=ref)
        self.assertTrue(bool((terms["reference_kl"]>=0.).all()))
        self.assertGreater(float(terms["reference_kl"].sum()),0.)
        terms["loss"].sum().backward();self.assertIsNone(ref.grad)
        self.assertLess(float(new.grad[0]),0.)
        self.assertGreater(float(new.grad[1]),0.)
        with self.assertRaises(ValueError):clipped_token_terms(new,old,0.,beta=.1)

    def test_sampled_assistant_mask_vector(self):
        import torch
        model=self._model(vocab=6)
        with torch.no_grad():model.table.copy_(torch.arange(36).reshape(6,6)/10.)
        sample=SampledTurn((0,1,2),(3,4))
        got=sampled_token_logprobs(model,sample,device="cpu")
        want=torch.stack([torch.log_softmax(model.table[2],dim=0)[3],torch.log_softmax(model.table[3],dim=0)[4]])
        self.assertTrue(torch.allclose(got,want));got.sum().backward()
        self.assertEqual(float(model.table.grad[0].abs().sum()),0.)
        self.assertEqual(float(model.table.grad[1].abs().sum()),0.)
        self.assertEqual(float(model.table.grad[4].abs().sum()),0.)

    def test_two_real_epoch_updates_use_same_old_probabilities(self):
        import torch
        model=self._model();optimizer=torch.optim.SGD(model.parameters(),lr=.1)
        group=self._group();calls=[]
        info=update_group(model,optimizer,group,device="cpu",epochs=2,checkpoint_scoring=False,after_update=lambda row:calls.append(row))
        self.assertEqual(info["optimizer_steps"],2,info)
        self.assertEqual(len(calls),2)
        self.assertAlmostEqual(info["epochs"][0]["mean_abs_logratio"],0.,places=6)
        self.assertGreater(info["epochs"][1]["mean_abs_logratio"],0.)
        self.assertGreater(float(model.table[0,1].detach()),0.)
        self.assertLess(float(model.table[0,2].detach()),0.)
        self.assertEqual(group[0].turns[0].old_logprobs,(-math.log(3),))

    def test_second_epoch_clipping_can_zero_gradient(self):
        import torch
        model=self._model();optimizer=torch.optim.SGD(model.parameters(),lr=1.)
        info=update_group(model,optimizer,self._group(),device="cpu",epochs=2,checkpoint_scoring=False)
        self.assertEqual(info["optimizer_steps"],1,info)
        self.assertEqual(info["epochs"][1]["reason"],"zero_gradient")
        self.assertEqual(info["epochs"][1]["objective_clip_fraction"],1.)

    def test_behavior_mismatch_refuses_first_step(self):
        import torch
        model=self._model();optimizer=torch.optim.SGD(model.parameters(),lr=.1)
        info=update_group(model,optimizer,self._group(old=-2.),device="cpu",checkpoint_scoring=False)
        self.assertEqual(info["reason"],"behavior_logprob_max_mismatch")
        self.assertEqual(info["optimizer_steps"],0)
        self.assertEqual(float(model.table.detach().abs().sum()),0.)
        self.assertIsNone(model.table.grad)

    def test_frozen_reference_context_scored_once_and_restored(self):
        import torch
        model=self._model();optimizer=torch.optim.SGD(model.parameters(),lr=.1)
        with torch.no_grad():model.ref_table[0,2]=.5
        enter=[]
        @contextmanager
        def reference():
            enter.append(True);model.ref_active=True
            try:yield
            finally:model.ref_active=False
        info=update_group(model,optimizer,self._group(),device="cpu",epochs=2,beta=.1,
                          reference_context=reference,checkpoint_scoring=False)
        self.assertEqual(info["optimizer_steps"],2,info)
        self.assertEqual(len(enter),1);self.assertFalse(model.ref_active)
        self.assertGreater(info["epochs"][0]["sampled_reference_kl"],0.)
        self.assertEqual(float(model.ref_table[0,2]),.5)

    def test_scoring_oom_after_first_epoch_preserves_confirmed_step(self):
        import torch
        model=self._model();optimizer=torch.optim.SGD(model.parameters(),lr=.1)
        count=0
        def score(*args,**kwargs):
            nonlocal count
            count+=1
            if count==3:raise torch.cuda.OutOfMemoryError("fixture")
            return sampled_token_logprobs(*args,**kwargs)
        with patch("agentic_factory.grpo_native.sampled_token_logprobs",side_effect=score):
            info=update_group(model,optimizer,self._group(),device="cpu",epochs=2,checkpoint_scoring=False)
        self.assertEqual(info["optimizer_steps"],1)
        self.assertEqual(info["reason"],"scoring_oom_before_step")
        self.assertIsNone(model.table.grad)

    def test_optimizer_step_oom_marked_uncertain_not_confirmed(self):
        import torch
        model=self._model();optimizer=torch.optim.SGD(model.parameters(),lr=.1)
        with patch.object(optimizer,"step",side_effect=torch.cuda.OutOfMemoryError("fixture")):
            info=update_group(model,optimizer,self._group(),device="cpu",epochs=1,checkpoint_scoring=False)
        self.assertEqual(info["optimizer_steps"],0)
        self.assertEqual(info["reason"],"optimizer_step_oom_unconfirmed")
        self.assertIsNone(model.table.grad)


if __name__=="__main__":unittest.main()
