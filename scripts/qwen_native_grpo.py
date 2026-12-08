#!/usr/bin/env python3
"""Native BF16 Qwen local clipped-GRPO pilot on synthetic enterprise tasks.

No quantized/decompressed checkpoint, external inference API, production tool,
private evaluator prompt, or hidden reasoning is used. Start from an existing
local SFT LoRA adapter. Actual sampled assistant token scores supply frozen
old-policy logprobs; one or more clipped optimization epochs reuse each group.
Optional beta>0 uses an explicitly frozen reference LoRA adapter on the same
base model. Default beta=0 is reference-free clipped GRPO. This remains a
single-process model-parallel pilot, not a complete distributed RL framework.

Checkpoints contain the policy adapter only; a new run can start from one, but
optimizer/RNG/curriculum are not resumed bit-for-bit. Use an external process
hard timeout in addition to this script's cooperative deadline.
"""
from __future__ import annotations
import argparse
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import random
import re
import signal
import sys
import time
from typing import Any, Mapping

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from agentic_factory.factory import read_jsonl
from agentic_factory.grpo import SampledTurn, guard_zero_stochastic_training
from agentic_factory.grpo_native import (VERSION, DEFAULT_PRIORITY, BehaviorTurn, BehaviorEpisode,
    DifficultyScheduler, behavior_logprobs_from_scores, validate_train_pool, update_group)
from agentic_factory.grpo_batch import BatchRequest, BatchAnswer, run_group_batches
from agentic_factory.parallel_reward import (VERSION as PARALLEL_REWARD_VERSION, MAX_WEIGHT as MAX_PARALLEL_REWARD_WEIGHT,
    parallel_training_reward, validate_parallel_weight)
from agentic_factory.model_runner import run_task
from agentic_factory.teacher_collection import read_exclusions,deterministic_queue
from agentic_factory.trajectory import TrajectoryError
try:
    from .qwen_pilot import (Deadline, Journal, QwenResponder, render, parse_qwen_response,
                             load_model, gpu_memory, sha256_file)
except ImportError:
    from qwen_pilot import (Deadline, Journal, QwenResponder, render, parse_qwen_response,
                           load_model, gpu_memory, sha256_file)

POLICY = "default"
REFERENCE = "grpo_reference"
MODEL_REPO = "Qwen/Qwen3.6-27B"
MODEL_REVISION = "1cda14dd71a3f47115850eb790f416f165da1cb5"
_SHA256 = re.compile(r"[0-9a-f]{64}")
_SHA1 = re.compile(r"[0-9a-f]{40}")


def _object(path: Path) -> dict:
    value=json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value,dict):raise ValueError(f"expected JSON object: {path.name}")
    return value


def validate_native_manifest(model_dir:Path,revision:str=MODEL_REVISION)->dict:
    """Verify pinned official native source and manifest WITHOUT rehashing all shards.

    Native SFT already fully rehashes the publisher snapshot. RL additionally
    binds its exact SFT adapter manifest to this checkpoint digest, checks all
    file sizes and recorded publisher shard hashes, rehashes small config and
    tokenizer files, and rereads actual safetensor dtype/index headers. This
    is deliberately not a claim of a second full weight-body rehash.
    """
    directory=model_dir.resolve();path=directory/"verified-checkpoint.json";manifest=_object(path)
    if (manifest.get("status")!="complete" or manifest.get("repo")!=MODEL_REPO
        or not _SHA1.fullmatch(revision) or manifest.get("revision")!=revision
        or manifest.get("license")!="Apache-2.0" or "quantization_config" not in manifest
        or manifest["quantization_config"] is not None):
        raise ValueError("official pinned complete native unquantized Qwen3.6-27B manifest required")
    entries=manifest.get("verified_files");files={};total=0
    if not isinstance(entries,list) or not entries:raise ValueError("checkpoint manifest missing verified files")
    for item in entries:
        if not isinstance(item,dict):raise ValueError("malformed checkpoint file entry")
        name=item.get("name");size=item.get("size");sha=item.get("sha256")
        if (not isinstance(name,str) or not name or Path(name).name!=name or name in (".","..") or name in files
            or type(size) is not int or size<=0 or not isinstance(sha,str) or not _SHA256.fullmatch(sha)):
            raise ValueError("invalid checkpoint manifest file entry")
        file=directory/name
        if not file.is_file() or file.stat().st_size!=size:raise ValueError(f"checkpoint file missing/size mismatch: {name}")
        if name.endswith(".safetensors"):
            if item.get("publisher_sha256")!=sha:raise ValueError(f"weight publisher digest mismatch: {name}")
        elif sha256_file(file)!=sha:raise ValueError(f"checkpoint config/tokenizer checksum mismatch: {name}")
        files[name]=item;total+=size
    if manifest.get("bytes")!=total:raise ValueError("checkpoint manifest byte count mismatch")
    required={"config.json","tokenizer.json","tokenizer_config.json","chat_template.jinja","generation_config.json","model.safetensors.index.json"}
    if not required<=files.keys():raise ValueError("required native config/tokenizer/index files missing")
    config=_object(directory/"config.json");text=config.get("text_config")
    if (config.get("model_type")!="qwen3_5" or not isinstance(text,dict) or config.get("quantization_config")
        or text.get("quantization_config") or text.get("dtype",text.get("torch_dtype")) not in ("bfloat16","bf16")):
        raise ValueError("checkpoint config is not native BF16 Qwen family")
    weight_map=_object(directory/"model.safetensors.index.json").get("weight_map");shards={k for k in files if k.endswith(".safetensors")}
    if (not isinstance(weight_map,dict) or not weight_map or any(not isinstance(v,str) for v in weight_map.values())
        or set(weight_map.values())!=shards or {p.name for p in directory.glob("*.safetensors")}!=shards):
        raise ValueError("checkpoint weight index/shard mismatch")
    claimed=manifest.get("safetensors_tensor_dtypes")
    if (not isinstance(claimed,dict) or type(claimed.get("BF16")) is not int or claimed["BF16"]<=0
        or any(not isinstance(k,str) or k.startswith(("F8","F4")) or k in ("I8","I4","U8","U4") or type(v) is not int or v<=0
               for k,v in claimed.items())):
        raise ValueError("checkpoint manifest has compressed or missing BF16 weights")
    actual=Counter();keys=set()
    for name in sorted(shards):
        with (directory/name).open("rb") as f:
            prefix=f.read(8);length=int.from_bytes(prefix,"little")
            if len(prefix)!=8 or not 0<length<100_000_000 or length>files[name]["size"]-8:
                raise ValueError(f"malformed safetensors header: {name}")
            header=json.loads(f.read(length))
        if not isinstance(header,dict):raise ValueError("safetensors header must be object")
        for key,item in header.items():
            if key=="__metadata__":continue
            if key in keys or weight_map.get(key)!=name or not isinstance(item,dict) or not isinstance(item.get("dtype"),str):
                raise ValueError("safetensors index/header key mismatch")
            keys.add(key);actual[item["dtype"]]+=1
    if keys!=set(weight_map) or dict(actual)!=claimed or manifest.get("tensor_count")!=sum(actual.values()):
        raise ValueError("actual checkpoint header dtypes/count differ from manifest")
    return {"repo":MODEL_REPO,"revision":revision,"license":"Apache-2.0","manifest_sha256":sha256_file(path),
            "bytes":total,"config_sha256":files["config.json"]["sha256"],"tokenizer_sha256":files["tokenizer.json"]["sha256"],
            "verified_weight_shards":len(shards),"safetensors_tensor_dtypes":dict(actual),"tensor_count":len(keys),
            "precision":"native BF16 source; SFT performed full publisher rehash, RL verified manifest/headers/small file hashes"}


def validate_adapter_manifest(directory:Path,base:Mapping[str,Any])->dict:
    """Bind adapter weights to the same fully verified native base snapshot."""
    directory=directory.resolve();path=directory/"adapter-manifest.json";manifest=_object(path)
    model=manifest.get("base_model",{})
    for key in ("repo","revision","manifest_sha256","config_sha256","tokenizer_sha256","bytes"):
        if model.get(key)!=base[key]:raise ValueError(f"adapter/native base manifest mismatch: {key}")
    if manifest.get("adapter_only") is not True or type(manifest.get("optimizer_steps_completed")) is not int or manifest["optimizer_steps_completed"]<=0:
        raise ValueError("adapter manifest must record completed native optimization")
    entries=manifest.get("files");seen={}
    if not isinstance(entries,list):raise ValueError("adapter file manifest missing")
    for item in entries:
        if not isinstance(item,dict):raise ValueError("malformed adapter file entry")
        name=item.get("name");size=item.get("bytes");sha=item.get("sha256")
        if (not isinstance(name,str) or not name or Path(name).name!=name or name in (".","..") or name in seen
            or type(size) is not int or size<=0 or not isinstance(sha,str) or not _SHA256.fullmatch(sha)):
            raise ValueError("malformed adapter manifest entry")
        file=directory/name
        if not file.is_file() or file.stat().st_size!=size or sha256_file(file)!=sha:
            raise ValueError(f"adapter file size/hash mismatch: {name}")
        seen[name]=item
    if not {"adapter_model.safetensors","adapter_config.json"}<=seen.keys():raise ValueError("PEFT adapter files not bound by manifest")
    sha=seen["adapter_model.safetensors"]["sha256"]
    previous_rl=manifest.get("phase")=="native_clipped_grpo"
    initial_sft=manifest.get("initial_sft_adapter_sha256") if previous_rl else sha
    manifest_sha=sha256_file(path)
    initial_sft_manifest=manifest.get("initial_sft_adapter_manifest_sha256") if previous_rl else manifest_sha
    if not isinstance(initial_sft,str) or not _SHA256.fullmatch(initial_sft):raise ValueError("original native SFT anchor hash missing")
    if not isinstance(initial_sft_manifest,str) or not _SHA256.fullmatch(initial_sft_manifest):raise ValueError("original native SFT manifest hash missing")
    sft_data=manifest.get("initial_sft_training_data") if previous_rl else manifest.get("training_data")
    if not isinstance(sft_data,dict) or not isinstance(sft_data.get("sha256"),str) or not _SHA256.fullmatch(sft_data["sha256"]):
        raise ValueError("adapter missing original native SFT selected-data binding")
    consumed=manifest.get("consumed_train_task_ids",[]) if previous_rl else []
    if not isinstance(consumed,list) or not all(isinstance(value,str) and value for value in consumed) or len(set(consumed))!=len(consumed):
        raise ValueError("malformed previous native RL consumed-task lineage")
    return {"path":str(directory),"manifest_sha256":manifest_sha,"adapter_sha256":sha,"previous_native_rl":previous_rl,
            "initial_sft_adapter_sha256":initial_sft,"initial_sft_adapter_manifest_sha256":initial_sft_manifest,"initial_sft_training_data":sft_data,
            "prior_optimizer_steps":manifest["optimizer_steps_completed"],"consumed_train_task_ids":consumed}


@contextmanager
def isolated_generation_config(model:Any,config:Any):
    """Prevent Transformers 5.x from inheriting unset decoder transforms.

    HF 5.8 merges None fields of a supplied GenerationConfig from the model
    defaults (including filters/suppression). PEFT 0.19 causal generate copies
    its wrapper config to the underlying model. Temporarily install the same
    clean config on both, then restore the exact previous objects. The model
    is used serially; no concurrent rollout or scoring occurs in this scope.
    """
    base=model.get_base_model() if callable(getattr(model,"get_base_model",None)) else model
    prior_base=base.generation_config
    had_wrapper=base is not model and "generation_config" in vars(model)
    prior_wrapper=model.generation_config if had_wrapper else None
    try:
        base.generation_config=deepcopy(config)
        if base is not model:model.generation_config=deepcopy(config)
        yield
    finally:
        base.generation_config=prior_base
        if base is not model:
            if had_wrapper:model.generation_config=prior_wrapper
            elif "generation_config" in vars(model):delattr(model,"generation_config")


class BehaviorResponder(QwenResponder):
    """Same strict Qwen protocol, but retain actual generation-score logprobs."""
    def __init__(self, model: Any, tokenizer: Any, torch: Any, args: argparse.Namespace,
                 deadline: float, cancelled: Any = None):
        super().__init__(model,tokenizer,torch,args,deadline,capture_tokens=False,sample=True,cancelled=cancelled)
        self.behavior_turns: list[BehaviorTurn] = []

    def __call__(self,messages:list[dict],tools:list[dict])->dict:
        from transformers import GenerationConfig, StoppingCriteria, StoppingCriteriaList
        t=self.torch
        text=render(self.tokenizer,messages,tools,generation=True)
        encoded=self.tokenizer(text,return_tensors="pt",add_special_tokens=False)
        length=int(encoded["input_ids"].shape[-1])
        if length+self.args.max_new_tokens>self.args.max_seq_len:
            raise TrajectoryError("context limit reached; no truncation")
        if time.monotonic()>=self.deadline or self.cancelled():
            raise TrajectoryError("generation deadline reached")
        deadline,cancelled=self.deadline,self.cancelled
        class TimeLimit(StoppingCriteria):
            def __call__(self,input_ids:Any,scores:Any,**kwargs:Any)->Any:
                return t.full((input_ids.shape[0],),time.monotonic()>=deadline or cancelled(),dtype=t.bool,device=input_ids.device)
        dev=self.model.get_input_embeddings().weight.device
        data={k:v.to(dev) for k,v in encoded.items() if k in {"input_ids","attention_mask"}}
        if ("attention_mask" not in data or data["attention_mask"].shape!=data["input_ids"].shape
                or not bool(t.all(data["attention_mask"]==1))):
            raise RuntimeError("single unpadded text-only behavior sequence required for exact scorer mask")
        started=time.monotonic();self.generation_calls+=1;self.prompt_tokens+=length
        try:
            original=self.model.generation_config
            pad=self.tokenizer.pad_token_id
            if pad is None: pad=self.tokenizer.eos_token_id
            # Fresh unfiltered T=1 categorical behavior: no inherited
            # generation processors that would invalidate model-logprob ratios.
            config=GenerationConfig(do_sample=True,max_new_tokens=self.args.max_new_tokens,
                eos_token_id=self.eos_token_ids,pad_token_id=pad,bos_token_id=original.bos_token_id,
                use_cache=not getattr(self.args,"rollout_no_cache",False),num_beams=1,num_return_sequences=1,
                temperature=1.,top_k=0,top_p=1.,typical_p=1.,
                repetition_penalty=1.,no_repeat_ngram_size=0,forced_bos_token_id=None,forced_eos_token_id=None,
                suppress_tokens=None,begin_suppress_tokens=None,bad_words_ids=None,
                min_length=0,min_new_tokens=0,encoder_no_repeat_ngram_size=0,encoder_repetition_penalty=1.,
                epsilon_cutoff=0.,eta_cutoff=0.,remove_invalid_values=False,
                return_dict_in_generate=True,output_scores=True,output_logits=False,output_attentions=False,output_hidden_states=False,
                disable_compile=True,max_time=max(.001,deadline-time.monotonic()))
            with isolated_generation_config(self.model,config),t.inference_mode():
                generated=self.model.generate(**data,generation_config=config,
                    stopping_criteria=StoppingCriteriaList([TimeLimit()]))
                if generated.sequences.ndim!=2 or generated.sequences.shape[0]!=1:
                    raise RuntimeError("generation returned unexpected batch shape")
                prefix=tuple(int(x) for x in data["input_ids"][0].detach().cpu().tolist())
                sequence=tuple(int(x) for x in generated.sequences[0].detach().cpu().tolist())
                if sequence[:length]!=prefix:
                    raise RuntimeError("actual generated sequence prefix differs from rollout input")
                completion=sequence[length:]
                old=behavior_logprobs_from_scores(generated.scores,completion)
                self.behavior_turns.append(BehaviorTurn(SampledTurn(prefix,completion),old))
                self.generated_tokens+=len(completion)
                # Do not retain vocabulary scores/KV tensors or write raw
                # sampled token sequences into persistent logs.
                del generated
            decoded=self.tokenizer.decode(list(completion),skip_special_tokens=False,clean_up_tokenization_spaces=False)
            if time.monotonic()>=deadline or cancelled():raise TrajectoryError("generation deadline reached")
            return parse_qwen_response(decoded,tools)
        except Exception as exc:
            self.last_error=f"{type(exc).__name__}: {str(exc)[:400]}"
            if isinstance(exc,t.cuda.OutOfMemoryError): t.cuda.empty_cache()
            raise
        finally:
            self.generation_seconds+=time.monotonic()-started


class EqualLengthBehaviorBatch:
    """Batched actual HF behavior probabilities, no left/right prompt padding.

    Group equal-token-length prompts only. Divergent trajectories naturally
    form smaller buckets. This keeps the original all-ones scoring mask and
    never substitutes teacher-forced logprobs for the behavior probabilities.
    """
    def __init__(self,model,tokenizer,torch,args,deadline,cancelled):
        self.model,self.tokenizer,self.torch=model,tokenizer,torch
        self.args,self.deadline,self.cancelled=args,deadline,cancelled
        self.eos=QwenResponder(model,tokenizer,torch,args,deadline,capture_tokens=False,sample=True,cancelled=cancelled).eos_token_ids
        self.widths=[];self.generated_tokens=0;self.seconds=0.

    def __call__(self,requests:list[BatchRequest])->list[BatchAnswer]:
        from transformers import GenerationConfig,StoppingCriteria,StoppingCriteriaList
        t=self.torch; buckets={};answers=[None]*len(requests)
        for index,req in enumerate(requests):
            try:
                text=render(self.tokenizer,req.messages,req.tools,generation=True)
                ids=tuple(int(x) for x in self.tokenizer(text,add_special_tokens=False)['input_ids'])
                if not ids or len(ids)+self.args.max_new_tokens>self.args.max_seq_len:
                    raise TrajectoryError('context limit reached; no truncation')
                buckets.setdefault(len(ids),[]).append((index,ids))
            except Exception as exc:answers[index]=BatchAnswer(None,error=exc)
        deadline,cancelled=self.deadline,self.cancelled
        class TimeLimit(StoppingCriteria):
            def __call__(self,input_ids,scores,**kwargs):
                return t.full((input_ids.shape[0],),time.monotonic()>=deadline or cancelled(),dtype=t.bool,device=input_ids.device)
        dev=self.model.get_input_embeddings().weight.device
        for length,entries in sorted(buckets.items()):
            if time.monotonic()>=deadline or cancelled():
                for i,_ in entries:answers[i]=BatchAnswer(None,error=TrajectoryError('generation deadline reached'))
                continue
            ids=t.tensor([p for _,p in entries],dtype=t.long,device=dev)
            data={'input_ids':ids,'attention_mask':t.ones_like(ids)}
            pad=self.tokenizer.pad_token_id
            if pad is None:pad=self.tokenizer.eos_token_id
            original=self.model.generation_config
            config=GenerationConfig(do_sample=True,max_new_tokens=self.args.max_new_tokens,
                eos_token_id=self.eos,pad_token_id=pad,bos_token_id=original.bos_token_id,
                use_cache=not getattr(self.args,'rollout_no_cache',False),num_beams=1,num_return_sequences=1,
                temperature=1.,top_k=0,top_p=1.,typical_p=1.,repetition_penalty=1.,no_repeat_ngram_size=0,
                forced_bos_token_id=None,forced_eos_token_id=None,suppress_tokens=None,begin_suppress_tokens=None,
                bad_words_ids=None,min_length=0,min_new_tokens=0,encoder_no_repeat_ngram_size=0,encoder_repetition_penalty=1.,
                epsilon_cutoff=0.,eta_cutoff=0.,remove_invalid_values=False,return_dict_in_generate=True,
                output_scores=True,output_logits=False,output_attentions=False,output_hidden_states=False,
                disable_compile=True,max_time=max(.001,deadline-time.monotonic()))
            started=time.monotonic();self.widths.append(len(entries));generated=None
            try:
                with isolated_generation_config(self.model,config),t.inference_mode():
                    generated=self.model.generate(**data,generation_config=config,stopping_criteria=StoppingCriteriaList([TimeLimit()]))
                    if generated.sequences.ndim!=2 or generated.sequences.shape[0]!=len(entries):
                        raise RuntimeError('generation returned unexpected batch shape')
                    sequences=generated.sequences.detach().cpu().tolist()
                    if any(score.ndim!=2 or score.shape[0]!=len(entries) for score in generated.scores):
                        raise RuntimeError('generation score batch shape mismatch')
                    for lane,((index,prefix),sequence) in enumerate(zip(entries,sequences)):
                        turn=None
                        try:
                            if tuple(sequence[:length])!=prefix:raise RuntimeError('generated prefix mismatch')
                            completion=tuple(int(x) for x in sequence[length:])
                            if len(completion)!=len(generated.scores):raise RuntimeError('generation steps mismatch')
                            # HF pads finished rows until the slowest row stops.
                            # Only the first EOS is an actually sampled token.
                            stop=next((j+1 for j,x in enumerate(completion) if x in self.eos),len(completion))
                            completion=completion[:stop]
                            old=behavior_logprobs_from_scores([x[lane:lane+1] for x in generated.scores[:stop]],completion)
                            turn=BehaviorTurn(SampledTurn(prefix,completion),old);self.generated_tokens+=len(completion)
                            decoded=self.tokenizer.decode(list(completion),skip_special_tokens=False,clean_up_tokenization_spaces=False)
                            if time.monotonic()>=deadline or cancelled():raise TrajectoryError('generation deadline reached')
                            answers[index]=BatchAnswer(turn,parse_qwen_response(decoded,requests[index].tools))
                        except Exception as exc:answers[index]=BatchAnswer(turn,error=exc)
            except Exception as exc:
                for i,_ in entries:answers[i]=BatchAnswer(None,error=exc)
                if isinstance(exc,t.cuda.OutOfMemoryError):t.cuda.empty_cache()
            finally:
                del generated,data,ids
                self.seconds+=time.monotonic()-started
        if any(x is None for x in answers):raise RuntimeError('missing batched behavior response')
        return answers


def verify_loaded_adapter(model:Any,torch:Any,directory:Path,adapter_name:str)->dict:
    """PEFT 0.19 can warn on missing adapter keys; require actual exact load.

    Compare the adapter-only state dict (names normalized by PEFT's public
    helper) with the verified safetensors file. Copy one adapter tensor at a
    time to CPU, never the base model. FP32 autocast of source BF16 adapter
    values is allowed only if casting back is exact.
    """
    from peft import get_peft_model_state_dict
    from safetensors.torch import load_file
    expected=load_file(str(directory/"adapter_model.safetensors"),device="cpu")
    actual=get_peft_model_state_dict(model,adapter_name=adapter_name,save_embedding_layers=False)
    if set(actual)!=set(expected) or not expected:
        raise RuntimeError(f"loaded {adapter_name} adapter keys do not match checkpoint")
    count=0;devices=Counter()
    for key,source in expected.items():
        tensor=actual[key]
        if (not (".lora_A." in key or ".lora_B." in key) or "visual" in key.lower()
            or tensor.device.type!="cuda" or tensor.shape!=source.shape or not source.is_floating_point()):
            raise RuntimeError(f"loaded {adapter_name} adapter has an unexpected shape/device/tensor type")
        if not bool(torch.isfinite(source).all()) or not torch.equal(tensor.detach().to(device="cpu",dtype=source.dtype),source):
            raise RuntimeError(f"loaded {adapter_name} adapter values differ from checkpoint")
        count+=source.numel();devices[str(tensor.device)]+=source.numel()
    return {"tensors":len(expected),"parameters":count,"parameters_by_device":dict(devices),"exact_values_verified":True}


def _active_adapter(model:Any,expected:str)->None:
    if getattr(model,"active_adapter",None)!=expected:
        raise RuntimeError(f"PEFT active adapter mismatch (expected {expected})")
    if callable(getattr(model,"get_model_status",None)):
        status=model.get_model_status()
        if status.enabled is not True or status.active_adapters!=[expected] or status.merged_adapters!=[]:
            raise RuntimeError("PEFT layer adapters are disabled/irregular/merged")


def _attach_policy(model:Any,torch:Any,args:argparse.Namespace,journal:Journal):
    from peft import PeftModel
    if not (args.adapter_dir/"adapter_model.safetensors").is_file():
        raise ValueError("required native-SFT adapter_model.safetensors missing")
    model=PeftModel.from_pretrained(model,str(args.adapter_dir.resolve()),adapter_name=POLICY,
                                    is_trainable=True,local_files_only=True)
    reference_path=None
    if args.beta>0.:
        reference_path=args.reference_adapter_dir or args.adapter_dir
        if not (reference_path/"adapter_model.safetensors").is_file():
            raise ValueError("frozen reference adapter_model.safetensors missing")
        model.load_adapter(str(reference_path.resolve()),adapter_name=REFERENCE,is_trainable=False,local_files_only=True)
        model.set_adapter(POLICY,inference_mode=False)
    _active_adapter(model,POLICY)
    named=[(name,p) for name,p in model.named_parameters() if p.requires_grad]
    if not named or any(("lora_A" not in name and "lora_B" not in name) or f".{POLICY}." not in name
                        or "visual" in name.lower() or p.device.type!="cuda" for name,p in named):
        raise RuntimeError("unexpected trainable parameter outside local text policy LoRA")
    policy_names={name for name,_ in named}
    if any(f".{REFERENCE}." in name and p.requires_grad for name,p in model.named_parameters()):
        raise RuntimeError("reference adapter unexpectedly trainable")
    policy_verified=verify_loaded_adapter(model,torch,args.adapter_dir,POLICY)
    reference_verified=None
    if reference_path is not None:
        reference_verified=verify_loaded_adapter(model,torch,reference_path,REFERENCE)
        all_params=dict(model.named_parameters())
        for name,param in named:
            reference_param=all_params.get(name.replace(f".{POLICY}.",f".{REFERENCE}."))
            if (reference_param is None or reference_param.requires_grad or reference_param.device!=param.device
                or reference_param.dtype!=param.dtype or reference_param.shape!=param.shape):
                raise RuntimeError("reference adapter placement/dtype/shape differs from policy")
    if hasattr(model,"gradient_checkpointing_disable"):model.gradient_checkpointing_disable()
    # Adapter loading may install a gradient hook; remove only if present.
    base=model.get_base_model()
    if hasattr(base,"_require_grads_hook") and hasattr(model,"disable_input_require_grads"):
        model.disable_input_require_grads()
    if hasattr(model.config,"use_cache"):model.config.use_cache=True
    if getattr(model.config,"text_config",None) is not None:model.config.text_config.use_cache=True
    model.eval();guard_zero_stochastic_training(model)

    @contextmanager
    def frozen_reference():
        if reference_path is None:raise RuntimeError("reference adapter not configured")
        model.eval();model.set_adapter(REFERENCE,inference_mode=True);_active_adapter(model,REFERENCE)
        # PEFT 0.19 supports inference_mode=True; explicitly verify/freeze all
        # params as an additional guard. Restore exactly the policy set.
        for p in model.parameters():p.requires_grad_(False)
        try:yield
        finally:
            model.set_adapter(POLICY,inference_mode=False);_active_adapter(model,POLICY)
            for name,p in model.named_parameters():p.requires_grad_(name in policy_names)
            model.eval()
    stats={"trainable_parameters":sum(p.numel() for _,p in named),"total_parameters":sum(p.numel() for p in model.parameters()),
           "adapter_dtypes":sorted({str(p.dtype) for _,p in named}),"input_adapter_sha256":sha256_file(args.adapter_dir/"adapter_model.safetensors"),
           "policy_loaded_state":policy_verified,"reference_loaded_state":reference_verified,
           "reference_adapter_sha256":sha256_file(reference_path/"adapter_model.safetensors") if reference_path is not None else None,
           "reference_adapter_path":str(reference_path.resolve()) if reference_path is not None else None}
    journal.event("policy_adapter_ready",**stats)
    return model,[p for _,p in named],stats,(frozen_reference if reference_path is not None else None)


def _consumed_task_ids(source:Mapping[str,Any],groups:list[dict])->list[str]:
    consumed=set(source.get("consumed_train_task_ids",[]))
    for group in groups:
        # Keep only intact completed policy groups or genuine zero-signal
        # groups. Infrastructure/partial/mismatch attempts can be retried.
        if group.get("optimizer_steps",0)>0 or group.get("reason") in {"identical_rewards","zero_gradient"}:
            consumed.add(group["task_id"])
    return sorted(consumed)


def _save_policy(model:Any,tokenizer:Any,journal:Journal,step:int,metrics:Mapping[str,Any],groups:list[dict])->str:
    name=f"adapter-step-{step:04d}";dest=journal.directory/name;temp=journal.directory/(name+".partial")
    if dest.exists() or temp.exists():raise FileExistsError("checkpoint path already exists")
    temp.mkdir()
    model.save_pretrained(str(temp),safe_serialization=True,selected_adapters=[POLICY],save_embedding_layers=False)
    tokenizer.save_pretrained(str(temp))
    if not (temp/"adapter_model.safetensors").is_file():raise RuntimeError("policy adapter not saved at expected root")
    files=[{"name":file.name,"bytes":file.stat().st_size,"sha256":sha256_file(file)} for file in sorted(temp.iterdir()) if file.is_file()]
    source=metrics["input_adapter"]
    manifest={"phase":"native_clipped_grpo","adapter_only":True,"base_model":metrics["native_checkpoint"],
              "optimizer_steps_completed":step,"files":files,"source_adapter_sha256":source["adapter_sha256"],
              "source_adapter_manifest_sha256":source["manifest_sha256"],
              "initial_sft_adapter_sha256":source["initial_sft_adapter_sha256"],
              "initial_sft_adapter_manifest_sha256":source["initial_sft_adapter_manifest_sha256"],
              "initial_sft_training_data":source["initial_sft_training_data"],"reference_adapter":metrics.get("reference_adapter"),
              "consumed_train_task_ids":_consumed_task_ids(source,groups),
              "rl_training_data":metrics["data"],"exclusions":metrics["exclusions"],
              "parallel_reward_shaping":metrics.get("parallel_reward_shaping",{"enabled":False}),
              "resume_limitation":"Adapter weights only; not exact optimizer/RNG/curriculum continuation"}
    (temp/"adapter-manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    os.replace(temp,dest)
    journal.event("adapter_checkpoint",step=step,path=name,sha256=sha256_file(dest/"adapter_model.safetensors"))
    return name


def _infra(outcome:Mapping[str,Any],episode:BehaviorEpisode)->bool:
    for error in outcome.get("errors",[]):
        if error.startswith("responder failed:") and error!="responder failed: TrajectoryError":return True
        if error.startswith(("synthetic tool execution failed:","replay verifier failed:")):return True
    return episode.token_count==0


def fit_initial_prompts(tasks:list[dict],tokenizer:Any,*,max_seq_len:int,max_new_tokens:int,
                        deadline:Deadline,reserve:float)->tuple[list[dict],dict]:
    """Reject too-long initial contexts before spending rollout budget.

    Later tool observations are still bounded by the real runner and may
    cause a policy/context-limit failure. No truncation or hidden truth is
    used to make tasks fit.
    """
    selected=[];lengths=[];overlong=Counter()
    for task in tasks:
        if deadline.remaining()<=reserve:raise RuntimeError("deadline during prompt-length audit")
        prompt=render(tokenizer,[{"role":"user","content":task["prompt"]}],task["tools"],generation=True)
        n=len(tokenizer(prompt,add_special_tokens=False)["input_ids"]);lengths.append(n)
        if n+max_new_tokens<=max_seq_len:selected.append(task)
        else:overlong[task["family"]]+=1
    return selected,{"audited":len(tasks),"eligible":len(selected),"overlong":sum(overlong.values()),
                     "overlong_families":dict(overlong),"max_initial_prompt_tokens":max(lengths) if lengths else 0}


def parse_args(argv:list[str]|None=None)->argparse.Namespace:
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("model-dir","adapter-dir","output-dir"):p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--rl-jsonl",type=Path,nargs="+",required=True,help="one or more disjoint private train task files")
    p.add_argument("--excluded",type=Path,nargs="*",default=[],help="optional independent heldout/source exclusion files")
    p.add_argument("--sft-selected-jsonl",type=Path,help="relocated original selected SFT JSONL (hash must match input adapter lineage)")
    p.add_argument("--reference-adapter-dir",type=Path)
    p.add_argument("--model-revision","--expected-revision",default=MODEL_REVISION)
    p.add_argument("--beta",type=float,default=0.)
    p.add_argument("--epsilon",type=float,default=.2)
    p.add_argument("--max-groups",type=int,default=32)
    p.add_argument("--group-size",type=int,default=4)
    p.add_argument("--rollout-batch-size",type=int,default=1,help="equal-length simultaneous synthetic episodes per frozen-policy group (1 preserves prior sequential behavior)")
    p.add_argument("--parallel-reward-weight",type=float,default=0.,
                   help=f"Opt-in training-only V3 independent-read efficiency shaping in [0,{MAX_PARALLEL_REWARD_WEIGHT}]; 0 preserves raw task reward")
    p.add_argument("--optimization-epochs",type=int,default=2)
    p.add_argument("--max-updates",type=int,default=64)
    p.add_argument("--max-turns",type=int,default=8)
    p.add_argument("--max-tool-calls",type=int,default=24)
    p.add_argument("--max-seq-len",type=int,default=3072)
    p.add_argument("--max-new-tokens",type=int,default=192)
    p.add_argument("--learning-rate",type=float,default=1e-5)
    p.add_argument("--max-grad-norm",type=float,default=1.)
    p.add_argument("--old-mean-tolerance",type=float,default=.05)
    p.add_argument("--old-max-tolerance",type=float,default=.35)
    p.add_argument("--min-gpus",type=int,default=2)
    p.add_argument("--max-memory-gib",type=int,default=36)
    p.add_argument("--seed",type=int,default=20261204)
    p.add_argument("--budget-seconds",type=float,default=7200.)
    p.add_argument("--deadline-utc")
    p.add_argument("--reserve-save-seconds",type=float,default=120.)
    p.add_argument("--save-every",type=int,default=1,help="save at completed group when this many new steps accrued, plus final")
    p.add_argument("--allow-revisit-tasks",action="store_true",help="allow previous checkpoint's consumed training task IDs in a new RL phase")
    p.add_argument("--rollout-no-cache",action="store_true",help="diagnostic only: recompute full context per generated token if cached-vs-scorer numerical mismatch")
    p.add_argument("--audit-only",action="store_true",help="validate native/adapter/data lineage without loading model or CUDA")
    p.add_argument("--priority-families",nargs="*",default=sorted(DEFAULT_PRIORITY))
    p.add_argument("--priority-weight",type=float,default=2.)
    p.add_argument("--no-adaptive-sampling",action="store_true")
    p.add_argument("--no-scoring-checkpointing",action="store_true",help="small-model diagnosis; otherwise guarded checkpointing")
    a=p.parse_args(argv)
    if not (1<=a.max_groups<=10000 and 2<=a.group_size<=16 and 1<=a.optimization_epochs<=8 and a.max_updates>=1):p.error("invalid group or epoch budget")
    if not 1<=a.rollout_batch_size<=a.group_size:p.error("rollout batch size must be 1..group size")
    try:validate_parallel_weight(a.parallel_reward_weight)
    except ValueError as exc:p.error(str(exc))
    if not (1<=a.max_turns<=33 and 0<=a.max_tool_calls<=32 and 1<=a.max_new_tokens<a.max_seq_len):p.error("invalid turn/context budget")
    if not (a.min_gpus>=1 and a.max_memory_gib>=10 and a.save_every>=1 and 0<=a.seed<2**31):p.error("invalid device/save/seed settings")
    for key in ("learning_rate","max_grad_norm","budget_seconds","reserve_save_seconds","old_mean_tolerance","old_max_tolerance","priority_weight","epsilon","beta"):
        if not math.isfinite(getattr(a,key)):p.error(f"{key} must be finite")
    if min(a.learning_rate,a.max_grad_norm,a.reserve_save_seconds)<=0 or not a.budget_seconds>a.reserve_save_seconds:
        p.error("invalid optimizer/deadline settings")
    if not (0<a.epsilon<1 and a.beta>=0 and 0<a.old_mean_tolerance<=a.old_max_tolerance and 1<=a.priority_weight<=10):p.error("invalid objective/curriculum settings")
    if a.reference_adapter_dir and not a.beta>0:p.error("explicit reference adapter requires beta>0")
    # Shared loader rejects any quantized checkpoint unless this flag is set;
    # it cannot be enabled in the native driver.
    a.decompress_quantized=False
    return a


def train(model:Any,tokenizer:Any,parameters:list[Any],torch:Any,tasks:list[dict],args:argparse.Namespace,
          deadline:Deadline,journal:Journal,metrics:dict,reference_context:Any)->dict:
    optimizer=torch.optim.AdamW(parameters,lr=args.learning_rate,weight_decay=0.,foreach=False,fused=False)
    device=model.get_input_embeddings().weight.device
    scheduler=DifficultyScheduler(tasks,seed=args.seed,priority_families=args.priority_families,
                                  priority_weight=args.priority_weight,adaptive=not args.no_adaptive_sampling)
    start=time.monotonic();updates=0;last_saved=0;checkpoints=[];groups=[];rollouts=[];mode_verified=False
    stop_reason="group_budget_exhausted";mismatch_streak=0

    def shape_episode(task,episode):
        weight=getattr(args,"parallel_reward_weight",0.)
        # Default path keeps the exact BehaviorEpisode and optimizer reward.
        if not weight:return episode
        info=parallel_training_reward(task,episode.result,weight)
        return replace(episode,training_reward=info["shaped_training_reward"],reward_shaping=info)

    def summarize()->dict:
        return {"groups_planned":min(args.max_groups,len(tasks)),"groups_attempted":len(groups),
            "complete_groups":sum(group["rollouts"]==args.group_size for group in groups),
            "nonzero_spread_groups":sum(group.get("nonzero_spread",False) for group in groups),
            "identical_reward_groups":sum(group.get("reason")=="identical_rewards" for group in groups),
            "rollouts":len(rollouts),"rollout_statuses":dict(Counter(row["status"] for row in rollouts)),
            "rollout_passed":sum(row["passed"] is True for row in rollouts),
            "rollout_mean_reward":math.fsum(row["reward"] for row in rollouts)/len(rollouts) if rollouts else None,
            "rollout_mean_raw_task_reward":math.fsum(row["raw_task_reward"] for row in rollouts)/len(rollouts) if rollouts else None,
            "rollout_mean_shaped_training_reward":math.fsum(row["shaped_training_reward"] for row in rollouts)/len(rollouts) if rollouts else None,
            "raw_nonzero_spread_groups":sum(group.get("raw_nonzero_spread",False) for group in groups),
            "parallel_reward_shaping_applied_rollouts":sum(bool(row.get("parallel_reward_shaping",{}).get("applied")) for row in rollouts),
            "parallel_efficiency_bonus_rollouts":sum(row.get("parallel_reward_shaping",{}).get("efficiency_component",0.)>0 for row in rollouts),
            "sampled_assistant_tokens":sum(row["assistant_tokens"] for row in rollouts),"optimizer_steps_completed":updates,
            "checkpoints":checkpoints.copy(),"stop_reason":stop_reason,"elapsed_seconds":round(time.monotonic()-start,3),
            "scheduler":scheduler.summary(),"devices":gpu_memory(torch)}

    for group_index in range(1,min(args.max_groups,len(tasks))+1):
        work_deadline=deadline.end-args.reserve_save_seconds
        if time.monotonic()>=work_deadline or deadline.requested_stop:stop_reason="cooperative_deadline";break
        choice=scheduler.next()
        if choice is None:stop_reason="task_pool_exhausted";break
        task,selection=choice
        model.eval();optimizer.zero_grad(set_to_none=True);torch.cuda.empty_cache()
        journal.event("group_start",group_index=group_index,task_id=task["id"],family=task["family"],selection=selection)
        episodes=[];invalid=False;batch_info=None
        def record_episode(index,episode,seed,elapsed,seed_mode):
            outcome=episode.result;failed=_infra(outcome,episode)
            row={**outcome,"family":task["family"],"split":"train","group_index":group_index,"rollout_index":index,
                 "assistant_tokens":episode.token_count,"behavior_logprob_tokens":episode.token_count,
                 "infrastructure_failure":failed,"seed":seed,"seed_mode":seed_mode,"elapsed_seconds":round(elapsed,3)}
            row.update(raw_task_reward=episode.raw_task_reward,shaped_training_reward=episode.reward)
            if episode.reward_shaping is not None:row["parallel_reward_shaping"]=dict(episode.reward_shaping)
            journal.append("rollouts.jsonl",row)
            rollouts.append({key:row[key] for key in ("status","passed","reward","raw_task_reward","shaped_training_reward","assistant_tokens")})
            if episode.reward_shaping is not None:rollouts[-1]["parallel_reward_shaping"]=dict(episode.reward_shaping)
            journal.event("group_rollout",group_index=group_index,rollout_index=index,task_id=task["id"],
                          status=outcome["status"],reward=episode.raw_task_reward,raw_task_reward=episode.raw_task_reward,
                          shaped_training_reward=episode.reward,assistant_tokens=episode.token_count,infrastructure_failure=failed)
            return failed
        if args.rollout_batch_size>1:
            # One reproducible categorical RNG stream per group. Different
            # episodes are sampled in distinct batch lanes, not identical seeds.
            seed=args.seed+group_index*args.group_size
            torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);began=time.monotonic()
            backend=EqualLengthBehaviorBatch(model,tokenizer,torch,args,work_deadline,lambda:deadline.requested_stop)
            episodes,batch_info=run_group_batches(task,group_size=args.group_size,batch_size=args.rollout_batch_size,
                backend=backend,max_turns=args.max_turns,max_tool_calls=args.max_tool_calls,deadline=work_deadline,cancelled=lambda:deadline.requested_stop)
            if sum(x.token_count for x in episodes)!=backend.generated_tokens:raise RuntimeError("batched sampled assistant token/logprob capture mismatch")
            episodes=[shape_episode(task,episode) for episode in episodes]
            batch_info.update(model_batch_widths=backend.widths,model_seconds=round(backend.seconds,3),
                              elapsed_seconds=round(time.monotonic()-began,3),assistant_tokens=backend.generated_tokens)
            for index,episode in enumerate(episodes):
                invalid=record_episode(index,episode,seed,time.monotonic()-began,"group_categorical_stream") or invalid
            journal.event("group_batched_rollout",group_index=group_index,**batch_info)
            del backend;torch.cuda.empty_cache()
        else:
            for index in range(args.group_size):
                if time.monotonic()>=work_deadline or deadline.requested_stop:break
                seed=args.seed+group_index*args.group_size+index
                torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
                responder=BehaviorResponder(model,tokenizer,torch,args,work_deadline,cancelled=lambda:deadline.requested_stop)
                began=time.monotonic()
                outcome=run_task(task,responder,max_turns=args.max_turns,max_tool_calls=args.max_tool_calls,deadline_monotonic=work_deadline)
                episode=BehaviorEpisode(outcome,tuple(responder.behavior_turns))
                if episode.token_count!=responder.generated_tokens:raise RuntimeError("sampled assistant token/logprob capture mismatch")
                episode=shape_episode(task,episode)
                episodes.append(episode);invalid=record_episode(index,episode,seed,time.monotonic()-began,"per_rollout_seed")
                del responder;torch.cuda.empty_cache()
                if invalid:break
        rewards=[episode.reward for episode in episodes]
        raw_rewards=[episode.raw_task_reward for episode in episodes]
        info={"task_id":task["id"],"family":task["family"],"group_index":group_index,"rollouts":len(episodes),
              "selection":selection,"rewards":rewards,"raw_task_rewards":raw_rewards,"shaped_training_rewards":rewards,
              "raw_nonzero_spread":False,"nonzero_spread":False,"optimizer_steps":0,"epochs":[],"reason":None}
        if batch_info is not None:info["rollout_batch"]=batch_info
        if time.monotonic()>=work_deadline or deadline.requested_stop:
            info["reason"]="deadline_before_complete_group_update";stop_reason="cooperative_deadline"
        elif invalid or len(episodes)!=args.group_size:
            info["reason"]="infrastructure_failure_or_incomplete_group";stop_reason=info["reason"]
        else:
            from agentic_factory.grpo import group_advantages
            scheduler.observe(task["family"],rewards)
            info["nonzero_spread"]=any(group_advantages(rewards))
            info["raw_nonzero_spread"]=any(group_advantages(raw_rewards))
            def after_update(epoch_row:dict):
                nonlocal updates
                updates+=1
                journal.event("grpo_optimizer_step",group_index=group_index,optimizer_step=updates,**epoch_row)
            try:
                optimized=update_group(model,optimizer,episodes,device=device,
                    epochs=min(args.optimization_epochs,args.max_updates-updates),epsilon=args.epsilon,beta=args.beta,
                    max_grad_norm=args.max_grad_norm,checkpoint_scoring=not args.no_scoring_checkpointing,
                    verify_mode=not mode_verified,old_mean_tolerance=args.old_mean_tolerance,old_max_tolerance=args.old_max_tolerance,
                    reference_context=reference_context,deadline_monotonic=work_deadline,cancelled=lambda:deadline.requested_stop,
                    after_update=after_update)
                info.update(optimized)
                if "mode_probe" in optimized:mode_verified=True;journal.event("scoring_mode_verified",**optimized["mode_probe"])
                if info["reason"] in {"behavior_logprob_max_mismatch","behavior_logprob_mean_mismatch"}:
                    mismatch_streak+=1
                    if mismatch_streak>=3:stop_reason="repeated_behavior_logprob_mismatch"
                elif info["reason"]!="identical_rewards":mismatch_streak=0
                if info["reason"] and info["reason"].startswith("deadline_"):stop_reason="cooperative_deadline"
                if info["reason"] in {"nonfinite_objective","nonfinite_gradient"}:stop_reason=info["reason"]
                if info["reason"] in {"scoring_oom_before_step","optimizer_step_oom_unconfirmed"}:stop_reason=info["reason"]
            except Exception as exc:
                info["reason"]=f"update_failed:{type(exc).__name__}";stop_reason="update_failed"
                journal.event("group_update_error",group_index=group_index,error_type=type(exc).__name__,error=str(exc)[:400])
        # Never publish uncertain weights after an optimizer/unknown update
        # failure. Prior successfully committed adapter directories survive.
        if updates-last_saved>=args.save_every and stop_reason not in {"update_failed","optimizer_step_oom_unconfirmed"}:
            try:checkpoints.append(_save_policy(model,tokenizer,journal,updates,metrics,groups+[info]));last_saved=updates
            except Exception as exc:info["checkpoint_error"]=type(exc).__name__;stop_reason="checkpoint_failed"
        groups.append(info);journal.append("groups.jsonl",info)
        journal.event("group_end",group_index=group_index,optimizer_steps_completed=updates,group_steps=info["optimizer_steps"],
                      reason=info["reason"],rewards=rewards,raw_task_rewards=raw_rewards,shaped_training_rewards=rewards,
                      raw_nonzero_spread=info["raw_nonzero_spread"],nonzero_spread=info["nonzero_spread"])
        metrics["training"]=summarize();journal.save_metrics(metrics)
        if stop_reason!="group_budget_exhausted":break
        if updates>=args.max_updates:stop_reason="update_budget_exhausted";break
    # Save every confirmed policy step that is not already checkpointed; even
    # a partially completed later epoch does not discard earlier valid steps.
    if updates>last_saved and stop_reason not in {"checkpoint_failed","update_failed","optimizer_step_oom_unconfirmed"}:
        try:checkpoints.append(_save_policy(model,tokenizer,journal,updates,metrics,groups));last_saved=updates
        except Exception as exc:stop_reason="checkpoint_failed";journal.event("checkpoint_error",type=type(exc).__name__)
    summary=summarize();journal.event("grpo_end",**summary)
    return summary


def main(argv:list[str]|None=None)->int:
    args=parse_args(argv)
    os.environ.update({"HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1","HF_DATASETS_OFFLINE":"1",
                       "HF_HUB_DISABLE_TELEMETRY":"1","TOKENIZERS_PARALLELISM":"false"})
    deadline=Deadline(args.budget_seconds,args.deadline_utc);signal.signal(signal.SIGTERM,deadline.stop);signal.signal(signal.SIGINT,deadline.stop)
    native=validate_native_manifest(args.model_dir,args.model_revision)
    source=validate_adapter_manifest(args.adapter_dir,native)
    reference=None
    if args.beta>0:
        if source["previous_native_rl"] and args.reference_adapter_dir is None:
            raise ValueError("continued native RL with beta>0 requires original frozen SFT reference adapter dir")
        args.reference_adapter_dir=args.reference_adapter_dir or args.adapter_dir
        reference=validate_adapter_manifest(args.reference_adapter_dir,native)
        if (reference["previous_native_rl"] or reference["adapter_sha256"]!=source["initial_sft_adapter_sha256"]
            or reference["manifest_sha256"]!=source["initial_sft_adapter_manifest_sha256"]):
            raise ValueError("reference adapter must be the exact original native SFT checkpoint")
    # The actual SFT selection is automatically excluded and content-bound;
    # explicit heldout/source-private exclusions add group/state/seed checks.
    sft_data=source["initial_sft_training_data"]
    selected=args.sft_selected_jsonl or Path(sft_data.get("path") or "/nonexistent-selected-sft")
    if not selected.is_file() or sha256_file(selected)!=sft_data["sha256"]:
        raise ValueError("original selected SFT JSONL missing/changed; pass --sft-selected-jsonl to its hash-identical copy")
    exclusion_paths=[selected,*args.excluded]
    tasks=[task for path in args.rl_jsonl for task in read_jsonl(path)];validate_train_pool(tasks)
    exclusions,lineage=read_exclusions(exclusion_paths)
    tasks=deterministic_queue(tasks,seed=args.seed,exclusions=exclusions)
    original_count=len(tasks)
    if not args.allow_revisit_tasks:
        consumed=set(source["consumed_train_task_ids"])
        tasks=[task for task in tasks if task["id"] not in consumed]
    if not tasks:raise ValueError("no unconsumed train tasks remain; use fresh tasks or explicit --allow-revisit-tasks")
    journal=Journal(args.output_dir)
    metrics={"version":VERSION,"status":"initializing","training":None,"train_split_only":True,
             "data":[{"path":str(path),"sha256":sha256_file(path)} for path in args.rl_jsonl],"task_count":len(tasks),"exclusions":lineage,
             "input_task_count":original_count,"skipped_consumed_tasks":original_count-len(tasks),
             "model_dir":str(args.model_dir.resolve()),"model_revision":args.model_revision,
             "model_config_sha256":native["config_sha256"],"native_checkpoint":native,"input_adapter":source,"reference_adapter":reference,
             "sft_selected_data_excluded":{"path":str(selected),"sha256":sft_data["sha256"]},
             "objective":"token-wise clipped GRPO, group-standardized advantages, actual frozen HF behavior token logprobs",
             "reference_kl":"disabled (beta=0)" if args.beta==0 else "sampled-token k3 estimate from fixed reference adapter",
             "sampling":"T=1 raw categorical; no top-k/top-p filtering or repetition transforms; isolated generation defaults",
             "rollout_cache":not args.rollout_no_cache,
             "rollout_batch_size":args.rollout_batch_size,
             "parallel_reward_shaping":{"enabled":bool(args.parallel_reward_weight),"version":PARALLEL_REWARD_VERSION,
                 "weight":args.parallel_reward_weight,"scope":"original train-only V3 calendar, budget and dependency; exact local read schema, verified complete trace, no extra/duplicate/failed reads",
                 "formula":"eligible: (1-w)*raw + w*proven_read_efficiency; otherwise raw",
                 "raw_vs_shaped":"rollout reward/pass and rollout_mean_reward remain raw; optimizer, group rewards and adaptive scheduler use shaped training reward only",
                 "caveat":"Standardized within-group advantages can amplify small efficiency differences among equally successful traces; evaluate independently using raw verifier"},
             "checkpoint_note":"adapter-only with consumed task lineage; optimizer/RNG/curriculum exact resume not implemented",
             "quality_note":"Training rollout rewards do not establish held-out improvement.",
             "args":{k:([str(x) for x in v] if isinstance(v,list) else str(v) if isinstance(v,Path) else v) for k,v in vars(args).items()}}
    journal.save_metrics(metrics)
    try:
        if args.audit_only:
            metrics["status"]="audit_only_passed";journal.event("preflight",status=metrics["status"],tasks=len(tasks));return 0
        import torch
        if torch.cuda.device_count()<args.min_gpus:raise RuntimeError("insufficient explicitly selected GPUs")
        torch.manual_seed(args.seed);random.seed(args.seed)
        if deadline.remaining()<=args.reserve_save_seconds:metrics["status"]="deadline_before_model_load";return 0
        model,tokenizer=load_model(args,torch,journal)
        precision=getattr(model,"_pilot_precision_note",None)
        if precision!="native checkpoint loaded BF16":raise RuntimeError("native BF16 source required; quantized/decompressed checkpoints rejected")
        metrics["precision_note"]=precision
        if deadline.remaining()<=args.reserve_save_seconds:metrics["status"]="deadline_after_model_load";return 0
        tasks,prompt_audit=fit_initial_prompts(tasks,tokenizer,max_seq_len=args.max_seq_len,max_new_tokens=args.max_new_tokens,
                                              deadline=deadline,reserve=args.reserve_save_seconds)
        metrics["prompt_audit"]=prompt_audit;journal.event("prompt_audit",**prompt_audit)
        if not tasks:raise RuntimeError("all initial task prompts exceed rollout context budget")
        model,params,adapter,ref_context=_attach_policy(model,torch,args,journal);metrics["adapter"]=adapter
        metrics["training"]=train(model,tokenizer,params,torch,tasks,args,deadline,journal,metrics,ref_context)
        if args.beta>0 and deadline.remaining()>10 and not deadline.requested_stop:
            metrics["reference_state_after_training"]=verify_loaded_adapter(model,torch,args.reference_adapter_dir,REFERENCE)
        stop=metrics["training"]["stop_reason"]
        metrics["status"]="completed" if stop in {"group_budget_exhausted","update_budget_exhausted","task_pool_exhausted","cooperative_deadline"} else stop
        return 0 if metrics["status"]=="completed" else 1
    except Exception as exc:
        metrics["status"]="error";metrics["error_type"]=type(exc).__name__;journal.event("error",error_type=type(exc).__name__,error=str(exc)[:400]);return 1
    finally:journal.save_metrics(metrics)


if __name__=="__main__":raise SystemExit(main())
