#!/usr/bin/env python3
"""Explicit opt-in compressed-tensors AWQ + PEFT LoRA offline V3 teacher.

Separate from the original HF dequantized and vLLM base-only paths.
Eight new benign first-turn prompts MUST complete native parsing and return
matching LoRA request metadata before any replay-gated train collection.
No HTTP, real tool dispatch, model downloads, answer/eval data to model, or
automatic fallback. This experimental path still requires actual GPU testing.
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
from pathlib import Path
import signal
import time
from datetime import datetime, timezone
from collections import Counter
from typing import Any

from agentic_factory.environment_v3 import VERSION as V3, TOOLS
from agentic_factory.factory import atomic_text, canonical, read_jsonl
from agentic_factory.teacher_collection import BackendFailure, collect_teacher, export_teacher, audit_teacher_export
from scripts.qwen_pilot import render, parse_qwen_response, qwen_eos_ids, sha256_file
from scripts.smoke_vllm_native import audit_lora_config, fixtures, safetensors_header, lora_key

REPO = "cyankiwi/Qwen3.8-27B-AWQ-INT4"
REVISION = "e3a700906e6a73ba4290b1873dc2ba8198527ab5"
VERIFIED_SHA256 = "4f67cb29ba52fd3babbf9626eeb62ff84325d866796c96dcac32b819eb65c6e5"
CONFIG_SHA256 = "8a4c7cc94e338329a92ec9a1bb78cbd86f936de1c26aa82af90361ed5d3ef6a7"
# Exact original teacher-protocol-adapter-v1 artifacts, produced by the HF
# dequantized teacher's 80-step training job. No eval metrics file needed.
ADAPTER_CONFIG_SHA256 = "44ed1b6913dd6d02f3b2814744aaaae0b0256dc92f1667321540dfcf57e39d35"
ADAPTER_SHA256 = "e8a86bd8cf3caf6e6bfffcc9bc0c30b2db8d40e6373ede1913e4bc9b5193fdd0"
BACKEND_ID = "vllm-0.23.0-offline-qwen-nonthinking-compressed-tensors-awq-lora-v1"
PRECISION = ("Verified compressed-tensors AWQ INT4 W4A16 asymmetric group32 source; "
             "vLLM native compressed-tensors BF16 activation inference with separate BF16 LoRA "
             "cast from the pinned FP32 adapter trained on HF-dequantized AWQ. Original quantization "
             "loss retained; not native BF16 source and not HF-dequantized inference.")


def logical_target_shapes(config: dict, *, tp=2) -> dict:
    """Validate the exact pinned AWQ scheme and derive logical projections.

    This does not infer a vLLM runtime/kernel support claim.
    """
    if (config.get("model_type") != "qwen3_5"
        or config.get("architectures") != ["Qwen3_5ForConditionalGeneration"]):
        raise ValueError("expected Qwen3.5-family dense teacher architecture")
    q=config.get("quantization_config") or {}
    groups=q.get("config_groups") or {}
    if (q.get("quant_method")!="compressed-tensors" or q.get("format")!="pack-quantized"
        or q.get("quantization_status")!="compressed" or set(groups)!={"group_0"}):
        raise ValueError("teacher is not the pinned compressed-tensors pack-quantized source")
    g=groups["group_0"];w=g.get("weights") or {}
    if (g.get("targets")!=["Linear"] or g.get("format")!="pack-quantized"
        or g.get("input_activations") is not None or g.get("output_activations") is not None
        or w.get("num_bits")!=4 or w.get("type")!="int" or w.get("strategy")!="group"
        or w.get("symmetric") is not False or w.get("group_size")!=32
        or w.get("dynamic") is not False or w.get("actorder") is not None):
        raise ValueError("expected weight-only asymmetric static INT4 group32, no activation quantization")
    t=config["text_config"]
    required={"hidden_size":5120,"intermediate_size":17408,"num_hidden_layers":64,
              "num_attention_heads":24,"num_key_value_heads":4,"head_dim":256,
              "attn_output_gate":True,"dtype":"bfloat16"}
    if any(t.get(k)!=v for k,v in required.items()) or t.get("layer_types") != (["linear_attention"]*3+["full_attention"])*16:
        raise ValueError("unexpected gated-GQA dense text model geometry")
    if len(t["layer_types"])!=64:
        raise ValueError("expected 64 hybrid layers")
    h,inter,heads,kv,hd=t["hidden_size"],t["intermediate_size"],t["num_attention_heads"],t["num_key_value_heads"],t["head_dim"]
    targets={}
    for i,typ in enumerate(t["layer_types"]):
        prefix=f"model.language_model.layers.{i}."
        m={"mlp.down_proj":(h,inter),"mlp.gate_proj":(inter,h),"mlp.up_proj":(inter,h)}
        if typ=="full_attention":
            m.update({"self_attn.o_proj":(h,heads*hd),"self_attn.q_proj":(2*heads*hd,h),"self_attn.v_proj":(kv*hd,h)})
        for name,(out,inp) in m.items():
            path=prefix+name
            # For either row/column TP, dimensions and asymmetric groups must
            # remain divisible in a shard. This is conservative, not a kernel test.
            if out%tp or inp%(tp*32) or out%(tp*8):
                raise ValueError("teacher projection does not align with TP/group/pack geometry")
            if path in q.get("ignore",[]):
                raise ValueError("expected LoRA-target base projection is quantization-ignored")
            targets[path+".weight"]=(out,inp)
    if len(targets)!=240:
        raise ValueError("expected all 240 audited language projections")
    return targets


def audit_adapter(adapter_dir:Path, config:dict) -> dict:
    targets=logical_target_shapes(config)
    if (sha256_file(adapter_dir/"adapter_config.json")!=ADAPTER_CONFIG_SHA256
        or sha256_file(adapter_dir/"adapter_model.safetensors")!=ADAPTER_SHA256):
        raise ValueError("not the original pinned teacher-protocol-adapter-v1 artifact")
    cfg=json.loads((adapter_dir/"adapter_config.json").read_text())
    if not str(cfg.get("base_model_name_or_path","")).endswith("/Qwen3.8-27B-AWQ-INT4"):
        raise ValueError("teacher adapter base path identity mismatch")
    return {**audit_lora_config(adapter_dir, targets), "adapter_sha256":ADAPTER_SHA256,
            "config_sha256":ADAPTER_CONFIG_SHA256,
            "training_source":"80-step PEFT teacher-protocol-adapter-v1 on HF-dequantized AWQ teacher"}


def audit_teacher(model_dir:Path, adapter_dir:Path, check_budget=lambda:None) -> dict:
    """Rehash the complete pinned AWQ local snapshot; no weight deserialization."""
    manifest_path=model_dir/"verified-teacher.json"
    if sha256_file(manifest_path)!=VERIFIED_SHA256:
        raise ValueError("AWQ verified-teacher manifest SHA mismatch")
    ck=json.loads(manifest_path.read_text())
    if (ck.get("repo"),ck.get("revision"),ck.get("license"))!=(REPO,REVISION,"apache-2.0"):
        raise ValueError("wrong pinned teacher identity/license")
    seen={}
    started=time.monotonic()
    for item in ck["files"]:
        check_budget()
        name=item["name"];file=model_dir/name
        if Path(name).name!=name or name in seen or not file.is_file() or file.stat().st_size!=item["size"] or sha256_file(file)!=item["sha256"]:
            raise ValueError(f"teacher snapshot file size/hash mismatch: {name}")
        seen[name]=item
    shards={x for x in seen if x.endswith(".safetensors")}
    if len(shards)!=5 or {p.name for p in model_dir.glob("*.safetensors")}!=shards:
        raise ValueError("unexpected AWQ checkpoint shard set")
    if seen["config.json"]["sha256"]!=CONFIG_SHA256:
        raise ValueError("AWQ config SHA mismatch")
    config=json.loads((model_dir/"config.json").read_text())
    target_shapes=logical_target_shapes(config)
    weight_map=json.loads((model_dir/"model.safetensors.index.json").read_text())["weight_map"]
    if set(weight_map.values())!=shards:
        raise ValueError("AWQ index/shard mismatch")
    count=0
    headers={s:safetensors_header(model_dir/s) for s in shards}
    # Verify actual compressed keys at every target, instead of treating an
    # AWQ model name as proof. Header layout is deliberately limited to this
    # pinned compressed-tensors W4 grouped packing; no format rewriting.
    for weight,(out,inp) in target_shapes.items():
        prefix=weight[:-len(".weight")]
        required={
            ".weight_packed":([out,inp//8],{"I32"}),
            ".weight_scale":([out,inp//32],{"BF16","F16","F32"}),
            ".weight_shape":([2],{"I64","I32"}),
        }
        for suf,(shape,dtypes) in required.items():
            name=prefix+suf
            item=headers[weight_map[name]][name]
            if item["shape"]!=shape or item["dtype"] not in dtypes:
                raise ValueError("unexpected compressed target header: "+name)
        # Asymmetric zero-point keys must exist, without assuming whether a
        # pack-quantized publisher stores original or packed zero-point dtype.
        zp=prefix+".weight_zero_point"
        z=headers[weight_map[zp]][zp]
        if z["dtype"] not in {"I8","I32","U8"} or len(z["shape"])!=2:
            raise ValueError("unexpected asymmetric target zero-point header: "+zp)
        count+=1
    return {"repo":REPO,"revision":REVISION,"manifest_sha256":VERIFIED_SHA256,
            "full_snapshot_rehash":True,"weight_shards":len(shards),
            "bytes":sum(m["size"] for m in seen.values()),"actual_packed_targets":count,
            "config_sha256":CONFIG_SHA256,"tokenizer_sha256":seen["tokenizer.json"]["sha256"],
            "audit_seconds":round(time.monotonic()-started,3),"adapter":audit_adapter(adapter_dir,config)}


def validate_v3_tools(tools:list[dict]) -> None:
    names=[]
    if not isinstance(tools,list) or not tools:
        raise ValueError("V3 tool list required")
    for tool in tools:
        name=tool["function"]["name"]
        if name not in TOOLS or canonical(tool)!=canonical(TOOLS[name]):
            raise ValueError("non-V3 or modified tool schema")
        names.append(name)
    if len(set(names))!=len(names):
        raise ValueError("duplicated tool schema")


def validate_v3_tasks(tasks:list[dict]) -> None:
    if not tasks or any(t.get("split")!="train" or t.get("environment_version")!=V3
                        or t.get("provenance",{}).get("source")!=V3
                        or t.get("provenance",{}).get("synthetic") is not True
                        or t.get("tool_scope")!={}
                        for t in tasks):
        raise ValueError("experimental collector accepts only private V3 synthetic train tasks with read-only scope")
    for t in tasks:
        validate_v3_tools(t["tools"])


def engine_kwargs(a) -> dict:
    return dict(model=str(a.model_dir.resolve()),tokenizer=str(a.model_dir.resolve()),
        trust_remote_code=False,model_impl="vllm",load_format="safetensors",
        quantization="compressed-tensors",dtype="bfloat16",tensor_parallel_size=2,
        distributed_executor_backend="mp",gpu_memory_utilization=a.gpu_memory_utilization,
        max_model_len=4096,max_num_seqs=a.batch_size,max_num_batched_tokens=4096,
        language_model_only=True,limit_mm_per_prompt={"image":0,"video":0},
        enforce_eager=True,disable_log_stats=True,enable_prefix_caching=False,
        generation_config="vllm",seed=a.seed,enable_lora=True,max_lora_rank=16,
        max_loras=1,max_cpu_loras=1,lora_dtype="bfloat16")


def verify_runtime_config(engine) -> dict:
    c=engine.llm_engine.vllm_config
    m=c.model_config;l=c.lora_config
    result={"quantization":m.quantization,"model_impl":m.model_impl,"dtype":str(m.dtype),
            "lora_dtype":str(l.lora_dtype),"max_lora_rank":l.max_lora_rank,
            "quant_config_class":type(c.quant_config).__name__}
    if (result["quantization"]!="compressed-tensors" or result["model_impl"]!="vllm"
        or result["dtype"]!="torch.bfloat16" or result["lora_dtype"]!="torch.bfloat16"
        or result["max_lora_rank"]!=16 or c.quant_config is None):
        raise RuntimeError("unexpected actual engine quantization/LoRA configuration")
    return result


def parse_actual_output(output,prompt,tools,tokenizer,eos,expected_lora,max_tokens):
    """Validate vLLM request identity then parse only the actual output IDs."""
    if list(output.prompt_token_ids or [])!=prompt["prompt_token_ids"] or output.finished is not True or len(output.outputs)!=1:
        raise RuntimeError("vLLM output did not bind a completed original prompt")
    x=output.outputs[0];ids=list(x.token_ids)
    if len(ids)>max_tokens or any(type(i) is not int or i<0 for i in ids):
        raise RuntimeError("invalid actual output token IDs")
    meta=[lora_key(v) for v in (getattr(output,"lora_request",None),getattr(x,"lora_request",None)) if v is not None]
    if not meta or any(v!=lora_key(expected_lora) for v in meta):
        raise RuntimeError("missing or mismatched vLLM adapter acknowledgment")
    info={"prompt_tokens":len(prompt["prompt_token_ids"]),"generated_tokens":len(ids),
          "finish_reason":x.finish_reason,"stop_reason":x.stop_reason,
          "native_eos_tokens_in_output":[i for i in ids if i in eos],
          "lora_acknowledged":True,"parse_ok":False}
    if x.finish_reason!="stop" or not ids:
        return BackendFailure("policy"),info
    try:
        text=tokenizer.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
        parsed=parse_qwen_response(text,tools)
        info.update(parse_ok=True,native_kind="tool_call" if parsed.get("tool_calls") else "json_final")
        return parsed,info
    except Exception:
        return BackendFailure("policy"),info


class AwqLoraBackend:
    def __init__(self,a):
        import torch,transformers,vllm
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams
        from vllm.lora.request import LoRARequest
        if (vllm.__version__!="0.23.0" or transformers.__version__!="5.8.0"
            or not torch.__version__.startswith("2.11.0+") or torch.version.cuda!="13.0"):
            raise RuntimeError("use the verified 102 vLLM 0.23 / Torch 2.11 CUDA13 / Transformers 5.8 venv")
        if not torch.cuda.is_available() or torch.cuda.device_count()!=2:
            raise RuntimeError("exactly two assigned CUDA devices required")
        for i in range(2):
            p=torch.cuda.get_device_properties(i)
            free,total=torch.cuda.mem_get_info(i)
            if "A100" not in p.name or (p.major,p.minor)!=(8,0) or free<total*a.gpu_memory_utilization:
                raise RuntimeError("TP2 free A100 SM80 preflight failed")
        self.a=a;self.SamplingParams=SamplingParams
        self.tokenizer=AutoTokenizer.from_pretrained(str(a.model_dir.resolve()),local_files_only=True,trust_remote_code=False,use_fast=True)
        self.eos=qwen_eos_ids(self.tokenizer)
        self.adapter=LoRARequest(f"v3-teacher-protocol-{ADAPTER_SHA256[:12]}",1,str(a.adapter_dir.resolve()))
        self.config=engine_kwargs(a)
        t=time.monotonic();self.engine=LLM(**self.config)
        self.load_seconds=round(time.monotonic()-t,3)
        self.runtime=verify_runtime_config(self.engine)
        self.reset_stats()

    def reset_stats(self):
        self.calls=0;self.requests=0;self.tokens=0;self.seconds=0.;self.failures=0;self.last_rows=[]

    def __call__(self,requests,deadline):
        result=[BackendFailure("policy") for _ in requests];prepared=[];indices=[];params=[]
        self.last_rows=[]
        if deadline is not None and time.monotonic()>=deadline:
            return [BackendFailure("deadline") for _ in requests]
        for i,r in enumerate(requests):
            if set(r)!={"messages","tools"}:
                raise ValueError("model requests must contain public messages/tools only")
            validate_v3_tools(r["tools"])
            try:
                text=render(self.tokenizer,r["messages"],r["tools"],generation=True)
                ids=list(self.tokenizer(text,add_special_tokens=False)["input_ids"])
                if not ids or len(ids)+self.a.max_tokens>4096:
                    continue
                seed=int(hashlib.sha256(canonical(r).encode()).hexdigest()[:8],16)^self.a.seed
                params.append(self.SamplingParams(temperature=0,top_p=1,top_k=0,min_p=0,
                   max_tokens=self.a.max_tokens,stop_token_ids=self.eos,seed=seed,
                   skip_special_tokens=False,detokenize=True,spaces_between_special_tokens=False))
                prepared.append({"prompt_token_ids":ids});indices.append(i)
            except Exception:
                continue
        if not prepared:return result
        self.calls+=1;self.requests+=len(prepared);started=time.monotonic()
        try:
            outputs=self.engine.generate(prepared,params,lora_request=self.adapter,use_tqdm=False)
            if len(outputs)!=len(prepared) or len({o.request_id for o in outputs})!=len(prepared):
                raise RuntimeError("vLLM output cardinality/request ID mismatch")
            # Validate all identities first. If ANY adapter/request mismatch
            # occurs the entire batch is infrastructure-failed, not accepted.
            parsed=[]
            for i,p,o in zip(indices,prepared,outputs):
                value,row=parse_actual_output(o,p,requests[i]["tools"],self.tokenizer,self.eos,self.adapter,self.a.max_tokens)
                parsed.append((i,value,row))
            for i,value,row in parsed:
                self.tokens+=row["generated_tokens"]
                self.last_rows.append({"input_index":i,**row})
                result[i]=value
        except Exception as exc:
            self.failures+=1
            self.last_rows=[]
            print(json.dumps({"event":"experimental_awq_lora_engine_error","type":type(exc).__name__,"message":str(exc)[:400]},ensure_ascii=False),flush=True)
            for i in indices:result[i]=BackendFailure("infrastructure")
        finally:self.seconds+=time.monotonic()-started
        if self.calls%10==0 or self.calls==1:
            print(json.dumps({"event":"experimental_awq_lora_batch",**self.stats()},ensure_ascii=False),flush=True)
        return result

    def stats(self):
        return {"calls":self.calls,"requests":self.requests,"generated_tokens":self.tokens,
                "engine_seconds":round(self.seconds,3),"tokens_per_second":round(self.tokens/max(self.seconds,.001),3),
                "engine_failures":self.failures}


def run(a):
    """Called only by an explicit experimental branch of the old CLI."""
    if (a.backend!="vllm" or a.adapter_dir is None or a.tp!=2 or a.max_model_len!=4096
        or a.temperature!=0 or a.thinking or not a.enforce_eager
        or not 8<=a.batch_size<=32 or not 1<=a.max_tokens<=512
        or not .70<=a.gpu_memory_utilization<=.92):
        raise ValueError("experimental AWQ LoRA requires vLLM, pinned adapter, TP2, eager, 4096 context, greedy nonthinking, batch8..32, max_tokens<=512")
    if a.vllm_awq_lora_smoke_only and a.tasks_file is not None:
        raise ValueError("smoke-only reads NO task file")
    if not a.vllm_awq_lora_smoke_only and a.tasks_file is None:
        raise ValueError("actual collection needs explicit V3 synthetic train tasks file")
    visible=os.environ.get("CUDA_VISIBLE_DEVICES","").split(",")
    if len(visible)!=2 or len(set(visible))!=2 or not all(x.strip() for x in visible):
        raise ValueError("explicitly assign two free distinct GPUs")
    os.environ.update({"HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1","HF_DATASETS_OFFLINE":"1",
        "HF_HUB_DISABLE_TELEMETRY":"1","TOKENIZERS_PARALLELISM":"false","VLLM_NO_USAGE_STATS":"1",
        "DO_NOT_TRACK":"1","VLLM_WORKER_MULTIPROC_METHOD":"spawn"})
    a.output_dir.mkdir(parents=True,exist_ok=True)
    stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    report_path=a.output_dir/("vllm-awq-lora-preflight-"+stamp+".json")
    end=time.monotonic()+a.budget_seconds;cancelled=[False];backend=None
    def stop(*_):cancelled[0]=True
    signal.signal(signal.SIGINT,stop);signal.signal(signal.SIGTERM,stop)
    def check_budget():
        if cancelled[0] or time.monotonic()>=end:raise TimeoutError("cooperative deadline reached")
    report={"status":"validating","actual_gpu_smoke_completed":False,"scope":"experimental compressed AWQ + adapter; no benchmark"}
    def save():atomic_text(report_path,json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    save()
    try:
        report["source_audit"]=audit_teacher(a.model_dir,a.adapter_dir,check_budget);save()
        check_budget()
        tasks=[] if a.vllm_awq_lora_smoke_only else list(read_jsonl(a.tasks_file))
        if tasks:validate_v3_tasks(tasks)
        if not a.vllm_awq_lora_smoke_only and not tasks:raise ValueError("empty V3 train queue")
        report.update(status="engine_initializing",engine_config=engine_kwargs(a));save()
        backend=AwqLoraBackend(a)
        report.update(status="smoke_generating",runtime_config=backend.runtime,load_seconds=backend.load_seconds);save()
        check_budget()
        rows=fixtures()
        inputs=[{"messages":x["messages"],"tools":x["tools"]} for x in rows]
        generated=backend(inputs,end)
        summary={"fixture_sha256":hashlib.sha256(canonical(rows).encode()).hexdigest(),
                 "requests":len(inputs),"actual_rows":backend.last_rows,"stats":backend.stats(),
                 "native_protocol_ok":sum(isinstance(x,dict) for x in generated),
                 "failure_counts":dict(Counter(x.kind for x in generated if isinstance(x,BackendFailure)))}
        report["smoke"]=summary
        report["actual_gpu_smoke_completed"]=len(backend.last_rows)==8
        save()
        if summary["native_protocol_ok"]!=8 or not report["actual_gpu_smoke_completed"]:
            raise RuntimeError("strict eight-request AWQ-LoRA native smoke failed; no collection started")
        check_budget()
        report["status"]="smoke_completed";save()
        if a.vllm_awq_lora_smoke_only:return 0
        check_budget()
        # All provenance fields fit the existing immutable collector lineage
        # contract. This backend ID deliberately differs from the old HF run.
        audit=report["source_audit"]
        provenance={"source":"local_open_weight_model","training_use_authorized":True,
            "model_id":REPO,"model_revision":REVISION,"license":"Apache-2.0",
            "backend_id":BACKEND_ID,"precision":PRECISION,"adapter_sha256":ADAPTER_SHA256,
            "model_config_sha256":audit["config_sha256"],"tokenizer_sha256":audit["tokenizer_sha256"],
            "sampling_policy":canonical({"temperature":0,"top_p":1,"top_k":0,"min_p":0,"seed":a.seed,
                "max_tokens":a.max_tokens,"max_model_len":4096,"nonthinking":True,"tp":2,
                "eager":True,"batch_size":a.batch_size,"prefix_cache":False,"lora_dtype":"bfloat16",
                "quantization":"compressed-tensors","teacher_manifest_sha256":VERIFIED_SHA256})}
        report.update(status="collecting",provenance=provenance);save()
        backend.reset_stats()
        collection=collect_teacher(a.output_dir,tasks,provenance,backend,seed=a.seed,
             excluded_paths=a.excluded,max_turns=a.max_turns,max_tool_calls=24,
             max_infrastructure_failures=3,workers=a.workers,batch_size=a.batch_size,batch_wait_ms=60,
             max_new_attempts=a.max_new_attempts,deadline_monotonic=end,cancelled=lambda:cancelled[0])
        manifest=export_teacher(a.output_dir);audit_export=audit_teacher_export(a.output_dir)
        out={"collection":collection,"backend":backend.stats(),"manifest":manifest,"audit":audit_export,
             "awq_lora_preflight":report_path.name}
        atomic_text(a.output_dir/"last-run-summary.json",json.dumps(out,ensure_ascii=False,indent=2)+"\n")
        report["status"]="collection_returned";save()
        return 0
    except Exception as exc:
        report["status"]="failed";report["error"]=f"{type(exc).__name__}: {str(exc)[:1000]}";save()
        print(json.dumps({"event":"experimental_awq_lora_failed","report":str(report_path),"error":report["error"]},ensure_ascii=False),flush=True)
        return 2
    finally:
        if backend is not None:del backend
        gc.collect()
