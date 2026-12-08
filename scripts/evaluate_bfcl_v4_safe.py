#!/usr/bin/env python3
"""Evaluate native BF16 Qwen adapters on the frozen benign BFCL V4 AST subset.

Official score function and source rows from hash-pinned release; local native
XML inference and typed-parser bridge. No tools are executed.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import sys
import time
from typing import Any

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from agentic_factory.bfcl_official import (
    VERSION,COMMIT,WHEEL,WHEEL_SHA256,CATEGORIES,official_functions,source_rows,
    native_tools,score_calls,json_lines,sha256,
)
from agentic_factory.native_function_calls import parse_native_function_calls

PINNED_MANIFEST_SHA256 = "9068f716da435184ab3c05edb1dff4f147d1fc03966561cf836563527a3b7ea9"
RUN_VERSION = "bfcl-v4-frozen-benign-ast-native-qwen-v1"
PROTOCOL = {"enable_thinking":False,"do_sample":False,"temperature":0,
            "max_seq_len":8192,"max_new_tokens":512,"padding_side":"left",
            "scorer":"official BFCL 2025.12.17 Python AST",
            "tool_execution":False}


def canonical(v):
    return json.dumps(v,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False)


def atomic_text(path,text):
    tmp=path.with_suffix(path.suffix+".partial")
    with tmp.open("w",encoding="utf-8") as fh:
        fh.write(text);fh.flush();os.fsync(fh.fileno())
    os.replace(tmp,path)


class Journal:
    def __init__(self, directory): self.directory=directory
    def event(self,kind,**fields):
        row={"event":kind,"utc":datetime.now(timezone.utc).isoformat(),**fields}
        with (self.directory/"events.jsonl").open("a",encoding="utf-8") as f:
            f.write(canonical(row)+"\n")
        print(canonical(row),flush=True)


def fixture_native_calls(row,ground_truth):
    """Only for CPU checker audit: construct a known accepted fixture in memory."""
    def choose_item(v):
        if isinstance(v,dict):
            return {k:choose_item(next((x for x in choices if x!=""),"")) for k,choices in v.items()}
        if isinstance(v,list) and v and isinstance(v[0],dict):
            return [choose_item(x) for x in v]
        return v
    req={f["name"]:f["parameters"]["required"] for f in row["function"]}
    blocks=[]
    for call in ground_truth:
        for name,params in call.items():
            t=["<tool_call>","<function="+name.replace(".","_")+">"]
            for key,values in params.items():
                if key not in req[name] and "" in values:
                    continue
                value=choose_item(next((v for v in values if v!=""),""))
                raw=value if isinstance(value,str) else json.dumps(value,ensure_ascii=False,allow_nan=False)
                t.extend([f"<parameter={key}>",raw,"</parameter>"])
            t.extend(["</function>","</tool_call>"]);blocks.append("\n".join(t))
    return "\n".join(blocks)


def load_frozen_plan(plan: Path, wheel: Path, *, verify_gold_fixtures=False):
    """Check pinned dataset, official source bytes and complete row lineage."""
    if sha256(plan/"manifest.json")!=PINNED_MANIFEST_SHA256:
        raise ValueError("BFCL preregistered manifest SHA mismatch")
    m=json.loads((plan/"manifest.json").read_text())
    if m["release"]!=VERSION or m["upstream_commit"]!=COMMIT or m["upstream_wheel_sha256"]!=WHEEL_SHA256:
        raise ValueError("BFCL release mismatch")
    for name,meta in m["files"].items():
        p=plan/name
        if p.stat().st_size!=meta["bytes"] or sha256(p)!=meta["sha256"]:
            raise ValueError("frozen BFCL file changed")
    official=official_functions(wheel)
    if m["upstream_scoring_source_sha256"]!=official.source_hashes:
        raise ValueError("official BFCL scoring source changed")
    # Questions and answers remain separate. Answers are never inserted into
    # task prompt, tool schema, or model input.
    questions=json_lines((plan/"questions.jsonl").read_bytes())
    gold=json_lines((plan/"answers.evaluation-only.jsonl").read_bytes())
    ids=[r["id"] for r in questions]
    assert ids==[r["id"] for r in gold]==m["ordered_task_ids"]
    assert len(ids)==len(set(ids))==m["rows"]==711
    assert dict(Counter(r["category"] for r in questions))=={k:v["selected"] for k,v in m["categories"].items()}
    upstream={}
    for category in CATEGORIES:
        raw,truth=source_rows(wheel,category)
        upstream[category]=({r["id"]:r for r in raw},truth)
    reqs=[]
    for q,g in zip(questions,gold):
        rows,truth=upstream[q["category"]]
        if {k:v for k,v in q.items() if k!="category"}!=rows[q["id"]] or truth[q["id"]]!=g["ground_truth"]:
            raise ValueError("selected question/gold differs from official source")
        tools=native_tools(official,q["function"])
        reqs.append({"id":q["id"],"category":q["category"],"messages":q["question"][0],"tools":tools})
        if verify_gold_fixtures:
            fixture=fixture_native_calls(q,g["ground_truth"])
            parsed=parse_native_function_calls(fixture,tools)
            res=score_calls(official,q["category"],q["function"],g["ground_truth"],parsed["tool_calls"])
            if not res["valid"]:
                raise ValueError(f"official checker fixture failed: {q['id']}")
    return m,official,questions,gold,reqs


def results_summary(rows, manifest):
    per={}
    for category in CATEGORIES:
        selected=[r for r in rows if r["category"]==category]
        passed=sum(r["passed"] for r in selected);n=len(selected)
        per[category]={"planned":manifest["categories"][category]["selected"],"attempted":n,
                       "passed":passed,"accuracy":passed/n if n else None,
                       "statuses":dict(Counter(r["status"] for r in selected))}
    n=len(rows);passed=sum(r["passed"] for r in rows)
    return {"planned":manifest["rows"],"attempted":n,"passed":passed,
            "accuracy":passed/n if n else None,
            "subset_macro_category_accuracy":sum(x["accuracy"] for x in per.values())/len(per) if all(x["accuracy"] is not None for x in per.values()) else None,
            "categories":per,"statuses":dict(Counter(r["status"] for r in rows)),
            "length_limit_rows":sum(bool(r.get("length_limit")) for r in rows),
            "generated_tokens":sum(r["generated_tokens"] for r in rows),
            "actual_prompt_tokens":sum(r["prompt_tokens"] for r in rows)}


def score_prediction(official,q,g,req,raw,*,prompt_tokens,generated_tokens,length_limit):
    result={"id":q["id"],"category":q["category"],"prompt_tokens":prompt_tokens,
            "generated_tokens":generated_tokens,"length_limit":bool(length_limit),"response":raw}
    try:
        parsed=parse_native_function_calls(raw,req["tools"])
    except (ValueError,TypeError) as e:
        return {**result,"status":"parse_error","passed":False,
                "checker_error_type":"native_xml_or_argument_parse_error","tool_calls":[]}
    calls=parsed["tool_calls"]
    # A valid direct text answer is a wrong result for this positive-call subset.
    # Unchanged official AST checker handles name, argument, value, and count.
    checked=score_calls(official,q["category"],q["function"],g["ground_truth"],calls)
    if not isinstance(checked,dict) or type(checked.get("valid")) is not bool:
        raise ValueError("official AST checker returned malformed score")
    return {**result,"status":"passed" if checked["valid"] else ("no_call" if not calls else "rejected"),
            "passed":checked["valid"],"checker_error_type":checked.get("error_type"),
            "tool_calls":calls}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan-dir",type=Path,required=True)
    p.add_argument("--wheel",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--model-dir",type=Path)
    p.add_argument("--adapter-dir",type=Path)
    p.add_argument("--phase",choices=("base","sft","rl"),default="base")
    p.add_argument("--batch-size",type=int,default=8)
    p.add_argument("--max-memory-gib",type=int,default=32)
    p.add_argument("--budget-seconds",type=float,default=10800)
    p.add_argument("--reserve-seconds",type=float,default=60)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--audit-only",action="store_true")
    a=p.parse_args()
    if not 1<=a.batch_size<=64 or not 10<=a.max_memory_gib<=80: p.error("invalid batch/memory budget")
    if a.budget_seconds<=a.reserve_seconds or a.reserve_seconds<30: p.error("invalid finite budget")
    if not a.audit_only and (not a.model_dir or (a.phase=="base")!=(a.adapter_dir is None)):
        p.error("supply model-dir and native adapter for sft/rl; base needs no adapter")
    begin=time.monotonic();deadline=begin+a.budget_seconds
    stopped=False
    def stop(*_):
        nonlocal stopped
        stopped=True
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    out=a.output_dir
    out.mkdir(parents=True,exist_ok=True);journal=Journal(out)
    m,official,questions,gold,reqs=load_frozen_plan(a.plan_dir,a.wheel,verify_gold_fixtures=a.audit_only)
    if a.audit_only:
        if any(out.iterdir()):raise FileExistsError("audit output directory must be empty")
        report={"status":"audit_only_passed","rows":len(questions),"official_gold_fixture_passed":len(questions),
                "manifest_sha256":PINNED_MANIFEST_SHA256,"model_inference":False,"scorer_source_hashes":official.source_hashes}
        atomic_text(out/"metrics.json",json.dumps(report,indent=2)+"\n")
        print(canonical(report),flush=True)
        return 0
    # CPU lineage verification prior to GPU allocation.
    from qwen_native_sft import validate_native_checkpoint
    from qwen_native_grpo import validate_adapter_manifest,isolated_generation_config
    from qwen_pilot import load_model,qwen_eos_ids
    base=validate_native_checkpoint(a.model_dir,cancelled=lambda:stopped or time.monotonic()>=deadline-a.reserve_seconds)
    adapter=validate_adapter_manifest(a.adapter_dir,base) if a.adapter_dir else None
    if adapter and adapter["previous_native_rl"]!=(a.phase=="rl"):
        raise ValueError("adapter checkpoint phase mismatch")
    signature={"version":RUN_VERSION,"manifest_sha256":PINNED_MANIFEST_SHA256,
               "phase":a.phase,"base_manifest_sha256":base["manifest_sha256"],
               "model_revision":base["revision"],"adapter_sha256":adapter["adapter_sha256"] if adapter else None,
               "protocol":PROTOCOL,"batch_size":a.batch_size,"max_memory_gib":a.max_memory_gib,
               "cuda_visible_devices":os.environ.get("CUDA_VISIBLE_DEVICES")}
    path=out/"run-config.json";batches=out/"batches"
    if a.resume:
        if not path.is_file() or json.loads(path.read_text())!=signature: raise ValueError("resume signature mismatch")
    else:
        if any(out.iterdir()):raise FileExistsError("new output directory required")
        atomic_text(path,json.dumps(signature,indent=2)+"\n");batches.mkdir()
    expected_batches=[list(range(start,min(start+a.batch_size,len(reqs)))) for start in range(0,len(reqs),a.batch_size)]
    rows=[];completed=0
    for index,inds in enumerate(expected_batches):
        path=batches/f"{index:05d}.jsonl"
        if not path.is_file(): break
        prior=json_lines(path.read_bytes())
        if [r["id"] for r in prior]!=[reqs[i]["id"] for i in inds] or any(r["category"]!=reqs[i]["category"] for r,i in zip(prior,inds)):
            raise ValueError("resume batch IDs invalid")
        rows.extend(prior);completed+=1
    if len(list(batches.glob("*.jsonl")))!=completed:raise ValueError("resume has non-contiguous batch files")
    status="running";error=None;model=None
    def save_metrics():
        metrics={"status":status,"run_config":signature,"base":base,
                 "adapter":adapter,"elapsed_seconds":round(time.monotonic()-begin,3),
                 "score":results_summary(rows,m),"error":error,
                 "completed_batches":completed,"total_batches":len(expected_batches),
                 "scope":m["scope"],"official_scoring_source_sha256":official.source_hashes}
        atomic_text(out/"metrics.json",json.dumps(metrics,ensure_ascii=False,indent=2)+"\n")
    save_metrics()
    try:
        if completed<len(expected_batches):
            if stopped or time.monotonic()>=deadline-a.reserve_seconds: raise TimeoutError("deadline before GPU load")
            import torch
            from transformers import GenerationConfig,StoppingCriteria,StoppingCriteriaList
            from peft import PeftModel
            if torch.cuda.device_count()<2: raise ValueError("native BF16 requires at least two actual CUDA devices")
            torch.manual_seed(20261204);torch.cuda.manual_seed_all(20261204)
            model,tokenizer=load_model(a,torch,journal)
            if a.adapter_dir: model=PeftModel.from_pretrained(model,str(a.adapter_dir.resolve()),is_trainable=False,local_files_only=True)
            model.eval();tokenizer.padding_side="left"
            device=model.get_input_embeddings().weight.device
            eos=qwen_eos_ids(tokenizer)
            config=GenerationConfig(
                do_sample=False,num_beams=1,use_cache=True,
                max_new_tokens=PROTOCOL["max_new_tokens"],eos_token_id=eos,
                pad_token_id=tokenizer.pad_token_id,repetition_penalty=1.0,
            )
            class StopAtDeadline(StoppingCriteria):
                def __call__(self,input_ids,scores,**kwargs):
                    return stopped or time.monotonic()>=deadline-a.reserve_seconds
            criteria=StoppingCriteriaList([StopAtDeadline()])
            # Tokenizer audit never receives the separate answer data.
            prompts=[tokenizer.apply_chat_template(r["messages"],tools=r["tools"],tokenize=False,
                    add_generation_prompt=True,enable_thinking=False) for r in reqs]
            lengths=[len(tokenizer(s,add_special_tokens=False)["input_ids"]) for s in prompts]
            if any(n+PROTOCOL["max_new_tokens"]>PROTOCOL["max_seq_len"] for n in lengths):
                raise ValueError("frozen task exceeds max context; do not silently drop/truncate")
            journal.event("inference_preflight",rows=len(reqs),max_prompt_tokens=max(lengths),
                min_prompt_tokens=min(lengths),batch_size=a.batch_size,eos_token_ids=eos,
                prompt_answers_loaded_into_context=False)
            for bi in range(completed,len(expected_batches)):
                if stopped or time.monotonic()>=deadline-a.reserve_seconds:
                    break
                inds=expected_batches[bi]
                encoded=tokenizer([prompts[i] for i in inds],padding=True,add_special_tokens=False,return_tensors="pt")
                inputs={k:v.to(device) for k,v in encoded.items() if k in ("input_ids","attention_mask")}
                width=inputs["input_ids"].shape[-1]
                started=time.monotonic()
                with torch.inference_mode(),isolated_generation_config(model,config):
                    outputs=model.generate(**inputs,generation_config=config,stopping_criteria=criteria)
                if stopped or time.monotonic()>=deadline-a.reserve_seconds:break
                completions=outputs[:,width:].detach().cpu().tolist()
                batch=[]
                for i,seq in zip(inds,completions):
                    stop_index=next((j for j,x in enumerate(seq) if x in eos),len(seq))
                    raw=tokenizer.decode(seq[:stop_index],skip_special_tokens=False,clean_up_tokenization_spaces=False)
                    result=score_prediction(official,questions[i],gold[i],reqs[i],raw,
                       prompt_tokens=lengths[i],generated_tokens=stop_index,length_limit=stop_index==len(seq))
                    batch.append(result)
                if len(batch)!=len(inds):raise RuntimeError("generation returned wrong batch count")
                del outputs,inputs,encoded
                atomic_text(batches/f"{bi:05d}.jsonl","".join(canonical(r)+"\n" for r in batch))
                rows.extend(batch);completed=bi+1
                journal.event("bfcl_batch",batch=completed,attempted=len(rows),planned=len(reqs),
                              passed=sum(r["passed"] for r in rows),elapsed_seconds=round(time.monotonic()-started,3))
                save_metrics()
        status="completed" if len(rows)==len(reqs) else "partial_finite_budget"
        return 0 if status=="completed" else 2
    except Exception as exc:
        status="error";error=f"{type(exc).__name__}: {str(exc)[:300]}"
        journal.event("error",error=error)
        return 1
    finally:
        atomic_text(out/"predictions.jsonl","".join(canonical(r)+"\n" for r in rows))
        save_metrics()
        journal.event("finish",status=status,attempted=len(rows),passed=sum(r["passed"] for r in rows))
        del model


if __name__=="__main__":
    raise SystemExit(main())
