#!/usr/bin/env python3
"""Bounded native-BF16 static SFT on the pinned open Gemma calendar corpus.

Static source transcripts, not simulator replay, distillation of hidden
reasoning, or RL. No tool is executed, no model API or network called. A
single fixed train pass teaches only the assistant's recorded visible response
and tool-call spans. The fixed holdout is never used for training selection or
optimizer steps. Evaluation reports paired teacher-forced assistant NLL and,
optionally, exact next-tool-call reproduction in source contexts only.
"""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import signal
import sys
import time
from typing import Any, Mapping, Sequence

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(Path(__file__).resolve().parent))
from qwen_pilot import Deadline, EncodedSFT, Journal, canonical, gpu_memory, inject_lora, load_model, render, sha256_file
from qwen_native_sft import (GateError, Candidate, TrainingWindow, MODEL_REVISION, load_native_tokenizer,
                             train_native, validate_assistant_mask, validate_native_checkpoint)
from agentic_factory.native_function_calls import parse_native_function_calls

VERSION="plan2-pinned-publisher-calendar-static-native-sft-v1"
SOURCE_PIN={"repo":"glouriousgautam/lilm1-tool-teacher-corpora", "revision":"0c2f11fae52f3827162621b65623744bc42da937",
            "license":"Apache-2.0", "teacher_model":"unsloth/gemma-4-26B-A4B-it"}
FAMILIES=frozenset({"alarm_management","ambiguity_resolution","calendar_event_management","date_time_reasoning","reminder_management","schedule_modification"})
ALLOWED_TOOLS=frozenset({"calculate_datetime","get_current_datetime","list_calendar_events","search_calendar","create_calendar_event","update_calendar_event","delete_calendar_event","create_alarm","update_alarm","cancel_alarm","snooze_alarm","create_reminder","update_reminder","delete_reminder"})
HEX=re.compile(r"[0-9a-f]{64}")
NAME=re.compile(r"[A-Za-z_][A-Za-z0-9_.-]{0,127}")
CONTROL_MARKERS=("<|im_start|>","<|im_end|>","<|endoftext|>","<think>","</think>","<tool_call>","</tool_call>","<tool_response>","</tool_response>")
MAX_FILE_BYTES=256*1024*1024
MAX_LINE_BYTES=2*1024*1024


def _pairs(items):
    out={}
    for k,v in items:
        if k in out:raise GateError("duplicate JSON key in static corpus")
        out[k]=v
    return out


def _bad_constant(value):raise GateError("nonfinite JSON constant in static corpus")


def _json(raw):
    try:
        data=json.loads(raw,object_pairs_hook=_pairs,parse_constant=_bad_constant)
        # Also reject exponent overflow such as 1e999, which parse_constant
        # does not catch. Canonical formatting must be finite.
        json.dumps(data,allow_nan=False)
        return data
    except (ValueError,UnicodeError,RecursionError,TypeError) as exc:
        raise GateError(f"invalid static JSON: {type(exc).__name__}") from None


def _sha(raw:bytes)->str:return hashlib.sha256(raw).hexdigest()


def _hash_text(text:str)->str:return _sha(text.encode("utf-8"))


def _safe_string(value,*,nullable=False):
    if value is None and nullable:return
    if not isinstance(value,str) or "\x00" in value or any(k in value for k in CONTROL_MARKERS):
        raise GateError("invalid/control-marked visible source message")


def _descriptor(call:Mapping[str,Any])->tuple[str,str]:
    fn=call["function"]
    args=fn["arguments"]
    if isinstance(args,str):args=_json(args)
    if not isinstance(args,dict):raise GateError("tool arguments must be a JSON object")
    return fn["name"],canonical(args)


def _require_digest(value,name):
    if not isinstance(value,str) or not HEX.fullmatch(value):raise GateError(f"invalid {name} digest")
    return value


def validate_row(row:Any, split:str, source:Mapping[str,Any])->tuple[dict,dict]:
    if not isinstance(row,dict) or set(row)!={"messages","tools","metadata"}:
        raise GateError("static record must have exactly messages/tools/metadata")
    meta=row["metadata"]
    if not isinstance(meta,dict):raise GateError("static metadata must be an object")
    expected={"source_repo":source["repo"],"source_revision":source["revision"],"source_license":source["license"],
              "teacher_model":source["teacher_model"],"split":split,"verified":False,"replay_verified":False,
              "source_configuration":source["configuration"],"source_method":source["source_method"],
              "source_rows_revision_pinned":source["source_rows_revision_pinned"],"publisher_decision_summary_model_input":False}
    for key,value in expected.items():
        if meta.get(key)!=value or (isinstance(value,bool) and meta.get(key) is not value):
            raise GateError(f"static source lineage or split mismatch: {key}")
    for key in ("id","family","source_shard","source_blueprint_id"):
        if not isinstance(meta.get(key),str) or not meta[key].strip() or len(meta[key])>1000:raise GateError(f"invalid static {key}")
    if meta["family"] not in FAMILIES:raise GateError("only reviewed calendar task families permitted")
    if type(meta.get("source_row_no")) is not int or meta["source_row_no"]<0:raise GateError("invalid source row number")
    for key in ("source_record_sha256","prompt_group_sha256"):_require_digest(meta.get(key),key)
    tools=row["tools"]
    if not isinstance(tools,list) or not tools or len(tools)>64:raise GateError("invalid static tool schemas")
    names={}
    for tool in tools:
        if not isinstance(tool,dict) or set(tool)!={"type","function"} or tool.get("type")!="function":raise GateError("invalid tool schema wrapper")
        fn=tool["function"]
        if not isinstance(fn,dict) or set(fn)-{"name","description","parameters","strict"}:raise GateError("unexpected tool schema fields")
        name=fn.get("name");params=fn.get("parameters")
        if not isinstance(name,str) or not NAME.fullmatch(name) or name in names or not isinstance(params,dict):raise GateError("invalid/duplicate source tool")
        _safe_string(fn.get("description"))
        if "strict" in fn and type(fn["strict"]) is not bool:raise GateError("invalid tool schema strict field")
        props=params.get("properties",{});required=params.get("required",[])
        if not isinstance(props,dict) or not isinstance(required,list) or any(not isinstance(x,str) or x not in props for x in required):raise GateError("invalid source schema fields")
        names[name]=params
    # Tool schemas/arguments are structure only, never imported as code.
    # Pin all tool names to the reviewed calendar set in the data manifest.
    if not set(names)<=ALLOWED_TOOLS:
        raise GateError("tool not present in reviewed calendar name set")
    msgs=row["messages"]
    if not isinstance(msgs,list) or not 3<=len(msgs)<=256 or any(not isinstance(m,dict) for m in msgs):raise GateError("invalid static messages")
    if msgs[0].get("role")!="system" or msgs[1].get("role")!="user" or msgs[-1].get("role")!="assistant" or msgs[-1].get("tool_calls"):
        raise GateError("static trajectory must have system/user start and final visible assistant")
    seen=set();pending=[];last=None;assistant_turns=0;call_count=0;users=[]
    for i,msg in enumerate(msgs):
        role=msg.get("role")
        allowed={"system":{"role","content"},"user":{"role","content"},"assistant":{"role","content","tool_calls"},"tool":{"role","content","tool_call_id","name"}}
        if role not in allowed or set(msg)-allowed[role]:raise GateError("unexpected role or hidden/private message field")
        if pending and role!="tool":raise GateError("unanswered source tool call")
        if role=="system":
            if i!=0:raise GateError("source system must be first")
            _safe_string(msg.get("content"))
        elif role=="user":
            if last not in ("system","assistant"):raise GateError("invalid source user turn")
            _safe_string(msg.get("content"));users.append(" ".join(msg["content"].split()).casefold())
        elif role=="assistant":
            # Explicit consecutive visible assistant messages are allowed
            # after the preceding assistant has closed every tool call. The
            # per-turn native template audit below must independently prove
            # each completion boundary; never merge/rewrite source messages.
            if last not in ("user","tool","assistant"):raise GateError("invalid source assistant turn")
            assistant_turns+=1;calls=msg.get("tool_calls") or []
            if not isinstance(calls,list) or len(calls)>32:raise GateError("invalid source assistant calls")
            _safe_string(msg.get("content"),nullable=bool(calls))
            if not calls and not msg["content"].strip():raise GateError("empty plain assistant response")
            for call in calls:
                if not isinstance(call,dict) or set(call)!={"id","type","function"} or call["type"]!="function":raise GateError("invalid source call wrapper")
                cid=call["id"]
                if not isinstance(cid,str) or not cid or len(cid)>128 or cid in seen:raise GateError("duplicate/invalid source call ID")
                fn=call["function"]
                if not isinstance(fn,dict) or set(fn)!={"name","arguments"}:raise GateError("invalid source call fields")
                name,args_json=_descriptor(call)
                if name not in names:raise GateError("undeclared tool in static trajectory")
                args=_json(args_json);params=names[name];props=params.get("properties",{});required=set(params.get("required",[]))
                if not required<=set(args) or not set(args)<=set(props):raise GateError("source arguments mismatch declared schema")
                if any(k in args_json for k in CONTROL_MARKERS):raise GateError("chat-control marker in static call arguments")
                seen.add(cid);pending.append((cid,name));call_count+=1
        elif role=="tool":
            if not pending or msg.get("tool_call_id")!=pending[0][0]:raise GateError("unmatched or out-of-order source tool result")
            _,name=pending.pop(0)
            if "name" in msg and msg["name"]!=name:raise GateError("source tool result name mismatch")
            _safe_string(msg.get("content"))
        last=role
    if pending or not users or assistant_turns<1 or call_count<1:raise GateError("incomplete or non-tool static source trace")
    # Never copy optional publisher summaries, prompts outside messages, or
    # arbitrary metadata into model training records.
    clean_meta={k:meta[k] for k in ("id","family","split","source_repo","source_revision","source_license","teacher_model",
               "source_row_no","source_shard","source_blueprint_id","source_record_sha256","prompt_group_sha256","verified","replay_verified",
               "source_configuration","source_method","source_rows_revision_pinned","publisher_decision_summary_model_input")}
    clean={"messages":msgs,"tools":tools,"metadata":clean_meta}
    identity={"id":meta["id"],"source_record":meta["source_record_sha256"],"prompt_group":meta["prompt_group_sha256"],
              "source_position":(meta["source_shard"],meta["source_row_no"]),"visible_user_prompt":_hash_text("\n".join(users)),
              "source_blueprint_id":meta["source_blueprint_id"],"transcript":_hash_text(canonical({"messages":msgs,"tools":tools})),"calls":call_count,"assistant_turns":assistant_turns}
    return clean,identity


def load_corpus(manifest_path:Path,expected_sha256:str)->tuple[dict[str,list[dict]],dict]:
    manifest_path=manifest_path.resolve();raw=manifest_path.read_bytes()
    _require_digest(expected_sha256,"expected manifest")
    if _sha(raw)!=expected_sha256:raise GateError("static manifest content hash mismatch")
    manifest=_json(raw)
    if not isinstance(manifest,dict) or manifest.get("source_schema_only") is not True or type(manifest.get("replay_verified_rows")) is not int or manifest["replay_verified_rows"]!=0:
        raise GateError("static publisher manifest must explicitly disclaim replay verification")
    source=manifest.get("source")
    if not isinstance(source,dict) or any(source.get(k)!=v for k,v in SOURCE_PIN.items()):raise GateError("unapproved publisher dataset revision/license/teacher")
    config=source.get("configuration")
    if config!="gemma-26b-a4b-calendar":raise GateError("only approved calendar configuration supported")
    if source.get("source_method")!="viewer_snapshot_unpinned" or source.get("source_rows_revision_pinned") is not False:
        raise GateError("static pilot must transparently identify viewer snapshot row provenance")
    if not isinstance(manifest.get("allowed_tool_names"),list) or set(manifest["allowed_tool_names"])!=ALLOWED_TOOLS:
        raise GateError("manifest calendar tool whitelist differs from reviewed names")
    files=manifest.get("files")
    if not isinstance(files,dict) or not {"train","holdout"}<=files.keys():raise GateError("manifest must bind separate train and holdout files")
    rows={};identities={};bindings={}
    for split in ("train","holdout"):
        entry=files[split]
        if not isinstance(entry,dict) or not isinstance(entry.get("path"),str) or type(entry.get("rows")) is not int or not 0<entry["rows"]<=100_000:
            raise GateError("invalid manifest file entry")
        relative=Path(entry["path"])
        if relative.is_absolute() or ".." in relative.parts:raise GateError("static corpus path must be relative")
        path=(manifest_path.parent/relative).resolve()
        if not path.is_relative_to(manifest_path.parent) or path.stat().st_size>MAX_FILE_BYTES:raise GateError("static corpus outside manifest or too large")
        file_bytes=path.read_bytes();digest=_require_digest(entry.get("sha256"),"file")
        if _sha(file_bytes)!=digest or ("bytes" in entry and len(file_bytes)!=entry["bytes"]):raise GateError("static corpus hash/size mismatch")
        lines=file_bytes.splitlines();rows[split]=[];identities[split]=[]
        for line in lines:
            if not line or len(line)>MAX_LINE_BYTES:raise GateError("empty/oversized static JSONL row")
            row,identity=validate_row(_json(line),split,source);rows[split].append(row);identities[split].append(identity)
        if len(rows[split])!=entry["rows"]:raise GateError("static corpus row count mismatch")
        for key in ("id","source_record","source_position","source_blueprint_id","transcript"):
            values=[x[key] for x in identities[split]]
            if len(set(values))!=len(values):raise GateError(f"duplicate static {split} {key}")
        bindings[split]={"path":str(path),"sha256":digest,"bytes":len(file_bytes),"rows":len(rows[split]),
                         "families":dict(Counter(r["metadata"]["family"] for r in rows[split]))}
    if bindings["train"]["path"]==bindings["holdout"]["path"]:raise GateError("train and holdout must be distinct files")
    for key in ("id","source_record","source_position","source_blueprint_id","prompt_group","visible_user_prompt","transcript"):
        if {x[key] for x in identities["train"]}&{x[key] for x in identities["holdout"]}:raise GateError(f"train/holdout overlap: {key}")
    report={"source":dict(source),"manifest":str(manifest_path),"manifest_sha256":expected_sha256,"files":bindings,
            "source_schema_only":True,"replay_verified_rows":0,"source_rows_revision_pinned":False,"disjoint_checks":["id","source_record_sha256","source shard-row position","source_blueprint_id","prompt_group_sha256","normalized visible-user prompt","exact transcript"],
            "limitation":"Exact normalized source split isolation; not proof that the base or teacher never saw similar content during pretraining."}
    return rows,report


def _order(rows:Sequence[dict],seed:int)->list[dict]:
    # Deterministic family round robin, no outcomes, no model or tokenizer
    # randomness. Never choose based on heldout loss/action fidelity.
    families={}
    for row in rows:families.setdefault(row["metadata"]["family"],[]).append(row)
    for family in families:families[family].sort(key=lambda row:_hash_text(f"{seed}:{row['metadata']['id']}"))
    names=sorted(families);random.Random(seed).shuffle(names);out=[];pos=0
    while len(out)<len(rows):
        for name in names:
            if pos<len(families[name]):out.append(families[name][pos])
        pos+=1
    return out


def encode_assistant_turn(token,row,i:int,max_seq_len:int)->EncodedSFT | None:
    """Label this one visible assistant completion, not earlier assistant history.

    The native template can reformat historical assistant headers after a
    later user turn. Rendering each completed prefix independently as the
    current generation turn removes that cross-turn ambiguity. The input
    prefix must still match exactly, and straddling tokens stay masked.
    """
    msgs,tools=row["messages"],row["tools"]
    if i<=0 or msgs[i]["role"]!="assistant":raise GateError("invalid static assistant turn index")
    before=render(token,msgs[:i],tools,generation=True);after=render(token,msgs[:i+1],tools)
    if not after.startswith(before) or len(after)<=len(before):raise GateError("native current-turn prefix mismatch")
    encoded=token(after,add_special_tokens=False,return_offsets_mapping=True);ids=list(encoded["input_ids"]);offsets=list(encoded["offset_mapping"])
    if not ids or len(ids)!=len(offsets):raise GateError("native fast tokenizer offsets unavailable")
    if len(ids)>max_seq_len:return None
    labels=[-100]*len(ids);boundary=0
    for n,(lo,hi) in enumerate(offsets):
        if not 0<=lo<=hi<=len(after):raise GateError("invalid native tokenizer offset")
        if hi==lo:continue
        if lo>=len(before):labels[n]=int(ids[n])
        elif hi>len(before):boundary+=1
    active=sum(x!=-100 for x in labels)
    if not active or labels[0]!=-100:raise GateError("missing safe current-turn labels")
    return EncodedSFT(ids,labels,active,1,boundary)


def select_encoded(rows:Sequence[dict], token, eos, count:int, seed:int, max_seq_len:int, deadline:Deadline, reserve:float):
    chosen=[];turn_examples=[];seen_prompt=set();seen_group=set();skips=Counter()
    for row in _order(rows,seed):
        if len(chosen)==count:break
        if deadline.requested_stop or deadline.remaining()<=reserve:raise RuntimeError("CPU static tokenization deadline reached")
        meta=row["metadata"];prompt=_hash_text("\n".join(" ".join(x["content"].split()).casefold() for x in row["messages"] if x["role"]=="user"))
        group=meta["prompt_group_sha256"]
        if group in seen_group or prompt in seen_prompt:skips["duplicate_prompt_group"]+=1;continue
        examples=[];overlong=False
        try:
            for i,msg in enumerate(row["messages"]):
                if msg["role"]!="assistant":continue
                if deadline.requested_stop or deadline.remaining()<=reserve:raise RuntimeError("CPU static tokenization deadline reached")
                enc=encode_assistant_turn(token,row,i,max_seq_len)
                if enc is None:overlong=True;break
                validate_assistant_mask(enc,eos,1)
                turn_meta={**meta,"source_record_id":meta["id"],"assistant_message_index":i,"id":f"{meta['id']}:assistant:{i}"}
                # Context contains exactly the original preceding messages;
                # only the last assistant completion is supervised.
                examples.append(({"messages":row["messages"][:i+1],"tools":row["tools"],"metadata":turn_meta},enc))
        except (ValueError,TypeError,KeyError,RuntimeError,AttributeError):
            # No truncated or improperly masked transcript ever enters SFT;
            # export incompatibility counts instead of accepting it.
            if deadline.requested_stop or deadline.remaining()<=reserve:raise RuntimeError("CPU static tokenization deadline reached")
            skips["template_or_mask_incompatible"]+=1;continue
        if overlong:skips["overlong"]+=1;continue
        if not examples:raise GateError("no assistant turn encoded from complete static record")
        seen_group.add(group);seen_prompt.add(prompt);chosen.append(row);turn_examples.extend(examples)
    if len(chosen)!=count:raise GateError(f"not enough distinct compatible static rows: {len(chosen)}/{count}, skips={dict(skips)}")
    return chosen,turn_examples,{"selected_source_records":len(chosen),"selected_assistant_turn_examples":len(turn_examples),"skips":dict(skips),
                   "ordered_ids":[r["metadata"]["id"] for r in chosen],"ordered_turn_ids":[r["metadata"]["id"] for r,_ in turn_examples],
                   "context_tokens":sum(len(e.input_ids) for _,e in turn_examples),"assistant_tokens":sum(e.supervised for _,e in turn_examples),
                   "assistant_turns":sum(e.assistant_turns for _,e in turn_examples),"max_context_tokens":max(len(e.input_ids) for _,e in turn_examples),
                   "boundary_masked_tokens":sum(e.boundary_masked for _,e in turn_examples),"families":dict(Counter(r["metadata"]["family"] for r in chosen)),
                   "encoding":"one source assistant turn per independently rendered prefix; every selected source assistant turn appears as a target exactly once"}


def save_selected(path:Path,rows:Sequence[dict])->dict:
    if path.exists():raise FileExistsError("new selected data file required")
    raw="".join(canonical(r)+"\n" for r in rows).encode("utf-8");path.write_bytes(raw)
    return {"path":str(path.resolve()),"sha256":_sha(raw),"bytes":len(raw),"rows":len(rows),"source_schema_only":True,"replay_verified_rows":0}


def phase_end(deadline:Deadline,seconds:float,reserve:float)->float:
    return min(time.monotonic()+seconds,deadline.end-reserve)


def heldout_nll(model,torch,examples,deadline,phase_limit,journal,phase):
    model.eval();device=model.get_input_embeddings().weight.device;items=[];began=time.monotonic()
    with torch.no_grad():
        for row,enc in examples:
            if deadline.requested_stop or time.monotonic()>=phase_limit:break
            ids=torch.tensor([enc.input_ids],dtype=torch.long,device=device);labels=torch.tensor([enc.labels],dtype=torch.long,device=device)
            out=model(input_ids=ids,attention_mask=torch.ones_like(ids),labels=labels,use_cache=False)
            if out.loss is None or not bool(torch.isfinite(out.loss).item()):raise RuntimeError("nonfinite/missing heldout assistant NLL")
            val=float(out.loss.item());items.append({"id":row["metadata"]["id"],"source_record_id":row["metadata"]["source_record_id"],"assistant_tokens":enc.supervised,"mean_nll":val})
            journal.append(f"heldout-{phase}-nll.jsonl",items[-1]);del ids,labels,out
    n=sum(x["assistant_tokens"] for x in items);loss=math.fsum(x["mean_nll"]*x["assistant_tokens"] for x in items)/n if n else None
    report={"planned":len(examples),"attempted":len(items),"complete":len(items)==len(examples),"source_records_covered":len({x["source_record_id"] for x in items}),"assistant_tokens":n,
            "token_weighted_assistant_nll":loss,"perplexity":math.exp(loss) if loss is not None and loss<700 else None,
            "ordered_ids":[x["id"] for x in items],"elapsed_seconds":round(time.monotonic()-began,3)}
    journal.event("heldout_teacher_forced_nll",phase=phase,**report)
    return report


def action_contexts(examples,token,max_count,max_seq_len,max_new_tokens):
    contexts=[]
    for row in examples:
        if len(contexts)>=max_count:break
        for i,msg in enumerate(row["messages"]):
            if msg["role"]!="assistant" or not msg.get("tool_calls"):continue
            prefix=render(token,row["messages"][:i],row["tools"],generation=True)
            if len(token(prefix,add_special_tokens=False)["input_ids"])+max_new_tokens>max_seq_len:break
            contexts.append((row["metadata"]["id"],prefix,row["tools"],[_descriptor(c) for c in msg["tool_calls"]]));break
    return contexts


def action_fidelity(model,token,torch,contexts,eos,max_new_tokens,deadline,phase_limit,journal,phase):
    """Greedy first call to fixed source context. No tool execution or simulator."""
    from transformers import GenerationConfig, StoppingCriteria, StoppingCriteriaList
    model.eval();device=model.get_input_embeddings().weight.device;items=[]
    class Stop(StoppingCriteria):
        def __call__(self,ids,scores,**kwargs):
            return torch.full((ids.shape[0],),deadline.requested_stop or time.monotonic()>=phase_limit,dtype=torch.bool,device=ids.device)
    for tid,prefix,tools,target in contexts:
        if deadline.requested_stop or time.monotonic()>=phase_limit:break
        encoded=token(prefix,add_special_tokens=False,return_tensors="pt");data={k:v.to(device) for k,v in encoded.items() if k in ("input_ids","attention_mask")}
        cfg=GenerationConfig(do_sample=False,max_new_tokens=max_new_tokens,num_beams=1,use_cache=True,eos_token_id=eos,pad_token_id=token.pad_token_id)
        with torch.no_grad():result=model.generate(**data,generation_config=cfg,stopping_criteria=StoppingCriteriaList([Stop()]))
        ids=result[0,data["input_ids"].shape[1]:].detach().cpu().tolist();text=token.decode(ids,skip_special_tokens=False)
        parsed=False;exact=False;names=False;interrupted=deadline.requested_stop or time.monotonic()>=phase_limit
        if not interrupted:
            try:
                got=parse_native_function_calls(text,tools);observed=[_descriptor(c) for c in got.get("tool_calls",[])];parsed=True
                names=[n for n,_ in observed]==[n for n,_ in target];exact=observed==target
            except (ValueError,TypeError,KeyError):pass
        item={"id":tid,"native_parse_ok":parsed,"source_name_sequence_exact":names,"source_name_arguments_sequence_exact":exact,
              "generated_tokens":len(ids),"interrupted":interrupted}
        items.append(item);journal.append(f"heldout-{phase}-actions.jsonl",item);del data,result,encoded,ids,text
    report={"planned":len(contexts),"attempted":len(items),"complete":len(items)==len(contexts) and not any(x["interrupted"] for x in items),
            "native_parse_ok":sum(x["native_parse_ok"] for x in items),"source_name_sequence_exact":sum(x["source_name_sequence_exact"] for x in items),
            "source_name_arguments_sequence_exact":sum(x["source_name_arguments_sequence_exact"] for x in items),"ordered_ids":[x["id"] for x in items],
            "limitations":"Exact source action imitation only; not real tool execution, task success, or a reward."}
    journal.event("heldout_static_next_call",phase=phase,**report);return report


def save_static_adapter(model,path:Path,base,data,stats,journal):
    if path.exists():raise FileExistsError("new adapter directory required")
    tmp=path.with_name(path.name+".tmp")
    if tmp.exists():raise FileExistsError("stale adapter temporary directory")
    model.save_pretrained(tmp,safe_serialization=True,save_embedding_layers=False)
    if not all((tmp/n).is_file() for n in ("adapter_config.json","adapter_model.safetensors")):raise RuntimeError("PEFT adapter files missing")
    files=[{"name":f.name,"bytes":f.stat().st_size,"sha256":sha256_file(f)} for f in sorted(tmp.iterdir()) if f.is_file()]
    meta={"phase":"plan2_static_sft","source_schema_only":True,"replay_verified_rows":0,"base_model":dict(base),"training_data":dict(data),
          "optimizer_steps_completed":stats["optimizer_steps_completed"],"processed_tokens":stats["total_tokens"],"supervised_tokens":stats["supervised_tokens"],
          "adapter_only":True,"committed_rows":stats["microsteps_committed"],"files":files,
          "resume_limitation":"Weights-only static publisher SFT; no exact optimizer/RNG continuation; no replay/RL or real tool execution claim."}
    (tmp/"adapter-manifest.json").write_text(json.dumps(meta,ensure_ascii=False,indent=2)+"\n",encoding="utf-8");os.rename(tmp,path)
    result={"path":str(path.resolve()),**meta,"adapter_manifest_sha256":sha256_file(path/"adapter-manifest.json")}
    journal.event("static_adapter_saved",path=str(path),optimizer_steps=stats["optimizer_steps_completed"],committed_rows=meta["committed_rows"],
                  adapter_sha256=next(x["sha256"] for x in files if x["name"]=="adapter_model.safetensors"));return result


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir",type=Path,required=True);p.add_argument("--manifest",type=Path,required=True);p.add_argument("--manifest-sha256",required=True)
    p.add_argument("--output-dir",type=Path,required=True);p.add_argument("--train-samples",type=int,default=38);p.add_argument("--holdout-samples",type=int,default=25)
    p.add_argument("--action-eval-count",type=int,default=0);p.add_argument("--action-max-new-tokens",type=int,default=256)
    p.add_argument("--max-seq-len",type=int,default=4096);p.add_argument("--grad-accum",type=int,default=1);p.add_argument("--learning-rate",type=float,default=5e-5)
    p.add_argument("--lora-rank",type=int,default=16);p.add_argument("--seed",type=int,default=20261207);p.add_argument("--max-memory-gib",type=int,default=32)
    p.add_argument("--budget-seconds",type=float,default=1500);p.add_argument("--eval-budget-seconds",type=float,default=180);p.add_argument("--post-eval-reserve-seconds",type=float,default=180)
    p.add_argument("--reserve-save-seconds",type=float,default=120);p.add_argument("--deadline-utc");p.add_argument("--audit-only",action="store_true")
    a=p.parse_args(argv)
    if not HEX.fullmatch(a.manifest_sha256):p.error("--manifest-sha256 must be exact lowercase 64hex digest")
    if not (1<=a.train_samples<=128 and 1<=a.holdout_samples<=64 and 0<=a.action_eval_count<=min(8,a.holdout_samples) and 1<=a.grad_accum<=8):p.error("invalid bounded static sample/accumulation settings")
    if not (256<=a.max_seq_len<=8192 and 1<=a.action_max_new_tokens<a.max_seq_len and 1<=a.lora_rank<=64 and 10<=a.max_memory_gib<=36 and 0<=a.seed<2**31):p.error("invalid model/generation settings")
    if not math.isfinite(a.learning_rate) or not 0<a.learning_rate<=1e-3:p.error("invalid learning rate")
    if not all(math.isfinite(getattr(a,k)) and getattr(a,k)>0 for k in ("budget_seconds","eval_budget_seconds","post_eval_reserve_seconds","reserve_save_seconds")) or not a.budget_seconds>a.post_eval_reserve_seconds+a.reserve_save_seconds+30:p.error("invalid deadline/reserve settings")
    a.max_steps=None;a.checkpoint_every=0;a.decompress_quantized=False
    return a


def main(argv=None):
    args=parse_args(argv)
    os.environ.update({"HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1","HF_DATASETS_OFFLINE":"1","HF_HUB_DISABLE_TELEMETRY":"1","TOKENIZERS_PARALLELISM":"false"})
    d=Deadline(args.budget_seconds,args.deadline_utc);signal.signal(signal.SIGTERM,d.stop);signal.signal(signal.SIGINT,d.stop)
    journal=Journal(args.output_dir);started=time.monotonic()
    metrics={"version":VERSION,"status":"running","started_utc":datetime.now(timezone.utc).isoformat(),"settings":json.loads(json.dumps(vars(args),default=str)),
             "source_schema_only":True,"replay_verified_rows":0,"teacher_forced_error_scope":"assistant-only visible recorded tokens; not simulator task success",
             "limitations":["One bounded pass of the pinned publisher's normalized calendar train rows only; no prior adapters, synthetic data, external model calls or RL.","Heldout fixed by deterministic IDs/length-mask checks before model load, never used to choose train samples, stopping criteria, optimizer updates or checkpoints.","Exact normalized source split isolation is not proof of absence of upstream pretraining contamination; static traces cannot establish real tool success."]}
    journal.save_metrics(metrics)
    try:
        corpus,metrics["static_data_gate"]=load_corpus(args.manifest,args.manifest_sha256);journal.event("static_data_gate_passed",train_rows=len(corpus["train"]),holdout_rows=len(corpus["holdout"]),source_schema_only=True,replay_verified_rows=0)
        token,eos=load_native_tokenizer(args.model_dir)
        train_rows,train,metrics["train_selection"]=select_encoded(corpus["train"],token,eos,args.train_samples,args.seed,args.max_seq_len,d,args.reserve_save_seconds)
        heldout_rows,held,metrics["holdout_selection"]=select_encoded(corpus["holdout"],token,eos,args.holdout_samples,args.seed+1,args.max_seq_len,d,args.reserve_save_seconds)
        if len(train)%args.grad_accum:raise GateError("assistant-turn example count must be divisible by grad_accum; use 1 to retain every turn")
        args.max_steps=len(train)//args.grad_accum;metrics["settings"]["max_steps"]=args.max_steps
        metrics["tokenizer_audit"]={"tokenizer_sha256":sha256_file(args.model_dir/"tokenizer.json"),"template_sha256":sha256_file(args.model_dir/"chat_template.jinja"),"assistant_eos_per_turn_verified":True,"weights_loaded":False}
        metrics["selected_train_data"]=save_selected(journal.directory/"selected-static-train.jsonl",train_rows)
        metrics["selected_train_data"].update(source_manifest_sha256=args.manifest_sha256,source=metrics["static_data_gate"]["source"],
            selected_turns=save_selected(journal.directory/"selected-static-train-turns.jsonl",[r for r,_ in train]),encoding="one assistant target per independently rendered source prefix")
        metrics["selected_holdout_ids"]=metrics["holdout_selection"]["ordered_ids"]
        contexts=action_contexts(heldout_rows,token,args.action_eval_count,args.max_seq_len,args.action_max_new_tokens)
        metrics["action_context_ids"]=[c[0] for c in contexts];journal.save_metrics(metrics);journal.event("static_tokenizer_gate_passed",train=metrics["train_selection"],holdout=metrics["holdout_selection"])
        if args.audit_only:
            metrics["status"]="audit_only_passed";return 0
        metrics["native_checkpoint"]=validate_native_checkpoint(args.model_dir,MODEL_REVISION,cancelled=lambda:d.requested_stop or d.remaining()<=args.reserve_save_seconds+args.post_eval_reserve_seconds)
        import torch,transformers,peft,accelerate
        if not torch.cuda.is_available() or torch.cuda.device_count()!=4:raise RuntimeError("static pilot requires exactly four explicitly selected visible GPUs")
        torch.manual_seed(args.seed);torch.cuda.manual_seed_all(args.seed);random.seed(args.seed)
        metrics["versions"]={"torch":str(torch.__version__),"transformers":transformers.__version__,"peft":peft.__version__,"accelerate":accelerate.__version__,"cuda":torch.version.cuda};metrics["initial_devices"]=gpu_memory(torch)
        model,actual_token=load_model(args,torch,journal)
        if model._pilot_precision_note!="native checkpoint loaded BF16" or token.chat_template!=actual_token.chat_template or token.convert_tokens_to_ids("<|im_end|>")!=actual_token.convert_tokens_to_ids("<|im_end|>"):
            raise RuntimeError("native model/tokenizer lineage mismatch")
        del token;token=actual_token;metrics["tokenizer_audit"]["weights_loaded"]=True
        limit=phase_end(d,args.eval_budget_seconds,args.post_eval_reserve_seconds+args.reserve_save_seconds)
        metrics["baseline_nll"]=heldout_nll(model,torch,held,d,limit,journal,"base");journal.save_metrics(metrics)
        if not metrics["baseline_nll"]["complete"]:
            metrics["status"]="baseline_incomplete_no_training";return 2
        if contexts:metrics["baseline_action_fidelity"]=action_fidelity(model,token,torch,contexts,eos,args.action_max_new_tokens,d,limit,journal,"base")
        model,params,metrics["lora"]=inject_lora(model,torch,args,journal)
        examples=[(Candidate(row=r,task={"id":r["metadata"]["id"],"family":r["metadata"]["family"]},source_class="publisher_static",source_manifest=str(args.manifest)),enc) for r,enc in train]
        metrics["sft"]=train_native(model,params,torch,examples,args,TrainingWindow(d,args.post_eval_reserve_seconds),journal,base=metrics["native_checkpoint"],data=metrics["selected_train_data"])
        journal.save_metrics(metrics)
        if not metrics["sft"]["optimizer_steps_completed"]:
            metrics["status"]="partial_no_optimizer_update";return 2
        metrics["adapter"]=save_static_adapter(model,journal.directory/"adapter",metrics["native_checkpoint"],metrics["selected_train_data"],metrics["sft"],journal);journal.save_metrics(metrics)
        post_limit=phase_end(d,args.eval_budget_seconds,0.)
        metrics["post_sft_nll"]=heldout_nll(model,torch,held,d,post_limit,journal,"sft")
        before,after=metrics["baseline_nll"],metrics["post_sft_nll"]
        if before["complete"] and after["complete"] and before["ordered_ids"]==after["ordered_ids"] and before["assistant_tokens"]==after["assistant_tokens"]:
            metrics["paired_nll"]={"assistant_tokens":before["assistant_tokens"],"baseline_mean_nll":before["token_weighted_assistant_nll"],"post_sft_mean_nll":after["token_weighted_assistant_nll"],
                                   "post_minus_base_nll":after["token_weighted_assistant_nll"]-before["token_weighted_assistant_nll"]}
        if contexts:metrics["post_sft_action_fidelity"]=action_fidelity(model,token,torch,contexts,eos,args.action_max_new_tokens,d,post_limit,journal,"sft")
        metrics["final_devices"]=gpu_memory(torch)
        metrics["status"]="completed" if metrics["sft"]["optimizer_steps_completed"]==args.max_steps and "paired_nll" in metrics else "partial"
        return 0 if metrics["status"]=="completed" else 2
    except Exception as exc:
        metrics["status"]="error";metrics["error"]=f"{type(exc).__name__}: {str(exc)[:500]}";journal.event("error",error_type=type(exc).__name__,error=str(exc)[:300]);return 1
    finally:
        metrics["elapsed_seconds"]=round(time.monotonic()-started,3);journal.save_metrics(metrics);journal.event("finish",status=metrics["status"],elapsed_seconds=metrics["elapsed_seconds"])


if __name__=="__main__":raise SystemExit(main())
