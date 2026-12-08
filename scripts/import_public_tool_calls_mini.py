#!/usr/bin/env python3
"""Curate the owner's explicitly train-licensed, pinned tool-calls-mini corpus.

Fetch and decode official public train Parquet in memory; no raw/rejected row
saved, no external tools executed. Exact reviewed read-only schema allowlist,
NVIDIA importer's unchanged structural/PII/topic gates, train/test prompt
fingerprint disjointness. Template-composed static traces, not Teacher model
inference and not replay-verified.
"""
from __future__ import annotations
import argparse
from collections import Counter,deque
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
import uuid
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import import_public_agentic as gate
from agentic_factory.profile import to_trl,to_swift,profile_datasets

REPO="qgallouedec/tool-calls-mini"
REVISION="bd4039441db9074ac4e5621c6ebdd77726e878ef"
FILE="data/train-00000-of-00001.parquet"
EXPECTED_SIZE=898676
EXPECTED_SHA="54158461c0ee22edf777970d0cb6e19b27cc3c7c900d45a8887cff541cdb58a7"
CARD=f"https://huggingface.co/datasets/{REPO}/blob/{REVISION}/README.md"
URL=f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{FILE}"
LICENSE="Apache-2.0"
# The source owner exposes exactly 16 tools. Only these 10 schemas were
# approved by reviewing the original pinned file's descriptions and parameters.
# No arbitrary web/database/system tool, writes/booking/payment, authentication,
# personal account access, real communication, or shipment tracking.
REVIEWED={
 "get_weather":("weather_lookup","Gets the current weather for a city.",{"city":"string","unit":"string"},["city"]),
 "get_forecast":("weather_lookup","Gets a multi-day weather forecast for a city.",{"city":"string","days":"integer"},["city","days"]),
 "get_timezone_offset":("date_time_lookup","Gets a city's current UTC offset.",{"city":"string"},["city"]),
 "convert_currency":("calculation","Converts an amount from one currency to another at today's rate.",{"amount":"number","from_currency":"string","to_currency":"string"},["amount","from_currency","to_currency"]),
 "calculate":("calculation","Evaluates an arithmetic expression.",{"expression":"string"},["expression"]),
 "search_flights":("general_lookup","Searches for available flights between two cities on a given date.",{"origin":"string","destination":"string","date":"string"},["origin","destination","date"]),
 "search_hotels":("general_lookup","Searches for available hotels in a city.",{"city":"string","check_in":"string","nights":"integer"},["city","check_in","nights"]),
 "find_free_slot":("date_time_lookup","Finds an open slot on the user's calendar.",{"date":"string","duration_minutes":"integer"},["date","duration_minutes"]),
 "translate_text":("general_lookup","Translates text into another language.",{"text":"string","target_language":"string"},["text","target_language"]),
 "get_stock_price":("general_lookup","Gets the latest traded price for a stock.",{"ticker":"string"},["ticker"]),
}
ACTION_INTENT=re.compile(r"(?i)\b(?:book\s+(?:me|a|the|an|it|my|into)|reserve\s+(?:me|a|the|an|it|my)|buy\s|sell\s|purchase|pay\s|send\s|email\s|set\s+(?:a\s+)?reminder|delete\s|update\s|cancel\s|place\s+(?:an\s+)?order|transfer\s+funds|credit\s+card|account|password|login|investment\s+advice|medical\s+advice)\b")
ARITHMETIC=re.compile(r"[0-9\s.()+*/%\-]{1,200}\Z")

def digest(data):return hashlib.sha256(data).hexdigest()
def canonical(v):return gate.canonical(v)

def fetch():
 import requests
 errors=[]
 for attempt in range(8):
  u=URL if attempt<6 else URL.replace("huggingface.co","hf-mirror.com")
  if attempt%4 in (2,3):u += "?download=true"
  headers={"Accept-Encoding":"identity"}
  if attempt%2:headers["Range"]=f"bytes=0-{EXPECTED_SIZE-1}"
  try:
   with requests.get(u,headers=headers,timeout=(8,25),stream=True) as r:
    if r.status_code in (401,403,404):
     raise PermissionError("public source not available; do not circumvent")
    if r.status_code not in (200,206):raise RuntimeError(f"HTTP {r.status_code}")
    if r.status_code==206 and r.headers.get("Content-Range")!=f"bytes 0-{EXPECTED_SIZE-1}/{EXPECTED_SIZE}":raise RuntimeError("incomplete range")
    data=r.raw.read(EXPECTED_SIZE+1)
   if len(data)!=EXPECTED_SIZE or digest(data)!=EXPECTED_SHA:
    raise RuntimeError("publisher file SHA/size mismatch")
   return data,{"requested_pinned_url":URL,"transport_origin":u.split("/")[2],"bytes":len(data),"sha256":digest(data),"prior_transient_failures":errors}
  except PermissionError:raise
  except Exception as exc:
   # Do not retain signed CDN URLs, raw data, or headers containing anything private.
   errors.append(type(exc).__name__)
   if attempt<7:time.sleep(min(5,attempt+1))
 raise RuntimeError("verified public download unavailable after bounded retries: "+",".join(errors))

def prompt_hashes(messages):
 values=[" ".join(str(m.get("content","")).split()) for m in messages if m.get("role")=="user"]
 return {digest(s.encode()) for s in values+["\n".join(values)] +[v.casefold() for v in values]+["\n".join(v.casefold() for v in values)]}

def holdout_hashes(paths, hashfiles):
 all_hashes=set();record=[]
 for p in paths:
  n=0
  with p.open(encoding="utf8") as f:
   for line in f:
    if not line.strip():continue
    row=json.loads(line)
    if isinstance(row.get("messages"),list):messages=row["messages"]
    elif isinstance(row.get("prompt"),str):messages=[{"role":"user","content":row["prompt"]}]
    elif isinstance(row.get("prompt"),list):messages=row["prompt"]
    else:raise ValueError(f"unknown holdout prompt shape {p}")
    all_hashes.update(prompt_hashes(messages));n+=1
  record.append({"path":str(p),"rows":n})
 for p in hashfiles:
  obj=json.loads(p.read_text())
  def recurse(v):
   if isinstance(v,str) and re.fullmatch(r"[0-9a-f]{64}",v):all_hashes.add(v)
   elif isinstance(v,list):
    for x in v:recurse(x)
   elif isinstance(v,dict):
    for k,x in v.items():
     if k!="source_questions_sha256":recurse(x)
  before=len(all_hashes);recurse(obj)
  record.append({"path":str(p),"additional_hashes":len(all_hashes)-before,"hashes_only":True})
 return all_hashes,record

def decode_and_link(raw,index):
 # Parquet's JSON list is decoded exactly, not interpreted as executable code.
 msgs=[json.loads(x) if isinstance(x,str) else copy.deepcopy(x) for x in raw["messages"]]
 tools=copy.deepcopy(raw["tools"])
 if not 1<=len(tools)<=20:raise gate.Reject("toolset_size")
 for t in tools:
  f=t["function"];name=f["name"]
  if name not in REVIEWED:raise gate.Reject("tool_outside_positive_allowlist")
  family,desc,expected_types,required=REVIEWED[name]
  if t.get("type")!="function" or f.get("description")!=desc:raise gate.Reject("unreviewed_schema_variant")
  p=f["parameters"]
  if isinstance(p.get("properties"),str):p["properties"]=json.loads(p["properties"])
  props=p["properties"]
  if p.get("type")!="object" or set(p)!={"type","properties","required"} or p.get("required")!=required or {k:v.get("type") for k,v in props.items()}!=expected_types:
   raise gate.Reject("unreviewed_schema_variant")
  if any(set(v)!={"type","description"} or not isinstance(v["description"],str) for v in props.values()):raise gate.Reject("unreviewed_schema_variant")
  if set(f)!={"name","description","parameters","return"} or set(f["return"])!={"type","description"} or f["return"]["type"]!="string":
   raise gate.Reject("unreviewed_schema_variant")
 # Apply full inherited lexical/PII gate prior to normalizing/discarding fields.
 if any(m.get("reasoning_content") is not None for m in msgs):raise gate.Reject("unexpected_reasoning_content")
 gate.safety_check(canonical({"messages":msgs,"tools":tools}))
 user="\n".join(m.get("content","") or "" for m in msgs if m.get("role")=="user")
 if ACTION_INTENT.search(user): raise gate.Reject("stateful_or_sensitive_user_intent")
 # The source has named tool replies but no IDs. Assign deterministic IDs only
 # if explicit reply order/name is exactly consistent. No repair/reorder/drop.
 pending=deque();call_count=0
 for m in msgs:
  role=m.get("role")
  if pending and role!="tool":raise gate.Reject("unanswered_prior_call")
  if role=="assistant" and m.get("tool_calls"):
   for c in m["tool_calls"]:
    f=c["function"];name=f["name"]
    if name=="calculate":
     args=f["arguments"]
     if isinstance(args,str):args=json.loads(args)
     if not ARITHMETIC.fullmatch(str(args.get("expression",""))):raise gate.Reject("non_arithmetic_calculator_argument")
    call_count+=1;cid=f"mini-{index:03}-{call_count:03}"
    if "id" in c:raise gate.Reject("unexpected_source_identifier")
    c["id"]=cid;pending.append((name,cid))
  elif role=="tool":
   if not pending:raise gate.Reject("tool_response_without_call")
   name,cid=pending.popleft()
   if m.get("name")!=name or "tool_call_id" in m:raise gate.Reject("ambiguous_tool_response_pairing")
   m["tool_call_id"]=cid
 if pending:raise gate.Reject("unanswered_prior_call")
 return msgs,tools

def curate(output,paths,hashfiles):
 import pyarrow
 import pyarrow.parquet as pq
 if output.exists() and any(output.iterdir()):raise FileExistsError("new output directory required")
 output.mkdir(parents=True,exist_ok=True)
 block,checks=holdout_hashes(paths,hashfiles)
 data,transport=fetch()
 raw_rows=pq.read_table(pyarrow.BufferReader(data)).to_pylist()
 assert len(raw_rows)==500
 seen=set();accepted=[];reject=Counter();schema_hashes={}
 # Reuse the original positive-scope/structure gates, only adding the exact
 # reviewed schemas above. Internal source fields assigned by normalize_row
 # are replaced by this dataset's independent provenance, never NVIDIA claims.
 original=dict(gate.TOOL_KIND)
 gate.TOOL_KIND.update({k:v[0] for k,v in REVIEWED.items()})
 try:
  for index,raw in enumerate(raw_rows):
   try:
    msgs,tools=decode_and_link(raw,index)
    source_digest=digest(canonical(raw).encode())
    uid=str(uuid.uuid5(uuid.NAMESPACE_URL,f"{REPO}/{REVISION}/{FILE}#{index}"))
    row=gate.normalize_row({"uuid":uid,"used_in":["train"],"messages":msgs,"tools":tools},
        source_split="tool_calling",raw_index=index,raw_sha256=source_digest,source_hash_kind="pinned_parquet_canonical_row_json")
    # Per-row source metadata never mislabels static template corpus as teacher.
    meta=row["metadata"]
    meta.update(id=f"public-mini-{index:03d}-{source_digest[:10]}",source="public_static_synthetic",source_dataset=REPO,
        source_revision=REVISION,source_revision_pin=True,source_split="train",source_row_index=index,
        source_uuid=None,source_raw_sha256=source_digest,source_hash_kind="pinned_parquet_canonical_row_json",
        source_license=LICENSE,source_teacher_pool=[],per_row_teacher="not_claimed_template_composed",
        modifications=["decoded_public_parquet_JSON_fields","deterministic_named_tool_call_ids_preserved_source_order","normalized_TRL_schema"],
        structural_valid=True,replay_verified=False,verified=False,
        quality_status="static_template_composed_not_outcome_verified")
    ph=prompt_hashes(row["messages"])
    if ph&block:raise gate.Reject("prior_training_or_holdout_prompt_overlap")
    joined=gate.fingerprint_prompt(row["messages"])
    if joined in seen:raise gate.Reject("duplicate_prompt")
    seen.add(joined)
    # Check actual function schema hash; all accepted instances have exact review signature.
    for t in tools:
     f=t["function"];name=f["name"];h=digest(canonical(f).encode())
     if name in schema_hashes and schema_hashes[name]!=h:raise gate.Reject("unreviewed_schema_hash_variant")
     schema_hashes[name]=h
    accepted.append(row)
   except gate.Reject as e:reject[str(e)]+=1
   except (ValueError,KeyError,TypeError,AttributeError,RecursionError):reject["parse_or_schema_error"]+=1
 finally:
  gate.TOOL_KIND.clear();gate.TOOL_KIND.update(original)
 del raw_rows,data
 files=[];report=None
 if accepted:
  files=[gate._write_jsonl(output/"sft_public_static_train.jsonl",accepted),
         gate._write_jsonl(output/"swift_public_static_train.jsonl",(to_swift(r) for r in accepted))]
  report=profile_datasets([output/"sft_public_static_train.jsonl"])
  if not report["ok"]:raise ValueError("final static profile failed")
  (output/"profile.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
 manifest={"status":"complete_source_screened" if accepted else "no_accepted_rows","dataset":REPO,
    "revision":REVISION,"source_file":FILE,"source_gated":False,"source_private":False,
    "public_gating_verified_by":"HF public metadata API for this revision; no authentication required",
    "dataset_card":CARD,"license":LICENSE,"source_split":"train","publisher_size":EXPECTED_SIZE,
    "publisher_sha256":EXPECTED_SHA,"publisher_sha_verified":True,"retrieval":transport,
    "source_rows":500,"examined":500,"accepted":len(accepted),"rejections":dict(reject),
    "structural_valid_rows":report["sft"]["valid_rows"] if report else 0,"replay_verified_rows":0,
    "families":dict(Counter(r["metadata"]["family"] for r in accepted)),
    "approved_schema_hashes":schema_hashes,"public_evaluation_gold_used":False,
    "prior_and_holdout_prompt_hashes_checked":len(block),"isolation_sources":checks,
    "training_overlap_or_evaluation_overlap_accepted":0,"files":files,
    "limitations":["Template-composed static dataset explicitly licensed for SFT by original owner; no Teacher model inference claimed.",
                   "No true tool execution or task outcome verification; never RL reward data.",
                   "All advertised tools (including distractors) must be reviewed, and no original tool or sensitive field was deleted to get through gate.",
                   "Exact prompt fingerprints are not semantic decontamination.", "Finite source 500; conservative domain and safety filter can produce small subset."],
    "notice":"Source qgallouedec/tool-calls-mini, Apache-2.0, copyright/source credit retained. Normalized IDs and format; no hot model output or private reasoning."}
 (output/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n")
 (output/"NOTICE.md").write_text(f"# Public static source attribution\n\n{REPO}, published by qgallouedec\n\n{CARD}\n\nApache License 2.0: https://www.apache.org/licenses/LICENSE-2.0\n\nSynthetic template-composed train corpus; changes limited to scope filtering, linked call IDs, and message schema normalization.\n")
 print(json.dumps({k:manifest[k] for k in ("status","accepted","rejections","families","structural_valid_rows","replay_verified_rows","prior_and_holdout_prompt_hashes_checked","training_overlap_or_evaluation_overlap_accepted")},indent=2),flush=True)
 return manifest

if __name__=="__main__":
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument("--output",required=True,type=Path);p.add_argument("--holdout",nargs="+",type=Path,required=True);p.add_argument("--hashfiles",nargs="+",type=Path,required=True)
 a=p.parse_args();curate(a.output,a.holdout,a.hashfiles)
