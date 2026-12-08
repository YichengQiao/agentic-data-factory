#!/usr/bin/env python3
"""Produce the strictly reviewed subset of the public static import.

Manual source-row allowlist was chosen by inspecting the accepted train-only
traces' user intent, full candidate schemas, tool arguments/observations and
final response. Public benchmark answers never read. Keep original messages
and tool definitions unmodified; review is NOT outcome/replay verification.
"""
from __future__ import annotations
import argparse
import ast
import math
import operator
import re
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import import_public_agentic as gate
from scripts.import_public_tool_calls_mini import prompt_hashes
from agentic_factory.profile import profile_datasets,to_swift,to_trl

ROOT=Path("runs/20261204-public-training-import")
# Avoid manifest-level quality overclaims. A deliberately small set survives
# review because synthetic tool outcomes can be factually wrong or ambiguous.
MINI_APPROVED={18,87,98,115,172,275,310,363,373,417,472,498}
NV1_APPROVED={4932621203,8224939644,9865411395,9865799770}
NV2_APPROVED={8225487029,8227029086,9048384949,9049428813,9054936966,9878428438,9879625847}

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def numeric_expression(text):
 """Small local arithmetic interpreter, never eval/exec or a tool backend."""
 tree=ast.parse(text,mode="eval")
 if len(list(ast.walk(tree)))>128:raise ValueError("oversized arithmetic expression")
 binary={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Div:operator.truediv,ast.Pow:operator.pow,ast.Mod:operator.mod}
 def visit(node,depth=0):
  if depth>20:raise ValueError("arithmetic depth")
  def rec(x):return visit(x,depth+1)
  if isinstance(node,ast.Constant) and type(node.value) in (int,float):
   result=float(node.value)
  elif isinstance(node,ast.UnaryOp) and type(node.op) in (ast.UAdd,ast.USub):
   result=rec(node.operand)*(1 if isinstance(node.op,ast.UAdd) else -1)
  elif isinstance(node,ast.BinOp) and type(node.op) in binary:
   a,b=rec(node.left),rec(node.right)
   if isinstance(node.op,ast.Pow) and abs(b)>100:raise ValueError("arith exponent bound")
   result=binary[type(node.op)](a,b)
  elif isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=="sqrt" and len(node.args)==1 and not node.keywords:
   result=math.sqrt(rec(node.args[0]))
  else:raise ValueError("non-arithmetic expression")
  if type(result) not in (int,float) or not math.isfinite(result) or abs(result)>1e20:raise ValueError("invalid arithmetic result")
  return result
 return visit(tree.body)

def check_calculator_observations(row):
 entry=to_trl(row);expected={};n=0
 for m in entry["messages"]:
  for call in m.get("tool_calls",[]):
   if call["function"]["name"]=="calculate":
    expected[call["id"]]=numeric_expression(call["function"]["arguments"]["expression"])
  if m["role"]=="tool" and m.get("tool_call_id") in expected:
   value=m["content"]
   try:
    parsed=json.loads(value)
    if isinstance(parsed,(float,int)):result=float(parsed)
    elif isinstance(parsed,dict) and isinstance(parsed.get("text"),str):
     match=re.search(r"=\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*$",parsed["text"])
     if not match:raise ValueError("unknown calculator observation")
     result=float(match[1])
    else:raise ValueError("unknown calculator observation")
   except json.JSONDecodeError:
    result=float(value.strip())
   if not math.isclose(expected.pop(m["tool_call_id"]),result,rel_tol=1e-8,abs_tol=1e-8):raise ValueError("calculator observation numeric mismatch")
   n+=1
 if expected:raise ValueError("missing calculator observation")
 return n


def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument("--output",required=True,type=Path)
 p.add_argument("--include-nv2",action="store_true")
 a=p.parse_args();out=a.output
 if out.exists() and any(out.iterdir()):raise FileExistsError("new review output required")
 out.mkdir(parents=True,exist_ok=True)
 sources=[("tool-calls-mini-v2","source_row_index",MINI_APPROVED),("nemotron-v4-spread-windows-v1","source_byte_offset",NV1_APPROVED)]
 if a.include_nv2:sources.append(("nemotron-v4-safe-domain-windows-v2","source_byte_offset",NV2_APPROVED))
 rows=[];seen=set();sources_meta=[];arithmetic_observations=0
 for name,key,ids in sources:
  d=ROOT/name;f=d/"sft_public_static_train.jsonl";m=json.loads((d/"manifest.json").read_text())
  matching=set()
  for line in f.read_text().splitlines():
   r=json.loads(line);meta=r["metadata"]
   if meta[key] not in ids:continue
   if meta["split"]!="train" or meta["replay_verified"] is not False or meta["verified"] is not False:raise ValueError("static provenance mismatch")
   # No schema repair or text modification; only extra review provenance.
   to_trl(r);gate.safety_check(gate.canonical({"messages":r["messages"],"tools":r["tools"]}))
   fingerprints=prompt_hashes(r["messages"])
   if fingerprints&seen:raise ValueError("cross-source overlapping reviewed prompt")
   seen.update(fingerprints)
   arithmetic_count=check_calculator_observations(r)
   arithmetic_observations+=arithmetic_count
   meta["arithmetic_observations_checked"]=arithmetic_count
   meta["manual_quality_review"]="static_protocol_review_passed"
   meta["manual_quality_review_note"]="Reviewed explicit benign source trajectory for clear intent, tool-result consistency and obvious template defects. External factual correctness/replay unverified."
   rows.append(r);matching.add(meta[key])
  if matching!=ids:raise ValueError("approved source row set not exact")
  sources_meta.append({"input":name,"original_imported":m["accepted"],"review_accepted":len(matching),"review_not_selected":m["accepted"]-len(matching),"approved_source_keys":sorted(matching),"source_manifest_sha256":sha(d/"manifest.json"),"source_train_sha256":sha(f)})
 files=[gate._write_jsonl(out/"sft_public_static_train.jsonl",rows),gate._write_jsonl(out/"swift_public_static_train.jsonl",(to_swift(r) for r in rows))]
 profile=profile_datasets([out/"sft_public_static_train.jsonl"])
 if not profile["ok"]:raise ValueError("final profile errors")
 (out/"profile.json").write_text(json.dumps(profile,ensure_ascii=False,indent=2)+"\n")
 manifest={"status":"reviewed_static_only","accepted":len(rows),"structural_valid_rows":profile["sft"]["valid_rows"],"replay_verified_rows":0,"sources":sources_meta,"families":dict(Counter(r["metadata"]["family"] for r in rows)),"public_eval_gold_used":False,"arithmetical_tool_observations_checked":arithmetic_observations,"files":files,
 "isolated_prior_training_and_eval":"Each original import rejected overlaps using exact user prompt hashes before review; cross-source hash check repeated.",
 "manual_review_exclusion_reasons":["Incorrect timezone/placeholder translation/fake or ambiguous market quotes", "Minimum-price selection and currency ambiguity", "Plaintext tool errors/failures; ungrounded or inconsistent answers", "Weather forecast unsupported by current-only tool; unrelated date snapshots", "Numerical rounding inconsistency","Other synthetic-template quality limitations"],
 "usage":"Static SFT candidates only. NOT baseline replay reference, RL reward data, verified factual responses, or new model distillation. This small batch is not sufficient for scale training and should not be silently mixed into the verified native SFT source."}
 (out/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n")
 (out/"NOTICE.md").write_text("# Public source attribution\n\n- qgallouedec/tool-calls-mini — Apache-2.0.\n- NVIDIA Nemotron-SFT-Agentic-v4 — OpenMDW-1.1; persona-grounding source NVIDIA Nemotron-Personas-USA CC BY 4.0.\n\nSee each input import's full NOTICE and source card; manual filtering and metadata annotations only.\n")
 print(json.dumps({k:manifest[k] for k in ("status","accepted","structural_valid_rows","replay_verified_rows","families")},ensure_ascii=False,indent=2))
if __name__=="__main__":main()
