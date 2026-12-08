#!/usr/bin/env python3
"""Independently re-score complete frozen BFCL subset phases and compare them."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from evaluate_bfcl_v4_safe import (load_frozen_plan,score_prediction,results_summary,PROTOCOL,
    PINNED_MANIFEST_SHA256,atomic_text)
from agentic_factory.bfcl_official import CATEGORIES,json_lines,sha256

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan-dir",required=True,type=Path);p.add_argument("--wheel",required=True,type=Path)
    for phase in ("base","sft","rl"):p.add_argument("--"+phase,required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    a=p.parse_args()
    m,o,questions,gold,reqs=load_frozen_plan(a.plan_dir,a.wheel)
    signatures={};rows={};scores={};hashes={}
    for phase in ("base","sft","rl"):
        d=getattr(a,phase)
        metrics=json.loads((d/"metrics.json").read_text())
        if metrics["status"]!="completed":raise ValueError(f"{phase} not complete; do not publish a full paired score")
        s=metrics["run_config"];signatures[phase]=s
        if s["phase"]!=phase or (s["adapter_sha256"] is None)!=(phase=="base") or s["protocol"]!=PROTOCOL or s["manifest_sha256"]!=PINNED_MANIFEST_SHA256:
            raise ValueError(f"{phase} run signature mismatch")
        rows[phase]=json_lines((d/"predictions.jsonl").read_bytes())
        if [r["id"] for r in rows[phase]]!=m["ordered_task_ids"]:
            raise ValueError(f"{phase} task ordering differs")
        for r,q,g,req in zip(rows[phase],questions,gold,reqs):
            other=score_prediction(o,q,g,req,r["response"],prompt_tokens=r["prompt_tokens"],
                    generated_tokens=r["generated_tokens"],length_limit=r["length_limit"])
            if other!=r:raise ValueError(f"{phase} {r['id']} prediction/rescore mismatch")
        scores[phase]=results_summary(rows[phase],m)
        if scores[phase]!=metrics["score"]:raise ValueError(f"{phase} stored score mismatch")
        hashes[phase]={"metrics_sha256":sha256(d/"metrics.json"),"predictions_sha256":sha256(d/"predictions.jsonl")}
    # GPU IDs may differ across runs, but all decoding/batch settings and the
    # exact same base model must match.
    for k in ("version","manifest_sha256","base_manifest_sha256","model_revision","protocol","batch_size","max_memory_gib"):
        if len({json.dumps(s[k],sort_keys=True) for s in signatures.values()})!=1:
            raise ValueError(f"paired setting mismatch: {k}")
    if signatures["sft"]["adapter_sha256"]==signatures["rl"]["adapter_sha256"]:raise ValueError("SFT and RL weights are identical")
    paired={}
    for from_phase,to_phase in (("base","sft"),("sft","rl"),("base","rl")):
        key=from_phase+"_to_"+to_phase
        pair=list(zip(rows[from_phase],rows[to_phase]))
        def compare(pairs):
            n=len(pairs)
            gains=sum(not x["passed"] and y["passed"] for x,y in pairs)
            losses=sum(x["passed"] and not y["passed"] for x,y in pairs)
            return {"n":n,"improved":gains,"regressed":losses,"accuracy_delta":(gains-losses)/n}
        paired[key]={**compare(pair),"categories":{c:compare([(x,y) for x,y in pair if x["category"]==c]) for c in CATEGORIES}}
    result={"status":"complete_three_phase_paired_subset","benchmark":m["benchmark"],"scope":m["scope"],
            "manifest_sha256":PINNED_MANIFEST_SHA256,"scores":scores,"paired":paired,"input_artifacts":hashes,
            "run_signatures":signatures,"independent_rescore_verified":True,
            "warning":"Selected benign non-live Python AST subset only; not BFCL V4 aggregate leaderboard score."}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    if a.output.exists():raise FileExistsError("new summary path required")
    atomic_text(a.output,json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({"status":result["status"],"scores":{p:{k:s[k] for k in ("attempted","passed","accuracy")} for p,s in scores.items()}},ensure_ascii=False,indent=2))
if __name__=="__main__":main()
