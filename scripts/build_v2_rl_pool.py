#!/usr/bin/env python3
"""Build a fresh train-only V2 RL pool and prove corpus disjointness.

Audits available prior task JSONL, SFT/public framework exports, prior model
attempt/eval/rollout JSONL, dataset manifests, and checkpointed read-only
SQLite jobs.task fixtures. Prior corpora may overlap one another; no new task
may overlap any indexed ID/group/prompt/state or declared scenario seed.
Only private train fixtures are exported; no reference transcript is model
input. This script performs no model/GPU/network calls.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, field
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import sys
from typing import Any, Mapping

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from agentic_factory.dataset_v2 import FAMILIES, generate_tasks_v2, canonical
from agentic_factory.environment_v2 import VERSION
from agentic_factory.reference_v2 import REFERENCE_POLICY_VERSION
from agentic_factory.trajectory import reference_trajectory, verify, VERIFIER_VERSION
from agentic_factory.factory import atomic_text,write_jsonl

AUDIT_VERSION="v2-rl-split-audit-v1"
FIELDS=("id","group_id","prompt_sha256","state_sha256","source_seed","scenario_seed")
EXCLUDED_DIR_NAMES={"model-cache","model","adapter","checkpoints","__pycache__"}


def digest(raw:bytes)->str:
    return sha256(raw).hexdigest()


def prompt_hash(prompt:str)->str:
    return digest(" ".join(prompt.split()).encode("utf-8"))


def file_digest(path:Path)->str:
    h=sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""):
            h.update(chunk)
    return h.hexdigest()


def _text(content:Any)->str|None:
    if isinstance(content,str):
        return content if content.strip() else None
    if isinstance(content,list):
        pieces=[]
        for item in content:
            if isinstance(item,dict) and item.get("type") in ("text","input_text") and isinstance(item.get("text"),str):
                pieces.append(item["text"])
        joined="\n".join(pieces)
        return joined if joined.strip() else None
    return None


def _user_prompts(messages:Any):
    if isinstance(messages,list):
        for message in messages:
            if isinstance(message,dict) and message.get("role")=="user":
                value=_text(message.get("content"))
                if value:
                    yield value


def fingerprints(item:Mapping[str,Any], *, is_manifest:bool=False)->dict[str,set]:
    result={f:set() for f in FIELDS}
    meta=item.get("metadata")
    prov=item.get("provenance")
    sources=[item]
    if isinstance(meta,dict):
        sources.append(meta)
    for row in sources:
        for key in ("id","task_id","base_id"):
            if isinstance(row.get(key),str) and row[key]:
                result["id"].add(row[key])
        for key in ("group_id","base_group_id"):
            if isinstance(row.get(key),str) and row[key]:
                result["group_id"].add(row[key])
        for key in ("prompt","user_request","question","instruction"):
            value=row.get(key)
            if isinstance(value,str) and value.strip():
                result["prompt_sha256"].add(prompt_hash(value))
        for key in ("messages","prompt"):
            for prompt in _user_prompts(row.get(key)):
                result["prompt_sha256"].add(prompt_hash(prompt))
        state=row.get("initial_state")
        if isinstance(state,dict):
            result["state_sha256"].add(digest(canonical(state).encode("utf-8")))
    if isinstance(prov,dict):
        for key,result_key in (("base_id","id"),("base_group_id","group_id"),("base_prompt_sha256","prompt_sha256")):
            if isinstance(prov.get(key),str) and prov[key]:
                result[result_key].add(prov[key])
        for source_name,seed_name in (("source","seed"),("challenge_source","challenge_seed")):
            seed=prov.get(seed_name)
            if type(seed) is int:
                result["scenario_seed"].add(seed)
                source=prov.get(source_name)
                if isinstance(source,str) and source:
                    result["source_seed"].add((source,seed))
    if is_manifest:
        # Dataset manifests may declare seeds even if no rows were retained.
        # Never treat per-rollout sampling RNG seeds as scenario generation seeds.
        for row in [item,item.get("config")]:
            if isinstance(row,dict) and type(row.get("seed")) is int:
                seed=row["seed"]
                result["scenario_seed"].add(seed)
                source=row.get("source") or row.get("environment_version")
                if isinstance(source,str) and source:
                    result["source_seed"].add((source,seed))
    # Some collection logs embed a structured task/result beneath a wrapper.
    # Only known task/episode containers are considered, not arbitrary model
    # outputs or tool-response text.
    for key in ("task","outcome","episode","last_outcome"):
        nested=item.get(key)
        if isinstance(nested,dict):
            for field,values in fingerprints(nested).items():
                result[field].update(values)
    return result


@dataclass
class Index:
    values:dict[str,set]=field(default_factory=lambda:{k:set() for k in FIELDS})
    files:list[dict]=field(default_factory=list)

    def add_file(self,path:Path,kind:str,rows:list[dict],sha:str,display:Path):
        local={k:set() for k in FIELDS}
        covered=Counter()
        for row in rows:
            found=fingerprints(row,is_manifest=(kind=="manifest"))
            for name,values in found.items():
                local[name].update(values)
                if values:
                    covered[name]+=1
        for name,values in local.items():
            self.values[name].update(values)
        self.files.append({
            "path":str(display),"kind":kind,"rows":len(rows),"sha256":sha,
            "field_rows":{k:covered[k] for k in FIELDS},
            "unique_fingerprints":{k:len(v) for k,v in local.items()},
        })


def _jsonl(raw:bytes,path:Path)->list[dict]:
    rows=[]
    for i,line in enumerate(raw.splitlines(),1):
        if not line.strip():
            continue
        try:
            row=json.loads(line)
        except (ValueError,UnicodeError) as exc:
            raise ValueError(f"invalid existing JSONL {path}:{i}") from exc
        if not isinstance(row,dict):
            raise ValueError(f"existing row is not object {path}:{i}")
        rows.append(row)
    return rows


def _sqlite_tasks(path:Path)->tuple[list[dict],str]:
    # Immutable snapshot mode avoids writing shared-memory/WAL files in old
    # run directories. Require checkpointed DBs rather than ignoring WAL tasks.
    wal=path.with_name(path.name+"-wal")
    if wal.exists() and wal.stat().st_size:
        raise ValueError(f"nonempty WAL: need an explicit checkpointed snapshot for audit: {path}")
    before=file_digest(path)
    uri=path.resolve().as_uri()+"?mode=ro&immutable=1"
    db=sqlite3.connect(uri,uri=True)
    try:
        cols={r[1] for r in db.execute("PRAGMA table_info(jobs)")}
        if "task" not in cols:
            raise ValueError(f"existing SQLite jobs table lacks task fixtures: {path}")
        rows=[]
        for (value,) in db.execute("SELECT task FROM jobs"):
            obj=json.loads(value)
            if not isinstance(obj,dict) or not isinstance(obj.get("initial_state"),dict):
                raise ValueError(f"invalid persisted private task: {path}")
            rows.append(obj)
    finally:
        db.close()
    after=file_digest(path)
    if before!=after or (wal.exists() and wal.stat().st_size):
        raise ValueError(f"existing SQLite changed during audit: {path}")
    return rows,before


def _inside(path:Path,root:Path)->bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def build_index(runs_dir:Path,output_dir:Path,required_roots:list[str])->Index:
    runs=runs_dir.resolve()
    if not runs.is_dir():
        raise ValueError(f"runs directory does not exist: {runs}")
    for name in required_roots:
        path=runs/name
        if not path.is_dir() or not _inside(path,runs):
            raise ValueError(f"missing/invalid mandatory exclusion corpus: {name}")
    index=Index()
    files=[]
    for path in runs.rglob("*"):
        if not path.is_file() or _inside(path,output_dir):
            continue
        rel=path.relative_to(runs)
        if any(part in EXCLUDED_DIR_NAMES for part in rel.parts[:-1]):
            continue
        if path.suffix==".jsonl" or path.name=="manifest.json" or path.name in {"jobs.sqlite3","teacher.sqlite3"}:
            files.append(path)
    for path in sorted(files):
        if path.suffix==".jsonl":
            raw=path.read_bytes()
            rows=_jsonl(raw,path)
            index.add_file(path,"jsonl",rows,digest(raw),path.relative_to(runs))
        elif path.name=="manifest.json":
            raw=path.read_bytes()
            packed=json.loads(raw)
            if not isinstance(packed,dict):
                raise ValueError(f"existing manifest not object: {path}")
            index.add_file(path,"manifest",[packed],digest(raw),path.relative_to(runs))
        else:
            rows,sha=_sqlite_tasks(path)
            index.add_file(path,"sqlite_jobs_task",rows,sha,path.relative_to(runs))
    for required in required_roots:
        if not any(Path(item["path"]).parts[0]==required for item in index.files):
            raise ValueError(f"mandatory exclusion corpus had no auditable file: {required}")
    if not index.files:
        raise ValueError("no prior corpus records found")
    return index


def validate_new(tasks:list[dict],index:Index,seed:int)->dict:
    seen={k:set() for k in ("id","group_id","prompt_sha256","state_sha256")}
    family=Counter()
    branches=Counter()
    difficulty=Counter()
    required_calls=Counter()
    reference_calls=Counter()
    calculator_count=0
    for task in tasks:
        if task.get("split")!="train" or task.get("environment_version")!=VERSION:
            raise ValueError("new pool contains non-train or non-V2 task")
        if task.get("provenance",{}).get("seed")!=seed or task["provenance"].get("source")!=VERSION:
            raise ValueError("new pool scenario seed/source mismatch")
        found=fingerprints(task)
        for field,values in found.items():
            if not values:
                raise ValueError(f"new task lacks {field}: {task['id']}")
            overlap=values & index.values[field]
            if overlap:
                raise ValueError(f"prior corpus collision in {field}: {task['id']}")
            if field in seen:
                if seen[field]&values:
                    raise ValueError(f"internal pool duplicate in {field}: {task['id']}")
                seen[field].update(values)
        reference=reference_trajectory(task)
        replay=verify(task,reference)
        if replay.get("passed") is not True or replay.get("reward")!=1.0:
            raise ValueError(f"new reference replay failed: {task['id']}")
        family[task["family"]]+=1
        branches[f"{task['family']}:{task['provenance']['scenario_variant']}"]+=1
        difficulty[task["provenance"]["difficulty"]]+=1
        required_calls[len(task["required_calls"])]+=1
        reference_calls[len(task["reference_steps"])]+=1
        calculator_count+=any(s["name"]=="calculate" for s in task["reference_steps"])
    if set(family)!=set(FAMILIES) or len(set(family.values()))!=1:
        raise ValueError("new RL pool family counts must be exactly balanced")
    return {
        "families":dict(sorted(family.items())),
        "branch_counts":dict(sorted(branches.items())),
        "difficulty_counts":dict(sorted(difficulty.items())),
        "required_call_histogram":{str(k):v for k,v in sorted(required_calls.items())},
        "reference_call_histogram":{str(k):v for k,v in sorted(reference_calls.items())},
        "reference_avg_calls":round(sum(k*v for k,v in reference_calls.items())/len(tasks),4),
        "reference_calculator_tasks":calculator_count,
        "unique_new":{k:len(v) for k,v in seen.items()},
        "reference_replay_passed":len(tasks),
    }


def main(argv:list[str]|None=None)->int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir",type=Path,required=True)
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--count",type=int,default=1600)
    parser.add_argument("--seed",type=int,default=2026120330)
    parser.add_argument("--require-root",action="append",default=[])
    args=parser.parse_args(argv)
    if args.count<=0 or args.count%len(FAMILIES):
        parser.error("--count must be a positive multiple of the V2 family count")
    out=args.output_dir
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("new output directory must be empty")
    index=build_index(args.runs_dir,out,args.require_root)
    tasks=generate_tasks_v2(args.count,args.seed,"train")
    validation=validate_new(tasks,index,args.seed)
    record=write_jsonl(out/"rl_private_train.jsonl",tasks)
    manifest={
        "audit_version":AUDIT_VERSION,"split":"train","source":VERSION,"seed":args.seed,
        "rows":len(tasks),"purpose":"Fresh V2 train-only on-policy RL scenario pool; no SFT/teacher/heldout overlap in audited fingerprints.",
        "reference_policy":REFERENCE_POLICY_VERSION,"verifier":VERIFIER_VERSION,
        **validation,"file":record,
        "disjointness":{
            "passed":True,"checks":list(FIELDS),
            "mandatory_roots":args.require_root,
            "prior_files":len(index.files),
            "prior_unique_fingerprints":{k:len(v) for k,v in index.values.items()},
            "prior_declared_scenario_seeds":sorted(index.values["scenario_seed"]),
            "prior_source_seed_pairs":[list(x) for x in sorted(index.values["source_seed"])],
            "prior_files_by_kind":dict(Counter(entry["kind"] for entry in index.files)),
            "indexed_sources":index.files,
            "limitations":[
                "All locally available prior run JSONL, manifests, and checkpointed SQLite task fixtures were inspected; this does not prove disjointness with unavailable external/unexported corpora.",
                "Each record is checked for fields it actually contains; public SFT/converted rows without private state or generator seed can be checked only through available identity/prompt fields.",
                "Exact ID/group/normalized-prompt/state hashes and source-seed separation do not imply semantic/template independence; V2 families intentionally recur.",
            ],
        },
        "privacy":"Private evaluator/rollout environment input. Models receive only prompt/tools/actual tool observations; do not pass initial_state, expected, reference_steps, provenance, branch labels, or this manifest to model.",
        "training_note":"This is a scenario pool with deterministic replay verification, not model-generated teacher data and not evidence of actual policy performance. No heldout rows or SFT reference trajectories exported.",
    }
    atomic_text(out/"manifest.json",json.dumps(manifest,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({
        "rows":manifest["rows"],"families":validation["families"],
        "reference_replay_passed":validation["reference_replay_passed"],
        "prior_files":manifest["disjointness"]["prior_files"],
        "prior_unique_fingerprints":manifest["disjointness"]["prior_unique_fingerprints"],
        "file":record,"manifest":str(out/"manifest.json"),
    },ensure_ascii=False,indent=2))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
