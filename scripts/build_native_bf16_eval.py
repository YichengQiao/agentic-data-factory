#!/usr/bin/env python3
"""Pre-register a 60-task V1+V2 test-only native-BF16 paired evaluation.

No model/GPU/network calls. Select by deterministic ID hash, family, source
and V2 branch diversity, never by previous model scores. Exclude task IDs
mentioned in locally persisted prior evaluations or evaluation plans.
Audit all available train rows, including previous teacher candidate SQLite
tasks. Preserve existing held-out task records and environments unchanged.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys
from typing import Any

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.build_v2_rl_pool import Index, FIELDS, EXCLUDED_DIR_NAMES, fingerprints, _jsonl, _sqlite_tasks, digest
from scripts.qwen_pilot import stratified_order
from agentic_factory.environment import FAMILIES as V1_FAMILIES
from agentic_factory.dataset_v2 import FAMILIES as V2_FAMILIES, canonical
from agentic_factory.factory import write_jsonl,atomic_text
from agentic_factory.model_runner import run_task
from agentic_factory.trajectory import reference_trajectory, verify

VERSION="native-bf16-fixed60-v1"
SELECTION_SEED=2026120332
EVAL_SEED=2026120331
SOURCES=(
    ("v1_standard","20261202-reference-v1/exports/rl_private_test.jsonl",tuple(V1_FAMILIES),2),
    ("v1_challenge","20261202-challenge/rl_private_test.jsonl",tuple(V1_FAMILIES),1),
    ("v2_advanced","20261203-v2-tasks/rl_private_test.jsonl",tuple(V2_FAMILIES),3),
)
EVAL_FILENAMES={"base.jsonl","baseline.jsonl","post_sft.jsonl","sft.jsonl","rl.jsonl"}
TRAIN_LOG_FILENAMES={"sft_microsteps.jsonl","groups.jsonl","rollouts.jsonl"}


def _inside(path:Path,root:Path)->bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _train_row(row:dict,path:Path)->bool:
    meta=row.get("metadata")
    split=row.get("split")
    if split is None and isinstance(meta,dict):
        split=meta.get("split")
    if split in ("train","dev","validation","test"):
        if path.name.endswith("_train.jsonl") and split!="train":
            raise ValueError(f"explicit non-train row in train-only prior file {path}")
        return split=="train"
    # Converted SFT/Public-RL datasets may intentionally omit metadata. Their
    # train-only filename is the available provenance. Teacher collections,
    # per-step SFT logs and RL sampled groups are train-only by design.
    if path.name.endswith("_train.jsonl") or path.name in TRAIN_LOG_FILENAMES:
        return True
    if any(part.startswith("teacher-") for part in path.parts) and path.name in {"attempts.jsonl","pending.jsonl","rejected.jsonl"}:
        return True
    return False


def audit_prior(runs_dir:Path,output_dir:Path)->tuple[Index,set[str],list[dict]]:
    runs=runs_dir.resolve()
    train=Index()
    previous_eval_ids:set[str]=set()
    eval_sources=[]
    for path in sorted(runs.rglob("*")):
        if not path.is_file() or _inside(path,output_dir):
            continue
        rel=path.relative_to(runs)
        if any(part in EXCLUDED_DIR_NAMES for part in rel.parts[:-1]):
            continue
        if path.suffix==".jsonl":
            raw=path.read_bytes()
            rows=_jsonl(raw,path)
            train_rows=[row for row in rows if _train_row(row,rel)]
            if train_rows:
                train.add_file(path,"jsonl_train_subset",train_rows,digest(raw),rel)
            if path.name in EVAL_FILENAMES:
                mentioned={r["task_id"] for r in rows if isinstance(r.get("task_id"),str)
                           and "messages" in r and "status" in r}
                if mentioned:
                    previous_eval_ids.update(mentioned)
                    eval_sources.append({"path":str(rel),"kind":"result_ids","ids":len(mentioned),"sha256":digest(raw)})
        elif path.name in {"jobs.sqlite3","teacher.sqlite3"}:
            rows,sha=_sqlite_tasks(path)
            train_rows=[row for row in rows if row.get("split")=="train"]
            if train_rows:
                train.add_file(path,"sqlite_train_subset",train_rows,sha,rel)
        elif path.name=="metrics.json":
            raw=path.read_bytes()
            json_obj=json.loads(raw)
            if not isinstance(json_obj,dict):
                raise ValueError(f"invalid metrics file {path}")
            mentioned=set()
            for key in ("task_ids","eval_task_ids"):
                if isinstance(json_obj.get(key),list):
                    mentioned.update(x for x in json_obj[key] if isinstance(x,str))
            if mentioned:
                previous_eval_ids.update(mentioned)
                eval_sources.append({"path":str(rel),"kind":"planned_ids","ids":len(mentioned),"sha256":digest(raw)})
        elif path.name=="manifest.json":
            raw=path.read_bytes()
            obj=json.loads(raw)
            if isinstance(obj,dict) and obj.get("split")=="train" and type(obj.get("seed")) is int:
                # Track explicit dataset declarations even if no rows survived.
                train.add_file(path,"manifest",[obj],digest(raw),rel)
    if not train.files or not train.values["id"] or not train.values["state_sha256"]:
        raise ValueError("training disjointness audit has no usable prior corpus")
    return train,previous_eval_ids,eval_sources


def _source_rows(path:Path)->tuple[list[dict],dict]:
    raw=path.read_bytes()
    source_manifest=path.parent/"manifest.json"
    m_raw=source_manifest.read_bytes()
    manifest=json.loads(m_raw)
    records=manifest.get("files") or [manifest.get("file")]
    expected=next((x for x in records if isinstance(x,dict) and x.get("path")==path.name), None)
    if not expected or expected.get("sha256")!=digest(raw) or expected.get("bytes")!=len(raw):
        raise ValueError(f"held-out source manifest mismatch: {path}")
    rows=_jsonl(raw,path)
    expected_count=expected.get("rows",manifest.get("rows"))
    if expected_count!=len(rows) or len({t["id"] for t in rows})!=len(rows):
        raise ValueError(f"held-out source count/ID mismatch: {path}")
    if any(t.get("split")!="test" for t in rows):
        raise ValueError(f"non-test row in source {path}")
    return rows,{"rows":len(rows),"bytes":len(raw),"sha256":digest(raw),"manifest_sha256":digest(m_raw)}


def _rank(seed:int,source:str,task:dict)->str:
    return sha256(f"{seed}:{source}:{task['family']}:{task['id']}".encode()).hexdigest()


def select_family(candidates:list[dict],n:int,seed:int,source:str,diverse_branches:bool)->list[dict]:
    available=sorted(candidates,key=lambda t:_rank(seed,source,t))
    if len(available)<n:
        raise ValueError(f"insufficient fresh held-out candidates: {source}")
    if not diverse_branches:
        return available[:n]
    # Prefer different documented branches, then fill any remaining slots
    # by the same deterministic hash. No observations of model performance.
    selected=[]; seen=set()
    for row in available:
        branch=row.get("provenance",{}).get("scenario_variant")
        if branch not in seen:
            selected.append(row);seen.add(branch)
            if len(selected)==n:
                return selected
    selected_ids={x["id"] for x in selected}
    selected.extend(t for t in available if t["id"] not in selected_ids)
    return selected[:n]


def prepare(runs_dir:Path,output_dir:Path,selection_seed:int=SELECTION_SEED,eval_seed:int=EVAL_SEED,
            *,sources=SOURCES,version:str=VERSION)->dict:
    runs=runs_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("fixed evaluation output must be new/empty")
    train,previous_eval_ids,old_eval_sources=audit_prior(runs,output_dir)
    selected:list[dict]=[]
    selected_info:dict[str,dict]={}
    source_manifest=[]
    all_selected={k:set() for k in ("id","group_id","prompt_sha256","state_sha256")}
    expected_count=sum(len(families)*n for _,_,families,n in sources)
    if expected_count<=0 or any(type(n) is not int or n<=0 for _,_,_,n in sources):
        raise ValueError("invalid preregistered family quotas")
    for label,relative,families,n in sources:
        rows,summary=_source_rows(runs/relative)
        eligible=defaultdict(list)
        overlaps=Counter()
        for task in rows:
            # Disallow selecting any row with available training lineage overlap,
            # not only exact task ID. Report source corpus integrity issues.
            fp=fingerprints(task)
            if any(fp[k]&train.values[k] for k in FIELDS):
                for k in FIELDS:
                    if fp[k]&train.values[k]:
                        overlaps[k]+=1
                continue
            if fp["id"] & previous_eval_ids:
                continue
            eligible[task["family"]].append(task)
        # Sources were registered as held-out. If any actual training collision
        # occurs, abort rather than silently describe the corpus as clean.
        if overlaps:
            raise ValueError(f"held-out source overlaps training fingerprints: {label}:{dict(overlaps)}")
        for family in sorted(families):
            picked=select_family(eligible[family],n,selection_seed,label,label in ("v2_advanced","v3_advanced"))
            for task in picked:
                fp=fingerprints(task)
                for field,known in all_selected.items():
                    if known&fp[field]:
                        raise ValueError(f"duplicate selected lineage {field}: {task['id']}")
                    known.update(fp[field])
                reference=reference_trajectory(task)
                outcome=verify(task,reference)
                if outcome.get("passed") is not True or outcome.get("reward")!=1:
                    raise ValueError(f"selected reference replay failed: {task['id']}")
                # Exercise the same generic tool-loop used by both model scripts
                # with deterministic reference assistant turns, CPU only.
                turns=iter([m for m in reference if m["role"]=="assistant"])
                def respond(messages,tools):
                    if messages[0]!={"role":"user","content":task["prompt"]}:
                        raise RuntimeError("runner public prompt mismatch")
                    return next(turns)
                mock=run_task(task,respond,max_turns=12,max_tool_calls=24)
                if mock.get("passed") is not True:
                    raise ValueError(f"selected reference runner failed: {task['id']}")
                selected.append(task)
                selected_info[task["id"]]={
                    "id":task["id"],"family":family,"source":label,
                    "group_id":task["group_id"],"split":"test",
                    "task_sha256":digest(canonical(task).encode()),
                    "prompt_sha256":sorted(fp["prompt_sha256"]),
                    "state_sha256":sorted(fp["state_sha256"]),
                    "scenario_variant":task.get("provenance",{}).get("scenario_variant"),
                    "challenge_variant":task.get("provenance",{}).get("perturbation"),
                    "reference_tool_calls":len(task["reference_steps"]),
                    "reference_assistant_turns":sum(m["role"]=="assistant" for m in reference),
                    "source_file":relative,
                }
        source_manifest.append({"source":label,"path":relative,**summary,
                                "previous_eval_ids_excluded":sum(bool(fingerprints(t)["id"]&previous_eval_ids) for t in rows),
                                "eligible_rows":sum(len(t) for t in eligible.values()),
                                "eligible_per_family":dict(sorted((k,len(v)) for k,v in eligible.items())),
                                "selected_per_family":n,"selected_rows":n*len(families)})
    if len(selected)!=expected_count or len(selected_info)!=expected_count:
        raise ValueError(f"fixed benchmark must contain exactly {expected_count} unique tasks")
    # Both actual evaluators run this ordering function. Serialize tasks in
    # pre-registered order and require the same function to reproduce it.
    ordered=stratified_order(selected,eval_seed)
    ids=[t["id"] for t in ordered]
    if [t["id"] for t in stratified_order(ordered,eval_seed)]!=ids:
        raise RuntimeError("evaluator ordering is not idempotent")
    file=write_jsonl(output_dir/"rl_private_test.jsonl",ordered)
    manifest={
        "version":version,"selection_seed":selection_seed,"eval_seed":eval_seed,
        "evaluation_only":True,"split":"test","rows":expected_count,
        "purpose":"Frozen synthetic business paired native-BF16 Base/SFT/RL comparison, never training input.",
        "file":file,"eval_count":expected_count,"ordered_task_ids":ids,
        "families":dict(sorted(Counter(t["family"] for t in ordered).items())),
        "sources":source_manifest,
        "source_counts":dict(Counter(selected_info[i]["source"] for i in ids)),
        "v2_branches":dict(sorted(Counter(f"{t['family']}:{t.get('provenance',{}).get('scenario_variant')}"
                                          for t in ordered if t.get("environment_version")=="planning-synthetic-v2").items())),
        "v3_branches":dict(sorted(Counter(f"{t['family']}:{t.get('provenance',{}).get('scenario_variant')}"
                                          for t in ordered if t.get("environment_version")=="planning-synthetic-v3").items())),
        "selected_task_details":[selected_info[i] for i in ids],
        "reference_verification":{"replay_passed":expected_count,"generic_runner_passed":expected_count,
                                  "max_reference_tool_calls":max(x["reference_tool_calls"] for x in selected_info.values()),
                                  "max_reference_assistant_turns":max(x["reference_assistant_turns"] for x in selected_info.values())},
        "train_disjointness":{
            "passed":True,"checks":list(FIELDS),"prior_training_files":len(train.files),
            "unique_prior_fingerprints":{k:len(v) for k,v in train.values.items()},
            "prior_training_scenario_seeds":sorted(train.values["scenario_seed"]),
            "prior_training_source_seed_pairs":[list(x) for x in sorted(train.values["source_seed"])],
            "indexed_sources":train.files,
        },
        "previous_eval_exclusion":{"passed":True,"prior_mentioned_ids":len(previous_eval_ids),
                                   "indexed_eval_sources":old_eval_sources,
                                   "note":"Selection uses only previously mentioned IDs, not model scores. Excludes locally persisted prior plans/results, not unknown external evaluations."},
        "settings":{
            "model_family":"native BF16 Qwen3.5/3.6-27B local checkpoint only; no --decompress-quantized",
            "eval_count":expected_count,"seed":eval_seed,"max_seq_len":8192,"max_new_tokens":384,"max_turns":12,
            "max_memory_gib":36,"max_tool_calls":24,"decode":"greedy, enable_thinking=False via qwen_pilot",
            "budget_note":"Keep eval/decode settings identical across all phases; choose enough wall-clock budget for full completion.",
        },
        "limitations":[
            "Exact ID/group/prompt/state/seed disjointness is relative to available local prior training artifacts. Public rows lacking private state/source seed can be checked only through available fields.",
            "All scenarios are prior held-out synthetic test/challenge rows, selected without model performance; results do not measure new task-family or production generalization.",
            "Reference replay and callback dry-run only; native BF16 inference performance not measured here.",
            "Do not use this frozen benchmark to tune adapters, select prompts, or choose training examples; keep all answers/state/reference plans evaluator-private.",
        ],
    }
    atomic_text(output_dir/"manifest.json",json.dumps(manifest,ensure_ascii=False,indent=2)+"\n")
    return manifest


def main(argv:list[str]|None=None)->int:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs-dir",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    a=p.parse_args(argv)
    result=prepare(a.runs_dir,a.output_dir)
    print(json.dumps({k:result[k] for k in ("version","rows","file","families","source_counts","reference_verification")},ensure_ascii=False,indent=2))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
