#!/usr/bin/env python3
"""Pre-register 600 original V3 SFT-train fixtures for future open Teacher (CPU only)."""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict,deque
import json,random
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from agentic_factory.dataset_v3 import FAMILIES,BRANCHES
from agentic_factory.environment_v3 import VERSION
from agentic_factory.factory import write_jsonl,atomic_text,canonical
from agentic_factory.teacher_collection import deterministic_queue,read_exclusions
from agentic_factory.trajectory import reference_trajectory,verify
from scripts.qwen_native_sft import read_bound_jsonl
from scripts.build_v2_rl_pool import file_digest,digest

EXCLUSION_PATHS=(
 '20261203-native-sft-data/rl_private_train.jsonl','20261203-native-sft-data/rl_private_dev.jsonl',
 '20261202-reference-v1/exports/rl_private_test.jsonl','20261202-challenge/rl_private_test.jsonl','20261203-v2-tasks/rl_private_test.jsonl',
 '20261202-rl-v1/rl_private_train.jsonl','20261203-v2-rl-train/rl_private_train.jsonl','20261204-scaled-v2-rl-train/rl_private_train.jsonl',
 '20261204-office-v3-sft-candidates/rl_private_dev.jsonl','20261204-office-v3-sft-candidates/rl_private_test.jsonl','20261204-office-v3-rl-train/rl_private_train.jsonl',
)


def prompt_stratum(task):
    context=task['prompt'].split('｜',1)[0].removeprefix('【')
    ending='only_json' if '只返回一个 JSON 对象' in task['prompt'] else 'structured_json' if '请给出单个结构化 JSON' in task['prompt'] else None
    if ending is None or not context:raise ValueError('unknown V3 prompt template')
    return context,ending


def select(tasks,seed,per_family=150):
    bins=defaultdict(lambda:defaultdict(list))
    for t in tasks:
        bins[t['family'],t['provenance']['scenario_variant']][prompt_stratum(t)].append(t)
    rng=random.Random(seed);selected=[]
    for family in FAMILIES:
        q,r=divmod(per_family,len(BRANCHES[family]))
        for i,branch in enumerate(BRANCHES[family]):
            n=q+(i<r);sub=bins[family,branch];keys=sorted(sub);rng.shuffle(keys)
            if sum(map(len,sub.values()))<n:raise ValueError('source branch cannot fill quota')
            queues={}
            for k in keys:
                rows=sorted(sub[k],key=lambda x:x['id']);rng.shuffle(rows);queues[k]=deque(rows)
            for _ in range(n):
                active=[k for k in keys if queues[k]]
                # Balanced context/ending rotation, naturally exhaust sparse strata.
                k=active[0];selected.append(queues[k].popleft());keys.remove(k);keys.append(k)
    return selected


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--runs-dir',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--seed',type=int,default=2026120406);a=p.parse_args(argv)
    root=a.runs_dir/'20261204-office-v3-sft-candidates';mp=root/'manifest.json';source,manifest,bound=read_bound_jsonl(root/'rl_private_train.jsonl',mp);refs,_,rbound=read_bound_jsonl(root/'sft_train.jsonl',mp)
    if manifest.get('environment_version')!=VERSION or 'train' not in manifest['split_seeds'] or len(source)!=2400 or len(refs)!=2400:raise ValueError('unexpected V3 staged source')
    by={t['id']:t for t in source};rby={r['metadata']['id']:r for r in refs}
    if len(by)!=len(source) or len(rby)!=len(refs) or by.keys()!=rby.keys():raise ValueError('reference/task lineage mismatch')
    for ident,t in by.items():
        if t['split']!='train' or t['environment_version']!=VERSION or t['provenance']['seed']!=manifest['split_seeds']['train'] or t['provenance']['synthetic'] is not True:raise ValueError('non-train/foreign source')
        ref=rby[ident];meta=ref['metadata']
        if meta['split']!='train' or meta['source']!='synthetic_reference_policy' or meta['verified'] is not True or ref['tools']!=t['tools'] or ref['messages']!=reference_trajectory(t) or not verify(t,ref['messages'])['passed']:raise ValueError('source reference not exact replay-verified')
    tasks=select(source,a.seed);excluded,lineage=read_exclusions([a.runs_dir/x for x in EXCLUSION_PATHS]);ordered=deterministic_queue(tasks,seed=a.seed,exclusions=excluded)
    if len(ordered)!=600 or len({x['id'] for x in ordered})!=600 or not all(t==by[t['id']] for t in ordered):raise ValueError('pilot not exact 600 unique source subset')
    family=Counter(t['family'] for t in ordered);branches=Counter(t['family']+':'+t['provenance']['scenario_variant'] for t in ordered);strata=Counter(t['family']+':'+t['provenance']['scenario_variant']+':'+':'.join(prompt_stratum(t)) for t in ordered)
    if set(family.values())!={150} or set(family)!=set(FAMILIES):raise ValueError('family selection imbalance')
    for f in FAMILIES:
        values=[branches[f+':'+b] for b in BRANCHES[f]]
        if max(values)-min(values)>1:raise ValueError('branch selection imbalance')
    out=a.output_dir
    if out.exists() and any(out.iterdir()):raise FileExistsError('new output directory must be empty')
    file=write_jsonl(out/'teacher_private_train.jsonl',ordered)
    public=a.runs_dir/'20261204-scale-plan'/'public-isolation.json';pa=json.loads(public.read_text())
    if pa['status']!='exact_fingerprint_isolation_passed' or not any(x['root']=='20261204-office-v3-sft-candidates' and x['sha256']==bound['sha256'] for x in pa['training_sources']):raise ValueError('parent V3 source not bound by public isolation audit')
    m={'status':'preregistered_cpu_only','purpose':'Pilot 600 synthetic train fixtures for future authorized local open model teacher generation AFTER public evaluation; no model run yet.',
       'split':'train','source':VERSION,'source_scenario_seed':manifest['split_seeds']['train'],'selection_and_queue_seed':a.seed,'rows':len(ordered),'file':file,
       'source_private':bound,'source_reference':rbound,'family_counts':dict(sorted(family.items())),'branch_counts':dict(sorted(branches.items())),'prompt_template_strata':dict(sorted(strata.items())),
       'reference_replay_passed':len(ordered),'source_reference_audited':len(source),'native_teacher_deterministic_queue_passed':True,'collector_exclusion_files':list(EXCLUSION_PATHS),'collector_exclusion_lineage':lineage,
       'public_prompt_hash_audit_sha256':file_digest(public),'selected_task_ids':[t['id'] for t in ordered],
       'selected_task_sha256s':[{'id':t['id'],'sha256':digest(canonical(t).encode())} for t in ordered],
       'replacement_policy':'These 600 IDs intentionally belong to the existing 2400 V3 reference SFT train pool (same exact private task SHA). An accepted Teacher trajectory supersedes the corresponding reference row, never adds another duplicate row; a rejected or ungenerated identity retains its reference row. Do NOT include the parent V3 train file in collector --excluded because intentional same-ID replacement is required.',
       'limitations':['No public benchmark prompt/answer, dev/test task or RL train identity used as Teacher candidate. Public comparison only answer-free exact hash/ID against parent source.','Reference replay is not Teacher success or model score. No new Teacher rows produced until actual collection.', 'Template strata cover existing authored prompt wrappers, not independent human paraphrases.'],
       'collector_example_args':['--tasks-file',str(out/'teacher_private_train.jsonl'),'--seed',str(a.seed),'--backend','transformers','--tp','4','--batch-size','4','--workers','16','--max-model-len','4096','--max-tokens','512','--max-turns','16','--max-new-attempts','600','--budget-seconds','14400','--excluded',*[str(a.runs_dir/x) for x in EXCLUSION_PATHS],'--confirm-training-rights'],
       'collector_note':'Operator must supply verified licensed local Teacher --model-dir, optional exact existing --adapter-dir, isolated new --output-dir, actual authorized idle CUDA devices, and outer finite timeout. Run only after public baseline; this manifest does not authorize or start a GPU job.'}
    atomic_text(out/'manifest.json',json.dumps(m,ensure_ascii=False,indent=2)+'\n');print(json.dumps({k:m[k] for k in ('rows','family_counts','branch_counts','reference_replay_passed','native_teacher_deterministic_queue_passed','file')},ensure_ascii=False,indent=2));return 0
if __name__=='__main__':raise SystemExit(main())
