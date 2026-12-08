#!/usr/bin/env python3
"""Prepare disjoint V3 Office-on-policy task pool, offline and CPU-only."""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from agentic_factory.dataset_v3 import FAMILIES,BRANCHES,generate_tasks_v3
from agentic_factory.environment_v3 import VERSION
from agentic_factory.reference_v3 import REFERENCE_POLICY_VERSION
from agentic_factory.trajectory import reference_trajectory,verify,VERIFIER_VERSION
from agentic_factory.factory import write_jsonl,atomic_text
from agentic_factory.model_runner import run_task
from agentic_factory.grpo_native import validate_train_pool
from scripts.build_v2_rl_pool import FIELDS,fingerprints,_jsonl,digest,file_digest
from scripts.build_scaled_v2_rl_pool import historical_index,AUDIT_ROOTS
from scripts.build_office_sft_extension import include_scaled_rl


def include_office_sft(index,runs:Path):
    root=runs/'20261204-office-v3-sft-candidates';mp=root/'manifest.json';raw=mp.read_bytes();m=json.loads(raw)
    expected={'rl_private_train.jsonl':'train','rl_private_dev.jsonl':'dev','rl_private_test.jsonl':'test','sft_train.jsonl':'train'}
    entries={e['path']:e for e in m.get('files',[])}
    if m.get('environment_version')!=VERSION or m.get('status')!='staged_cpu_only' or entries.keys()!=expected.keys():raise ValueError('office SFT manifest malformed')
    for filename,split in expected.items():
        p=root/filename;data=p.read_bytes();rows=_jsonl(data,p);e=entries[filename]
        if (e['sha256'],e['bytes'],e['rows'])!=(digest(data),len(data),len(rows)) or any(row.get('metadata',row).get('split')!=split for row in rows):raise ValueError('office SFT split/file binding mismatch')
        index.add_file(p,'jsonl',rows,digest(data),p.relative_to(runs))
    index.add_file(mp,'manifest',[m],digest(raw),mp.relative_to(runs))
    return {'manifest_sha256':digest(raw),'splits':{s:v['rows'] for s,v in m['splits'].items()},'seeds':m['split_seeds']}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--runs-dir',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--count',type=int,default=1600);p.add_argument('--seed',type=int,default=2026120405)
    a=p.parse_args(argv);runs=a.runs_dir.resolve();out=a.output_dir.resolve()
    if out.exists() and any(out.iterdir()):raise FileExistsError('new output directory must be empty')
    index=historical_index(runs);v2=include_scaled_rl(index,runs,'20261204-scaled-v2-rl-train');v3=include_office_sft(index,runs)
    if a.seed in index.values['scenario_seed']:raise ValueError('scenario seed previously used')
    tasks=generate_tasks_v3(a.count,a.seed,'train');validate_train_pool(tasks)
    seen={k:set() for k in ('id','group_id','prompt_sha256','state_sha256')};families=Counter();branches=Counter();calls=Counter();runner_passed=0
    for t in tasks:
        fp=fingerprints(t)
        for k,v in fp.items():
            if not v or v&index.values[k]:raise ValueError(f'overlap/missing {k}: {t["id"]}')
            if k in seen:
                if v&seen[k]:raise ValueError(f'duplicate {k}: {t["id"]}')
                seen[k].update(v)
        ref=reference_trajectory(t)
        if verify(t,ref)['passed'] is not True:raise ValueError('V3 RL reference replay failed')
        answers=iter([m for m in ref if m['role']=='assistant'])
        result=run_task(t,lambda messages,tools:next(answers),max_turns=16,max_tool_calls=24)
        if result['passed'] is not True:raise ValueError('V3 RL generic runner reference callback failed')
        runner_passed+=1;families[t['family']]+=1;branches[t['family']+':'+t['provenance']['scenario_variant']]+=1;calls[len(t['reference_steps'])]+=1
    if set(families)!=set(FAMILIES) or len(set(families.values()))!=1:raise ValueError('unbalanced V3 families')
    for f in FAMILIES:
        q=[branches[f+':'+b] for b in BRANCHES[f]]
        if min(q)<=0 or max(q)-min(q)>1:raise ValueError('unbalanced V3 branches')
    file=write_jsonl(out/'rl_private_train.jsonl',tasks)
    m={'status':'staged_cpu_only','source':VERSION,'split':'train','seed':a.seed,'rows':len(tasks),'purpose':'New V3 office RL tasks disjoint from all SFT/dev/test and V2 RL. No model/gradient/GPU operations.',
       'reference_policy':REFERENCE_POLICY_VERSION,'verifier':VERIFIER_VERSION,'file':file,'families':dict(sorted(families.items())),'branches':dict(sorted(branches.items())),
       'reference_replay_passed':len(tasks),'generic_runner_passed':runner_passed,'native_grpo_validate_train_pool_passed':True,'reference_call_histogram':{str(k):v for k,v in sorted(calls.items())},
       'disjointness':{'passed':True,'checks':list(FIELDS),'prior_files':len(index.files),'prior_unique_fingerprints':{k:len(v) for k,v in index.values.items()},'unique_new':{k:len(v) for k,v in seen.items()},'scaled_v2_exclusion':v2,'office_sft_exclusion':v3,'historical_local_roots':list(AUDIT_ROOTS),'indexed_sources':index.files,
                       'limitations':['Exact fingerprint and seed separation against local historical corpora and fresh V2/V3 staged pools; not unexported data.','New tasks share V3 families but independent fixture identities. Public prompt hashes audited separately from answer-free fingerprints; no benchmark data imported as train examples.']},
       'privacy':'Only public prompt/tool schema/actual tool outputs enter model; private expected/plan/state withheld. No SFT or test reference transcript exported.'}
    atomic_text(out/'manifest.json',json.dumps(m,ensure_ascii=False,indent=2)+'\n');print(json.dumps({k:m[k] for k in ('rows','families','branches','reference_replay_passed','generic_runner_passed','native_grpo_validate_train_pool_passed','file')},ensure_ascii=False,indent=2));return 0
if __name__=='__main__':raise SystemExit(main())
