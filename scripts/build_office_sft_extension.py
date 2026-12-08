#!/usr/bin/env python3
"""Stage new V3 office SFT reference candidates and private dev/test (CPU only).

No public benchmark data or model outputs are used. Historical internal
fingerprints and the separately staged RL pool are read only for exclusion.
"""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from agentic_factory.dataset_v3 import FAMILIES,BRANCHES,SCHEMA_VERSION,generate_tasks_v3
from agentic_factory.environment_v3 import VERSION
from agentic_factory.reference_v3 import REFERENCE_POLICY_VERSION
from agentic_factory.trajectory import reference_trajectory,verify,VERIFIER_VERSION
from agentic_factory.factory import write_jsonl,atomic_text
from scripts.build_v2_rl_pool import FIELDS, fingerprints, _jsonl,digest,file_digest
from scripts.build_scaled_v2_rl_pool import historical_index,AUDIT_ROOTS


def include_scaled_rl(index,runs:Path,root:str):
    # Only known staged internal synthetic task files; not arbitrary eval files.
    expected='20261204-scaled-v2-rl-train'
    if root!=expected:raise ValueError('scaled RL exclusion root must be the staged internal pool')
    path=runs/root
    manifest=path/'manifest.json';data=path/'rl_private_train.jsonl'
    mb=manifest.read_bytes();m=json.loads(mb);raw=data.read_bytes()
    rows=_jsonl(raw,data)
    bound=m.get('file',{})
    if m.get('status')!='staged_cpu_only' or m.get('source')!='planning-synthetic-v2' or m.get('split')!='train' or bound.get('sha256')!=digest(raw) or bound.get('bytes')!=len(raw) or bound.get('rows')!=len(rows):
        raise ValueError('scaled RL manifest/rows mismatch')
    if any(t.get('split')!='train' or t.get('provenance',{}).get('source')!='planning-synthetic-v2' for t in rows):
        raise ValueError('non-internal scaled RL task')
    index.add_file(data,'jsonl',rows,digest(raw),data.relative_to(runs));index.add_file(manifest,'manifest',[m],digest(mb),manifest.relative_to(runs))
    return bound


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--runs-dir',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
    for split,n in [('train',2400),('dev',160),('test',240)]:p.add_argument('--'+split,type=int,default=n)
    p.add_argument('--seed',type=int,default=2026120402);p.add_argument('--scaled-rl-root',default='20261204-scaled-v2-rl-train')
    a=p.parse_args(argv);runs=a.runs_dir.resolve();out=a.output_dir.resolve()
    if out.exists() and any(out.iterdir()):raise FileExistsError('new output dir must be empty')
    index=historical_index(runs);rl=include_scaled_rl(index,runs,a.scaled_rl_root)
    seeds={split:a.seed+i for i,split in enumerate(('train','dev','test'))}
    if set(seeds.values())&index.values['scenario_seed']:raise ValueError('split seed already used')
    seen={k:set() for k in ('id','group_id','prompt_sha256','state_sha256')};stats={};all_tasks={};train_refs=[]
    for split in ('train','dev','test'):
        tasks=generate_tasks_v3(getattr(a,split),seeds[split],split);family=Counter();branches=Counter();calls=Counter();tools=set()
        for t in tasks:
            fp=fingerprints(t)
            if t['split']!=split or t['environment_version']!=VERSION or t['provenance']['seed']!=seeds[split] or t['provenance']['source']!=VERSION:
                raise ValueError('wrong fixture lineage')
            for k,values in fp.items():
                if not values or values&index.values[k]:raise ValueError(f'prior corpus overlap or missing {k}: {t["id"]}')
                if k in seen:
                    if values&seen[k]:raise ValueError(f'internal split duplicate {k}: {t["id"]}')
                    seen[k].update(values)
            ref=reference_trajectory(t);v=verify(t,ref)
            if not v['passed'] or v['reward']!=1.:raise ValueError(f'V3 reference replay failed: {t["id"]}')
            if split=='train':train_refs.append({'messages':ref,'tools':t['tools'],'metadata':{'id':t['id'],'split':'train','group_id':t['group_id'],'family':t['family'],
                    'source':'synthetic_reference_policy','schema_version':SCHEMA_VERSION,'environment_version':VERSION,'reference_policy':REFERENCE_POLICY_VERSION,'verified':True}})
            family[t['family']]+=1;branches[t['family']+':'+t['provenance']['scenario_variant']]+=1;calls[len(t['reference_steps'])]+=1;tools.update(x['function']['name'] for x in t['tools'])
        if set(family)!=set(FAMILIES) or len(set(family.values()))!=1 or len(branches)!=sum(map(len,BRANCHES.values())):
            raise ValueError('split lacks exact family balance or branch coverage')
        for f in FAMILIES:
            q=[branches[f+':'+b] for b in BRANCHES[f]]
            if max(q)-min(q)>1:raise ValueError('split branch imbalance')
        stats[split]={'seed':seeds[split],'rows':len(tasks),'reference_replay_passed':len(tasks),'families':dict(sorted(family.items())),
                      'branches':dict(sorted(branches.items())),'reference_call_histogram':{str(k):v for k,v in sorted(calls.items())},'reference_avg_calls':round(sum(k*v for k,v in calls.items())/len(tasks),3),'tools':sorted(tools)}
        all_tasks[split]=tasks
    files=[write_jsonl(out/f'rl_private_{split}.jsonl',all_tasks[split]) for split in all_tasks]
    files.append(write_jsonl(out/'sft_train.jsonl',train_refs))
    root=Path(__file__).resolve().parents[1]
    m={'status':'staged_cpu_only','environment_version':VERSION,'schema_version':SCHEMA_VERSION,'reference_policy':REFERENCE_POLICY_VERSION,'verifier':VERIFIER_VERSION,'source':'original_synthetic_office_sft_candidates','split_seeds':seeds,'seed':a.seed,
       'splits':stats,'files':files,'code_hashes':{name:file_digest(root/name) for name in ('agentic_factory/environment_v3.py','agentic_factory/reference_v3.py','agentic_factory/dataset_v3.py')},
       'disjointness':{'passed':True,'checks':list(FIELDS),'historical_local_roots':list(AUDIT_ROOTS),'scaled_v2_rl_exclusion':rl,
                       'prior_files':len(index.files),'prior_unique_fingerprints':{k:len(v) for k,v in index.values.items()},'unique_new':{k:len(v) for k,v in seen.items()},'indexed_sources':index.files,
                       'limitations':['Exact overlap checked against locally available historical synthetic datasets/results and staged V2 RL data, not unexported corpora.','V3 new family/tool schemas, but templates still recur within families.','Public benchmark inputs/answers are not loaded; compare frozen public prompt fingerprints separately before expanded training if available.']},
       'privacy':'Private task JSONL is evaluator/rollout-only. Train messages contain only user prompt, declared tools, actual simulated tool observations and visible final answer. No dev/test reference transcripts exported.',
       'training_note':'2400 default rule reference candidates, not teacher model generated or student training. Reserve these train fixtures for future SFT teacher/reference selection; exclude from RL pool. No GPU/teacher/model/API calls.'}
    atomic_text(out/'manifest.json',json.dumps(m,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'splits':{k:{x:v for x,v in n.items() if x!='tools'} for k,n in stats.items()},'files':files,'unique_new':m['disjointness']['unique_new'],'prior_files':len(index.files),'manifest':str(out/'manifest.json')},ensure_ascii=False,indent=2));return 0

if __name__=='__main__':raise SystemExit(main())
