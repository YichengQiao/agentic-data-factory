#!/usr/bin/env python3
"""Freeze a test-only, score-independent 40-task subset of official tau2 v0.2.0."""
import argparse, collections, hashlib, json, pathlib, random

PIN='f8de30c298689cbe0117d76a378e7315a17e5bd8'
SEED=2026120405
DOMAINS=('airline','retail')
QUOTA={'short':7,'medium':7,'long':6}

def sha(raw): return hashlib.sha256(raw).hexdigest()
def canonical(x):return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()
def select(root):
    upstream=root/'upstream'; m=json.loads((root/'upstream-manifest.json').read_text()); assert m['commit']==PIN and m['status']=='complete'
    for entry in m['files']:
        p=upstream/entry['path'];raw=p.read_bytes()
        assert sha(raw)==entry['sha256'] and len(raw)==entry['bytes'], 'official source mismatch: '+entry['path']
    domains={}; rng=random.Random(SEED)
    for domain in DOMAINS:
        p=upstream/'data/tau2/domains'/domain/'tasks.json'; raw=p.read_bytes(); tasks=json.loads(raw)
        assert len(tasks)=={'airline':50,'retail':114}[domain] and len({x['id'] for x in tasks})==len(tasks)
        pools=collections.defaultdict(list)
        for t in tasks:
            n=len(t['evaluation_criteria'].get('actions') or []); bucket='short' if n<=2 else 'medium' if n<=5 else 'long';pools[bucket].append(t)
        selected=[]
        for bucket,quota in QUOTA.items():
            candidates=sorted(pools[bucket],key=lambda t:str(t['id'])); rng.shuffle(candidates)
            assert len(candidates)>=quota
            for t in candidates[:quota]:
                selected.append({'task_id':str(t['id']),'task_sha256':sha(canonical(t)),'stratum':bucket,'reference_action_count':len(t['evaluation_criteria'].get('actions') or [])})
        rng.shuffle(selected)
        domains[domain]={'official_total':len(tasks),'task_file':str(p.relative_to(root)),'task_file_sha256':sha(raw),'selected':selected,'available_strata':{k:len(v) for k,v in pools.items()}}
    return {'benchmark':'tau2-bench official v0.2.0, fixed benign text subset','repo':'sierra-research/tau2-bench','commit':PIN,'license':'MIT','upstream_manifest_sha256':sha((root/'upstream-manifest.json').read_bytes()),'evaluation_only':True,'selection_seed':SEED,'selection_rule':'Per domain choose 7 tasks with 0-2 reference actions, 7 with 3-5, 6 with >=6; sorted task IDs then seeded shuffle; no model scores used. Order also frozen.','rows':40,'domains':domains,'settings':{'evaluation_type':'ALL','agent':'llm_agent','user':'user_simulator','num_trials':1,'max_steps':100,'max_errors':10,'seed':2026120406,'temperature':0,'agent_max_new_tokens':512,'user_max_new_tokens':256,'max_seq_len':32768,'thinking':False},'limitations':['Only airline/retail; simulation databases are official synthetic fixtures, not actual transactions.','User simulator is fixed local open model, not official paper/leaderboard provider; one trial and a stratified 40-task subset; no leaderboard comparison.','No NL assertion judge (ALL is the official v0.2.0 standard deterministic DB/communication scorer).','Selection and answers are evaluation only; forbid reuse in training.']}

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=pathlib.Path,required=True);a=p.parse_args()
    m=select(a.root); f=a.root/'fixed40-manifest.json'; s=json.dumps(m,ensure_ascii=False,indent=2)+'\n'
    if f.exists(): assert f.read_text()==s, 'existing frozen manifest mismatch'
    else: f.write_text(s)
    print('Frozen 40 tasks', sha(f.read_bytes()),'strata',QUOTA)
if __name__=='__main__': main()
