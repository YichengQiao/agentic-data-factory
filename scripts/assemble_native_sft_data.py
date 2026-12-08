#!/usr/bin/env python3
"""Assemble a replay-gated, train-only mixed corpus from completed local runs.
Teacher rows supersede a reference row for the same *exact* private task;
never duplicate examples or silently change their tool observation/answer.
"""
from __future__ import annotations
import argparse,json,hashlib,sys
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from agentic_factory.factory import read_jsonl,write_jsonl,atomic_text,canonical,digest
from agentic_factory.trajectory import verify,reference_trajectory
from agentic_factory.teacher_collection import audit_teacher_export

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def paired(sft,private):
    tasks={t['id']:t for t in read_jsonl(private)};assert len(tasks)==sum(1 for _ in read_jsonl(private)),f'duplicate task ID {private}'
    out=[];seen=set()
    for r in read_jsonl(sft):
        m=r['metadata'];t=tasks[m['id']];assert t['split']==m['split']=='train' and m['verified'] is True and m['id'] not in seen
        assert m['group_id']==t['group_id'] and m['family']==t['family'] and r['tools']==t['tools']
        assert verify(t,r['messages'])['passed'],(t['id'],'replay failed')
        if m['source']!='synthetic_reference_policy':assert m.get('model',{}).get('training_use_authorized') is True
        seen.add(m['id']);out.append((r,t))
    assert seen==set(tasks),(sft,'SFT/private row mismatch');return out

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,default=Path('runs/20261203-native-sft-data'));p.add_argument('--gpu-results',type=Path,default=Path('runs/20261203-gpu-run'));a=p.parse_args();root=Path('runs');out=a.output_dir
    references=[(root/'20261202-reference-v1/exports/sft_train.jsonl',root/'20261202-reference-v1/exports/rl_private_train.jsonl'),(root/'20261203-v2-tasks/sft_train.jsonl',root/'20261203-v2-tasks/rl_private_train.jsonl')]
    teacher_names=['teacher-v1-tf','teacher-v2-tf','teacher-v2-thinking-fresh','teacher-v1-production-adapted','teacher-v2-production-adapted','teacher-targeted-numerical'];sources=[];selected={};teachers={};replaced=0
    def insert(pair,kind):
        nonlocal replaced
        r,t=pair;i=t['id'];old=selected.get(i)
        if old:
            assert canonical(old[1])==canonical(t),(i,'conflicting private task')
            if kind=='teacher' and old[0]['metadata']['source']=='synthetic_reference_policy':replaced+=1
            else:raise ValueError(f'duplicate teacher/reference identity: {i}')
        selected[i]=pair
        if kind=='teacher':assert i not in teachers;teachers[i]=pair
    for s,t in references:
        pairs=paired(s,t);sources.append({'kind':'reference','sft':str(s),'sft_sha256':sha(s),'private':str(t),'private_sha256':sha(t),'rows':len(pairs)})
        for pair in pairs:insert(pair,'reference')
    # The targeted numerical corpus fills scarce numerical families with reference
    # rows; real teacher successes on the same tasks supersede these rows.
    target=root/'20261203-targeted-numerical/rl_private_train.jsonl'
    targeted=list(read_jsonl(target));sources.append({'kind':'reference_generated','private':str(target),'private_sha256':sha(target),'rows':len(targeted)})
    for t in targeted:
        m=reference_trajectory(t);assert verify(t,m)['passed'];r={'messages':m,'tools':t['tools'],'metadata':{'id':t['id'],'group_id':t['group_id'],'family':t['family'],'split':'train','source':'synthetic_reference_policy','schema_version':2,'verified':True,'environment_version':t['environment_version']}};insert((r,t),'reference')
    # Previous authorized local model output is preserved separately as lineage.
    old=root/'20261202-open-model-data';s=old/'sft_teacher_train.jsonl';t=old/'rl_private_train.jsonl';pairs=paired(s,t);sources.append({'kind':'teacher_previous','sft':str(s),'sft_sha256':sha(s),'private':str(t),'private_sha256':sha(t),'rows':len(pairs),'manifest_sha256':sha(old/'manifest.json')})
    for pair in pairs:insert(pair,'teacher')
    for n in teacher_names:
        d=a.gpu_results/n;check=audit_teacher_export(d);assert check['passed'],(n,check)
        e=d/'exports';s=e/'sft_teacher_train.jsonl';t=e/'rl_private_train.jsonl';pairs=paired(s,t);m=json.loads((e/'manifest.json').read_text());assert len(pairs)==m['accepted'];sources.append({'kind':'teacher','run':n,'rows':len(pairs),'model_outcomes':m['model_outcomes'],'pending':m['pending'],'config_sha256':m['config_sha256'],'model':m['config']['model'],'manifest_sha256':sha(e/'manifest.json'),'sft_sha256':sha(s),'private_sha256':sha(t)})
        for pair in pairs:insert(pair,'teacher')
    # Exact IDs/group/prompt/state exclusions against independent dev/test and RL.
    heldout=[root/'20261202-reference-v1/exports/rl_private_dev.jsonl',root/'20261202-reference-v1/exports/rl_private_test.jsonl',root/'20261202-challenge/rl_private_test.jsonl',root/'20261203-v2-tasks/rl_private_dev.jsonl',root/'20261203-v2-tasks/rl_private_test.jsonl',root/'20261202-rl-v1/rl_private_train.jsonl',root/'20261203-v2-rl-train/rl_private_train.jsonl']
    def fingerprints(t):return (t['id'],t['group_id'],digest(' '.join(t['prompt'].split()).encode()),digest(canonical(t['initial_state']).encode()))
    blocked=[set()for _ in range(4)]
    for path in heldout:
        for t in read_jsonl(path):
            for j,k in enumerate(fingerprints(t)):blocked[j].add(k)
    seen=[set()for _ in range(4)]
    for r,t in selected.values():
        for j,k in enumerate(fingerprints(t)):
            assert k not in blocked[j],(t['id'],'heldout/RL exact overlap',j);assert k not in seen[j],(t['id'],'duplicate identity/prompt/state',j);seen[j].add(k)
    ordered=[selected[k]for k in sorted(selected)];teach=[teachers[k]for k in sorted(teachers)];files=[write_jsonl(out/'sft_train.jsonl',(r for r,t in ordered)),write_jsonl(out/'rl_private_train.jsonl',(t for r,t in ordered)),write_jsonl(out/'teacher_only_sft_train.jsonl',(r for r,t in teach)),write_jsonl(out/'teacher_only_rl_private_train.jsonl',(t for r,t in teach))]
    manifest={'status':'complete','source':'mixed_verified_reference_and_authorized_open_model','split':'train','rows':len(ordered),'teacher_rows':len(teach),'reference_rows':len(ordered)-len(teach),'reference_replaced_by_teacher':replaced,'sources':sources,'files':files,'families':dict(Counter(t['family']for r,t in ordered)),'teacher_families':dict(Counter(t['family']for r,t in teach)),'heldout_or_rl_overlaps':0,'replayed_verified_rows':len(ordered),'note':'Model teacher outputs include both original and calibration adapter lineage via source manifest. No ChatGPT/private CoT or unverified public static rows. No score claim.'};atomic_text(out/'manifest.json',json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    dev=list(read_jsonl(root/'20261202-reference-v1/exports/rl_private_dev.jsonl'))+list(read_jsonl(root/'20261203-v2-tasks/rl_private_dev.jsonl'));f=write_jsonl(out/'rl_private_dev.jsonl',dev);atomic_text(out/'dev-manifest.json',json.dumps({'status':'complete','split':'dev','files':[f],'note':'Independent V1+V2 dev; no training.'},indent=2)+'\n')
    print(json.dumps({k:manifest[k]for k in ('rows','teacher_rows','reference_rows','reference_replaced_by_teacher','families','teacher_families','heldout_or_rl_overlaps')},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
