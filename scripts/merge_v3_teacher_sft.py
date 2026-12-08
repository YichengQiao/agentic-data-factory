#!/usr/bin/env python3
"""Merge actual replay-gated V3 teacher successes by exact pre-registered task ID.

Requires a real completed/partial collector export, not mock scores. Rejected
or pending tasks retain the original reference row; no extra training identity.
"""
from __future__ import annotations
import argparse
from collections import Counter
from pathlib import Path
import json,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.qwen_native_sft import read_bound_jsonl,_validate_candidate
from agentic_factory.teacher_collection import audit_teacher_export
from agentic_factory.factory import atomic_text,write_jsonl,canonical,digest
from scripts.build_v2_rl_pool import file_digest


def merge_rows(source,refs,pilot,teacher_tasks,teacher_rows,teacher_manifest):
    by={x['id']:x for x in source};rby={x['metadata']['id']:x for x in refs};pby={x['id']:x for x in pilot};tby={x['id']:x for x in teacher_tasks};tsby={x['metadata']['id']:x for x in teacher_rows}
    if (len(by)!=len(source) or len(rby)!=len(refs) or by.keys()!=rby.keys() or len(pby)!=len(pilot) or len(tby)!=len(teacher_tasks) or len(tsby)!=len(teacher_rows) or tby.keys()!=tsby.keys()):raise ValueError('duplicate/mismatched private or SFT identities')
    if any(t!=by.get(i) for i,t in pby.items()) or any(t!=pby.get(i) for i,t in tby.items()):raise ValueError('teacher private task differs from preregistered source')
    for i,t in by.items():_validate_candidate(rby[i],t,{'source':'original_synthetic_office_sft_candidates'},'reference')
    for i,t in tby.items():_validate_candidate(tsby[i],t,teacher_manifest,'actual teacher export')
    return [tsby.get(i,rby[i]) for i in sorted(by)],[by[i] for i in sorted(by)],Counter(x['family'] for x in tby.values())


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--office-dir',type=Path,required=True);p.add_argument('--pilot-dir',type=Path,required=True);p.add_argument('--teacher-run',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args(argv)
    out=a.output_dir
    if out.exists() and any(out.iterdir()):raise FileExistsError('new output directory must be empty')
    m=a.office_dir/'manifest.json';source,_,bound=read_bound_jsonl(a.office_dir/'rl_private_train.jsonl',m);refs,_,rbound=read_bound_jsonl(a.office_dir/'sft_train.jsonl',m)
    pm=a.pilot_dir/'manifest.json';pilot,pmanifest,pbound=read_bound_jsonl(a.pilot_dir/'teacher_private_train.jsonl',pm)
    if pmanifest.get('status')!='preregistered_cpu_only' or len(pilot)!=600 or pmanifest['source_private']['sha256']!=bound['sha256'] or pmanifest['source_reference']['sha256']!=rbound['sha256'] or [x['id'] for x in pilot]!=pmanifest['selected_task_ids']:raise ValueError('wrong source/pilot manifest lineage')
    audit=audit_teacher_export(a.teacher_run)
    if audit.get('passed') is not True:raise ValueError(f'actual teacher export audit failed: {audit}')
    ex=a.teacher_run/'exports';tm=ex/'manifest.json';teacher_tasks,tmanifest,tbound=read_bound_jsonl(ex/'rl_private_train.jsonl',tm);teacher_rows,_,trbound=read_bound_jsonl(ex/'sft_teacher_train.jsonl',tm)
    cfg=tmanifest['config'];model=cfg['model']
    if cfg.get('tasks')!=600 or cfg.get('queue_seed')!=pmanifest['selection_and_queue_seed'] or cfg.get('ordered_tasks_sha256')!=digest(canonical(pilot).encode()) or cfg.get('exclusions')!=pmanifest['collector_exclusion_lineage']:
        raise ValueError('teacher export not from the exact preregistered queue and exclusion set')
    if len(teacher_rows)!=tmanifest.get('accepted') or not teacher_rows or model.get('training_use_authorized') is not True:raise ValueError('no eligible actual teacher successes to merge')
    merged,private,fam=merge_rows(source,refs,pilot,teacher_tasks,teacher_rows,tmanifest)
    files=[write_jsonl(out/'sft_train.jsonl',merged),write_jsonl(out/'rl_private_train.jsonl',private)]
    report={'status':'complete','source':'mixed_verified_reference_and_authorized_open_model','split':'train','rows':len(merged),'teacher_rows':len(teacher_rows),'reference_rows':len(merged)-len(teacher_rows),'replaced_same_source_ids':len(teacher_rows),'teacher_families':dict(fam),'files':files,
            'sources':[{'kind':'reference','private_sha256':bound['sha256'],'sft_sha256':rbound['sha256'],'source_manifest_sha256':bound['manifest_sha256'],'rows':len(source)},
                       {'kind':'teacher','run':str(a.teacher_run),'rows':len(teacher_rows),'config_sha256':tmanifest['config_sha256'],'model':model,'manifest_sha256':file_digest(tm),'private_sha256':tbound['sha256'],'sft_sha256':trbound['sha256'],'pilot_manifest_sha256':pbound['manifest_sha256'],'collection_completed':tmanifest.get('completed',False)}],
            'data_note':'Actual teacher successes replace exactly matching original reference IDs; no additional identities, no rejected/pending rows used as teacher. Original V3 dev/test unchanged and remain separate holdouts.'}
    # Revalidate merged source semantics exactly as native SFT driver sees them.
    for row,task in zip(merged,private):_validate_candidate(row,task,report,'merged V3')
    atomic_text(out/'manifest.json',json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps(report,ensure_ascii=False,indent=2));return 0
if __name__=='__main__':raise SystemExit(main())
