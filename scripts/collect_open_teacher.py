#!/usr/bin/env python3
"""Collect replay-verified SFT rows from a local, explicitly licensed open model.
The task pool is train-only and synthetic; only public messages and schemas reach
model inference. No network, API keys or external-model endpoints are used.
"""
from __future__ import annotations
import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path
from collections import Counter

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from agentic_factory.model_runner import run_task, verified_model_row
from agentic_factory.environment import generate_tasks
from qwen_pilot import Deadline, Journal, QwenResponder, load_model, stratified_order


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-dir',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--adapter-dir',type=Path,help='Optional local adapter; record its digest as lineage')
    p.add_argument('--model-id',required=True);p.add_argument('--model-revision',required=True);p.add_argument('--license',required=True)
    p.add_argument('--confirm-training-rights',action='store_true',required=True)
    p.add_argument('--tasks',type=int,default=24);p.add_argument('--seed',type=int,default=2026120201)
    p.add_argument('--max-seq-len',type=int,default=4096);p.add_argument('--max-new-tokens',type=int,default=256)
    p.add_argument('--max-turns',type=int,default=8);p.add_argument('--max-memory-gib',type=int,default=36)
    p.add_argument('--budget-seconds',type=float,default=1200);p.add_argument('--deadline-utc')
    p.add_argument('--decompress-quantized',action='store_true'); args=p.parse_args(argv)
    if not 1<=args.tasks<=5000:p.error('tasks must be 1..5000')
    os.environ.update({'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','HF_DATASETS_OFFLINE':'1','HF_HUB_DISABLE_TELEMETRY':'1','TOKENIZERS_PARALLELISM':'false'})
    deadline=Deadline(args.budget_seconds,args.deadline_utc);signal.signal(signal.SIGTERM,deadline.stop);signal.signal(signal.SIGINT,deadline.stop)
    journal=Journal(args.output_dir);start=time.monotonic()
    from qwen_pilot import sha256_file
    revision=args.model_revision
    if args.adapter_dir:
        revision += '+local-adapter-sha256:'+sha256_file(args.adapter_dir/'adapter_model.safetensors')
    provenance={'source':'local_open_weight_model','model_id':args.model_id,'model_revision':revision,'license':args.license,'training_use_authorized':True}
    metrics={'status':'running','requested':args.tasks,'attempted':0,'accepted':0,'rejected':0,'model':provenance,'seed':args.seed,'synthetic_tasks':True}
    journal.save_metrics(metrics)
    try:
        import torch
        torch.manual_seed(args.seed);torch.cuda.manual_seed_all(args.seed)
        model, tokenizer=load_model(args,torch,journal)
        metrics['precision_note']=model._pilot_precision_note
        if args.adapter_dir:
            from peft import PeftModel
            model=PeftModel.from_pretrained(model,str(args.adapter_dir.resolve()),is_trainable=False,local_files_only=True)
        model.eval();tasks=stratified_order(generate_tasks(args.tasks,args.seed,'train'),args.seed)
        rewards=[];status_counts=Counter();counts=Counter()
        for task in tasks:
            if deadline.remaining()<15 or deadline.requested_stop:break
            r=QwenResponder(model,tokenizer,torch,args,deadline.end-5,cancelled=lambda:deadline.requested_stop)
            result=run_task(task,r,max_turns=args.max_turns,max_tool_calls=24,deadline_monotonic=deadline.end-5)
            metrics['attempted']+=1;status_counts[result['status']]+=1;rewards.append(result['reward'])
            if result['passed']:
                record=verified_model_row(task,result,provenance)
                journal.append('sft_teacher_train.jsonl',record);journal.append('rl_private_train.jsonl',task)
                metrics['accepted']+=1;counts[task['family']]+=1
            else:metrics['rejected']+=1
            journal.append('attempts.jsonl',{'task_id':task['id'],'family':task['family'],'status':result['status'],'reward':result['reward'],'errors':result.get('errors',[]),'generation':r.stats()})
            journal.event('teacher_task',task_id=task['id'],family=task['family'],status=result['status'],reward=result['reward'],accepted=metrics['accepted'],attempted=metrics['attempted'])
            metrics.update({'status_counts':dict(status_counts),'accepted_families':dict(counts),'mean_reward':sum(rewards)/len(rewards),'pass_rate':metrics['accepted']/metrics['attempted']});journal.save_metrics(metrics)
        metrics['status']='completed' if metrics['attempted']==args.tasks else 'partial'
        return 0
    except Exception as exc:
        metrics.update(status='error',error=f'{type(exc).__name__}: {str(exc)[:1000]}');journal.event('error',error=metrics['error']);return 1
    finally:
        metrics['elapsed_seconds']=round(time.monotonic()-start,3);journal.save_metrics(metrics);journal.event('finish',status=metrics['status'],attempted=metrics['attempted'],accepted=metrics['accepted'])

if __name__=='__main__':raise SystemExit(main())
