#!/usr/bin/env python3
"""Paired, train-disjoint held-out evaluation of a local Qwen base and adapter(s)."""
from __future__ import annotations
import argparse,os,signal,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from qwen_pilot import Deadline,Journal,load_model,evaluate,read_jsonl,stratified_order,paired_metrics,sha256_file


def main(argv=None):
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--model-dir',type=Path,required=True);p.add_argument('--eval-jsonl',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
 p.add_argument('--sft-adapter',type=Path);p.add_argument('--rl-adapter',type=Path);p.add_argument('--decompress-quantized',action='store_true');p.add_argument('--eval-count',type=int,default=24)
 p.add_argument('--max-seq-len',type=int,default=4096);p.add_argument('--max-new-tokens',type=int,default=256);p.add_argument('--max-turns',type=int,default=10);p.add_argument('--max-memory-gib',type=int,default=36)
 p.add_argument('--budget-seconds',type=float,default=7200);p.add_argument('--eval-budget-seconds',type=float,default=2100);p.add_argument('--reserve-save-seconds',type=float,default=30);p.add_argument('--deadline-utc');p.add_argument('--seed',type=int,default=20261202);args=p.parse_args(argv)
 os.environ.update({'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','HF_DATASETS_OFFLINE':'1','HF_HUB_DISABLE_TELEMETRY':'1','TOKENIZERS_PARALLELISM':'false'})
 if args.rl_adapter and not args.sft_adapter:p.error('provide source SFT adapter when comparing RL')
 tasks=read_jsonl(args.eval_jsonl)
 if not tasks or any(x.get('split') not in ('test','dev') for x in tasks):p.error('strict held-out dev/test only')
 if len(set(x['id'] for x in tasks))!=len(tasks):p.error('duplicate task IDs')
 tasks=stratified_order(tasks,args.seed)[:args.eval_count]
 deadline=Deadline(args.budget_seconds,args.deadline_utc); signal.signal(signal.SIGTERM,deadline.stop);signal.signal(signal.SIGINT,deadline.stop)
 journal=Journal(args.output_dir); started=time.monotonic()
 metrics={'status':'running','eval_file':str(args.eval_jsonl.resolve()),'eval_file_sha256':sha256_file(args.eval_jsonl),'task_ids':[x['id'] for x in tasks],'eval_split':sorted(set(x['split'] for x in tasks)),'scores':{},'paired':{},'adapters':{},'note':'Small controlled synthetic paired test, no public benchmark score.'};journal.save_metrics(metrics)
 try:
  import torch
  from peft import PeftModel
  torch.manual_seed(args.seed);torch.cuda.manual_seed_all(args.seed)
  model,tokenizer=load_model(args,torch,journal);metrics['precision_note']=model._pilot_precision_note
  b,metrics['scores']['base']=evaluate(model,tokenizer,torch,tasks,args,deadline,journal,'base');journal.save_metrics(metrics)
  previous=b
  for label,path in [('sft',args.sft_adapter),('rl',args.rl_adapter)]:
   if not path or deadline.remaining()<args.reserve_save_seconds:continue
   if label=='sft':model=PeftModel.from_pretrained(model,str(path.resolve()),adapter_name='sft',is_trainable=False,local_files_only=True)
   else:model.load_adapter(str(path.resolve()),adapter_name='rl',is_trainable=False,local_files_only=True);model.set_adapter('rl')
   model.eval()
   metrics['adapters'][label]={'path':str(path.resolve()),'sha256':sha256_file(path/'adapter_model.safetensors')}
   valid_tasks=[t for t in tasks if t['id'] in {x['task_id'] for x in b if not x.get('deadline_interrupted',False)}]
   current,metrics['scores'][label]=evaluate(model,tokenizer,torch,valid_tasks,args,deadline,journal,label)
   metrics['paired'][f'base_to_{label}']=paired_metrics(b,current)
   if label=='rl':metrics['paired']['sft_to_rl']=paired_metrics(previous,current)
   previous=current;journal.save_metrics(metrics)
  expected=['base']+(['sft']if args.sft_adapter else[])+(['rl']if args.rl_adapter else[])
  metrics['status']='completed' if all(metrics['scores'].get(k,{}).get('attempted')==len(tasks) for k in expected) else 'partial'
  return 0
 except Exception as e:
  metrics.update(status='error',error=f'{type(e).__name__}: {str(e)[:1000]}');journal.event('error',error=metrics['error']);return 1
 finally:
  metrics['elapsed_seconds']=round(time.monotonic()-started,3);journal.save_metrics(metrics);journal.event('finish',status=metrics['status'])
if __name__=='__main__':raise SystemExit(main())
