#!/usr/bin/env python3
"""Evaluate one fixed local adapter on exactly the pre-registered baseline tasks.
Used to parallelize paired, independent held-out evaluation across GPU groups.
"""
from __future__ import annotations
import argparse,json,os,signal,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from qwen_pilot import Deadline,Journal,load_model,evaluate,read_jsonl,stratified_order,paired_metrics,sha256_file

def main(argv=None):
 p=argparse.ArgumentParser(description=__doc__)
 for n in ('model-dir','adapter-dir','eval-jsonl','output-dir','baseline-dir'):p.add_argument('--'+n,type=Path,required=True)
 p.add_argument('--phase',choices=['sft','rl'],required=True);p.add_argument('--decompress-quantized',action='store_true');p.add_argument('--eval-count',type=int,default=48)
 p.add_argument('--max-seq-len',type=int,default=4096);p.add_argument('--max-new-tokens',type=int,default=256);p.add_argument('--max-turns',type=int,default=10);p.add_argument('--max-memory-gib',type=int,default=36)
 p.add_argument('--budget-seconds',type=float,default=3600);p.add_argument('--eval-budget-seconds',type=float,default=2700);p.add_argument('--reserve-save-seconds',type=float,default=30);p.add_argument('--deadline-utc');p.add_argument('--seed',type=int,default=20261202);a=p.parse_args(argv)
 os.environ.update({'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','HF_DATASETS_OFFLINE':'1','HF_HUB_DISABLE_TELEMETRY':'1','TOKENIZERS_PARALLELISM':'false'})
 tasks=read_jsonl(a.eval_jsonl)
 if not tasks or any(t.get('split')!='test' for t in tasks):p.error('test split only')
 tasks=stratified_order(tasks,a.seed)[:a.eval_count]
 bm=json.loads((a.baseline_dir/'metrics.json').read_text());before=read_jsonl(a.baseline_dir/'base.jsonl')
 ids=[t['id'] for t in tasks]
 if (bm.get('status')!='completed' or bm.get('task_ids')!=ids or bm['eval_file_sha256']!=sha256_file(a.eval_jsonl) or [r['task_id']for r in before]!=ids or any(r.get('deadline_interrupted') for r in before)):
  p.error('baseline incomplete or task IDs/dataset differ; do not combine')
 d=Deadline(a.budget_seconds,a.deadline_utc);signal.signal(signal.SIGTERM,d.stop);signal.signal(signal.SIGINT,d.stop);j=Journal(a.output_dir);start=time.monotonic()
 m={'status':'running','phase':a.phase,'task_ids':ids,'eval_file_sha256':bm['eval_file_sha256'],'baseline_metrics_sha256':sha256_file(a.baseline_dir/'metrics.json'),'baseline_results_sha256':sha256_file(a.baseline_dir/'base.jsonl'),'adapter_sha256':sha256_file(a.adapter_dir/'adapter_model.safetensors'),'settings':{k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}};j.save_metrics(m)
 try:
  import torch
  from peft import PeftModel
  torch.manual_seed(a.seed);torch.cuda.manual_seed_all(a.seed)
  model,tokenizer=load_model(a,torch,j);m['precision_note']=model._pilot_precision_note
  model=PeftModel.from_pretrained(model,str(a.adapter_dir.resolve()),is_trainable=False,local_files_only=True);model.eval()
  after,m['score']=evaluate(model,tokenizer,torch,tasks,a,d,j,a.phase);m['paired_against_base']=paired_metrics(before,after)
  m['status']='completed' if len(after)==len(ids) and not any(r.get('deadline_interrupted') for r in after) else 'partial';return 0
 except Exception as e:
  m.update(status='error',error=f'{type(e).__name__}: {str(e)[:1000]}');j.event('error',error=m['error']);return 1
 finally:
  m['elapsed_seconds']=round(time.monotonic()-start,3);j.save_metrics(m);j.event('finish',status=m['status'])
if __name__=='__main__':raise SystemExit(main())
