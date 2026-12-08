#!/usr/bin/env python3
"""Actual native Qwen tokenizer preflight for scaled staged pools, no model weights/CUDA."""
from __future__ import annotations
import argparse
from collections import Counter
import json,math
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.qwen_native_sft import read_bound_jsonl,validate_assistant_mask
from scripts.qwen_native_grpo import fit_initial_prompts
from scripts.qwen_pilot import Deadline,encode_sft,render,qwen_eos_ids,sha256_file
from agentic_factory.grpo_native import validate_train_pool
from agentic_factory.trajectory import reference_trajectory
from agentic_factory.factory import atomic_text


def stats(values):
    values=sorted(values)
    return {'count':len(values),'mean':round(sum(values)/len(values),2),'p95':values[math.ceil(.95*len(values))-1],'max':values[-1]}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model-dir',type=Path,required=True);p.add_argument('--runs-dir',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--max-seq-len',type=int,default=4096);p.add_argument('--max-new-tokens',type=int,default=256);a=p.parse_args(argv)
    import transformers,tokenizers
    from transformers import AutoTokenizer
    t=AutoTokenizer.from_pretrained(a.model_dir,local_files_only=True,trust_remote_code=False);eos=qwen_eos_ids(t)
    def load(root,name):
        p=a.runs_dir/root/name;return read_bound_jsonl(p,p.parent/'manifest.json')[0]
    v2=load('20261204-scaled-v2-rl-train','rl_private_train.jsonl');v3=load('20261204-office-v3-rl-train','rl_private_train.jsonl');pool=v2+v3;validate_train_pool(pool)
    fit,init=fit_initial_prompts(pool,t,max_seq_len=a.max_seq_len,max_new_tokens=a.max_new_tokens,deadline=Deadline(300,None),reserve=10)
    ref_prompt=[];delta=[];late=Counter();too_long=Counter();mask_len=[];sup=0;boundary=0;mask_over=Counter()
    for task in v3:
        messages=reference_trajectory(task);tools=task['tools']
        for i,m in enumerate(messages):
            if m['role']!='assistant':continue
            before=render(t,messages[:i],tools,generation=True);after=render(t,messages[:i+1],tools)
            n=len(t(before,add_special_tokens=False)['input_ids']);end=len(t(after,add_special_tokens=False)['input_ids']);ref_prompt.append(n);delta.append(end-n)
            if n+a.max_new_tokens>a.max_seq_len:late[task['family']]+=1
            if end-n>a.max_new_tokens:too_long[task['family']]+=1
    refs=load('20261204-office-v3-sft-candidates','sft_train.jsonl')
    for row in refs:
        enc=encode_sft(t,row,a.max_seq_len)
        if enc is None:mask_over[row['metadata']['family']]+=1;continue
        validate_assistant_mask(enc,eos,sum(m['role']=='assistant' for m in row['messages']))
        mask_len.append(len(enc.input_ids));sup+=enc.supervised;boundary+=enc.boundary_masked
    m={'status':'native_tokenizer_cpu_audit_complete','versions':{'transformers':transformers.__version__,'tokenizers':tokenizers.__version__},'weights_loaded':False,'cuda_used':False,
       'tokenizer_sha256':sha256_file(a.model_dir/'tokenizer.json'),'template_sha256':sha256_file(a.model_dir/'chat_template.jinja'),'eos_token_ids':eos,
       'max_seq_len':a.max_seq_len,'max_new_tokens':a.max_new_tokens,'combined_rl_pool':len(pool),'actual_fit_initial_prompts':init,
       'v3_reference_next_turn_prompt_tokens':stats(ref_prompt),'v3_reference_completion_encoded_length_delta':stats(delta),'v3_reference_context_exceeded_turns':dict(late),'v3_reference_completion_exceeded_turns':dict(too_long),
       'office_sft_rows':len(refs),'office_sft_mask_validation_passed':len(mask_len),'office_sft_overlong':dict(mask_over),'office_sft_full_tokens':stats(mask_len),'office_sft_total_supervised_tokens':sup,'office_sft_boundary_masked':boundary,
       'limitations':['Reference traces are not model rollouts; real model can use more turns/context than references. Completion length delta includes template closing delimiters and may differ by boundary tokenization.','This is actual BPE/chat-template compatibility only, not a GPU smoke test or behavior-logprob validation.']}
    atomic_text(a.output,json.dumps(m,ensure_ascii=False,indent=2)+'\n');print(json.dumps(m,ensure_ascii=False,indent=2));return 0
if __name__=='__main__':raise SystemExit(main())
