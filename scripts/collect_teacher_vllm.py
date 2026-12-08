#!/usr/bin/env python3
"""Resumable, batched offline generation from a checksum-verified open Teacher.
No HTTP inference services or credentials. Model sees only public task messages
and allowed synthetic tool schemas; replay gate controls the SFT export.
"""
from __future__ import annotations
import argparse,gc,hashlib,json,os,signal,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from agentic_factory.environment import generate_tasks
from agentic_factory.factory import read_jsonl,atomic_text,canonical
from agentic_factory.teacher_collection import collect_teacher,export_teacher,audit_teacher_export,teacher_status,BackendFailure
from qwen_pilot import render,normalize_qwen_messages,parse_qwen_response,qwen_eos_ids,sha256_file

def render_teacher(tokenizer,request,thinking=False):
    if not thinking:return render(tokenizer,request['messages'],request['tools'],generation=True)
    return tokenizer.apply_chat_template(normalize_qwen_messages(request['messages']),tools=request['tools'],tokenize=False,add_generation_prompt=True,enable_thinking=True)

def parse_teacher(text,tools,thinking=False):
    # For authorized local open models only: discard the explicitly generated
    # reasoning channel; persist and evaluate public actions/final response only.
    # A truncated reasoning turn is a failed sample, not a fabricated answer.
    if thinking:
        if '</think>' not in text:raise ValueError('incomplete local reasoning turn')
        _,text=text.split('</think>',1)
        if '<think>' in text or '</think>' in text:raise ValueError('unexpected reasoning marker in public response')
    return parse_qwen_response(text,tools)

class VllmBackend:
    """One local engine; collector serializes every generate() invocation."""
    def __init__(self,args):
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams
        self.args=args;self.tokenizer=AutoTokenizer.from_pretrained(str(args.model_dir),local_files_only=True,trust_remote_code=False,use_fast=True)
        self.eos=qwen_eos_ids(self.tokenizer);self.SamplingParams=SamplingParams
        kw=dict(model=str(args.model_dir),tokenizer=str(args.model_dir),trust_remote_code=False,dtype='bfloat16',tensor_parallel_size=args.tp,gpu_memory_utilization=args.gpu_memory_utilization,max_model_len=args.max_model_len,max_num_seqs=args.batch_size,enforce_eager=args.enforce_eager,disable_log_stats=True,enable_prefix_caching=True,limit_mm_per_prompt={'image':0,'video':0},seed=args.seed)
        self.engine=LLM(**kw)
        self.calls=0;self.tokens=0;self.seconds=0.0;self.requests=0;self.failures=0
    def __call__(self,requests,deadline):
        result=[BackendFailure('policy') for _ in requests];indices=[];prompts=[];params=[]
        if deadline is not None and time.monotonic()>=deadline:return [BackendFailure('deadline') for _ in requests]
        for i,r in enumerate(requests):
            try:
                text=render_teacher(self.tokenizer,r,self.args.thinking)
                ids=self.tokenizer(text,add_special_tokens=False)['input_ids']
                if len(ids)+self.args.max_tokens>self.args.max_model_len:continue
                seed=int(hashlib.sha256(canonical(r).encode()).hexdigest()[:8],16) ^ self.args.seed
                params.append(self.SamplingParams(temperature=self.args.temperature,top_p=0.95 if self.args.temperature else 1.0,max_tokens=self.args.max_tokens,stop_token_ids=self.eos,seed=seed,skip_special_tokens=False))
                prompts.append({'prompt_token_ids':ids});indices.append(i)
            except Exception:continue
        if not prompts:return result
        self.calls+=1;self.requests+=len(prompts);start=time.monotonic()
        try:
            outputs=self.engine.generate(prompts,params,use_tqdm=False)
            if len(outputs)!=len(indices):raise RuntimeError('batch output cardinality mismatch')
        except Exception as exc:
            self.failures+=1;print(json.dumps({'event':'engine_error','type':type(exc).__name__,'message':str(exc)[:400]},ensure_ascii=False),flush=True)
            for i in indices:result[i]=BackendFailure('infrastructure')
            return result
        finally:self.seconds+=time.monotonic()-start
        for i,o in zip(indices,outputs):
            try:
                x=o.outputs[0];self.tokens+=len(x.token_ids)
                result[i]=parse_teacher(x.text,requests[i]['tools'],self.args.thinking)
            except Exception:result[i]=BackendFailure('policy')
        if self.calls%10==0 or self.calls==1:print(json.dumps({'event':'teacher_batch','batches':self.calls,'requests':self.requests,'generated_tokens':self.tokens,'decode_seconds':round(self.seconds,2),'tokens_per_second':round(self.tokens/max(self.seconds,.001),2),'batch_width':len(prompts),'engine_failures':self.failures}),flush=True)
        return result
    def stats(self):return {'calls':self.calls,'requests':self.requests,'generated_tokens':self.tokens,'engine_seconds':self.seconds,'tokens_per_second':self.tokens/max(self.seconds,.001),'engine_failures':self.failures}


class TransformersBackend:
    """Conservative batched local fallback when an optimized kernel is unavailable."""
    def __init__(self,args):
        import inspect,torch
        from transformers import AutoTokenizer,AutoModelForImageTextToText,CompressedTensorsConfig,GenerationConfig
        self.args=args;self.torch=torch;self.GenerationConfig=GenerationConfig
        self.tokenizer=AutoTokenizer.from_pretrained(str(args.model_dir),local_files_only=True,trust_remote_code=False,use_fast=True)
        self.tokenizer.padding_side='left';self.eos=qwen_eos_ids(self.tokenizer)
        if self.tokenizer.pad_token_id is None:self.tokenizer.pad_token=self.tokenizer.eos_token
        signature=inspect.signature(CompressedTensorsConfig)
        quant=CompressedTensorsConfig(dequantize=True) if 'dequantize' in signature.parameters else CompressedTensorsConfig(run_compressed=False)
        mem={i:f'{min(36,int(torch.cuda.mem_get_info(i)[0]/1024**3)-2)}GiB' for i in range(torch.cuda.device_count())}
        self.model=AutoModelForImageTextToText.from_pretrained(str(args.model_dir),local_files_only=True,trust_remote_code=False,use_safetensors=True,device_map='balanced' if len(mem)>1 else {'':0},max_memory=mem,dtype=torch.bfloat16,attn_implementation='sdpa',low_cpu_mem_usage=True,quantization_config=quant)
        assert all(p.device.type=='cuda' for p in self.model.parameters()),'unexpected CPU/disk model offload'
        if args.adapter_dir:
            from peft import PeftModel
            self.model=PeftModel.from_pretrained(self.model,str(args.adapter_dir.resolve()),is_trainable=False,local_files_only=True)
        self.model.eval();self.device=self.model.get_input_embeddings().weight.device
        self.calls=0;self.requests=0;self.tokens=0;self.seconds=0.0;self.failures=0
        print(json.dumps({'event':'teacher_loaded','parameter_devices':sorted({str(p.device) for p in self.model.parameters()}),'parameter_dtypes':sorted({str(p.dtype) for p in self.model.parameters()}),'precision':'decompressed AWQ INT4 to BF16; source quantization loss retained'}),flush=True)
    def __call__(self,requests,deadline):
        result=[BackendFailure('policy') for _ in requests];ids=[];texts=[]
        if deadline is not None and time.monotonic()>=deadline:return [BackendFailure('deadline') for _ in requests]
        for i,r in enumerate(requests):
            try:
                s=render_teacher(self.tokenizer,r,self.args.thinking)
                if len(self.tokenizer(s,add_special_tokens=False)['input_ids'])+self.args.max_tokens>self.args.max_model_len:continue
                texts.append(s);ids.append(i)
            except Exception:continue
        if not texts:return result
        self.calls+=1;self.requests+=len(texts);start=time.monotonic();t=self.torch;retry_split=False;x=inputs=out=None
        try:
            x=self.tokenizer(texts,padding=True,add_special_tokens=False,return_tensors='pt')
            inputs={k:v.to(self.device) for k,v in x.items() if k in ('input_ids','attention_mask')};length=inputs['input_ids'].shape[-1]
            cfg=self.GenerationConfig(do_sample=False,max_new_tokens=self.args.max_tokens,eos_token_id=self.eos,pad_token_id=self.tokenizer.pad_token_id,use_cache=True,num_beams=1)
            with t.inference_mode():out=self.model.generate(**inputs,generation_config=cfg)
            for i,seq in zip(ids,out[:,length:].detach().cpu().tolist()):
                stop=next((j for j,v in enumerate(seq) if v in self.eos),len(seq));seq=seq[:stop];self.tokens+=len(seq)
                try:result[i]=parse_teacher(self.tokenizer.decode(seq,skip_special_tokens=False,clean_up_tokenization_spaces=False),requests[i]['tools'],self.args.thinking)
                except Exception:result[i]=BackendFailure('policy')
        except Exception as e:
            self.failures+=1;print(json.dumps({'event':'engine_error','type':type(e).__name__,'message':str(e)[:400]}),flush=True)
            for i in ids:result[i]=BackendFailure('infrastructure')
            if isinstance(e,t.cuda.OutOfMemoryError):
                # The broker is serialized. Recover by reducing this batch,
                # not increasing the task's permitted resources or skipping
                # evaluation. Single-request OOM remains infrastructure failure.
                x=inputs=out=None;e.__traceback__=None;gc.collect();t.cuda.empty_cache()
                retry_split=len(requests)>1
        finally:self.seconds+=time.monotonic()-start
        if retry_split:
            halfway=len(requests)//2
            return self(requests[:halfway],deadline)+self(requests[halfway:],deadline)
        if self.calls%10==0 or self.calls==1:print(json.dumps({'event':'teacher_batch','batches':self.calls,'requests':self.requests,'generated_tokens':self.tokens,'decode_seconds':round(self.seconds,2),'tokens_per_second':round(self.tokens/max(self.seconds,.001),2),'batch_width':len(texts),'engine_failures':self.failures}),flush=True)
        return result
    def stats(self):return {'calls':self.calls,'requests':self.requests,'generated_tokens':self.tokens,'engine_seconds':self.seconds,'tokens_per_second':self.tokens/max(self.seconds,.001),'engine_failures':self.failures}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model-dir',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--tasks-file',type=Path);p.add_argument('--adapter-dir',type=Path);p.add_argument('--count',type=int,default=1200);p.add_argument('--seed',type=int,default=2026120301);p.add_argument('--excluded',nargs='*',type=Path,default=[]);p.add_argument('--backend',choices=['vllm','transformers'],default='vllm');p.add_argument('--tp',type=int,default=2);p.add_argument('--gpu-memory-utilization',type=float,default=.85);p.add_argument('--batch-size',type=int,default=24);p.add_argument('--workers',type=int,default=48);p.add_argument('--max-model-len',type=int,default=8192);p.add_argument('--max-tokens',type=int,default=512);p.add_argument('--max-turns',type=int,default=12);p.add_argument('--temperature',type=float,default=0.2);p.add_argument('--max-new-attempts',type=int);p.add_argument('--budget-seconds',type=float,default=21600);p.add_argument('--enforce-eager',action='store_true');p.add_argument('--thinking',action='store_true');p.add_argument('--confirm-training-rights',action='store_true',required=True)
    p.add_argument('--experimental-vllm-awq-lora',action='store_true',help='explicit opt-in pinned Qwen3.8 AWQ+protocol LoRA; mandatory 8-request preflight')
    p.add_argument('--vllm-awq-lora-smoke-only',action='store_true',help='run only the 8 newly authored read-only prompt smoke; do not load task data')
    a=p.parse_args()
    if not 1<=a.count<=10000 or not 1<=a.batch_size<=a.workers<=128 or a.budget_seconds<60 or a.temperature<0 or a.max_model_len<=a.max_tokens:p.error('invalid resource limits')
    if a.vllm_awq_lora_smoke_only and not a.experimental_vllm_awq_lora:
        p.error('--vllm-awq-lora-smoke-only requires --experimental-vllm-awq-lora')
    if a.experimental_vllm_awq_lora:
        from scripts.teacher_vllm_awq_lora import run
        return run(a)
    os.environ.update({'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','HF_DATASETS_OFFLINE':'1','HF_HUB_DISABLE_TELEMETRY':'1','TOKENIZERS_PARALLELISM':'false','VLLM_NO_USAGE_STATS':'1','DO_NOT_TRACK':'1','VLLM_WORKER_MULTIPROC_METHOD':'spawn'})
    ck=json.loads((a.model_dir/'verified-teacher.json').read_text());assert ck['license']=='apache-2.0'
    for n in ('config.json','tokenizer.json','chat_template.jinja'):
        expected=next(x['sha256'] for x in ck['files'] if x['name']==n);assert sha256_file(a.model_dir/n)==expected,n
    tasks=list(read_jsonl(a.tasks_file)) if a.tasks_file else generate_tasks(a.count,a.seed,'train')
    assert tasks and all(t['split']=='train' for t in tasks)
    import transformers,torch
    version=transformers.__version__
    if a.backend=='vllm':
        if a.adapter_dir:p.error('vLLM adapter loading is not supported by this offline wrapper')
        import vllm
        version=vllm.__version__
    elif a.temperature!=0:p.error('transformers fallback uses greedy temperature=0 for reproducibility')
    prov={'source':'local_open_weight_model','training_use_authorized':True,'model_id':ck['repo'],'model_revision':ck['revision'],'license':'Apache-2.0','backend_id':f"{a.backend}-{version}-offline-qwen-{'thinking-public-actions' if a.thinking else 'nonthinking'}-v1",'precision':'AWQ INT4 compressed-tensors W4A16 inference' if a.backend=='vllm' else 'AWQ INT4 decompressed BF16 inference; quantization loss retained','model_config_sha256':sha256_file(a.model_dir/'config.json'),'tokenizer_sha256':sha256_file(a.model_dir/'tokenizer.json'),'sampling_policy':canonical({'temperature':a.temperature,'top_p':0.95 if a.temperature else 1.0,'max_tokens':a.max_tokens,'max_model_len':a.max_model_len,'seed':a.seed,'nonthinking':not a.thinking})}
    if a.adapter_dir:prov['adapter_sha256']=sha256_file(a.adapter_dir/'adapter_model.safetensors')
    print(json.dumps({'event':'start','model':prov,'tasks':len(tasks),'backend_versions':{a.backend:version,'torch':torch.__version__,'transformers':transformers.__version__},'visible_gpus':torch.cuda.device_count()},ensure_ascii=False),flush=True)
    assert torch.cuda.is_available() and torch.cuda.device_count()==a.tp
    end=time.monotonic()+a.budget_seconds;backend=None;cancelled=[False]
    def stop(*_):cancelled[0]=True
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    try:
        backend=VllmBackend(a) if a.backend=='vllm' else TransformersBackend(a)
        summary=collect_teacher(a.output_dir,tasks,prov,backend,seed=a.seed,excluded_paths=a.excluded,max_turns=a.max_turns,max_tool_calls=24,max_infrastructure_failures=3,workers=a.workers,batch_size=a.batch_size,batch_wait_ms=60,max_new_attempts=a.max_new_attempts,deadline_monotonic=end,cancelled=lambda:cancelled[0])
        manifest=export_teacher(a.output_dir);audit=audit_teacher_export(a.output_dir);out={'collection':summary,'backend':backend.stats(),'manifest':manifest,'audit':audit};atomic_text(a.output_dir/'last-run-summary.json',json.dumps(out,ensure_ascii=False,indent=2)+'\n');print(json.dumps({'event':'finish','summary':summary,'backend':backend.stats(),'audit':audit},ensure_ascii=False),flush=True)
    finally:
        if backend is not None:del backend
        gc.collect()
    return 0
if __name__=='__main__':raise SystemExit(main())
