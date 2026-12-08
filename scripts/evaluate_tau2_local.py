#!/usr/bin/env python3
"""Official pinned tau2 v0.2.0 orchestrator + scorer; finite offline HF clients.

Only the LLM generation transport is replaced. Real tools and real service
endpoints are forbidden: the airline/retail tools are official synthetic DB
fixtures. The fixed local UserSimulator checkpoint is not the leaderboard
simulator. Do not train on these artifacts.
"""
from __future__ import annotations
import argparse, ast, collections, contextlib, hashlib, importlib.metadata, json, os, pathlib, select, signal, socket, subprocess, sys, time
from typing import Any

ROOT=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from agentic_factory.native_function_calls import parse_native_function_calls
from scripts.prepare_tau2_eval import select as freeze_selection, PIN
from scripts import tau2_local_resume as ledger

class ModelOutputError(RuntimeError):
    def __init__(self, role, reason):
        super().__init__(f'{role}: {reason}')
        self.role=role;self.reason=reason

class WorkerFailure(RuntimeError): pass

class DeadlineExceeded(RuntimeError): pass

def sha(p):
    h=hashlib.sha256()
    with pathlib.Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''): h.update(b)
    return h.hexdigest()

def save(path,obj):
    p=pathlib.Path(path);tmp=p.with_suffix(p.suffix+'.partial');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n');os.replace(tmp,p)

def log(event,**fields):
    print(json.dumps({'event':event,**fields},ensure_ascii=False),flush=True)

def verify_checkpoint_dir(path, *, quantized, full_hash=False):
    path=pathlib.Path(path).resolve()
    config=json.loads((path/'config.json').read_text())
    if config.get('model_type')!='qwen3_5': raise ValueError('expected Qwen native multimodal family checkpoint')
    if bool(config.get('quantization_config')) != quantized: raise ValueError('checkpoint precision mismatch')
    provenance=path/('verified-teacher.json' if quantized else 'verified-checkpoint.json')
    if not provenance.is_file(): raise ValueError('verified source manifest required: '+str(provenance))
    declared=json.loads(provenance.read_text())
    # The previously verified official student/teacher revisions are fixed.
    expected=('cyankiwi/Qwen3.8-27B-AWQ-INT4','e3a700906e6a73ba4290b1873dc2ba8198527ab5') if quantized else ('Qwen/Qwen3.6-27B','1cda14dd71a3f47115850eb790f416f165da1cb5')
    if (declared.get('repo'),declared.get('revision'))!=expected: raise ValueError('unexpected checkpoint source revision')
    if not quantized and (declared.get('status')!='complete' or declared.get('quantization_config') is not None): raise ValueError('not a verified native BF16 checkpoint')
    files=declared.get('files' if quantized else 'verified_files') or []
    metadata={}
    for entry in files:
        file=path/entry['name'];size=entry.get('size',entry.get('bytes'))
        if not file.is_file() or file.stat().st_size!=size:raise ValueError('checkpoint file missing or wrong size: '+entry['name'])
        if entry['name'] in {'config.json','tokenizer.json','chat_template.jinja','tokenizer_config.json'}:
            digest=sha(file)
            if digest!=entry['sha256']:raise ValueError('checkpoint metadata hash mismatch: '+entry['name'])
            metadata[entry['name']]=digest
        elif full_hash and sha(file)!=entry['sha256']:
            raise ValueError('checkpoint payload hash mismatch: '+entry['name'])
    if not {'config.json','tokenizer.json'}.issubset(metadata):raise ValueError('verified checkpoint metadata incomplete')
    return {'model_dir':str(path),'manifest_sha256':sha(provenance),'config_sha256':metadata['config.json'],'tokenizer_sha256':metadata['tokenizer.json'],'source':expected[0],'revision':expected[1],'source_precision':'AWQ source decompressed to BF16' if quantized else 'native BF16'}


def verify_adapter(path,base):
    manifest=path/'adapter-manifest.json'; data=json.loads(manifest.read_text());model=data['base_model']
    for k,expected in [('repo',base['source']),('revision',base['revision']),('config_sha256',base['config_sha256']),('tokenizer_sha256',base['tokenizer_sha256']),('manifest_sha256',base['manifest_sha256'])]:
        if model.get(k)!=expected:raise ValueError('adapter base identity mismatch: '+k)
    found={}
    for e in data['files']:
        f=path/e['name']
        if not f.is_file() or f.stat().st_size!=e['bytes'] or sha(f)!=e['sha256']:raise ValueError('adapter file checksum mismatch: '+e['name'])
        found[e['name']]=e['sha256']
    if 'adapter_model.safetensors' not in found or 'adapter_config.json' not in found:raise ValueError('adapter manifest incomplete')
    return found['adapter_model.safetensors']

def worker(args):
    # All incidental progress and library output goes to stderr; stdout is JSONL protocol.
    protocol=sys.stdout
    def emit(obj): print(json.dumps(obj,ensure_ascii=False,allow_nan=False),file=protocol,flush=True)
    deadline=time.monotonic()+args.budget_seconds
    with contextlib.redirect_stdout(sys.stderr):
        try:
            import torch
            from transformers import GenerationConfig, StoppingCriteria, StoppingCriteriaList
            from scripts.qwen_pilot import Journal, load_model, qwen_eos_ids, render
            args.output_dir.mkdir(parents=True,exist_ok=True)
            journal=Journal(args.output_dir/'model-events')
            source=verify_checkpoint_dir(args.model_dir,quantized=args.decompress_quantized)
            model,tok=load_model(args,torch,journal)
            model.eval(); eos=qwen_eos_ids(tok)
            pad=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
            # Load each policy adapter only upon phase changes. Reference/user worker is immutable.
            active='base'; available={'base'}; adapter_hashes={}
            adapter_paths={'sft':args.sft_adapter,'rl':args.rl_adapter}
            emit({'status':'ready','source':source,'eos':eos,'devices':torch.cuda.device_count(),
                  'device_map':{k:str(v) for k,v in sorted((getattr(model,'hf_device_map',{}) or {}).items())},
                  'gpu_models':[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
                  'gpu_capabilities':[list(torch.cuda.get_device_capability(i)) for i in range(torch.cuda.device_count())]})
            class TimeStop(StoppingCriteria):
                def __call__(self,input_ids,scores,**kw): return torch.full((input_ids.shape[0],),time.monotonic()>=deadline,dtype=torch.bool,device=input_ids.device)
            for line in sys.stdin:
                if time.monotonic()>=deadline: break
                request={}
                try:
                    request=json.loads(line); op=request['op']
                    if op=='close': emit({'status':'closed'});break
                    if op=='phase':
                        phase=request['phase']
                        if phase not in ('base','sft','rl'): raise ValueError('unknown phase')
                        if args.role!='agent' and phase!='base': raise ValueError('user simulator is fixed')
                        if phase!='base' and phase not in available:
                            from peft import PeftModel
                            path=adapter_paths[phase]
                            if path is None or not (path/'adapter_model.safetensors').is_file(): raise ValueError('adapter unavailable')
                            adapter_hashes[phase]=verify_adapter(path,source)
                            if not isinstance(model,PeftModel): model=PeftModel.from_pretrained(model,str(path),adapter_name=phase,is_trainable=False,local_files_only=True)
                            else: model.load_adapter(str(path),adapter_name=phase,is_trainable=False,local_files_only=True)
                            available.add(phase)
                        if phase!='base': model.set_adapter(phase)
                        model.eval();active=phase
                        for param in model.parameters():param.requires_grad_(False)
                        emit({'status':'ok','phase':active,'adapter_sha256':adapter_hashes.get(phase)});continue
                    if op!='generate':raise ValueError('unknown worker operation')
                    if set(request)-{'op','messages','tools','seed'}: raise ValueError('unsupported generation input fields')
                    messages=request['messages'];tools=request['tools'] or []
                    text=render(tok,messages,tools,generation=True)
                    inputs=tok(text,return_tensors='pt',add_special_tokens=False)
                    n=int(inputs['input_ids'].shape[-1])
                    if n+args.max_new_tokens>args.max_seq_len:
                        emit({'status':'model_output_error','reason':'context_limit_without_truncation','prompt_tokens':n,'usage':{'prompt_tokens':n,'completion_tokens':0}});continue
                    if time.monotonic()>=deadline: raise DeadlineExceeded()
                    device=model.get_input_embeddings().weight.device
                    inp={k:v.to(device) for k,v in inputs.items() if k in {'input_ids','attention_mask'}}
                    cfg=GenerationConfig(do_sample=False,max_new_tokens=args.max_new_tokens,pad_token_id=pad,eos_token_id=eos,use_cache=True,num_beams=1)
                    started=time.monotonic()
                    cm=model.disable_adapter() if active=='base' and hasattr(model,'disable_adapter') else contextlib.nullcontext()
                    # Fresh generation config prevents trained/default repetition settings from changing decoding.
                    original=model.generation_config
                    base=model.get_base_model() if hasattr(model,'get_base_model') else None
                    original_base=getattr(base,'generation_config',None) if base is not None and base is not model else None
                    try:
                        model.generation_config=cfg
                        if original_base is not None:base.generation_config=cfg
                        with torch.inference_mode(),cm:
                            out=model.generate(**inp,generation_config=cfg,stopping_criteria=StoppingCriteriaList([TimeStop()]))
                    finally:
                        model.generation_config=original
                        if original_base is not None:base.generation_config=original_base
                    if time.monotonic()>=deadline:raise DeadlineExceeded()
                    ids=out[0,n:]; count=int(ids.shape[0]); eos_reached=bool(count and int(ids[-1]) in eos)
                    completion=tok.decode(ids,skip_special_tokens=False)
                    try:
                        parsed=parse_native_function_calls(completion,tools)
                        if not parsed['content'] and not parsed['tool_calls']:raise ValueError('empty model completion')
                    except ValueError as exc:
                        # Output protocol error is not an infrastructure failure; no fabricated tool invocation.
                        emit({'status':'model_output_error','reason':str(exc)[:120],'prompt_tokens':n,'completion_tokens':count,'usage':{'prompt_tokens':n,'completion_tokens':count},'elapsed_seconds':round(time.monotonic()-started,3)});continue
                    if args.role=='user' and parsed['tool_calls']:
                        emit({'status':'model_output_error','reason':'user simulator emitted forbidden tool call'});continue
                    emit({'status':'ok','message':parsed,'usage':{'prompt_tokens':n,'completion_tokens':count},'finish_reason':'stop' if eos_reached else 'length','elapsed_seconds':round(time.monotonic()-started,3)})
                except DeadlineExceeded:
                    emit({'status':'deadline'});break
                except Exception as exc:
                    # A model loading/execution failure is an infrastructure failure, never assigned a fake zero reward.
                    emit({'status':'worker_error','error_type':type(exc).__name__,'reason':str(exc)[:200]});break
        except Exception as exc:
            emit({'status':'worker_error','error_type':type(exc).__name__,'reason':str(exc)[:200]})

class Client:
    def __init__(self,args,role,deadline):
        self.role=role;self.deadline=deadline;self.proc=None;self.stderr=None
        self.stats=collections.Counter();self.elapsed_seconds=0.0
        out=args.output_dir; path=args.model_dir if role=='agent' else args.user_model_dir
        worker_name=role+'-worker'+getattr(args,'worker_session_suffix','')
        gpus=args.agent_gpus if role=='agent' else args.user_gpus
        argv=[str(args.worker_python),'-u',str(pathlib.Path(__file__).resolve()),'worker','--role',role,'--model-dir',str(path), '--output-dir',str(out/worker_name),'--max-seq-len',str(args.max_seq_len),'--max-new-tokens',str(args.agent_max_new_tokens if role=='agent' else args.user_max_new_tokens),'--max-memory-gib',str(args.max_memory_gib),'--budget-seconds',str(args.budget_seconds)]
        if role=='agent':
            for k in ('sft_adapter','rl_adapter'):
                path=getattr(args,k)
                if path is not None:argv+=['--'+k.replace('_','-'),str(path)]
        elif args.user_decompress_quantized:argv+=['--decompress-quantized']
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpus,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_DATASETS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',TOKENIZERS_PARALLELISM='false',PYTHONUNBUFFERED='1',PYTORCH_ALLOC_CONF='expandable_segments:True')
        self.stderr=(out/(worker_name+'.stderr.log')).open('x')
        self.proc=subprocess.Popen(argv,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.stderr,encoding='utf-8',env=env,bufsize=1,cwd=str(ROOT))
    def receive(self):
        remaining=self.deadline-time.monotonic()
        if remaining<=0:raise DeadlineExceeded('evaluation deadline')
        if not select.select([self.proc.stdout],[],[],remaining)[0]:raise DeadlineExceeded('worker deadline')
        raw=self.proc.stdout.readline()
        if not raw:raise WorkerFailure(self.role+' worker exited before response')
        try:r=json.loads(raw)
        except ValueError:raise WorkerFailure(self.role+' worker emitted invalid protocol') from None
        if r.get('status')=='deadline':raise DeadlineExceeded('worker deadline')
        if r.get('status')=='worker_error':raise WorkerFailure(self.role+' worker: '+str(r.get('error_type'))+': '+str(r.get('reason')))
        return r
    def call(self,data):
        if time.monotonic()>=self.deadline:raise DeadlineExceeded('evaluation deadline')
        try:self.proc.stdin.write(json.dumps(data,ensure_ascii=False,allow_nan=False)+'\n');self.proc.stdin.flush()
        except OSError:raise WorkerFailure(self.role+' worker input closed') from None
        r=self.receive()
        if data['op']=='generate':
            self.stats['calls']+=1
            for k,v in (r.get('usage') or {}).items(): self.stats[k]+=v
            self.elapsed_seconds+=r.get('elapsed_seconds',0)
            self.stats['model_output_errors']+=r.get('status')=='model_output_error'
        return r
    def close(self):
        if self.proc is not None:
            if self.proc.poll() is None:
                try:self.proc.stdin.write('{"op":"close"}\n');self.proc.stdin.flush();self.proc.stdin.close();self.proc.wait(15)
                except (OSError,subprocess.TimeoutExpired):
                    self.proc.terminate()
                    try:self.proc.wait(15)
                    except subprocess.TimeoutExpired:self.proc.kill();self.proc.wait(10)
            self.proc.stdout.close()
        if self.stderr is not None:self.stderr.close()

def import_official(root):
    # prevent LiteLLM network pricing lookups and telemetry; generation replaced below.
    # Fail closed if any imported harness path attempts an Internet socket.
    def offline_guard(event,args):
        if event=='socket.connect' and args[0].family in (socket.AF_INET,socket.AF_INET6):
            raise RuntimeError('Internet sockets prohibited in offline benchmark harness')
    sys.addaudithook(offline_guard)
    os.environ.update(TAU2_DATA_DIR=str((root/'upstream/data').resolve()),LITELLM_LOCAL_MODEL_COST_MAP='True',LITELLM_TELEMETRY='False',DO_NOT_TRACK='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    sys.path.insert(0,str((root/'upstream/src').resolve()))
    import tau2.agent.llm_agent as am
    import tau2.user.user_simulator as um
    import tau2.utils.llm_utils as lu
    from tau2.data_model.message import AssistantMessage, ToolCall
    from tau2.run import get_tasks,run_task
    from tau2.evaluator.evaluator import EvaluationType
    from loguru import logger
    logger.remove();logger.add(sys.stderr,level='WARNING')
    def forbid(*a,**kw):raise RuntimeError('external API generation prohibited')
    lu.completion=forbid
    return am,um,lu,AssistantMessage,ToolCall,get_tasks,run_task,EvaluationType

def safe_calculator_expression(expression):
    # Official calculate permits digits/operators then calls eval; enforce the
    # documented arithmetic-only subset and bound expression size before it is
    # executed. No functions, exponentiation or unrestricted evaluation.
    if not isinstance(expression,str) or not expression or len(expression)>256 or any(x not in "0123456789+-*/(). " for x in expression):
        return False
    try: tree=ast.parse(expression.strip(),mode="eval")
    except (SyntaxError,ValueError): return False
    allowed=(ast.Expression,ast.BinOp,ast.UnaryOp,ast.Add,ast.Sub,ast.Mult,ast.Div,ast.UAdd,ast.USub,ast.Constant)
    nodes=list(ast.walk(tree))
    if len(nodes)>128 or any(not isinstance(n,allowed) for n in nodes): return False
    return all(not isinstance(n,ast.Constant) or type(n.value) in (int,float) and abs(n.value)<=1e15 for n in nodes)

def bridge(local_clients,api,counter_state=None):
    am,um,lu,AssistantMessage,ToolCall,*_=api
    # Preserve native ToolCall ID progression across an interrupted run;
    # failed protocol turns can consume IDs, so a completed-row count alone
    # cannot reconstruct this state.
    counter_state={'count':0} if counter_state is None else counter_state
    def generate(model,messages,tools=None,tool_choice=None,**kwargs):
        if model not in local_clients:raise ValueError('unknown local model role')
        role='agent' if model=='local-agent' else 'user'
        if role=='user' and tools:raise ValueError('retail/airline user simulation may not execute tools')
        msg=lu.to_litellm_messages(messages)
        # Native tokenizer accepts empty assistant content when calls are present; preserve natural-language messages.
        msg=[{**m,'content':m.get('content') or ''} for m in msg]
        schemas=[t.openai_schema for t in tools] if tools else []
        r=local_clients[model].call({'op':'generate','messages':msg,'tools':schemas,'seed':kwargs.get('seed')})
        if r['status']=='model_output_error':raise ModelOutputError(role,r['reason'])
        if r['status']!='ok':raise WorkerFailure('unexpected generation status')
        parsed=r['message'];calls=[]
        for c in parsed['tool_calls']:
            f=c['function']
            if f['name']=='calculate' and not safe_calculator_expression(f['arguments'].get('expression')):
                raise ModelOutputError(role,'calculator expression outside documented bounded arithmetic subset')
            counter_state['count']+=1;calls.append(ToolCall(id=f"call_{counter_state['count']:08d}",name=f['name'],arguments=f['arguments']))
        return AssistantMessage(role='assistant',content=parsed['content'] or None,tool_calls=calls or None,cost=0.0,usage=r.get('usage'),raw_data={'local_offline':True,'finish_reason':r.get('finish_reason')})
    am.generate=generate;um.generate=generate
    return generate

def sanity(root):
    selected=freeze_selection(root);f=root/'fixed40-manifest.json';frozen=json.loads(f.read_text());assert selected==frozen,'pre-registered task identities changed'
    api=import_official(root);get_tasks=api[-3];registry=__import__('tau2.registry',fromlist=['registry']).registry
    for domain,plan in frozen['domains'].items():
        tasks=get_tasks(domain,task_ids=[x['task_id'] for x in plan['selected']]);assert len(tasks)==20
        env=registry.get_env_constructor(domain)(); assert env.get_tools(); print(f'Official {domain}: {len(tasks)} selected, {len(env.get_tools())} local tools')
        from tau2.data_model.tasks import RewardType
        assert all(set(t.evaluation_criteria.reward_basis)=={RewardType.DB,RewardType.COMMUNICATE} for t in tasks)
        for task in tasks:
            for action in task.evaluation_criteria.actions or []:
                if action.name=='calculate': assert safe_calculator_expression(action.arguments.get('expression')), 'reference calculator outside allowed arithmetic'
    print('Official code/data + fixed 40 + offline reward basis checked. No model or GPU loaded.')
    return frozen,api

def smoke(root):
    frozen,api=sanity(root);am,um,lu,AM,TC,get_tasks,run_task,ET=api
    class Stub:
        def __init__(self,role):self.role=role;self.count=0
        def call(self,request):
            self.count+=1
            if self.role=='user':text='Please create an Important Meeting task for user_1.' if self.count==1 else '###STOP###'
            elif self.count==1:
                text='<tool_call>\n<function=create_task>\n<parameter=user_id>\nuser_1\n</parameter>\n<parameter=title>\nImportant Meeting\n</parameter>\n</function>\n</tool_call>'
            else:text='The agent confirmed the task was created successfully.'
            return {'status':'ok','message':parse_native_function_calls(text,request['tools']),'usage':{'prompt_tokens':0,'completion_tokens':0},'finish_reason':'stop'}
    bridge({'local-agent':Stub('agent'),'local-user':Stub('user')},api)
    task=get_tasks('mock',task_ids=['create_task_1'])[0]
    sim=run_task(domain='mock',task=task,agent='llm_agent',user='user_simulator',llm_agent='local-agent',llm_user='local-user',llm_args_agent={'temperature':0.0},llm_args_user={'temperature':0.0},max_steps=20,max_errors=10,evaluation_type=ET.ALL,seed=42)
    assert sim.reward_info is not None and sim.reward_info.reward==1.0, 'official mock scorer did not accept reference callback'
    print('CPU SMOKE: official mock simulator + official scorer + native parser transport passed (scripted reference, NOT model evaluation).')

def _runtime_packages():
    return {'python':sys.version,'executable':str(pathlib.Path(sys.executable).absolute()),
            'packages':sorted([[(d.metadata.get('Name') or '').lower(),d.version] for d in importlib.metadata.distributions()])}


def build_run_signature(args,frozen):
    # Exact verified payloads, not only checkpoint file size.  Worker startup
    # retains its usual metadata verification; only coordinator hashes shards.
    agent=verify_checkpoint_dir(args.model_dir,quantized=False,full_hash=True)
    user=verify_checkpoint_dir(args.user_model_dir,quantized=args.user_decompress_quantized,full_hash=True)
    adapters={}
    for phase in ('sft','rl'):
        path=getattr(args,phase+'_adapter')
        if path is not None:
            path=path.resolve()
            adapters[phase]={'path':str(path),'manifest_sha256':sha(path/'adapter-manifest.json'),'weights_sha256':verify_adapter(path,agent)}
    probe="import sys,json,pathlib,importlib.metadata as m; print(json.dumps({'python':sys.version,'executable':str(pathlib.Path(sys.executable).absolute()),'packages':sorted([[(d.metadata.get('Name') or '').lower(),d.version] for d in m.distributions()])}))"
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_DATASETS_OFFLINE='1',PYTHONUNBUFFERED='1')
    runtime=json.loads(subprocess.check_output([str(args.worker_python),'-c',probe],env=env,cwd=str(ROOT),timeout=30,text=True))
    gpu_ids=args.agent_gpus+','+args.user_gpus
    gpu_fingerprint=subprocess.check_output(['nvidia-smi','--id='+gpu_ids,'--query-gpu=index,uuid,name,driver_version','--format=csv,noheader'],timeout=30,text=True).strip().splitlines()
    if len(gpu_fingerprint)!=len(gpu_ids.split(',')):raise ValueError('cannot fingerprint all assigned physical GPU devices')
    code_names=('scripts/evaluate_tau2_local.py','scripts/tau2_local_resume.py','scripts/prepare_tau2_eval.py','scripts/qwen_pilot.py','agentic_factory/native_function_calls.py','agentic_factory/trajectory.py')
    return {'version':ledger.VERSION,'manifest_sha256':sha(args.root/'fixed40-manifest.json'),'upstream_manifest_sha256':frozen['upstream_manifest_sha256'],
            'planned_phases':list(args.phases),'settings':frozen['settings'],'agent_source':agent,'user_source':user,'adapters':adapters,
            'code_sha256':{name:sha(ROOT/name) for name in code_names},'orchestrator_runtime':_runtime_packages(),'worker_runtime':runtime,
            'worker_python':str(args.worker_python.absolute()),'worker_python_sha256':sha(args.worker_python),
            'agent_gpus':args.agent_gpus,'user_gpus':args.user_gpus,'assigned_gpu_fingerprint':gpu_fingerprint,'max_memory_gib':args.max_memory_gib,
            'user_decompress_quantized':args.user_decompress_quantized,'generation_transport':'offline stdin/stdout native greedy (pinned code hashes)'}


def _adapter_sha(signature,phase):
    return signature['adapters'][phase]['weights_sha256'] if phase!='base' else None


def _validate_ready(ready,source,device_count):
    if type(device_count) is not int or device_count<1 or ready.get('status')!='ready' or ready.get('source')!=source or ready.get('devices')!=device_count:
        raise WorkerFailure('worker source or device count differs from run signature')


def _validate_progress(summary,signature_data,state):
    signature=signature_data['signature']
    if summary.get('run_signature_sha256')!=signature_data['signature_sha256']:
        raise ValueError('progress metrics do not belong to signed result ledger')
    for key in ('manifest_sha256','planned_phases','settings'):
        if summary.get(key)!=signature.get(key):raise ValueError('progress metrics signature metadata mismatch: '+key)
    for phase,score in summary.get('scores',{}).items():
        if phase not in signature['planned_phases'] or score.get('adapter_sha256')!=_adapter_sha(signature,phase):
            raise ValueError('progress phase adapter metadata mismatch')
    if summary.get('workers_exited') is not True:
        raise ValueError('previous coordinator did not prove both worker exits; do not resume ambiguous running/crashed output')
    # Metrics may lag the durable row by a single atomic commit; check that
    # their last claimed row really exists rather than guessing/skipping.
    count=summary.get('committed_rows');ordered=sorted(state['done'].values(),key=lambda r:r['sequence'])
    if type(count) is not int or not 0<=count<=state['seq']:
        raise ValueError('metrics claim unavailable committed rows')
    expected=ordered[count-1]['row_sha256'] if count else signature_data['signature_sha256']
    if summary.get('last_row_sha256')!=expected:
        raise ValueError('metrics last committed row hash mismatch')
    if state['seq'] and not all(k in summary for k in ('agent_ready','user_ready')):
        raise ValueError('existing scored rows lack worker identity records')
    for role in ('agent','user'):
        if role+'_ready' in summary:
            _validate_ready(summary[role+'_ready'],signature[role+'_source'],len(signature[role+'_gpus'].split(',')))


def _run_locked(args,frozen,api):
    from tau2.data_model.simulation import SimulationRun
    validator=SimulationRun.model_validate
    get_tasks,run_task,ET=api[-3:];settings=frozen['settings'];progress=args.output_dir/'metrics.json'
    if args.resume:
        # Reject legacy output *before* hashing tens of GB of weights.
        ledger.load_signature(args.output_dir)
    signature=build_run_signature(args,frozen)
    run_sha=ledger.digest(signature)
    if args.resume:
        sig_data=ledger.load_signature(args.output_dir,signature)
        summary=ledger.strict_loads(progress.read_bytes())
        state=ledger.read_ledger(args.output_dir,frozen,args.phases,run_sha,validator)
        _validate_progress(summary,sig_data,state)
    else:
        ledger.write_signature(args.output_dir,signature)
        state=ledger.read_ledger(args.output_dir,frozen,args.phases,run_sha,validator)
        summary={'benchmark':'tau2 v0.2.0 official scorer, local simulator fixed40 subset','official_leaderboard_comparable':False,
                 'manifest_sha256':signature['manifest_sha256'],'planned_phases':args.phases,'settings':settings,
                 'run_signature_sha256':run_sha,'sessions':[]}
    old_ready={k:summary[k] for k in ('agent_ready','user_ready') if k in summary}
    old_scores=summary.get('scores',{});summary['scores']={}
    for phase in args.phases:
        if phase in old_scores or any(p==phase for p,d,t in state['done']):
            summary['scores'][phase]=ledger.phase_summary(frozen,state['rows_by'],phase,_adapter_sha(signature,phase))
    summary.update(status='running',committed_rows=state['seq'],last_row_sha256=state['previous'],workers_exited=False)
    summary.pop('paired',None);summary.pop('error_type',None);summary.pop('reason',None)
    # Preserve old successful worker journals and stderr; the first session
    # uses the historical directory names. No existing trace is overwritten.
    n_sessions=len(summary.get('sessions',[]));suffix=f'-resume-{n_sessions:03d}' if args.resume else ''
    args.worker_session_suffix=suffix
    clients={};started=time.monotonic();deadline=started+args.budget_seconds
    save(progress,summary)
    def stop(*_):raise DeadlineExceeded('termination requested')
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    counter={'count':state['counter']}
    all_planned=ledger.planned(frozen,args.phases)
    try:
        if state['seq']<len(all_planned):
            clients['local-agent']=Client(args,'agent',deadline);clients['local-user']=Client(args,'user',deadline)
            for ready_key,client_key,source_key,gpu_group in [('agent_ready','local-agent','agent_source',args.agent_gpus),('user_ready','local-user','user_source',args.user_gpus)]:
                ready=clients[client_key].receive()
                _validate_ready(ready,signature[source_key],len(gpu_group.split(',')))
                if ready_key in old_ready and ready!=old_ready[ready_key]:
                    raise WorkerFailure('resumed worker configuration changed (including actual parameter device map)')
                summary[ready_key]=ready
            bridge(clients,api,counter);save(progress,summary)
            for phase in args.phases:
                if all((p,d,t) in state['done'] for p,d,t in all_planned if p==phase):
                    continue
                phase_result=clients['local-agent'].call({'op':'phase','phase':phase})
                if phase_result.get('status')!='ok' or phase_result.get('phase')!=phase or phase_result.get('adapter_sha256')!=_adapter_sha(signature,phase):
                    raise WorkerFailure('loaded adapter does not match signed expected phase')
                phase_out=args.output_dir/phase;phase_out.mkdir(exist_ok=True)
                summary['scores'][phase]=ledger.phase_summary(frozen,state['rows_by'],phase,_adapter_sha(signature,phase));save(progress,summary)
                for domain,plan in frozen['domains'].items():
                    desired=[x['task_id'] for x in plan['selected']];tasks={t.id:t for t in get_tasks(domain,task_ids=desired)}
                    rows=state['rows_by'][phase,domain];dest=phase_out/(domain+'.jsonl')
                    for task_id in desired[len(rows):]:
                        if time.monotonic()>=deadline:raise DeadlineExceeded()
                        t0=time.monotonic();before=counter['count'];sim=None
                        try:
                            sim=run_task(domain=domain,task=tasks[task_id],agent=settings['agent'],user=settings['user'],llm_agent='local-agent',llm_user='local-user',llm_args_agent={'temperature':0.0},llm_args_user={'temperature':0.0},max_steps=settings['max_steps'],max_errors=settings['max_errors'],evaluation_type=ET.ALL,seed=settings['seed'])
                            row={'task_id':task_id,'status':'official_scored','official_scored':True,'reward':float(sim.reward_info.reward),'simulation':sim.model_dump(mode='json')}
                        except ModelOutputError as exc:
                            row={'task_id':task_id,'status':'agent_protocol_failure' if exc.role=='agent' else 'simulator_protocol_failure','official_scored':False,'reward':0.0 if exc.role=='agent' else None,'reason':exc.reason}
                        row['elapsed_seconds']=round(time.monotonic()-t0,3)
                        ledger.validate_outcome(row,task_id,settings['seed'],validator)
                        row=ledger.sign_row(row,run_sha=run_sha,phase=phase,domain=domain,seed=settings['seed'],seq=state['seq'],previous=state['previous'],counter_before=before,counter_after=counter['count'])
                        # Commit an entire domain JSONL atomically. No partial row
                        # is ever counted when termination arrives mid-simulation.
                        ledger.atomic_write(dest,b''.join(ledger.canonical(r)+b'\n' for r in [*rows,row]))
                        rows.append(row);state['done'][phase,domain,task_id]=row;state['seq']+=1;state['previous']=row['row_sha256']
                        summary.update(committed_rows=state['seq'],last_row_sha256=state['previous'])
                        summary['scores'][phase]=ledger.phase_summary(frozen,state['rows_by'],phase,_adapter_sha(signature,phase))
                        save(progress,summary);log('tau_result',phase=phase,domain=domain,task_id=task_id,status=row['status'],reward=row['reward'],elapsed_seconds=row['elapsed_seconds'])
                score=summary['scores'][phase];save(progress,summary)
                log('tau_phase_finish',phase=phase,attempted=score['attempted'],passed=score['passed'],scored=score['scored_or_agent_failed'])
        # All-completed resume performs a CPU-only integrity check/summarize.
        for phase in args.phases:summary['scores'][phase]=ledger.phase_summary(frozen,state['rows_by'],phase,_adapter_sha(signature,phase))
        summary['status']='completed' if all(s['status']=='complete' for s in summary['scores'].values()) else 'partial_simulator_failure'
        if summary['status']=='completed':summary['paired']=ledger.paired_summary(frozen,state['rows_by'],args.phases)
    except DeadlineExceeded:summary['status']='partial_deadline'
    except Exception as exc:
        summary['status']='error';summary['error_type']=type(exc).__name__;summary['reason']=str(exc)[:300];raise
    finally:
        signal.signal(signal.SIGTERM,signal.SIG_IGN);signal.signal(signal.SIGINT,signal.SIG_IGN)
        for client in clients.values():client.close()
        summary['workers_exited']=all(c.proc.poll() is not None for c in clients.values())
        usage={k:{**v.stats,'generation_seconds':round(v.elapsed_seconds,3)} for k,v in clients.items()}
        elapsed=round(time.monotonic()-started,3);summary.setdefault('sessions',[]).append({'suffix':suffix,'budget_seconds':args.budget_seconds,'elapsed_seconds':elapsed,'worker_usage':usage,'status':summary['status']})
        totals={}
        for session in summary['sessions']:
            for role,d in session['worker_usage'].items():
                totals.setdefault(role,collections.Counter()).update(d)
        summary['worker_usage']={role:dict(d) for role,d in totals.items()};summary['elapsed_seconds']=round(sum(s['elapsed_seconds'] for s in summary['sessions']),3)
        save(progress,summary);log('tau_finish',status=summary['status'],workers_exited=summary['workers_exited'])
    return 0 if summary['status']=='completed' else 2


def run(args):
    frozen,api=sanity(args.root);settings=frozen['settings']
    for field in ('max_seq_len','agent_max_new_tokens','user_max_new_tokens'):
        if getattr(args,field)!=settings[field]:raise ValueError('generation settings must match frozen manifest')
    if args.phases is None:args.phases=['base','sft','rl']
    if not args.phases or len(set(args.phases))!=len(args.phases):raise ValueError('invalid phases')
    if any(p=='sft' and args.sft_adapter is None or p=='rl' and args.rl_adapter is None for p in args.phases):raise ValueError('adapter required')
    a=args.agent_gpus.split(',');b=args.user_gpus.split(',')
    if not a or not b or not all(x.isdigit() for x in a+b) or len(set(a))!=len(a) or len(set(b))!=len(b) or set(a)&set(b):
        raise ValueError('explicit disjoint agent and simulator GPU groups required')
    if args.resume:
        if not args.output_dir.is_dir():raise ValueError('--resume requires existing signed output directory')
        ledger.load_signature(args.output_dir)
    else:
        if args.output_dir.exists() and any(args.output_dir.iterdir()):raise ValueError('new output directory required; use --resume only for a signed run')
        args.output_dir.mkdir(parents=True,exist_ok=True)
    with ledger.run_lock(args.output_dir):
        return _run_locked(args,frozen,api)


def summarize(args):
    """Combine only whole, fixed-cohort phases from separate offline runs.

    Legacy unsigned runs may contribute a *complete* phase only with explicit
    acknowledgement of weaker provenance. This never resumes their rows.
    """
    frozen,_=sanity(args.root)
    from tau2.data_model.simulation import SimulationRun
    validator=SimulationRun.model_validate
    sources={}
    for item in args.phase_source:
        phase,sep,path=item.partition('=')
        if sep!='=' or phase not in ('base','sft','rl') or not path or phase in sources:raise ValueError('use exactly one --phase-source PHASE=DIR for each phase')
        sources[phase]=pathlib.Path(path)
    if set(sources)!={'base','sft','rl'}:raise ValueError('complete base/sft/rl phase sources required')
    if args.output.exists():raise FileExistsError('new summary output file required')
    if any(args.output.resolve().is_relative_to(root.resolve()) for root in sources.values()):raise ValueError('summary output must be outside all read-only phase source directories')
    observation_path=getattr(args,'legacy_exit_observation',None)
    if observation_path is not None and not args.allow_legacy_complete_phase:raise ValueError('--legacy-exit-observation requires explicit --allow-legacy-complete-phase')
    observation=ledger.load_legacy_exit_observation(observation_path) if observation_path is not None else None
    observation_used=False
    mf=sha(args.root/'fixed40-manifest.json')
    agent=verify_checkpoint_dir(args.model_dir,quantized=False,full_hash=True)
    user=verify_checkpoint_dir(args.user_model_dir,quantized=args.user_decompress_quantized,full_hash=True)
    expected_adapters={phase:verify_adapter(getattr(args,phase+'_adapter').resolve(),agent) for phase in ('sft','rl')}
    expected_adapters['base']=None
    rows_by={};scores={};provenance={};consistent_signature=None;sim_ids=set();device_counts=None
    for phase in ('base','sft','rl'):
        root=sources[phase];metrics_raw=(root/'metrics.json').read_bytes();m=ledger.strict_loads(metrics_raw);metrics_sha=hashlib.sha256(metrics_raw).hexdigest()
        signed=(root/ledger.SIGNATURE_FILE).exists();observed_hashes=None
        if m.get('manifest_sha256')!=mf or m.get('settings')!=frozen['settings'] or phase not in m.get('planned_phases',[]):
            raise ValueError('phase source lacks complete matching benchmark/exit metadata: '+phase)
        if m.get('workers_exited') is not True:
            if signed or observation is None or not args.allow_legacy_complete_phase:
                raise ValueError('phase source lacks complete matching benchmark/exit metadata: '+phase)
            observed_hashes=ledger.validate_legacy_exit_observation(observation,root,m,metrics_sha,phase,frozen['domains'])
            observation_used=True
        _validate_ready(m.get('agent_ready',{}),agent,m.get('agent_ready',{}).get('devices'))
        _validate_ready(m.get('user_ready',{}),user,m.get('user_ready',{}).get('devices'))
        counts=(m['agent_ready']['devices'],m['user_ready']['devices'])
        if device_counts is None:device_counts=counts
        elif counts!=device_counts:raise ValueError('phase sources use different agent/user device counts')
        score=m.get('scores',{}).get(phase,{})
        if score.get('status') not in ('complete','incomplete_simulator_failure') or score.get('attempted')!=frozen['rows'] or score.get('adapter_sha256')!=expected_adapters[phase]:
            raise ValueError('phase was not completely attempted with the expected adapter: '+phase)
        if signed:
            sig_data=ledger.load_signature(root);signature=sig_data['signature']
            if signature.get('manifest_sha256')!=mf or signature.get('settings')!=frozen['settings'] or signature.get('agent_source')!=agent or signature.get('user_source')!=user or phase not in signature.get('planned_phases',[]):
                raise ValueError('signed phase identity mismatch')
            if _adapter_sha(signature,phase)!=expected_adapters[phase]:raise ValueError('signed adapter mismatch')
            state=ledger.read_ledger(root,frozen,signature['planned_phases'],sig_data['signature_sha256'],validator)
            _validate_progress(m,sig_data,state)
            # Independent per-phase dirs differ in planned phase list and may
            # carry only that adapter. All other signed protocol/runtime fields
            # must match; no silently mixed evaluation implementation.
            shared={k:v for k,v in signature.items() if k not in ('planned_phases','adapters')}
            if consistent_signature is None:consistent_signature=shared
            elif shared!=consistent_signature:raise ValueError('signed phase source runtime/code/settings differ')
            provenance[phase]={'output_dir':str(root.resolve()),'provenance':'signed_ledger','run_signature_sha256':sig_data['signature_sha256']}
        else:
            if not args.allow_legacy_complete_phase:
                raise ValueError('unsigned legacy phase requires explicit --allow-legacy-complete-phase (cannot prove identical full runtime signature)')
            provenance[phase]={'output_dir':str(root.resolve()),'provenance':'legacy_unsigned_COMPLETE_phase_only','limitation':'Prior code did not record full runtime/code/device-group signature; source manifest, adapter hash, frozen settings and full terminal rows validated. No partial resume.'}
            if observed_hashes is not None:
                provenance[phase].update(provenance='legacy_unsigned_COMPLETE_phase_external_exit_observation',
                    original_overall_status=m.get('status'),original_workers_exited_field_present=False,
                    cleanup_attested_by_original_metrics=False,external_exit_observation=observation,
                    limitation='Original legacy overall status remains running and workers_exited was not persisted. Operator-supplied independent observation reports tracked outer timeout PID absent and all assigned GPU devices at 0 MiB; matched exact metrics/row hashes but is not authenticated proof of all worker exits. Prior full runtime/code/device-group signature absent. No signed resume, no status rewrite, no partial cohort.')
        for domain,plan in frozen['domains'].items():
            path=root/phase/(domain+'.jsonl')
            rows=ledger.read_jsonl(path,expected_sha=observed_hashes[domain] if observed_hashes is not None else None);desired=[x['task_id'] for x in plan['selected']]
            if len(rows)!=len(desired):raise ValueError('phase result is incomplete: '+phase+'/'+domain)
            for task_id,row in zip(desired,rows):
                ledger.validate_outcome(row,task_id,frozen['settings']['seed'],validator)
                if row['official_scored']:
                    sid=row['simulation']['id']
                    if sid in sim_ids:raise ValueError('duplicate official simulation ID across sources')
                    sim_ids.add(sid)
            raw_score=ledger.domain_summary(rows,len(desired))
            if raw_score!=score.get('domains',{}).get(domain):raise ValueError('phase summary differs from full terminal rows: '+phase+'/'+domain)
            rows_by[phase,domain]=rows
            actual_sha=sha(path)
            if observed_hashes is not None and actual_sha!=observed_hashes[domain]:raise ValueError('legacy source changed during read-only audit: '+phase+'/'+domain)
            provenance[phase].setdefault('domain_jsonl_sha256',{})[domain]=actual_sha
        scores[phase]=ledger.phase_summary(frozen,rows_by,phase,expected_adapters[phase])
        if any(scores[phase][k]!=score.get(k) for k in ('status','attempted','scored_or_agent_failed','passed','pass_rate')):raise ValueError('phase total summary differs from rows: '+phase)
        if sha(root/'metrics.json')!=metrics_sha:raise ValueError('phase metrics changed during read-only audit: '+phase)
        provenance[phase]['metrics_sha256']=metrics_sha
    if observation is not None and not observation_used:raise ValueError('external legacy observation was not used by any missing-cleanup complete phase')
    result={'status':'completed' if all(x['status']=='complete' for x in scores.values()) else 'partial_simulator_failure',
            'benchmark':'tau2 v0.2.0 official scorer, local simulator fixed40 subset','official_leaderboard_comparable':False,
            'manifest_sha256':mf,'settings':frozen['settings'],'agent_source':agent,'user_source':user,'scores':scores,'phase_provenance':provenance,
            'warning':'Separate complete-phase diagnostic; legacy unsigned phase lacks full run signature. No partial cohort is reused. No leaderboard claim.' if any(v['provenance'].startswith('legacy') for v in provenance.values()) else 'Separate complete signed phase diagnostic; no leaderboard claim.'}
    if observation_used:
        result.update(legacy_external_exit_observation_used=True,
            warning='Completed means all three fixed-cohort phases were audited, not that the legacy coordinator recorded cleanup. Legacy overall status running and workers_exited metadata missing; independent operator-supplied tracked-PID/zero-assigned-GPU observation is recorded, not authenticated proof of all worker exits. Legacy and signed runs do not share a full runtime signature. No partial cohort or signed resume; no leaderboard claim.')
    if result['status']=='completed':result['paired']=ledger.paired_summary(frozen,rows_by,['base','sft','rl'])
    ledger.atomic_write(args.output,ledger.canonical(result)+b'\n')
    log('tau_combined_complete_phases',status=result['status'],output=str(args.output))
    return 0 if result['status']=='completed' else 2

def main():
    ap=argparse.ArgumentParser(description=__doc__);sub=ap.add_subparsers(dest='command',required=True)
    for name in ('audit','smoke','run'):
        p=sub.add_parser(name);p.add_argument('--root',type=pathlib.Path,required=True)
        if name!='run':continue
        for k in ('model-dir','user-model-dir','worker-python','output-dir'):p.add_argument('--'+k,type=pathlib.Path,required=True)
        for k in ('sft-adapter','rl-adapter'):p.add_argument('--'+k,type=pathlib.Path)
        p.add_argument('--agent-gpus',required=True);p.add_argument('--user-gpus',required=True);p.add_argument('--phases',nargs='+',choices=('base','sft','rl'))
        p.add_argument('--user-decompress-quantized',action='store_true');p.add_argument('--budget-seconds',type=float,default=21600);p.add_argument('--max-memory-gib',type=int,default=32);p.add_argument('--resume',action='store_true',help='resume only a previous signed output with verified complete rows and exited workers')
        p.add_argument('--max-seq-len',type=int,default=32768);p.add_argument('--agent-max-new-tokens',type=int,default=512);p.add_argument('--user-max-new-tokens',type=int,default=256)
    p=sub.add_parser('summarize');p.add_argument('--root',type=pathlib.Path,required=True);p.add_argument('--phase-source',action='append',required=True,metavar='PHASE=DIR');p.add_argument('--output',type=pathlib.Path,required=True)
    for k in ('model-dir','user-model-dir','sft-adapter','rl-adapter'):p.add_argument('--'+k,type=pathlib.Path,required=True)
    p.add_argument('--user-decompress-quantized',action='store_true');p.add_argument('--allow-legacy-complete-phase',action='store_true',help='explicit weaker-provenance import of only a fully attempted legacy phase')
    p.add_argument('--legacy-exit-observation',type=pathlib.Path,help='read-only complete-phase audit with operator-supplied independent PID/GPU observation and exact metrics/domain hashes when old cleanup fields are absent; never enables resume')
    p=sub.add_parser('worker');p.add_argument('--role',choices=('agent','user'),required=True);p.add_argument('--model-dir',type=pathlib.Path,required=True);p.add_argument('--output-dir',type=pathlib.Path,required=True);p.add_argument('--sft-adapter',type=pathlib.Path);p.add_argument('--rl-adapter',type=pathlib.Path);p.add_argument('--decompress-quantized',action='store_true');p.add_argument('--max-seq-len',type=int,required=True);p.add_argument('--max-new-tokens',type=int,required=True);p.add_argument('--max-memory-gib',type=int,default=32);p.add_argument('--budget-seconds',type=float,required=True)
    args=ap.parse_args()
    if args.command=='audit':sanity(args.root);return 0
    if args.command=='smoke':smoke(args.root);return 0
    if args.command=='worker':worker(args);return 0
    if args.command=='summarize':return summarize(args)
    return run(args)
if __name__=='__main__':raise SystemExit(main())
