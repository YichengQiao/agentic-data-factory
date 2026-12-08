"""Strict artifact ledger for the fixed40 offline tau2 evaluator.

This detects accidental truncation/corruption/mismatched run configuration; it
is not attestation against somebody with write access who can rewrite hashes.
No test examples are returned to training.  Only complete terminal outcomes
are committed, in the exact frozen phase/domain/task order.
"""
from __future__ import annotations
import collections, contextlib, datetime, fcntl, hashlib, json, math, os, pathlib, re, tempfile

VERSION='tau2-local-resume-ledger-v1'
SIGNATURE_FILE='run-signature.json'
LOCK_FILE='.tau2-run.lock'
LEGACY_OBSERVATION_VERSION='tau2-legacy-external-exit-observation-v1'


def canonical(obj):
    return json.dumps(obj,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode('utf-8')


def digest(obj):return hashlib.sha256(canonical(obj)).hexdigest()


def strict_loads(raw):
    def pairs(items):
        out={}
        for k,v in items:
            if k in out:raise ValueError('duplicate JSON key in tau2 artifact')
            out[k]=v
        return out
    def bad_constant(_):raise ValueError('nonfinite tau2 artifact')
    return json.loads(raw,object_pairs_hook=pairs,parse_constant=bad_constant)


def atomic_write(path, raw):
    """Durable complete-file commit instead of a potentially torn JSONL append."""
    path=pathlib.Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent,prefix='.'+path.name+'.',suffix='.partial',delete=False) as fp:
            tmp=pathlib.Path(fp.name);fp.write(raw);fp.flush();os.fsync(fp.fileno())
        os.replace(tmp,path);tmp=None
        fd=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
        try:os.fsync(fd)
        finally:os.close(fd)
    finally:
        if tmp is not None:tmp.unlink(missing_ok=True)


@contextlib.contextmanager
def run_lock(root):
    path=pathlib.Path(root)/LOCK_FILE
    if path.is_symlink():raise ValueError('run lock may not be a symlink')
    with path.open('a+b') as lock:
        try:fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise ValueError('another tau2 coordinator holds this run lock') from None
        yield


def write_signature(root, signature):
    path=pathlib.Path(root)/SIGNATURE_FILE
    if path.exists() or path.is_symlink():raise FileExistsError('run signature already exists')
    atomic_write(path,canonical({'signature':signature,'signature_sha256':digest(signature)})+b'\n')


def load_signature(root, expected=None):
    path=pathlib.Path(root)/SIGNATURE_FILE
    if not path.is_file() or path.is_symlink():
        raise ValueError('legacy unsigned tau2 output cannot be safely resumed; rerun unfinished whole phase in a NEW output directory (--phases PHASE)')
    data=strict_loads(path.read_bytes());signature=data.get('signature')
    if not isinstance(signature,dict) or signature.get('version')!=VERSION or data.get('signature_sha256')!=digest(signature):
        raise ValueError('invalid tau2 run signature/hash')
    if expected is not None and signature!=expected:raise ValueError('tau2 run signature changed (source/model/adapter/code/runtime/settings/device groups)')
    return data


def planned(frozen,phases):
    return [(phase,domain,entry['task_id']) for phase in phases for domain,plan in frozen['domains'].items() for entry in plan['selected']]


def validate_outcome(row,task_id,seed,simulation_validator=None):
    """Validate terminal row semantics, never repair or invent reward/output."""
    if not isinstance(row,dict) or row.get('task_id')!=task_id:raise ValueError('result task identity mismatch')
    elapsed=row.get('elapsed_seconds')
    if type(elapsed) not in (float,int) or not math.isfinite(elapsed) or elapsed<0:raise ValueError('invalid completed row elapsed_seconds')
    status=row.get('status'); reward=row.get('reward')
    expected={'task_id','status','official_scored','reward','elapsed_seconds'}|({'simulation'} if status=='official_scored' else {'reason'})
    signed={'run_signature_sha256','phase','domain','task_seed','sequence','previous_row_sha256','bridge_counter_before','bridge_counter_after','row_sha256'}
    if set(row) not in (expected,expected|signed):raise ValueError('incomplete or unknown result fields')
    if status=='official_scored':
        if row.get('official_scored') is not True or type(reward) not in (float,int) or not math.isfinite(reward) or not 0<=reward<=1:raise ValueError('invalid official reward')
        sim=row.get('simulation')
        if not isinstance(sim,dict) or sim.get('task_id')!=task_id or type(sim.get('seed')) is not int or sim['seed']!=seed:raise ValueError('official simulation task/seed mismatch')
        info=sim.get('reward_info')
        if not isinstance(info,dict) or type(info.get('reward')) not in (float,int) or info['reward']!=reward:raise ValueError('official simulation reward mismatch')
        term=sim.get('termination_reason')
        if term not in {'user_stop','agent_stop','max_steps','too_many_errors'}:raise ValueError('missing terminal simulation reason')
        # The pinned official scorer deliberately returns an early zero with
        # default DB-only basis on its *own* terminal budget/error outcome.
        if term in {'max_steps','too_many_errors'}:
            if reward!=0 or set(info.get('reward_basis') or [])!={'DB'} or not str((info.get('info') or {}).get('note','')).startswith('Simulation terminated prematurely.'):
                raise ValueError('official early termination reward mismatch')
        elif set(info.get('reward_basis') or [])!={'DB','COMMUNICATE'}:raise ValueError('official reward basis differs from frozen protocol')
        if not isinstance(sim.get('messages'),list) or not sim['messages']:raise ValueError('missing complete simulation messages')
        for field in ('id','timestamp','start_time','end_time'):
            if not isinstance(sim.get(field),str) or not sim[field]:raise ValueError('incomplete simulation: '+field)
        if type(sim.get('duration')) not in (float,int) or not math.isfinite(sim['duration']) or sim['duration']<0:raise ValueError('invalid simulation duration')
        if 'reason' in row:raise ValueError('official row cannot contain protocol failure reason')
        if simulation_validator is not None:simulation_validator(sim)
    elif status in {'agent_protocol_failure','simulator_protocol_failure'}:
        if row.get('official_scored') is not False or 'simulation' in row or not isinstance(row.get('reason'),str) or not row['reason']:
            raise ValueError('invalid terminal protocol failure row')
        if status=='agent_protocol_failure' and (type(reward) not in (float,int) or reward!=0):raise ValueError('agent protocol failure must have explicit zero')
        if status=='simulator_protocol_failure' and reward is not None:raise ValueError('simulator failure must remain unscored')
    else:raise ValueError('nonterminal/unknown tau2 result status')
    return row


def read_jsonl(path,expected_sha=None):
    path=pathlib.Path(path)
    if not path.exists():
        if expected_sha is not None:raise ValueError('observed result file is missing: '+str(path))
        return []
    if path.is_symlink() or not path.is_file():raise ValueError('invalid result file path: '+str(path))
    raw=path.read_bytes()
    if expected_sha is not None and hashlib.sha256(raw).hexdigest()!=expected_sha:
        raise ValueError('result bytes differ from external observation: '+str(path))
    if not raw:return []
    if not raw.endswith(b'\n'):raise ValueError('torn/partial JSONL row: '+str(path))
    rows=[]
    for line in raw.splitlines():
        if not line.strip():raise ValueError('blank row in tau2 JSONL: '+str(path))
        try:rows.append(strict_loads(line))
        except (ValueError,UnicodeError) as exc:raise ValueError('corrupt JSONL: '+str(path)) from exc
    return rows


def load_legacy_exit_observation(path):
    """Load an *operator-supplied* read-only observation, not worker attestation.

    This is deliberately separate from the signed resume ledger. It can only
    support audit of an entire legacy phase with missing cleanup metadata;
    nobody can infer or write workers_exited=True from this evidence.
    """
    path=pathlib.Path(path);raw=path.read_bytes();data=strict_loads(raw)
    required={'version','observed_utc','output_dir','timeout_pid','timeout_pid_observed_absent','agent_gpus','user_gpus',
              'observed_gpu_used_mib','metrics_sha256','phase_jsonl_sha256','method'}
    if not isinstance(data,dict) or set(data)!=required or data['version']!=LEGACY_OBSERVATION_VERSION:
        raise ValueError('invalid legacy external exit observation schema/version')
    try:
        stamp=datetime.datetime.fromisoformat(data['observed_utc'].replace('Z','+00:00'))
        if stamp.utcoffset()!=datetime.timedelta(0):raise ValueError()
    except (AttributeError,TypeError,ValueError):raise ValueError('external observation needs UTC ISO8601 timestamp') from None
    if not isinstance(data['output_dir'],str) or not pathlib.Path(data['output_dir']).is_absolute():raise ValueError('external observation needs absolute source directory')
    if type(data['timeout_pid']) is not int or data['timeout_pid']<=0 or data['timeout_pid_observed_absent'] is not True:
        raise ValueError('external observation must explicitly record the absent tracked timeout PID')
    a,b=data['agent_gpus'],data['user_gpus']
    if not isinstance(a,list) or not isinstance(b,list) or not a or not b or any(type(i) is not int or i<0 for i in a+b) or len(set(a+b))!=len(a+b):
        raise ValueError('external observation requires explicit disjoint assigned GPU groups')
    mib=data['observed_gpu_used_mib']
    if not isinstance(mib,dict) or set(mib)!={str(i) for i in a+b} or any(type(x) is not int or x!=0 for x in mib.values()):
        raise ValueError('external observation must report all assigned devices at exactly zero MiB')
    def is_sha(v):return isinstance(v,str) and re.fullmatch('[0-9a-f]{64}',v) is not None
    phases=data['phase_jsonl_sha256']
    if not is_sha(data['metrics_sha256']) or not isinstance(phases,dict) or not phases or set(phases)-{'base','sft','rl'} or any(not isinstance(v,dict) or not v or any(not is_sha(h) for h in v.values()) for v in phases.values()):
        raise ValueError('external observation needs SHA256 of exact metrics and complete phase JSONL bytes')
    if not isinstance(data['method'],str) or not data['method'].strip():raise ValueError('external observation needs recorded observation method')
    return {'path':str(path.resolve()),'sha256':hashlib.sha256(raw).hexdigest(),'observation':data}


def validate_legacy_exit_observation(record,root,metrics,metrics_sha,phase,domains):
    data=record['observation']
    # Never use this exception for a signed source or overwrite an explicitly
    # negative exit flag. The caller checks unsigned status independently.
    if 'workers_exited' in metrics or metrics.get('status')!='running':
        raise ValueError('external observation only supports legacy missing cleanup metadata with recorded overall status running')
    if pathlib.Path(data['output_dir']).resolve()!=pathlib.Path(root).resolve() or data['metrics_sha256']!=metrics_sha:
        raise ValueError('external observation does not bind this legacy source/metrics')
    for role in ('agent','user'):
        if metrics.get(role+'_ready',{}).get('devices')!=len(data[role+'_gpus']):
            raise ValueError('external observation assigned device count differs from legacy worker metadata')
    files=data['phase_jsonl_sha256'].get(phase)
    if not isinstance(files,dict) or set(files)!=set(domains):
        raise ValueError('external observation does not bind every domain of requested complete phase: '+phase)
    return files


def sign_row(outcome, *, run_sha, phase, domain, seed, seq, previous, counter_before, counter_after):
    meta={'run_signature_sha256':run_sha,'phase':phase,'domain':domain,'task_seed':seed,'sequence':seq,
          'previous_row_sha256':previous,'bridge_counter_before':counter_before,'bridge_counter_after':counter_after}
    if set(outcome)&(set(meta)|{'row_sha256'}):raise ValueError('outcome shadows ledger fields')
    row={**outcome,**meta};return {**row,'row_sha256':digest(row)}


def verify_ledger_row(row, *, run_sha, phase, domain, task_id, seed, sequence, previous, counter_before, simulation_validator=None):
    validate_outcome(row,task_id,seed,simulation_validator)
    for key,expected in {'run_signature_sha256':run_sha,'phase':phase,'domain':domain,'task_seed':seed,'sequence':sequence,
                         'previous_row_sha256':previous,'bridge_counter_before':counter_before}.items():
        if row.get(key)!=expected or (type(expected) is int and type(row.get(key)) is not int):raise ValueError('tau2 row ledger mismatch: '+key)
    counter=row.get('bridge_counter_after')
    if type(counter) is not int or counter<counter_before:raise ValueError('invalid bridge tool-call counter')
    if row.get('row_sha256')!=digest({k:v for k,v in row.items() if k!='row_sha256'}):raise ValueError('tau2 row hash mismatch')
    return counter,row['row_sha256']


def read_ledger(root,frozen,phases,run_sha,simulation_validator=None):
    """A prefix-only ledger prevents mixed cohorts, duplicates, reordered phases."""
    root=pathlib.Path(root);seed=frozen['settings']['seed'];rows_by={};done={};previous=run_sha;counter=0;seq=0;gap=False;sim_ids=set()
    unexpected_dirs={p.name for p in root.iterdir() if p.is_dir() and p.name in {'base','sft','rl'} and p.name not in phases}
    if unexpected_dirs:raise ValueError('unexpected phase result directory')
    for phase in phases:
        pdir=root/phase
        if pdir.is_symlink():raise ValueError('phase directory symlink')
        if pdir.exists() and not pdir.is_dir():raise ValueError('invalid phase directory')
        if pdir.exists() and any(p.suffix=='.jsonl' and p.stem not in frozen['domains'] for p in pdir.iterdir()):raise ValueError('unexpected domain JSONL')
        for domain,plan in frozen['domains'].items():
            desired=[x['task_id'] for x in plan['selected']];rows=read_jsonl(pdir/(domain+'.jsonl'));rows_by[phase,domain]=rows
            if len(rows)>len(desired) or (gap and rows):raise ValueError('non-prefix or oversized tau2 result ledger')
            for expected,row in zip(desired,rows):
                counter,previous=verify_ledger_row(row,run_sha=run_sha,phase=phase,domain=domain,task_id=expected,seed=seed,sequence=seq,previous=previous,counter_before=counter,simulation_validator=simulation_validator)
                if row['official_scored']:
                    sid=row['simulation']['id']
                    if sid in sim_ids:raise ValueError('duplicate official simulation ID')
                    sim_ids.add(sid)
                done[phase,domain,expected]=row;seq+=1
            if len(rows)!=len(desired):gap=True
    return {'rows_by':rows_by,'done':done,'previous':previous,'counter':counter,'seq':seq}


def domain_summary(rows,planned_count):
    valid=[r for r in rows if r['reward'] is not None]
    return {'attempted':len(rows),'planned':planned_count,'scored_or_agent_failed':len(valid),'official_scored':sum(r['official_scored'] for r in rows),'passed':sum(r['reward']==1 for r in valid),'mean_reward_scored':sum(r['reward'] for r in valid)/len(valid) if valid else None,'status_counts':dict(collections.Counter(r['status'] for r in rows))}


def phase_summary(frozen,rows_by,phase,adapter_sha):
    doms={domain:domain_summary(rows_by.get((phase,domain),[]),len(plan['selected'])) for domain,plan in frozen['domains'].items()}
    n=sum(d['scored_or_agent_failed'] for d in doms.values());att=sum(d['attempted'] for d in doms.values());passed=sum(d['passed'] for d in doms.values());total=sum(d['planned'] for d in doms.values())
    return {'status':('complete' if n==att==total else 'incomplete_simulator_failure' if att==total else 'running'),'adapter_sha256':adapter_sha,'domains':doms,'attempted':att,'scored_or_agent_failed':n,'passed':passed,'pass_rate':passed/n if n else None}


def paired_summary(frozen,rows_by,phases):
    values={phase:{(domain,row['task_id']):row['reward'] for domain in frozen['domains'] for row in rows_by[phase,domain]} for phase in phases}
    out={}
    for before,after in [('base','sft'),('sft','rl'),('base','rl')]:
        if before not in values or after not in values:continue
        a,b=values[before],values[after]
        if a.keys()!=b.keys() or len(a)!=frozen['rows'] or any(v is None for v in list(a.values())+list(b.values())):
            raise ValueError('cannot compare incomplete/unscored cohorts')
        out[before+'_to_'+after]={'matched':len(a),'improved_passes':sum(a[k]!=1 and b[k]==1 for k in a),'regressed_passes':sum(a[k]==1 and b[k]!=1 for k in a),'pass_rate_delta':(sum(v==1 for v in b.values())-sum(v==1 for v in a.values()))/len(a),'mean_reward_delta':sum(b[k]-a[k] for k in a)/len(a)}
    return out
