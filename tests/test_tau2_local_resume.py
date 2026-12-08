"""CPU-only signed ledger and interrupted/resumed harness tests (no GPU/real tasks)."""
import collections,json,pathlib,tempfile,types,unittest
from unittest.mock import patch
from scripts import tau2_local_resume as L
from scripts import evaluate_tau2_local as E


def tiny_frozen():
    return {'rows':4,'upstream_manifest_sha256':'fixture-upstream','settings':{'seed':901,'agent':'llm_agent','user':'user_simulator','max_steps':100,'max_errors':10,'max_seq_len':32768,'agent_max_new_tokens':512,'user_max_new_tokens':256},
            'domains':{'airline':{'selected':[{'task_id':'a1'},{'task_id':'a2'}]},'retail':{'selected':[{'task_id':'r1'},{'task_id':'r2'}]}}}

def outcome(task_id,seed=901,reward=1.0,kind='official_scored',sim_id=None):
    row={'task_id':task_id,'status':kind,'official_scored':kind=='official_scored','reward':reward,'elapsed_seconds':1.0}
    if kind=='official_scored':row['simulation']={'id':sim_id or 'sim-'+task_id,'task_id':task_id,'seed':seed,'timestamp':'t','start_time':'t','end_time':'t','duration':1.0,'termination_reason':'user_stop','reward_info':{'reward':reward,'reward_basis':['DB','COMMUNICATE']},'messages':[{'role':'user','content':'mock'}]}
    else:row['reason']='mock protocol failure'
    return row

class LedgerTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=pathlib.Path(self.tmp.name);self.f=tiny_frozen();self.sig={'version':L.VERSION,'settings':self.f['settings'],'planned_phases':['base']};self.run_sha=L.digest(self.sig)
    def tearDown(self):self.tmp.cleanup()
    def signed(self,task='a1',domain='airline',seq=0,previous=None,before=0,after=1,**kwargs):
        return L.sign_row(outcome(task,**kwargs),run_sha=self.run_sha,phase='base',domain=domain,seed=901,seq=seq,previous=previous or self.run_sha,counter_before=before,counter_after=after)
    def put(self,rows,domain='airline'):
        L.atomic_write(self.root/'base'/f'{domain}.jsonl',b''.join(L.canonical(r)+b'\n' for r in rows))
    def test_signature_legacy_changed_hash(self):
        with self.assertRaisesRegex(ValueError,'legacy unsigned'):L.load_signature(self.root)
        L.write_signature(self.root,self.sig);self.assertEqual(L.load_signature(self.root,self.sig)['signature'],self.sig)
        with self.assertRaisesRegex(ValueError,'signature changed'):L.load_signature(self.root,{**self.sig,'new':'different'})
        data=L.load_signature(self.root);data['signature']['settings']['seed']=9
        (self.root/L.SIGNATURE_FILE).write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError,'invalid tau2 run signature'):L.load_signature(self.root)
    def test_prefix_counter_valid_then_wrong_counter_or_hash(self):
        first=self.signed(after=3);second=self.signed('a2',seq=1,previous=first['row_sha256'],before=3,after=7)
        self.put([first,second]);st=L.read_ledger(self.root,self.f,['base'],self.run_sha);self.assertEqual((st['seq'],st['counter'],len(st['done'])),(2,7,2))
        self.put([first,{**second,'bridge_counter_before':2}]);
        with self.assertRaisesRegex(ValueError,'ledger mismatch'):L.read_ledger(self.root,self.f,['base'],self.run_sha)
        self.put([first,{**second,'elapsed_seconds':9.0}]);
        with self.assertRaisesRegex(ValueError,'row hash mismatch'):L.read_ledger(self.root,self.f,['base'],self.run_sha)
    def test_duplicate_wrong_domain_or_after_gap_fail_closed(self):
        first=self.signed();self.put([first,first]);
        with self.assertRaises(ValueError):L.read_ledger(self.root,self.f,['base'],self.run_sha)
        self.put([first]);self.put([self.signed('r1',domain='retail',seq=1,previous=first['row_sha256'],before=1)],'retail')
        with self.assertRaisesRegex(ValueError,'non-prefix'):L.read_ledger(self.root,self.f,['base'],self.run_sha)
        self.put([],'retail');self.put([{**first,'domain':'retail'}]);
        with self.assertRaisesRegex(ValueError,'ledger mismatch'):L.read_ledger(self.root,self.f,['base'],self.run_sha)
    def test_truncated_jsonl_and_duplicate_keys(self):
        p=self.root/'base'/'airline.jsonl';p.parent.mkdir();p.write_bytes(b'{"task_id":"a1"}')
        with self.assertRaisesRegex(ValueError,'torn/partial'):L.read_ledger(self.root,self.f,['base'],self.run_sha)
        p.write_bytes(b'{"task_id":"a1","task_id":"a2"}\n')
        with self.assertRaisesRegex(ValueError,'corrupt JSONL'):L.read_ledger(self.root,self.f,['base'],self.run_sha)
    def test_outcome_terminal_semantics(self):
        for v in [outcome('a1'),outcome('a1',reward=0,kind='agent_protocol_failure'),outcome('a1',reward=None,kind='simulator_protocol_failure')]:L.validate_outcome(v,'a1',901)
        for bad in [outcome('a1',seed=9),outcome('a1',reward=None,kind='agent_protocol_failure'),outcome('a1',reward=0,kind='simulator_protocol_failure'),{**outcome('a1'),'reward':0}]:
            with self.assertRaises(ValueError):L.validate_outcome(bad,'a1',901)
        early=outcome('a1',reward=0);early['simulation']['termination_reason']='max_steps';early['simulation']['reward_info'].update(reward_basis=['DB'],info={'note':'Simulation terminated prematurely. Termination reason: max_steps'})
        L.validate_outcome(early,'a1',901)
    def test_lock_prevents_overlapping_coordinator(self):
        with L.run_lock(self.root):
            with self.assertRaisesRegex(ValueError,'another tau2 coordinator'):
                with L.run_lock(self.root):pass

class HarnessResumeTests(unittest.TestCase):
    def test_interrupted_phase_atomic_resume_skip_completed(self):
        f=tiny_frozen();calls=[];counter={};mode={'stop':True};clients=[]
        with tempfile.TemporaryDirectory() as tmp:
            root=pathlib.Path(tmp);out=root/'results';ns=types.SimpleNamespace(root=root,output_dir=out,resume=False,phases=['base','sft'],sft_adapter=root/'sft',rl_adapter=None,agent_gpus='0,1',user_gpus='2,3',budget_seconds=5,max_seq_len=32768,agent_max_new_tokens=512,user_max_new_tokens=256)
            sig={'version':L.VERSION,'manifest_sha256':'frozen','settings':f['settings'],'planned_phases':ns.phases,'adapters':{'sft':{'weights_sha256':'sft-hash'}},'agent_source':{'id':'agent'},'user_source':{'id':'user'},'agent_gpus':ns.agent_gpus,'user_gpus':ns.user_gpus}
            class Client:
                def __init__(self,args,role,deadline):self.role=role;self.proc=types.SimpleNamespace(poll=lambda:0);self.stats=collections.Counter();self.elapsed_seconds=0;clients.append((role,args.worker_session_suffix))
                def receive(self):return {'status':'ready','source':sig[self.role+'_source'],'devices':2,'device_map':{'mock':'0'}}
                def call(self,req):return {'status':'ok','phase':req['phase'],'adapter_sha256':None if req['phase']=='base' else 'sft-hash'}
                def close(self):pass
            def bridge(_clients,_api,state):counter['state']=state
            def tasks(domain,task_ids):return [types.SimpleNamespace(id=k) for k in task_ids]
            def run_task(**kw):
                task=kw['task'];current=counter['state'];calls.append((task.id,current['count'],kw['seed']))
                current['count']+=2
                if mode['stop'] and len(calls)==3:raise E.DeadlineExceeded('mock midtask')
                row=outcome(task.id,sim_id='sim-'+str(len(calls)))
                return types.SimpleNamespace(reward_info=types.SimpleNamespace(reward=1.0),model_dump=lambda **_:row['simulation'])
            api=(None,None,None,None,None,tasks,run_task,types.SimpleNamespace(ALL='all'))
            fake=types.ModuleType('tau2.data_model.simulation');fake.SimulationRun=types.SimpleNamespace(model_validate=lambda _:True)
            with patch.dict('sys.modules',{'tau2.data_model.simulation':fake}),patch.object(E,'sanity',return_value=(f,api)),patch.object(E,'build_run_signature',return_value=sig),patch.object(E,'Client',Client),patch.object(E,'bridge',bridge):
                self.assertEqual(E.run(ns),2)
                m=json.loads((out/'metrics.json').read_text());self.assertEqual(m['status'],'partial_deadline');self.assertEqual(m['committed_rows'],2);self.assertTrue(m['workers_exited'])
                st=L.read_ledger(out,f,ns.phases,L.digest(sig));self.assertEqual(st['counter'],4);self.assertEqual(st['seq'],2)
                ns.resume=True;mode['stop']=False;self.assertEqual(E.run(ns),0)
                self.assertEqual(calls[:4],[('a1',0,901),('a2',2,901),('r1',4,901),('r1',4,901)])
                m=json.loads((out/'metrics.json').read_text());self.assertEqual(m['committed_rows'],8);self.assertEqual(m['paired']['base_to_sft']['matched'],4);self.assertEqual(m['scores']['sft']['passed'],4)
                self.assertEqual(clients,[('agent',''),('user',''),('agent','-resume-001'),('user','-resume-001')])
                before=len(calls);self.assertEqual(E.run(ns),0);self.assertEqual(len(calls),before);self.assertEqual(len(clients),4)
                # Signature or worker-exit ambiguity must not schedule another task.
                m=json.loads((out/'metrics.json').read_text());m['workers_exited']=False;(out/'metrics.json').write_text(json.dumps(m))
                with self.assertRaisesRegex(ValueError,'worker exits'):E.run(ns)

    def test_legacy_only_complete_phase_aggregation(self):
        f=tiny_frozen()
        with tempfile.TemporaryDirectory() as tmp:
            root=pathlib.Path(tmp);manifest=root/'fixed40-manifest.json';manifest.write_text(json.dumps(f));mf=E.sha(manifest)
            agent={'id':'agent'};user={'id':'user'};ready={'agent_ready':{'status':'ready','source':agent,'devices':2},'user_ready':{'status':'ready','source':user,'devices':2}}
            for phase in ('base','sft','rl'):
                run=root/phase;rows_by={}
                for domain,plan in f['domains'].items():
                    rows=[outcome(x['task_id'],sim_id=phase+'-'+x['task_id']) for x in plan['selected']];rows_by[phase,domain]=rows
                    L.atomic_write(run/phase/(domain+'.jsonl'),b''.join(L.canonical(r)+b'\n' for r in rows))
                score=L.phase_summary(f,rows_by,phase,None if phase=='base' else phase+'-hash')
                (run/'metrics.json').write_text(json.dumps({'workers_exited':True,'manifest_sha256':mf,'settings':f['settings'],'planned_phases':[phase],'scores':{phase:score},**ready}))
            ns=types.SimpleNamespace(root=root,phase_source=[p+'='+str(root/p) for p in ('base','sft','rl')],output=root/'summary.json',
                model_dir=root/'model',user_model_dir=root/'user',sft_adapter=root/'sft-adapter',rl_adapter=root/'rl-adapter',user_decompress_quantized=True,allow_legacy_complete_phase=False)
            fake=types.ModuleType('tau2.data_model.simulation');fake.SimulationRun=types.SimpleNamespace(model_validate=lambda _:True)
            with patch.dict('sys.modules',{'tau2.data_model.simulation':fake}),patch.object(E,'sanity',return_value=(f,None)),patch.object(E,'verify_checkpoint_dir',side_effect=lambda path,**_:agent if path==ns.model_dir else user),patch.object(E,'verify_adapter',side_effect=lambda path,_:path.name.split('-')[0]+'-hash'):
                with self.assertRaisesRegex(ValueError,'unsigned legacy'):E.summarize(ns)
                ns.allow_legacy_complete_phase=True;self.assertEqual(E.summarize(ns),0)
                summary=json.loads(ns.output.read_text());self.assertEqual(summary['paired']['base_to_rl']['matched'],4);self.assertIn('legacy unsigned',summary['warning'])
                # No reuse of a legacy partial phase even when its old metrics
                # claim completion. New output path, leave original intact.
                ns.output=root/'bad.json';path=root/'rl'/'rl'/'airline.jsonl';path.write_bytes(path.read_bytes().splitlines(keepends=True)[0])
                with self.assertRaisesRegex(ValueError,'phase result is incomplete'):E.summarize(ns)

    def test_external_legacy_exit_observation_read_only_mixed_signed(self):
        f=tiny_frozen()
        with tempfile.TemporaryDirectory() as tmp:
            root=pathlib.Path(tmp);manifest=root/'fixed40-manifest.json';manifest.write_text(json.dumps(f));mf=E.sha(manifest)
            old=root/'legacy';new=root/'signed-rl';agent={'id':'agent'};user={'id':'user'}
            ready={'agent_ready':{'status':'ready','source':agent,'devices':2},'user_ready':{'status':'ready','source':user,'devices':2}}
            old_scores={};old_rows={}
            for phase in ('base','sft'):
                for domain,plan in f['domains'].items():
                    rows=[outcome(x['task_id'],sim_id=phase+'-'+x['task_id']) for x in plan['selected']];old_rows[phase,domain]=rows
                    L.atomic_write(old/phase/(domain+'.jsonl'),b''.join(L.canonical(r)+b'\n' for r in rows))
                old_scores[phase]=L.phase_summary(f,old_rows,phase,None if phase=='base' else 'sft-hash')
            old_metrics={'status':'running','manifest_sha256':mf,'settings':f['settings'],'planned_phases':['base','sft','rl'],'scores':old_scores,**ready}
            old_metric_path=old/'metrics.json';old_metric_path.write_text(json.dumps(old_metrics));original=old_metric_path.read_bytes()
            signature={'version':L.VERSION,'manifest_sha256':mf,'settings':f['settings'],'planned_phases':['rl'],'agent_source':agent,'user_source':user,'agent_gpus':'0,1','user_gpus':'2,3','adapters':{'rl':{'weights_sha256':'rl-hash'}}}
            new.mkdir();L.write_signature(new,signature);run_sha=L.digest(signature);prev=run_sha;seq=0;rl_rows={}
            for domain,plan in f['domains'].items():
                rows=[]
                for x in plan['selected']:
                    row=L.sign_row(outcome(x['task_id'],sim_id='rl-'+x['task_id']),run_sha=run_sha,phase='rl',domain=domain,seed=f['settings']['seed'],seq=seq,previous=prev,counter_before=seq,counter_after=seq+1)
                    rows.append(row);prev=row['row_sha256'];seq+=1
                rl_rows['rl',domain]=rows;L.atomic_write(new/'rl'/(domain+'.jsonl'),b''.join(L.canonical(r)+b'\n' for r in rows))
            (new/'metrics.json').write_text(json.dumps({'status':'completed','manifest_sha256':mf,'settings':f['settings'],'planned_phases':['rl'],'scores':{'rl':L.phase_summary(f,rl_rows,'rl','rl-hash')},'run_signature_sha256':run_sha,'workers_exited':True,'committed_rows':seq,'last_row_sha256':prev,**ready}))
            def make_observation():
                return {'version':L.LEGACY_OBSERVATION_VERSION,'observed_utc':'2026-12-04T20:00:00Z','output_dir':str(old),'timeout_pid':123,'timeout_pid_observed_absent':True,
                        'agent_gpus':[0,1],'user_gpus':[2,3],'observed_gpu_used_mib':{'0':0,'1':0,'2':0,'3':0},'metrics_sha256':E.sha(old_metric_path),
                        'phase_jsonl_sha256':{p:{d:E.sha(old/p/(d+'.jsonl')) for d in f['domains']} for p in ('base','sft')},'method':'mock independent PID absence and assigned GPU zero usage'}
            obs=root/'observation.json';obs.write_text(json.dumps(make_observation()))
            ns=types.SimpleNamespace(root=root,phase_source=['base='+str(old),'sft='+str(old),'rl='+str(new)],output=root/'summary.json',
                model_dir=root/'model',user_model_dir=root/'user',sft_adapter=root/'sft-adapter',rl_adapter=root/'rl-adapter',user_decompress_quantized=True,allow_legacy_complete_phase=True,legacy_exit_observation=None)
            fake=types.ModuleType('tau2.data_model.simulation');fake.SimulationRun=types.SimpleNamespace(model_validate=lambda _:True)
            with patch.dict('sys.modules',{'tau2.data_model.simulation':fake}),patch.object(E,'sanity',return_value=(f,None)),patch.object(E,'verify_checkpoint_dir',side_effect=lambda path,**_:agent if path==ns.model_dir else user),patch.object(E,'verify_adapter',side_effect=lambda path,_:path.name.split('-')[0]+'-hash'):
                with self.assertRaisesRegex(ValueError,'exit metadata'):E.summarize(ns)
                ns.legacy_exit_observation=obs;ns.allow_legacy_complete_phase=False
                with self.assertRaisesRegex(ValueError,'requires explicit'):E.summarize(ns)
                ns.allow_legacy_complete_phase=True;self.assertEqual(E.summarize(ns),0)
                result=json.loads(ns.output.read_text());self.assertTrue(result['legacy_external_exit_observation_used']);self.assertIn('not authenticated proof',result['warning'])
                self.assertEqual(result['paired']['base_to_rl']['matched'],4);self.assertEqual(result['phase_provenance']['base']['original_overall_status'],'running');self.assertFalse(result['phase_provenance']['base']['cleanup_attested_by_original_metrics']);self.assertEqual(result['phase_provenance']['rl']['provenance'],'signed_ledger')
                self.assertEqual(old_metric_path.read_bytes(),original);self.assertFalse((old/L.SIGNATURE_FILE).exists())
                with self.assertRaisesRegex(ValueError,'legacy unsigned'):L.load_signature(old)
                ns.output=root/'bad.json';bad=make_observation();bad['observed_gpu_used_mib']['3']=1;obs.write_text(json.dumps(bad))
                with self.assertRaisesRegex(ValueError,'zero MiB'):E.summarize(ns)
                obs.write_text(json.dumps(make_observation()));path=old/'sft'/'airline.jsonl';raw=path.read_bytes();path.write_bytes(raw+b'\n')
                with self.assertRaisesRegex(ValueError,'differ from external observation'):E.summarize(ns)
                path.write_bytes(raw);old_metric_path.write_text(json.dumps({**old_metrics,'workers_exited':False}));obs.write_text(json.dumps(make_observation()))
                with self.assertRaisesRegex(ValueError,'missing cleanup metadata'):E.summarize(ns)
                old_metric_path.write_bytes(original)

if __name__=='__main__':unittest.main()
