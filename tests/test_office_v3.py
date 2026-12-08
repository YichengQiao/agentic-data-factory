"""V3 office correctness, read-only execution, replay and old dispatch regression."""
from __future__ import annotations
from collections import Counter
from copy import deepcopy
import json
import unittest

from agentic_factory.dataset_v3 import generate_tasks_v3,FAMILIES,BRANCHES
from agentic_factory.environment_v3 import TaskEnvironmentV3
from agentic_factory.environment import TaskEnvironment,generate_tasks
from agentic_factory.environment_v2 import TaskEnvironmentV2,environment_for_task
from agentic_factory.dataset_v2 import generate_tasks_v2
from agentic_factory.reference_v3 import calendar_answer,budget_answer,choose_policy,schedule_answer
from agentic_factory.trajectory import reference_trajectory,verify
from agentic_factory.model_runner import run_task

class OfficeV3Tests(unittest.TestCase):
    def test_seeded_full_branch_coverage_and_readonly(self):
        ts=generate_tasks_v3(80,123456,'train')
        self.assertEqual(ts,generate_tasks_v3(80,123456,'train'))
        self.assertEqual(set(Counter((x['family'],x['provenance']['scenario_variant']) for x in ts)),{(f,b) for f in FAMILIES for b in BRANCHES[f]})
        for t in ts:
            env=environment_for_task(t);self.assertIsInstance(env,TaskEnvironmentV3)
            for step in t['reference_steps']:self.assertTrue(env.call(**step)['ok'])
            self.assertEqual(env.state,t['initial_state'])
            self.assertTrue(verify(t,reference_trajectory(t))['passed'])
            self.assertEqual(env.call('create_joint_draft',{})['error']['code'],'UNKNOWN_TOOL')
            self.assertEqual(env.call(t['reference_steps'][0]['name'],{})['error']['code'],'INVALID_ARGUMENTS')

    def test_reference_answer_not_echo_private_expected(self):
        for t in generate_tasks_v3(20,123,'train'):
            ref=reference_trajectory(t);bad=deepcopy(t);bad['expected']={'not':'the true answer'}
            self.assertEqual(reference_trajectory(bad),ref)
            self.assertFalse(verify(bad,ref)['passed'])
            self.assertFalse(verify(t,[ref[0],ref[-1]])['passed']) # no evidence
            forged=deepcopy(ref);forged[2]['content']='{"ok":true}'
            self.assertFalse(verify(t,forged)['passed'])

    def test_model_runner_replay_callback(self):
        for t in generate_tasks_v3(20,123,'dev'):
            ref=reference_trajectory(t);responses=iter([m for m in ref if m['role']=='assistant'])
            result=run_task(t,lambda history,tools:next(responses))
            self.assertTrue(result['passed'],result.get('errors'))

    def test_no_policy_cannot_read_extra_document(self):
        task=next(t for t in generate_tasks_v3(80,123,'train') if t['family']=='office_policy' and t['provenance']['scenario_variant']=='no_policy')
        self.assertEqual(task['max_tool_calls'],2)
        doc=next(iter(task['initial_state']['policy_documents']))
        t=deepcopy(task);# only expand reference/exposed list, not required calls or expected
        t['reference_steps'].append({'name':'get_mock_policy_document','arguments':{'document_id':doc}})
        from agentic_factory.environment_v3 import TOOLS
        if not any(x['function']['name']=='get_mock_policy_document' for x in t['tools']):t['tools'].append(TOOLS['get_mock_policy_document'])
        ref=reference_trajectory(task);env=environment_for_task(t)
        ref[-1:-1]=[{'role':'assistant','content':None,'tool_calls':[{'id':'extra','type':'function','function':{'name':'get_mock_policy_document','arguments':json.dumps({'document_id':doc})}}]},
                    {'role':'tool','tool_call_id':'extra','name':'get_mock_policy_document','content':json.dumps(env.call('get_mock_policy_document',{'document_id':doc}),ensure_ascii=False)}]
        self.assertFalse(verify(t,ref)['passed'])

    def test_independent_solvers_exact_edges(self):
        req={'request_id':'x','date':'2025-01-01','participant_ids':['P'],'room_id':'R','window_start':'09:10','window_end':'10:15','duration_minutes':30}
        people=[{'person_id':'P','date':req['date'],'busy':[{'start':'09:00','end':'09:45'}]}]
        room={'room_id':'R','date':req['date'],'capacity':1,'busy':[]}
        self.assertEqual(calendar_answer(req,people,room),{'request_id':'x','status':'available','start':'09:45','end':'10:15'})
        self.assertEqual(calendar_answer(req,people,{**room,'capacity':0})['status'],'room_too_small')
        case={'case_id':'x','allowed_categories':['C'],'budget_minor_units':5}
        items=[{'item_id':i,'category':'C','approval_status':'approved','unit':'U','minor_units':1} for i in ['b','a']]
        budget=budget_answer(case,items,[{'unit':'U','numerator':5,'denominator':2}])
        self.assertEqual(budget,{'case_id':'x','status':'over_budget','total_base_minor_units':6,'remaining_minor_units':-1,'included_item_ids':['a','b'],'excluded_item_ids':[]})
        policy={'topic':'T','department':'D','as_of':'2025-01-01'}
        docs=[{'document_id':i,'topic':'T','department':dep,'effective_from':'2025-01-01','effective_until':None,'approval_status':'approved'} for i,dep in [('z','ALL'),('b','D'),('a','D')]]
        self.assertEqual(choose_policy(policy,docs),'a')
        req={'project_id':'x','project_start_hour':0,'deadline_hour':4};tasks=[{'task_id':i,'not_before_hour':0,'duration_hours':2} for i in ('a','b')]
        edge=[{'predecessor':'a','successor':'b'}]
        self.assertEqual(schedule_answer(req,tasks,edge)['finish_hour'],4)
        self.assertEqual(schedule_answer(req,tasks,edge+[{ 'predecessor':'b','successor':'a'}])['status'],'blocked_cycle')
        self.assertEqual(schedule_answer(req,tasks,[{'predecessor':'c','successor':'a'}])['missing_ids'],['c'])

    def test_legacy_dispatch(self):
        # Existing generator semantics are unchanged.
        v2=generate_tasks_v2(8,4321,'train')
        for t in v2:self.assertIsInstance(environment_for_task(t),TaskEnvironmentV2);self.assertTrue(verify(t,reference_trajectory(t))['passed'])
        v1=generate_tasks(12,4321,'train')
        for t in v1:self.assertIs(type(environment_for_task(t)),TaskEnvironment);self.assertTrue(verify(t,reference_trajectory(t))['passed'])

if __name__=='__main__':unittest.main()
