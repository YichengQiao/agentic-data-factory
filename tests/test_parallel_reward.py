"""CPU-only tests of proven local V3 independent-read reward.

All traces are scripted synthetic callback fixtures, never model outputs.
"""
from __future__ import annotations
from copy import deepcopy
import unittest

from agentic_factory.dataset_v3 import generate_tasks_v3
from agentic_factory.dataset_v2 import generate_tasks_v2
from agentic_factory.model_runner import run_task
from agentic_factory.trajectory import reference_trajectory
from agentic_factory.parallel_reward import parallel_training_reward, validate_parallel_weight
from agentic_factory.grpo_native import BehaviorEpisode
from agentic_factory.grpo import group_advantages
from scripts.repack_v3_parallel_references import pack_row
from scripts.qwen_native_grpo import parse_args


def run_trace(task, messages):
    replies=iter([deepcopy(x) for x in messages if x['role']=='assistant'])
    return run_task(task,lambda *_:next(replies),max_turns=16,max_tool_calls=24)


def pack(task, widths):
    """Construct different synthetic batching patterns from genuine reference calls."""
    serial=reference_trajectory(task); calls=[m['tool_calls'][0] for m in serial[1:-1:2]]
    assert sum(widths)==len(calls)
    replies=[deepcopy(serial[0])];offset=0
    for width in widths:
        replies.append({'role':'assistant','content':'','tool_calls':deepcopy(calls[offset:offset+width])});offset+=width
    replies.append(deepcopy(serial[-1]));return replies


def row(task):
    return {'messages':reference_trajectory(task),'tools':deepcopy(task['tools']),
            'metadata':{**{k:task[k] for k in ('id','family','group_id','split')},'source':'synthetic_reference_policy','verified':True}}


def calc_message(call_id='calculation-01'):
    return {'role':'assistant','content':'','tool_calls':[{'id':call_id,'type':'function','function':{'name':'calculate','arguments':'{"expression":"1+1"}'}}]}


class ParallelRewardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks=generate_tasks_v3(120,9003,'train')
        cls.calendar=next(x for x in cls.tasks if x['family']=='office_calendar' and len(x['reference_steps'])==5)
        cls.calendar5=next(x for x in cls.tasks if x['family']=='office_calendar' and len(x['reference_steps'])==6)
        cls.budget=next(x for x in cls.tasks if x['family']=='office_budget')
        cls.dependency=next(x for x in cls.tasks if x['family']=='office_dependency')

    def test_default_unchanged_and_valid_serial_correct(self):
        for task in (self.calendar,self.budget,self.dependency):
            result=run_trace(task,reference_trajectory(task));old=deepcopy(result)
            self.assertTrue(result['passed']);self.assertEqual(result['reward'],1.)
            off=parallel_training_reward(task,result)
            self.assertFalse(off['applied']);self.assertEqual(off['shaped_training_reward'],1.)
            shaped=parallel_training_reward(task,result,.05)
            self.assertEqual(shaped['raw_task_reward'],1.)
            self.assertAlmostEqual(shaped['shaped_training_reward'],.95)
            self.assertEqual(shaped['efficiency_component'],0.)
            self.assertEqual(shaped['reason'],'valid_serial_reads')
            self.assertEqual(result,old)

    def test_real_safe_independent_parallel_and_width_cap(self):
        for task in (self.calendar,self.calendar5,self.budget,self.dependency):
            packed=pack_row(row(task),task)
            result=run_trace(task,packed['messages']);self.assertTrue(result['passed'])
            score=parallel_training_reward(task,result,.05)
            self.assertTrue(score['applied']);self.assertEqual(score['reason'],'proven_independent_read_efficiency')
            self.assertEqual(score['efficiency'],1.);self.assertEqual(score['shaped_training_reward'],1.)
            self.assertTrue(all(w<=4 for w in score['independent_read_widths']))
        score=parallel_training_reward(self.calendar5,run_trace(self.calendar5,pack(self.calendar5,[1,5])),.05)
        self.assertEqual(score['raw_task_reward'],1.)
        self.assertEqual(score['efficiency_component'],0.)  # outside reviewed bounded width
        self.assertAlmostEqual(score['shaped_training_reward'],.95)

    def test_partial_parallel_improvement_monotonic(self):
        result=run_trace(self.calendar,pack(self.calendar,[1,2,1,1]));self.assertTrue(result['passed'])
        score=parallel_training_reward(self.calendar,result,.05)
        self.assertAlmostEqual(score['efficiency'],1/3)
        self.assertAlmostEqual(score['shaped_training_reward'],.95+.05/3)

    def test_illegal_merge_or_duplicate_no_bonus_even_if_raw_passes(self):
        # The existing evidence verifier allows unordered V3 evidence, so a
        # guessed prerequisite bundled with its dependent reads can pass raw
        # task correctness. The efficiency proof must refuse that shortcut.
        result=run_trace(self.calendar,pack(self.calendar,[2,3]));self.assertTrue(result['passed'])
        score=parallel_training_reward(self.calendar,result,.05)
        self.assertEqual(score['reason'],'first_prerequisite_not_separate');self.assertEqual(score['efficiency_component'],0.)
        packed=pack_row(row(self.calendar),self.calendar)['messages'];extra=deepcopy(packed[3]['tool_calls'][0]);extra['id']='duplicate-read-unique-call-id'
        packed.insert(-1,{'role':'assistant','content':'','tool_calls':[extra]})
        result=run_trace(self.calendar,packed);self.assertTrue(result['passed'])
        score=parallel_training_reward(self.calendar,result,.05)
        self.assertEqual(score['reason'],'extra_duplicate_or_unproven_read');self.assertAlmostEqual(score['shaped_training_reward'],.95)

    def test_nonpass_and_fabricated_pass_not_bonus(self):
        packed=pack_row(row(self.budget),self.budget)['messages']
        # Losing a necessary read cannot receive a parallel bonus from a
        # correct-looking final answer.
        incomplete=deepcopy(packed);incomplete[3]['tool_calls'].pop()
        result=run_trace(self.budget,incomplete);self.assertFalse(result['passed'])
        score=parallel_training_reward(self.budget,result,.05)
        self.assertEqual(score['efficiency_component'],0.);self.assertAlmostEqual(score['shaped_training_reward'],.95*result['reward'])
        forged=run_trace(self.budget,packed);forged['messages'][2]['content']='{"ok":true,"case_id":"forged"}'
        score=parallel_training_reward(self.budget,forged,.05)
        self.assertEqual(score['reason'],'bonus_fresh_replay_failed');self.assertEqual(score['efficiency_component'],0.)

    def test_calculator_allowed_after_complete_reads_but_not_early_or_repeated(self):
        packed=pack_row(row(self.budget),self.budget)['messages'];packed.insert(-1,calc_message())
        result=run_trace(self.budget,packed);self.assertTrue(result['passed'])
        self.assertEqual(parallel_training_reward(self.budget,result,.05)['shaped_training_reward'],1.)
        packed.insert(-1,calc_message('calculation-02'));result=run_trace(self.budget,packed);self.assertTrue(result['passed'])
        score=parallel_training_reward(self.budget,result,.05);self.assertEqual(score['reason'],'early_or_duplicate_calculation');self.assertEqual(score['efficiency_component'],0.)
        packed=pack_row(row(self.budget),self.budget)['messages'];packed.insert(3,calc_message('calculation-03'))
        result=run_trace(self.budget,packed);self.assertTrue(result['passed'])
        score=parallel_training_reward(self.budget,result,.05);self.assertEqual(score['reason'],'early_or_duplicate_calculation')

    def test_non_v3_and_heldout_unaffected(self):
        heldout=next(t for t in generate_tasks_v3(4,9004,'test') if t['family']=='office_budget')
        for task in (heldout,generate_tasks_v2(8,9005,'train')[0],next(t for t in self.tasks if t['family']=='office_policy')):
            result=run_trace(task,reference_trajectory(task));score=parallel_training_reward(task,result,.05)
            self.assertFalse(score['applied']);self.assertEqual(score['shaped_training_reward'],result['reward'])
        altered=deepcopy(self.budget);altered['tools'][0]['function']['description']='not exact local schema'
        result=run_trace(self.budget,reference_trajectory(self.budget));score=parallel_training_reward(altered,result,.05)
        self.assertFalse(score['applied'])

    def test_behavior_episode_separates_raw_and_advantages(self):
        serial=run_trace(self.budget,reference_trajectory(self.budget));parallel=run_trace(self.budget,pack_row(row(self.budget),self.budget)['messages'])
        a=BehaviorEpisode(serial,(),training_reward=parallel_training_reward(self.budget,serial,.05)['shaped_training_reward'])
        b=BehaviorEpisode(parallel,(),training_reward=parallel_training_reward(self.budget,parallel,.05)['shaped_training_reward'])
        self.assertEqual([a.raw_task_reward,b.raw_task_reward],[1.,1.])
        self.assertEqual(group_advantages([a.raw_task_reward,b.raw_task_reward]),[0.,0.])
        self.assertTrue(any(group_advantages([a.reward,b.reward])))
        self.assertEqual(BehaviorEpisode(serial,()).reward,1.)

    def test_weight_validation_and_cli_default(self):
        for w in (-.001,.1001, float('nan'),float('inf'),True):
            with self.assertRaises(ValueError):validate_parallel_weight(w)
        args=['--model-dir','model','--adapter-dir','adapter','--output-dir','out','--rl-jsonl','data','--audit-only']
        self.assertEqual(parse_args(args).parallel_reward_weight,0.)
        self.assertEqual(parse_args(args+['--parallel-reward-weight','.05']).parallel_reward_weight,.05)

if __name__=='__main__': unittest.main()
