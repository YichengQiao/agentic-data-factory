import json
from copy import deepcopy
from pathlib import Path
import unittest
from collections import Counter

from agentic_factory.trajectory import verify
from scripts.repack_v3_parallel_references import ELIGIBLE, pack_row, repack_rows
from scripts.qwen_native_sft import read_bound_jsonl


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'runs/20261204-office-v3-sft-candidates'


class ParallelRepackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not DATA.exists():
            raise unittest.SkipTest('staged V3 corpus is not present')
        cls.tasks, cls.manifest, _ = read_bound_jsonl(DATA/'rl_private_train.jsonl', DATA/'manifest.json')
        cls.rows, _, _ = read_bound_jsonl(DATA/'sft_train.jsonl', DATA/'manifest.json')
        cls.by = {x['id']:x for x in cls.tasks}

    def row_for(self, family):
        return next(r for r in self.rows if r['metadata']['family']==family)

    def test_exact_same_call_ids_obs_final_and_replay(self):
        for family in ELIGIBLE:
            row=self.row_for(family);task=self.by[row['metadata']['id']];packed=pack_row(row,task)
            self.assertEqual(row['metadata']['id'],packed['metadata']['id'])
            self.assertEqual(row['messages'][0],packed['messages'][0]); self.assertEqual(row['messages'][-1],packed['messages'][-1])
            self.assertEqual([c for m in row['messages'] for c in m.get('tool_calls',[])],
                             [c for m in packed['messages'] for c in m.get('tool_calls',[])])
            self.assertEqual([m for m in row['messages'] if m['role']=='tool'],[m for m in packed['messages'] if m['role']=='tool'])
            self.assertEqual(verify(task,packed['messages'])['reward'],1.)
            self.assertEqual(sum(m['role']=='assistant' for m in packed['messages']), 2+len(packed['metadata']['parallel_repack']['parallel_call_widths']))
            self.assertGreater(len(packed['messages'][3]['tool_calls']),1)

    def test_five_reads_split_into_two_multi_call_turns(self):
        row=next(r for r in self.rows if r['metadata']['family']=='office_calendar' and sum(len(m.get('tool_calls',[])) for m in r['messages'])==6)
        task=self.by[row['metadata']['id']]; packed=pack_row(row,task)
        self.assertEqual(packed['metadata']['parallel_repack']['parallel_call_widths'],[3,2])
        self.assertEqual([len(m.get('tool_calls',[])) for m in packed['messages'] if m['role']=='assistant'],[1,3,2,0])

    def test_dependency_policy_not_repacked(self):
        row=self.row_for('office_policy');task=self.by[row['metadata']['id']]
        with self.assertRaises(ValueError):pack_row(row,task)

    def test_refuses_heldout_and_teacher(self):
        row=self.row_for('office_budget');task=self.by[row['metadata']['id']]
        heldout=deepcopy(task);heldout['split']='test'
        with self.assertRaises(ValueError):pack_row(row,heldout)
        # A metadata mutation is a negative unit-test fixture, never data.
        teacher=deepcopy(row);teacher['metadata']['source']='local_open_weight_model'
        with self.assertRaises(ValueError):pack_row(teacher,task)

    def test_refuses_tampered_observation_or_arg(self):
        row=self.row_for('office_calendar');task=self.by[row['metadata']['id']]
        wrong=deepcopy(row);obs=json.loads(wrong['messages'][2]['content']);obs['date']='2999-01-01';wrong['messages'][2]['content']=json.dumps(obs)
        with self.assertRaises(ValueError):pack_row(wrong,task)
        wrong=deepcopy(row);fn=wrong['messages'][3]['tool_calls'][0]['function'];args=json.loads(fn['arguments']);args['person_id']='WRONG';fn['arguments']=json.dumps(args)
        with self.assertRaises(ValueError):pack_row(wrong,task)

    def test_single_identity_and_balanced_half_replacement(self):
        # Use all V3 rows for an exact balance, unchanged identity, and actual
        # callback/replay audit of every repacked row.
        rows,stats=repack_rows(self.tasks,self.rows,self.manifest,fraction=.5,seed=2026120412)
        self.assertEqual([x['metadata']['id'] for x in rows],[x['metadata']['id'] for x in self.rows])
        self.assertEqual(stats['repacked_rows'],900)
        self.assertEqual(stats['repacked_per_family'],{f:300 for f in ELIGIBLE})
        self.assertEqual(stats['parallel_callback_passed'],900)
        self.assertEqual(sum(stats['parallel_call_widths'].values()),1007)
        self.assertEqual(stats['parallel_call_widths'],{2:707,3:200,4:100})
        unchanged=[a==b for a,b in zip(rows,self.rows)]
        self.assertEqual(sum(unchanged),1500)

if __name__=='__main__':unittest.main()
