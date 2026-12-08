import time
import unittest
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import patch
import importlib.util
from agentic_factory.dataset_v2 import generate_tasks_v2
from agentic_factory.trajectory import reference_trajectory,TrajectoryError
from agentic_factory.grpo import SampledTurn
from agentic_factory.grpo_native import BehaviorTurn
from agentic_factory.grpo_batch import BatchAnswer,run_group_batches

class GroupBatchTest(unittest.TestCase):
    def setUp(self):
        self.task=generate_tasks_v2(8,2026120409,'train')[0]
        self.reference=[m for m in reference_trajectory(self.task) if m['role']=='assistant']
        self.turn=BehaviorTurn(SampledTurn((1,2),(3,)),(-.1,))
    def run_fixture(self,backend,**kw):
        return run_group_batches(self.task,group_size=4,batch_size=kw.pop('batch_size',4),backend=backend,
            max_turns=12,max_tool_calls=24,deadline=kw.pop('deadline',time.monotonic()+10),**kw)
    def test_mock_independent_rounds(self):
        positions=defaultdict(int);batches=[]
        def backend(reqs):
            batches.append([r.index for r in reqs]);out=[]
            for r in reqs:
                self.assertEqual(r.messages[0]['content'],self.task['prompt']);self.assertNotIn('initial_state',r.messages[0]);self.assertEqual(len(r.messages),1+sum(1+len(m.get('tool_calls',[])) for m in self.reference[:positions[r.index]]))
                m=self.reference[positions[r.index]];positions[r.index]+=1;out.append(BatchAnswer(self.turn,m))
            return out
        episodes,info=self.run_fixture(backend)
        self.assertTrue(all(e.result['passed'] for e in episodes));self.assertEqual([e.token_count for e in episodes],[len(self.reference)]*4)
        self.assertEqual(batches,[[0,1,2,3]]*len(self.reference));self.assertEqual(info['max_request_width'],4)
    def test_malformed_one_preserves_token_and_remaining_episodes(self):
        positions=defaultdict(int)
        def backend(reqs):
            out=[]
            for r in reqs:
                if r.index==0:out.append(BatchAnswer(self.turn,error=TrajectoryError('malformed response')));continue
                out.append(BatchAnswer(self.turn,self.reference[positions[r.index]]));positions[r.index]+=1
            return out
        eps,info=self.run_fixture(backend,batch_size=2)
        self.assertEqual(eps[0].result['status'],'error');self.assertEqual(eps[0].token_count,1)
        self.assertTrue(all(e.result['passed'] for e in eps[1:]));self.assertLessEqual(info['max_request_width'],2)
    def test_infrastructure_cardinality_is_not_fake_reward(self):
        eps,_=self.run_fixture(lambda reqs:[])
        self.assertTrue(all(e.result['status']=='error' and e.token_count==0 for e in eps))
    def test_deadline_does_not_call_backend(self):
        eps,info=self.run_fixture(lambda reqs:self.fail('deadline called backend'),deadline=time.monotonic()-1)
        self.assertTrue(all(e.result['status']=='limit' and not e.turns for e in eps));self.assertEqual(info['batch_calls'],0)
    def test_cancellation_between_chunks_releases_all_workers(self):
        stopped=False
        def backend(reqs):
            nonlocal stopped
            stopped=True
            return [BatchAnswer(self.turn,self.reference[0]) for _ in reqs]
        eps,info=self.run_fixture(backend,batch_size=2,cancelled=lambda:stopped)
        self.assertEqual(len(eps),4);self.assertEqual(info['batch_calls'],1)
        self.assertTrue(any(e.token_count==0 for e in eps));self.assertTrue(any(not e.result['passed'] for e in eps))
    def test_refuses_test_split(self):
        self.task={**self.task,'split':'test'}
        with self.assertRaises(ValueError):self.run_fixture(lambda reqs:[])

@unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('transformers'),'optional torch/transformers environment')
class BehaviorScoresBatchTest(unittest.TestCase):
    def test_eos_trims_finished_rows_and_preserves_actual_scores(self):
        import torch
        from transformers import GenerationConfig
        from scripts.qwen_native_grpo import EqualLengthBehaviorBatch
        from agentic_factory.grpo_batch import BatchRequest
        import math
        class Tokenizer:
            pad_token_id=7;eos_token_id=7
            def __call__(self,text,**kw):return {'input_ids':[1,2]}
            def decode(self,ids,**kw):return str(ids)
        class Model:
            generation_config=GenerationConfig(bos_token_id=0)
            def get_input_embeddings(self):return SimpleNamespace(weight=torch.zeros(1))
            def generate(self,input_ids,attention_mask,**kw):
                assert torch.equal(attention_mask,torch.ones_like(input_ids))
                assert input_ids.tolist()==[[1,2],[1,2]]
                return SimpleNamespace(sequences=torch.tensor([[1,2,3,7,7],[1,2,4,5,7]]),
                    scores=[torch.zeros(2,8),torch.arange(8).repeat(2,1).float(),torch.ones(2,8)])
        m=Model();original=m.generation_config
        b=EqualLengthBehaviorBatch.__new__(EqualLengthBehaviorBatch)
        b.model=m;b.tokenizer=Tokenizer();b.torch=torch;b.args=SimpleNamespace(max_new_tokens=4,max_seq_len=16,rollout_no_cache=False)
        b.deadline=time.monotonic()+10;b.cancelled=lambda:False;b.eos=[7];b.widths=[];b.generated_tokens=0;b.seconds=0
        with patch('scripts.qwen_native_grpo.render',return_value='task'), patch('scripts.qwen_native_grpo.parse_qwen_response',side_effect=lambda text,tools:{'role':'assistant','content':text}):
            a=b([BatchRequest(0,[],[]),BatchRequest(1,[],[])])
        self.assertTrue(all(x.error is None for x in a));self.assertEqual(b.generated_tokens,5);self.assertEqual(b.widths,[2])
        self.assertEqual(a[0].turn.sample.generated_ids,(3,7));self.assertEqual(a[1].turn.sample.generated_ids,(4,5,7))
        self.assertAlmostEqual(a[0].turn.old_logprobs[0],-math.log(8),places=6)
        self.assertAlmostEqual(a[1].turn.old_logprobs[1],float(torch.log_softmax(torch.arange(8).float(),dim=0)[5]),places=6)
        self.assertIs(m.generation_config,original)

if __name__=='__main__': unittest.main()
