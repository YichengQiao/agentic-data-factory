import unittest
from agentic_factory.action_notes import summarize
from agentic_factory.environment import generate_tasks
from agentic_factory.trajectory import reference_trajectory

class ActionNotesTests(unittest.TestCase):
    def test_all_families_preserve_only_public_trace(self):
        for task in generate_tasks(24,123,'train'):
            messages=reference_trajectory(task)
            row={'messages':messages,'tools':task['tools'],'metadata':{'id':task['id'],'source':'synthetic_reference_policy'}}
            out=summarize(row)
            self.assertEqual(out['user_request'],task['prompt'])
            self.assertEqual(out['final_visible_answer'],messages[-1]['content'])
            self.assertEqual(len(out['actions']),sum(len(m.get('tool_calls',[])) for m in messages if m['role']=='assistant'))
            self.assertTrue(all(set(a)=={'tool','arguments','public_action_summary','observed_result'} for a in out['actions']))
            self.assertNotIn('expected',out);self.assertNotIn('initial_state',out); self.assertIn('Not private CoT',out['note'])
    def test_transient_retry_has_public_evidence(self):
        task=next(t for t in generate_tasks(12,42,'train') if t['family']=='error_recovery')
        out=summarize({'messages':reference_trajectory(task),'metadata':{'id':task['id']}})
        self.assertTrue(any('前次同参数调用返回错误' in a['public_action_summary'] for a in out['actions']))
if __name__=='__main__':unittest.main()
