import json, pathlib, tempfile, time, unittest
from types import SimpleNamespace
from scripts.evaluate_tau2_local import safe_calculator_expression, Client
from scripts.prepare_tau2_eval import select

class TauLocalTest(unittest.TestCase):
    def test_arithmetic_guard(self):
        for v in ('2+3*4','(45.5 - 2) / -3','1.0+(3)'):
            self.assertTrue(safe_calculator_expression(v))
        for v in ('2**100','1//2','NaN','()', '1+','1;1','', '1'*256, None, '1+'*200+'2'):
            with self.subTest(v=v): self.assertFalse(safe_calculator_expression(v))
    def test_child_pipe_protocol_and_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=pathlib.Path(tmp); shim=p/'shim.py'
            shim.write_text("#!/usr/bin/python3\nimport json,sys\nprint('{\"status\":\"ready\"}',flush=True)\nfor line in sys.stdin:\n r=json.loads(line)\n print(json.dumps({'status':'closed' if r['op']=='close' else 'ok','usage':{'prompt_tokens':2,'completion_tokens':1}}),flush=True)\n if r['op']=='close': break\n")
            shim.chmod(0o700)
            a=SimpleNamespace(output_dir=p,model_dir=p,user_model_dir=p,agent_gpus='0',user_gpus='1',worker_python=shim,max_seq_len=128,agent_max_new_tokens=16,user_max_new_tokens=8,max_memory_gib=32,budget_seconds=5,sft_adapter=None,rl_adapter=None,user_decompress_quantized=False)
            c=Client(a,'agent',time.monotonic()+5)
            try:
                self.assertEqual(c.receive()['status'],'ready')
                self.assertEqual(c.call({'op':'generate','messages':[],'tools':[]})['status'],'ok')
                self.assertEqual(c.stats['prompt_tokens'],2)
            finally:c.close()
            self.assertEqual(c.proc.returncode,0)
    def test_fixed_manifest(self):
        root=pathlib.Path(__file__).resolve().parents[1]/'runs/20261204-public-tau'
        p=root/'fixed40-manifest.json'
        if not p.exists():self.skipTest('official data snapshot not present')
        manifest=select(root); self.assertEqual(manifest,json.loads(p.read_text()))
        self.assertEqual(manifest['rows'],40)
        for domain,plan in manifest['domains'].items():
            self.assertEqual(len({r['task_id'] for r in plan['selected']}),20)

if __name__=='__main__': unittest.main()
