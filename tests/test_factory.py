"""Integration tests for durable generation, resume and artifact integrity."""
import json
import tempfile
import unittest
from pathlib import Path
from agentic_factory.factory import audit, export, generate, read_jsonl


class FactoryTests(unittest.TestCase):
    def test_resume_exports_and_audits_split(self):
        counts={'train':12,'dev':12,'test':12}
        with tempfile.TemporaryDirectory() as path:
            root=Path(path)
            a=generate(root,counts,42,limit=5)
            self.assertEqual(a['status']['queued'],31)
            with self.assertRaises(ValueError):export(root)
            b=generate(root,counts,42)
            self.assertEqual(b['status'],{'passed':36})
            m=export(root);self.assertEqual(m['splits']['train']['verified'],12)
            self.assertTrue(audit(root)['passed'])
            train=list(read_jsonl(root/'exports/sft_train.jsonl'))
            self.assertTrue(all(set(r)=={'messages','tools','metadata'} for r in train))
            self.assertTrue(all(r['metadata']['split']=='train' for r in train))
            self.assertTrue(all(r['metadata']['source']=='synthetic_reference_policy' for r in train))
            with self.assertRaises(ValueError):generate(root,counts,43)
            # Idempotent without re-executing successful tasks.
            self.assertEqual(generate(root,counts,42)['status'],{'passed':36})
    def test_audit_detects_modified_export(self):
        with tempfile.TemporaryDirectory() as path:
            root=Path(path);generate(root,{'train':12,'dev':0,'test':0},42);export(root)
            f=root/'exports/sft_train.jsonl';lines=f.read_text().splitlines();rec=json.loads(lines[0]);rec['messages'][-1]['content']='{}';lines[0]=json.dumps(rec,ensure_ascii=False)
            f.write_text('\n'.join(lines)+'\n',encoding='utf-8')
            r=audit(root);self.assertFalse(r['passed']);self.assertTrue(any('changed' in x for x in r['issues']))
if __name__=='__main__':unittest.main()
