"""CPU-only staging and split-isolation tests, no GPU or network."""
from __future__ import annotations
from collections import Counter
from pathlib import Path
import json
import tempfile
import unittest

from agentic_factory.dataset_v2 import FAMILIES
from scripts.build_scaled_v2_rl_pool import BRANCHES, branch_quotas, historical_index, stratified_tasks
from scripts.build_v2_rl_pool import Index, validate_new


class ScaledPoolTests(unittest.TestCase):
    def test_quotas_balance_both_levels(self):
        q=branch_quotas(6400)
        self.assertEqual(len(q),25)
        self.assertEqual(sum(q.values()),6400)
        for f in FAMILIES:
            counts=[q[f,b] for b in BRANCHES[f]]
            self.assertEqual(sum(counts),800)
            self.assertLessEqual(max(counts)-min(counts),1)
        for invalid in (0,100,8):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                branch_quotas(invalid)

    def test_deterministic_exact_branch_balance_replay(self):
        first,selection=stratified_tasks(80,2026120401,5000)
        second,selection2=stratified_tasks(80,2026120401,5000)
        self.assertEqual(first,second)
        self.assertEqual(selection,selection2)
        counts=Counter((x['family'],x['provenance']['scenario_variant']) for x in first)
        self.assertEqual(counts,branch_quotas(80))
        self.assertEqual(validate_new(first,Index(),2026120401)['reference_replay_passed'],80)

    def test_candidate_failure_not_silent(self):
        with self.assertRaisesRegex(ValueError,'candidate limit'):
            stratified_tasks(80,2026120401,8)

    def test_frozen_prior_scope_does_not_read_public_answers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);prior=root/'20261203-old';prior.mkdir()
            (prior/'manifest.json').write_text(json.dumps({'seed':123,'source':'synthetic'}))
            (prior/'rows.jsonl').write_text(json.dumps({'id':'old','prompt':'old train'})+'\n')
            public=root/'20261204-public';public.mkdir()
            # Deliberately invalid public JSONL: must never be opened by training staging.
            (public/'test.jsonl').write_text('INVALID')
            idx=historical_index(root,['20261203-old'])
            self.assertEqual(len(idx.files),2)
            self.assertIn(123,idx.values['scenario_seed'])
            self.assertIn('old',idx.values['id'])
            with self.assertRaisesRegex(ValueError,'outside frozen local scope'):
                historical_index(root,['20261204-public'])

if __name__=='__main__':
    unittest.main()
