import json
from pathlib import Path
import unittest
from scripts.review_public_static_candidates import numeric_expression,check_calculator_observations
from scripts.import_public_tool_calls_mini import prompt_hashes
from agentic_factory.profile import to_trl

class StaticReviewTests(unittest.TestCase):
    def test_numeric_observation_parser(self):
        self.assertEqual(numeric_expression("sqrt(256)/4"),4)
        self.assertAlmostEqual(numeric_expression("(25*12.99)*0.9*1.075"),314.195625)
        with self.assertRaises(ValueError):numeric_expression("unknown(1)")
        with self.assertRaises(ValueError):numeric_expression("2**101")
    def test_incompatible_expression_rejected(self):
        with self.assertRaises(ValueError):numeric_expression("x+1")
        with self.assertRaises(ValueError):numeric_expression("[1,2]")
    def test_prompt_hashes_user_only(self):
        messages=[{"role":"user","content":"  Hello   WORLD  "},{"role":"assistant","content":"not user input"}]
        changed=[messages[0],{"role":"assistant","content":"changed assistant"}]
        self.assertEqual(prompt_hashes(messages),prompt_hashes(changed))
        self.assertEqual(len(prompt_hashes(messages)),2)
    def test_reviewed_actual_corpus(self):
        p=Path(__file__).resolve().parents[1]/"runs/20261204-public-training-import/reviewed-static-v2"
        if not (p/"manifest.json").exists():self.skipTest("public reviewed data not downloaded")
        manifest=json.loads((p/"manifest.json").read_text())
        rows=[json.loads(l) for l in (p/"sft_public_static_train.jsonl").read_text().splitlines()]
        self.assertEqual(len(rows),manifest["accepted"])
        hashes=set();n=0
        for row in rows:
            m=row["metadata"]
            self.assertIs(m["replay_verified"],False);self.assertIs(m["verified"],False)
            self.assertEqual(m["split"],"train")
            self.assertIs(m["structural_valid"],True)
            self.assertTrue(to_trl(row))
            fh=prompt_hashes(row["messages"]);self.assertFalse(fh&hashes);hashes.update(fh)
            n+=check_calculator_observations(row)
        self.assertEqual(n,manifest["arithmetical_tool_observations_checked"])

if __name__=="__main__":unittest.main()
