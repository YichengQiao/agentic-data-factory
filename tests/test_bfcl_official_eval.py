import json
from pathlib import Path
import tempfile
import unittest
from agentic_factory.bfcl_official import WHEEL,official_functions,native_tools,score_calls,release
from agentic_factory.native_function_calls import parse_native_function_calls
from scripts.evaluate_bfcl_v4_safe import load_frozen_plan,fixture_native_calls,score_prediction,results_summary

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"runs/20261204-public-bfcl-v4"
W=DATA/"vendor"/WHEEL
PLAN=DATA/"fixed-safe"

@unittest.skipUnless(W.is_file() and PLAN.is_dir(),"hash-pinned public data not present")
class PinnedBFCL(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest,cls.official,cls.rows,cls.answers,cls.reqs=load_frozen_plan(PLAN,W,verify_gold_fixtures=True)
    def test_all_original_gold_fixtures(self):
        self.assertEqual(len(self.rows),711)
        self.assertEqual(set(self.reqs[0]),{"id","category","messages","tools"})
        self.assertEqual(self.manifest["rows"],711)
    def run_score(self,rowidx,raw):
        return score_prediction(self.official,self.rows[rowidx],self.answers[rowidx],self.reqs[rowidx],raw,prompt_tokens=1,generated_tokens=1,length_limit=False)
    def test_no_call_not_correct(self):
        self.assertEqual(self.run_score(0,"The area is 25 square units.")["status"],"no_call")
    def test_known_correct_and_wrong_argument(self):
        row=self.rows[0]; raw=fixture_native_calls(row,self.answers[0]["ground_truth"])
        self.assertTrue(self.run_score(0,raw)["passed"])
        self.assertFalse(self.run_score(0,raw.replace("<parameter=base>\n10\n","<parameter=base>\n999\n"))["passed"])
    def test_unknown_tool_and_duplicate_parameter(self):
        raw=fixture_native_calls(self.rows[0],self.answers[0]["ground_truth"])
        self.assertEqual(self.run_score(0,raw.replace("calculate_triangle_area","different_tool"))["status"],"parse_error")
        self.assertEqual(self.run_score(0,raw.replace("</function>","<parameter=base>1</parameter></function>"))["status"],"parse_error")
    def test_parallel_order_independent(self):
        idx=next(i for i,r in enumerate(self.rows) if r["category"]=="parallel" and len(self.answers[i]["ground_truth"])>1)
        raw=fixture_native_calls(self.rows[idx],self.answers[idx]["ground_truth"])
        blocks=raw.split("</tool_call>")
        reversed_raw="\n".join(x.strip()+"</tool_call>" for x in reversed(blocks) if x.strip())
        self.assertTrue(self.run_score(idx,reversed_raw)["passed"])
    def test_not_an_overall_bfcl_score(self):
        raw=fixture_native_calls(self.rows[0],self.answers[0]["ground_truth"])
        s=results_summary([self.run_score(0,raw)],self.manifest)
        self.assertEqual(s["accuracy"],1);self.assertEqual(s["attempted"],1)
        self.assertEqual(s["planned"],711)
        self.assertIsNone(s["subset_macro_category_accuracy"])
    def test_wheel_hash_rejects_unverified(self):
        with tempfile.TemporaryDirectory() as d:
            w=Path(d)/"not-official.whl";w.write_bytes(b"not the pinned release")
            with self.assertRaises(ValueError):release(w)
if __name__=="__main__":unittest.main()
