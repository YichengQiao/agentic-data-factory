#!/usr/bin/env python3
"""Build a fresh train-only verifiable RL pool, disjoint from existing datasets."""
import argparse,json,sys
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from agentic_factory.environment import generate_tasks,VERSION
from agentic_factory.trajectory import reference_trajectory,verify,VERIFIER_VERSION
from agentic_factory.factory import check_splits,read_jsonl,write_jsonl,atomic_text

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--existing',type=Path,nargs='*',default=[]);p.add_argument('--count',type=int,default=3000);p.add_argument('--seed',type=int,default=2026120297);args=p.parse_args()
 tasks=generate_tasks(args.count,args.seed,'train');existing=[r for f in args.existing for r in read_jsonl(f)];check_splits(existing+tasks)
 for t in tasks:
  result=verify(t,reference_trajectory(t))
  if not result['passed']:raise RuntimeError(f"reference replay failed {t['id']}: {result['errors']}")
 file=write_jsonl(args.output_dir/'rl_private_train.jsonl',tasks)
 manifest={'rows':len(tasks),'verified_reference':len(tasks),'split':'train','seed':args.seed,'source':VERSION,'verifier':VERIFIER_VERSION,'families':dict(Counter(t['family'] for t in tasks)),'file':file,'note':'Pool is distinct from SFT reference corpus; keep expected and simulator state outside model input.'}
 atomic_text(args.output_dir/'manifest.json',json.dumps(manifest,ensure_ascii=False,indent=2)+'\n');print(json.dumps(manifest,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
