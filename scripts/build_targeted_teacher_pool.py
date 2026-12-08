#!/usr/bin/env python3
"""Fresh train-only numerical hard-task pool with an explicit calculator budget.
This is a new synthetic task variant, not re-labeling or modifying held-out tasks.
"""
import argparse,json,sys
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from agentic_factory.dataset_v2 import generate_tasks_v2
from agentic_factory.trajectory import reference_trajectory,verify
from agentic_factory.factory import write_jsonl,atomic_text
FAMILIES=('area_efficiency','energy_invoice','purchase_plan','stock_transfer')
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--per-family',type=int,default=64);p.add_argument('--seed',type=int,default=2026120320);a=p.parse_args();assert 1<=a.per_family<=1000
 tasks=[t for t in generate_tasks_v2(a.per_family*8,a.seed,'train') if t['family'] in FAMILIES]
 assert all(v==a.per_family for v in Counter(t['family'] for t in tasks).values())
 for t in tasks:
  t['max_tool_calls']=min(20,t['max_tool_calls']+4)
  t['prompt']+=f" 为减少数值错误，涉及多项汇总、乘除、成本或库存分配计算时优先调用 calculate；已经获得的数据不要反复查询，除非前次工具明确失败。独立的只读查询可并行，依赖结果的调用必须按顺序。允许最多 {t['max_tool_calls']} 次工具调用，仍须遵守上述最终 JSON 要求。"
  t['provenance']['variant']='calculator_budget_prompt_v1';assert verify(t,reference_trajectory(t))['passed'],t['id']
 f=write_jsonl(a.output_dir/'rl_private_train.jsonl',tasks);manifest={'file':f,'seed':a.seed,'families':dict(Counter(t['family']for t in tasks)),'reference_replay_passed':len(tasks),'note':'Fresh synthetic training-only numerical tasks, extra optional calculator calls; not evaluation and not model distillation until teacher runs.'};atomic_text(a.output_dir/'manifest.json',json.dumps(manifest,ensure_ascii=False,indent=2)+'\n');print(manifest)
if __name__=='__main__':main()
