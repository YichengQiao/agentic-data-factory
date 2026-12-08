"""Derive short public action summaries from already-exported SFT messages.
These are synthetic, auditable explanations, not private chain of thought.
They are a sidecar for inspection/annotation, not extra independent SFT rows.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
from .factory import read_jsonl,write_jsonl,atomic_text

NOTES={
 'resolve_device':'将设备引用解析为候选标识，避免猜测设备编号。',
 'list_devices':'先获取指定区域的设备清单，后续只针对返回的设备查询。',
 'get_energy':'读取指定设备和日期范围的实际模拟能耗，数值计算以返回记录为依据。',
 'resolve_part':'根据物料引用解析出明确的备件标识。',
 'get_stock':'查询备件实际库存、预留量与阈值，依据可用数量判断库存。',
 'list_maintenance_slots':'确认模拟维护日期内的候选时段与可用状态。',
 'create_maintenance_draft':'在模拟状态中创建未提交草稿，不能作为真实预约成功的证据。',
 'get_maintenance_history':'读取规定时间范围的维护记录，再按用户规定筛选状态。',
 'get_ticket':'读取模拟反馈工单中的设备与时间范围，作为后续工具参数依据。',
}

def summarize(row):
    msgs=row['messages'];calls={};steps=[];previous={}
    for msg in msgs:
        if msg['role']=='assistant' and msg.get('tool_calls'):
            for call in msg['tool_calls']:
                fn=call['function']; args=json.loads(fn['arguments']) if isinstance(fn['arguments'],str) else fn['arguments']
                key=json.dumps([fn['name'],args],sort_keys=True,ensure_ascii=False)
                note=NOTES.get(fn['name'],'依照用户需求调用已声明的模拟业务工具。')
                if previous.get(key,{}).get('ok') is False: note='前次同参数调用返回错误，重新执行可用模拟工具。' + note
                entry={'tool':fn['name'],'arguments':args,'public_action_summary':note}
                calls[call['id']]=(entry,key);steps.append(entry)
        elif msg['role']=='tool':
            entry,key=calls[msg['tool_call_id']];observed=json.loads(msg['content']);entry['observed_result']=observed;previous[key]=observed
    return {'metadata':row['metadata'],'user_request':msgs[0]['content'],'actions':steps,'final_visible_answer':msgs[-1]['content'],
            'public_task_summary':('根据实际模拟工具返回和任务约束整理结果。' if steps else '按用户给出的信息计算或澄清，未调用工具。'),
            'annotation_source':'rule_based_public_action_summary','note':'Not private CoT; derived solely from public trace and tool semantics. Not additional unique SFT sample.'}

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 file=write_jsonl(a.output,(summarize(r) for r in read_jsonl(a.input)));print(json.dumps(file,ensure_ascii=False,indent=2));
 atomic_text(a.output.with_suffix('.manifest.json'),json.dumps({'file':file,'source':'canonical verified SFT trace','purpose':'public action summaries, not hidden chain-of-thought; do not count as new independent examples'},ensure_ascii=False,indent=2)+'\n')
if __name__=='__main__':main()
