"""Deterministic office computations; reference derives answers from observations."""
from __future__ import annotations
from typing import Any, Mapping, Sequence

REFERENCE_POLICY_VERSION='synthetic-office-rule-policy-v3'


def _minute(value:str)->int:
    h,m=map(int,value.split(':'))
    if not 0<=h<24 or not 0<=m<60 or value!=f'{h:02}:{m:02}':raise ValueError('invalid minute')
    return h*60+m


def _clock(value:int)->str:return f'{value//60:02}:{value%60:02}'


def calendar_answer(req:dict,people:list[dict],room:dict)->dict:
    want=set(req['participant_ids'])
    if len(people)!=len(want) or {x['person_id'] for x in people}!=want or room['room_id']!=req['room_id'] or any(x['date']!=req['date'] for x in [*people,room]):
        raise ValueError('calendar evidence does not match request')
    out={'request_id':req['request_id'],'status':'no_slot','start':None,'end':None}
    if room['capacity']<len(want):
        return dict(out,status='room_too_small')
    intervals=[(_minute(s['start']),_minute(s['end'])) for row in [*people,room] for s in row['busy']]
    lo,hi=_minute(req['window_start']),_minute(req['window_end']);dur=req['duration_minutes']
    for start in range(((lo+14)//15)*15,hi-dur+1,15):
        end=start+dur
        if all(end<=a or start>=b for a,b in intervals):
            return dict(out,status='available',start=_clock(start),end=_clock(end))
    return out


def choose_policy(case:dict,docs:list[dict])->str|None:
    valid=[d for d in docs if d['topic']==case['topic'] and d['approval_status']=='approved' and d['department'] in ('ALL',case['department']) and d['effective_from']<=case['as_of'] and (d['effective_until'] is None or case['as_of']<=d['effective_until'])]
    # Department-specific beats general; most recent start then ID ascending.
    if not valid:return None
    valid.sort(key=lambda d:d['document_id']);valid.sort(key=lambda d:d['effective_from'],reverse=True);valid.sort(key=lambda d:d['department']!='ALL',reverse=True)
    return valid[0]['document_id']


def policy_answer(case:dict,index:list[dict],doc:dict|None)->dict:
    selected=choose_policy(case,index)
    out={'case_id':case['case_id'],'document_id':selected,'status':'no_policy','cap_units':None,'allowed_units':0}
    if selected is None:
        if doc is not None:raise ValueError('extra policy document when none applies')
        return out
    if doc is None or doc['document_id']!=selected:raise ValueError('missing applicable policy evidence')
    out['cap_units']=doc['max_amount_units']
    if case['request_kind'] not in doc['allowed_kinds']:out['status']='wrong_kind'
    elif case['days_after_event']>doc['submission_days']:out['status']='too_late'
    elif case['amount_units']>doc['max_amount_units']:out['status']='over_cap'
    else:out.update(status='eligible',allowed_units=case['amount_units'])
    return out


def budget_answer(case:dict,items:list[dict],rates:list[dict])->dict:
    table={r['unit']:(r['numerator'],r['denominator']) for r in rates}
    approved=[];excluded=[];total=0
    for item in items:
        if item['category'] not in case['allowed_categories'] or item['approval_status']!='approved':
            excluded.append(item['item_id']);continue
        num,den=table[item['unit']]
        # Positive rational half-up per item before sum; all values in fictional base minor units.
        raw=item['minor_units']*num
        amt=(2*raw+den)//(2*den)
        total+=amt;approved.append(item['item_id'])
    status='no_eligible' if not approved else 'over_budget' if total>case['budget_minor_units'] else 'within_budget'
    return {'case_id':case['case_id'],'status':status,'total_base_minor_units':total,'remaining_minor_units':case['budget_minor_units']-total,
            'included_item_ids':sorted(approved),'excluded_item_ids':sorted(excluded)}


def schedule_answer(req:dict,tasks:list[dict],edges:list[dict])->dict:
    by={x['task_id']:x for x in tasks}
    if len(by)!=len(tasks):raise ValueError('duplicate project task')
    missing=sorted({edge[key] for edge in edges for key in ('predecessor','successor') if edge[key] not in by})
    result={'project_id':req['project_id'],'status':'blocked_missing','missing_ids':missing,'blocked_task_ids':[], 'finish_hour':None,'schedule':[]}
    if missing:return result
    deps={tid:set() for tid in by}
    for edge in edges:deps[edge['successor']].add(edge['predecessor'])
    pending=set(by);done={}
    while pending:
        ready=sorted(t for t in pending if deps[t]<=done.keys())
        if not ready:return dict(result,status='blocked_cycle',blocked_task_ids=sorted(pending))
        for t in ready:
            row=by[t]
            start=max([req['project_start_hour'],row['not_before_hour'],*[done[p]['end_hour'] for p in deps[t]]])
            done[t]={'task_id':t,'start_hour':start,'end_hour':start+row['duration_hours']}
            pending.remove(t)
    finish=max((x['end_hour'] for x in done.values()),default=req['project_start_hour'])
    return dict(result,status='on_time' if finish<=req['deadline_hour'] else 'late',finish_hour=finish,schedule=[done[t] for t in sorted(done)])


def reference_answer_v3(task:Mapping[str,Any],results:Sequence[tuple[dict,dict]])->dict:
    def all_(name):return [{k:v for k,v in out.items() if k!='ok'} for step,out in results if step['name']==name and out.get('ok') is True]
    def one(name):
        data=all_(name)
        if len(data)!=1:raise ValueError(f'office reference expected exactly one {name} observation')
        return data[0]
    family=task['family']
    if family=='office_calendar':return calendar_answer(one('get_meeting_request'),all_('get_person_calendar'),one('get_room_calendar'))
    if family=='office_policy':
        docs=all_('get_mock_policy_document')
        if len(docs)>1:raise ValueError('too many reference policy docs')
        return policy_answer(one('get_mock_policy_case'),one('search_mock_policy_index')['documents'],docs[0] if docs else None)
    if family=='office_budget':return budget_answer(one('get_mock_budget_case'),one('list_mock_expense_items')['items'],one('get_mock_conversion_rates')['rates'])
    if family=='office_dependency':return schedule_answer(one('get_mock_project_request'),one('list_mock_project_tasks')['tasks'],one('list_mock_task_dependencies')['dependencies'])
    raise ValueError(f'unknown V3 reference family: {family}')
