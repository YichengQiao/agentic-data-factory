"""Independent seeded V3 fictional office cases; original data, no external model or service."""
from __future__ import annotations
from copy import deepcopy
from datetime import date,timedelta
from hashlib import sha256
import random
from typing import Any
from .environment_v3 import VERSION,TOOLS,TaskEnvironmentV3
from .reference_v3 import calendar_answer,choose_policy,policy_answer,budget_answer,schedule_answer

FAMILIES=('office_calendar','office_policy','office_budget','office_dependency')
BRANCHES={
 'office_calendar':('available','no_slot','room_too_small'),
 'office_policy':('eligible','over_cap','too_late','wrong_kind','no_policy'),
 'office_budget':('within_budget','exact_budget','over_budget','no_eligible'),
 'office_dependency':('on_time','late','blocked_cycle','blocked_missing'),
}
SCHEMA_VERSION=3


def _h(x,length=16):return sha256(x.encode()).hexdigest()[:length]
def _clock(x):return f'{x//60:02}:{x%60:02}'
def _interval(lo,hi):return {'start':_clock(lo),'end':_clock(hi)}

class Case:
    def __init__(self,seed,split,index,family,branch):
        self.seed,self.split,self.index,self.family,self.branch=seed,split,index,family,branch
        self.entropy=f'{VERSION}:{split}:{seed}:{index}'
        self.tag=_h(self.entropy);self.r=random.Random(self.entropy)
        self.day=(date(2025,1,1)+timedelta(days=self.r.randint(100,680))).isoformat()
        self.state={'drafts':[]};self.steps=[];self.expected={};self.prompt='';self.names=set()
    def ident(self,prefix,label):return f'{prefix}-{_h(self.entropy+":"+label,12).upper()}'
    def call(self,name,**args):self.names.add(name);self.steps.append({'name':name,'arguments':args})
    def finish(self):
        if not self.expected or not self.prompt:raise ValueError('unfinished office fixture')
        # Only local read-only distractors, never mutable operations.
        distractors=sorted(set(TOOLS)-self.names-{'calculate'});self.r.shuffle(distractors)
        self.names.update(distractors[:self.r.randint(1,2)])
        if self.family=='office_budget':self.names.add('calculate')
        tools=sorted(self.names);self.r.shuffle(tools)
        context=self.r.choice({'train':['虚构办公室演练','内部工作样例','模拟办公验收','虚构事务复核'], 'dev':['离线办公模拟开发','独立模拟台账'], 'test':['虚构团队盲测','办公验证场景']}[self.split])
        keys=list(self.expected);self.r.shuffle(keys)
        ending=self.r.choice(('只返回一个 JSON 对象，不要说明或 Markdown；字段严格为：','请给出单个结构化 JSON，不附加自然语言；键名恰好是：'))
        p=f'【{context}｜{self.tag[:6].upper()}】\n{self.prompt}\n全部数据均为虚构，只读建议且不能执行实际操作。{ending}'+', '.join(keys)+'。缺失值用 null；数字使用 JSON 数字。'
        t={'id':f'office-{self.split}-{self.tag}','group_id':f'office-v3-{self.split}-{self.tag}', 'split':self.split,'family':self.family,
           'environment_version':VERSION,'prompt':p,'tools':[deepcopy(TOOLS[n]) for n in tools], 'initial_state':self.state,
           'reference_steps':self.steps,'expected':self.expected,'verify_state':{'drafts':[]},'tool_scope':{},'constraints':{},
           'evidence_ordered':False,'max_tool_calls':len(self.steps)+(0 if self.family=='office_policy' and self.branch=='no_policy' else 8 if self.family=='office_budget' else 1),
           'provenance':{'source':VERSION,'synthetic':True,'seed':self.seed,'index':self.index,'scenario_variant':self.branch,'difficulty':'office_multistep'}}
        env=TaskEnvironmentV3(t);required=[]
        for step in self.steps:
            obs=env.call(**step)
            if not obs.get('ok'):raise ValueError(f'office reference tool failed: {step["name"]}')
            if step['name']!='calculate':required.append({**deepcopy(step),'success':True})
        if env.state!=t['initial_state']:raise ValueError('read-only fixture mutated')
        t['required_calls']=required
        return t


def _calendar(s:Case):
    n=s.r.randint(2,4);people=[s.ident('PERSON',f'p{i}') for i in range(n)];room=s.ident('ROOM','room')
    lo=s.r.choice([525,540,550,565]);hi=lo+s.r.choice([210,240,270]);dur=s.r.choice([30,45,60]);reqid=s.ident('MEET','request')
    # Ensure available case retains a complete final interval; create staggered conflicts earlier.
    free_tail=((hi-dur)//15)*15
    person_rows=[]
    split_conflict=s.branch=='no_slot' and s.r.random()<.6
    for i,p in enumerate(people):
        a=s.r.randint(lo,min(lo+100,free_tail-15));b=min(a+s.r.choice([20,35,45,60]),free_tail)
        busy=[_interval(a,b)]
        if s.branch=='no_slot':
            if split_conflict and i<2:
                mid=(lo+hi)//2
                busy=[_interval(lo,mid+10)] if i==0 else [_interval(mid,hi)]
            elif not split_conflict and i==0:busy=[_interval(lo,hi)]
        person_rows.append({'person_id':p,'date':s.day,'busy':busy})
    roomrec={'room_id':room,'date':s.day,'capacity':n-1 if s.branch=='room_too_small' else n+s.r.randint(0,3),'busy':[_interval(lo,lo+s.r.choice([15,30,45]))]}
    req={'request_id':reqid,'date':s.day,'participant_ids':people,'room_id':room,'window_start':_clock(lo),'window_end':_clock(hi),'duration_minutes':dur}
    s.state.update(meetings={reqid:req},person_calendars={x['person_id']:{s.day:x} for x in person_rows},room_calendars={room:{s.day:roomrec}})
    s.call('get_meeting_request',request_id=reqid)
    for p in people:s.call('get_person_calendar',person_id=p,date=s.day)
    s.call('get_room_calendar',room_id=room,date=s.day)
    s.expected=calendar_answer(req,person_rows,roomrec)
    s.prompt=(f'为模拟会议申请 {reqid} 做只读排期核算。读取申请、每位参与者指定日忙碌区间及申请指定会议室容量/忙碌区间。'
              '房间容量小于参会人数时直接判 room_too_small（仍须读取全部日历），start/end 都为 null；否则从申请时间窗起点向上对齐到 15 分钟刻度，'
              '在时间窗内寻找最早可连续覆盖 duration_minutes 的区间，忙碌区间按 [start,end) 判断重叠；候选结束等于开始加时长，恰好抵达空闲边界允许。'
              '找到为 available，返回 HH:MM 格式 start/end；无可用时段为 no_slot 并返回 null。不要实际预约。')


def _policy(s:Case):
    cid=s.ident('CASE','policy');dept=s.r.choice(['行政组','资料组','设计组']);other='其他组';topic=s.r.choice(['文具领用','资料复制','展板制作'])
    asof=date.fromisoformat(s.day);prev=lambda n:(asof-timedelta(days=n)).isoformat();future=lambda n:(asof+timedelta(days=n)).isoformat()
    docs=[]
    def doc(label,department,start,end,status,cap,days,kinds,doc_topic=topic):
        did=s.ident('DOC',label)
        docs.append({'document_id':did,'topic':doc_topic,'department':department,'effective_from':start,'effective_until':end,'approval_status':status,
                     'max_amount_units':cap,'submission_days':days,'allowed_kinds':kinds,
                     'body':f'虚构办公政策：本版本适用部门={department}，单次金额不得超过{cap}单位；事后{days}日内申报，允许类别：'+ '、'.join(kinds)+'。'})
    cap=s.r.choice([100,150,200,250]);days=s.r.choice([5,7,10,15]);kind=s.r.choice(['日常','项目'])
    # Distractors: general, older expired, new draft/future, different department/topic.
    doc('general','ALL',prev(20),prev(1) if s.branch=='no_policy' else None,'approved',cap+70,days+3,['日常','项目'])
    doc('old',dept,prev(80),prev(15),'approved',cap-20,days+2,['日常'])
    doc('specific',dept,prev(30),None,'draft' if s.branch=='no_policy' else 'approved',cap,days,[kind])
    doc('old-open',dept,prev(50),prev(3) if s.branch=='no_policy' else None,'approved',cap+30,days+4,['日常','项目'])
    doc('future',dept,future(5),None,'approved',cap+100,days+6,['日常','项目'])
    doc('other',other,prev(4),None,'approved',cap*2,days*2,['日常','项目'])
    doc('unrelated','ALL',prev(1),None,'approved',cap*3,days*2,['日常','项目'],doc_topic='无关主题')
    case={'case_id':cid,'topic':topic,'department':dept,'as_of':s.day,'request_kind':('特殊' if s.branch=='wrong_kind' else kind),
          'amount_units':cap+s.r.randint(1,40) if s.branch=='over_cap' else s.r.choice([cap,cap-s.r.randint(1,40)]),
          'days_after_event':days+s.r.randint(1,3) if s.branch=='too_late' else s.r.choice([days,s.r.randint(0,days)])}
    s.state.update(policy_cases={cid:case},policy_documents={d['document_id']:d for d in docs})
    fields=('document_id','topic','department','effective_from','effective_until','approval_status')
    index=[{k:d[k] for k in fields} for d in docs if d['topic']==topic];chosen=choose_policy(case,index)
    selected=next((d for d in docs if d['document_id']==chosen),None)
    s.call('get_mock_policy_case',case_id=cid);s.call('search_mock_policy_index',topic=topic)
    if chosen:s.call('get_mock_policy_document',document_id=chosen)
    s.expected=policy_answer(case,index,selected)
    s.prompt=(f'复核虚构办公用品申请 {cid}，给出政策范围内的申请建议（政策全为虚构，不是现实制度）。先读取申请并按主题查询政策版本索引。'
              '仅 approved、ALL或申请所属部门、effective_from≤申请日≤effective_until 的版本有效，effective_until=null表示无结束。'
              '部门专属优先于 ALL，同等范围取最新生效日，再同则文件编号字典序最小。没有有效版本 status=no_policy，document_id/cap_units 为 null、allowed_units=0，不能随意读其他政策。'
              '选定后实际读取该文件正文，按顺序检查：类别不允许 wrong_kind；申报天数严格超过上限 too_late；申请金额严格大于上限 over_cap；否则 eligible。'
              '有选定政策则回报其文件编号、cap_units=该政策金额上限；仅 eligible 的 allowed_units 为申请金额，其他为0。')


def _budget(s:Case):
    cid=s.ident('BUD','case');units=('U1','U2','U3');cats=['材料','印制','布置'];allowed=s.r.sample(cats,s.r.randint(1,2))
    rates=[{'unit':'U1','numerator':1,'denominator':1},{'unit':'U2','numerator':s.r.choice([3,5,7]),'denominator':2},{'unit':'U3','numerator':s.r.choice([2,3]),'denominator':s.r.choice([3,4])}]
    count=s.r.randint(4,7);items=[]
    for i in range(count):
        approval=s.r.choice(['approved','approved','pending','rejected']);category=s.r.choice(cats)
        if s.branch=='no_eligible':approval='pending'
        elif i==0:approval='approved';category=allowed[0]
        items.append({'item_id':s.ident('ITEM',f'i{i}'),'category':category,'approval_status':approval,'unit':units[i%3],'minor_units':s.r.randint(25,600)})
    s.r.shuffle(items)
    case={'case_id':cid,'date':s.day,'allowed_categories':allowed,'budget_minor_units':1000}
    total=budget_answer(case,items,rates)['total_base_minor_units']
    case['budget_minor_units']=(total if s.branch=='exact_budget' else max(0,total-s.r.randint(1,max(1,total))) if s.branch=='over_budget' else total+s.r.randint(1,300))
    s.state.update(budget_cases={cid:case},expenses={cid:items},conversion_rates={s.day:rates})
    s.call('get_mock_budget_case',case_id=cid);s.call('list_mock_expense_items',case_id=cid);s.call('get_mock_conversion_rates',date=s.day)
    s.expected=budget_answer(case,items,rates)
    s.prompt=(f'核算虚构预算申请 {cid}：读取申请、全部条目以及同一日模拟换算表。U1/U2/U3 是虚构计量单位，不涉及实际货币。'
              '仅审批状态为 approved 且类别在 allowed_categories 中的项目纳入。每项目换算到基准最小单位的值=minor_units×numerator/denominator，'
              '按项目单独四舍五入到整数（恰好半数向上），再求合计 total_base_minor_units；可以调用 calculate。'
              'remaining_minor_units=预算减合计，可为负数。included_item_ids、excluded_item_ids 分别列编号的字典序。'
              '无纳入项为 no_eligible，其他若合计严格大于预算则 over_budget，否则 within_budget（等于预算也算）。')


def _dependency(s:Case):
    pid=s.ident('PROJ','project');n=s.r.randint(5,7);ids=[s.ident('TASK',f't{i}') for i in range(n)];start=s.r.randint(0,4)
    tasks=[{'task_id':tid,'duration_hours':s.r.randint(1,5),'not_before_hour':start+s.r.randint(0,6)} for tid in ids]
    edges=[{'predecessor':ids[0],'successor':ids[2]},{'predecessor':ids[1],'successor':ids[2]}, {'predecessor':ids[2],'successor':ids[4]}]
    for j in range(3,n):
        if j!=4:edges.append({'predecessor':ids[s.r.randrange(j)],'successor':ids[j]})
        if s.r.random()<.4:
            e={'predecessor':ids[s.r.randrange(j)],'successor':ids[j]}
            if e not in edges:edges.append(e)
    if s.branch=='blocked_cycle':edges.append({'predecessor':ids[2],'successor':ids[0]})
    if s.branch=='blocked_missing':edges.append({'predecessor':s.ident('TASK','missing'),'successor':ids[3]})
    s.r.shuffle(tasks);s.r.shuffle(edges)
    req={'project_id':pid,'project_start_hour':start,'deadline_hour':start+24}
    preview=schedule_answer(req,tasks,edges)
    if preview['finish_hour'] is not None:req['deadline_hour']=preview['finish_hour']+(s.r.randint(0,6) if s.branch=='on_time' else -s.r.randint(1,3))
    s.state.update(projects={pid:req},project_tasks={pid:tasks},project_dependencies={pid:edges})
    s.call('get_mock_project_request',project_id=pid);s.call('list_mock_project_tasks',project_id=pid);s.call('list_mock_task_dependencies',project_id=pid)
    s.expected=schedule_answer(req,tasks,edges)
    s.prompt=(f'给出虚构文档交付项目 {pid} 的只读工时计划，读取项目起止约束、全部任务和前置关系。每条边 predecessor 必须在 successor 开始前完成。'
              '先检查边两端编号是否都在任务列表；如不在，status=blocked_missing，missing_ids 为全部缺失编号升序，blocked_task_ids=[]、finish_hour=null、schedule=[]。'
              '否则逐轮确定所有前置都已排程的任务；任务开始工时=max(项目开始工时,任务自身 not_before_hour,全部前置任务的结束工时)，无前置则只取前两项；结束=开始+duration_hours。任务可并行，不考虑资源竞争。'
              '若仍有未排程项但无任何可排程项，status=blocked_cycle，blocked_task_ids=全部未排程编号升序，missing_ids=[]、finish_hour=null、schedule=[]。'
              '无阻塞则 schedule 列每项恰含 task_id、start_hour、end_hour，按 task_id 字典序；总 finish_hour 为最大结束工时，不晚于截止即 on_time，否则 late；missing_ids、blocked_task_ids 均为空。不要实际执行任务。')


_BUILDERS={'office_calendar':_calendar,'office_policy':_policy,'office_budget':_budget,'office_dependency':_dependency}

def generate_tasks_v3(count:int,seed:int,split:str)->list[dict]:
    if type(count)is not int or count<=0 or count%len(FAMILIES) or type(seed)is not int or split not in ('train','dev','test'):
        raise ValueError('V3 split count must be a positive multiple of four; integer seed')
    order=list(FAMILIES);random.Random(f'{VERSION}:{split}:{seed}:family').shuffle(order)
    branches={f:list(BRANCHES[f]) for f in FAMILIES}
    for f in FAMILIES:random.Random(f'{VERSION}:{split}:{seed}:{f}:branch').shuffle(branches[f])
    tasks=[]
    for i in range(count):
        family=order[i%len(order)];branch=branches[family][(i//len(order))%len(branches[family])]
        s=Case(seed,split,i,family,branch);_BUILDERS[family](s)
        predicted_branch=s.expected['status'];predicted_branch='exact_budget' if branch=='exact_budget' and s.expected['remaining_minor_units']==0 and predicted_branch=='within_budget' else predicted_branch
        if predicted_branch!=branch:raise ValueError(f'fixture branch mismatch: {family}:{branch}:{predicted_branch}')
        tasks.append(s.finish())
    return tasks
