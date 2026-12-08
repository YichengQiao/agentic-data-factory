"""Read-only fictional office tools; no I/O, shell, accounts or external services."""
from __future__ import annotations
from copy import deepcopy
from typing import Any, Mapping
from .environment import TaskEnvironment, _tool, _ok, _error
from .environment_v2 import TOOLS as V2_TOOLS, calculate

VERSION = 'planning-synthetic-v3'
TOOLS = {x['function']['name']:x for x in [
    _tool('get_meeting_request','读取本地虚构日程排查请求，含日期、候选时间窗、参会人、房间和时长。只读。',request_id='模拟会议申请编号'),
    _tool('get_person_calendar','读取虚构参会人的同日忙碌时段。只读，不访问真实日历。',person_id='虚构参会人编号',date='YYYY-MM-DD'),
    _tool('get_room_calendar','读取虚构会议室容量和同日忙碌时段。只读。',room_id='虚构会议室编号',date='YYYY-MM-DD'),
    _tool('get_mock_policy_case','读取虚构办公用品申请，含政策主题、部门、日期、金额单位和申报天数。只读。',case_id='模拟申请编号'),
    _tool('search_mock_policy_index','按主题精确列出虚构政策版本索引，仅含版本、部门范围、日期和审批状态；正文另读。',topic='政策主题'),
    _tool('get_mock_policy_document','读取虚构办公用品政策正文及结构化条件，不是现实法律或财务政策。',document_id='模拟政策文件编号'),
    _tool('get_mock_budget_case','读取虚构预算核算申请；仅模拟记账单位，无真实支付。',case_id='模拟预算编号'),
    _tool('list_mock_expense_items','读取虚构预算申请的项目条目及审批类别、模拟币种和最小单位金额。',case_id='模拟预算编号'),
    _tool('get_mock_conversion_rates','读取指定模拟核算日期的固定比例表；单位U1/U2/U3非真实币种。',date='YYYY-MM-DD'),
    _tool('get_mock_project_request','读取虚构文档交付项目的起始及截止工时。只给计划，不执行任务。',project_id='模拟项目编号'),
    _tool('list_mock_project_tasks','读取虚构项目子任务的工时及最早可开始时间。',project_id='模拟项目编号'),
    _tool('list_mock_task_dependencies','读取虚构项目的前置关系边，每条 predecessor -> successor。',project_id='模拟项目编号'),
]}
TOOLS['calculate']=deepcopy(V2_TOOLS['calculate'])


class TaskEnvironmentV3(TaskEnvironment):
    """Version-specific, stateless read-only dispatch over a fresh deep copy."""
    def __init__(self, task: Mapping[str, Any]):
        if task.get('environment_version') != VERSION:
            raise ValueError('V3 environment version mismatch')
        super().__init__(dict(task))
        if not self._allowed <= TOOLS.keys() or self._scope:
            raise ValueError('V3 only supports declared read-only tools')

    def call(self,name: str,arguments: dict[str,Any])->dict[str,Any]:
        if not isinstance(name,str) or name not in self._allowed or name not in TOOLS:
            return _error('UNKNOWN_TOOL','此任务没有该只读工具。')
        req=set(TOOLS[name]['function']['parameters']['required'])
        if not isinstance(arguments,dict) or set(arguments)!=req or any(not isinstance(v,str) or not v.strip() or len(v)>200 for v in arguments.values()):
            return _error('INVALID_ARGUMENTS','参数必须为完整的非空字符串字段。')
        if name=='calculate':
            try:return _ok(value=calculate(arguments['expression']))
            except ValueError as e:return _error('INVALID_EXPRESSION',str(e))
        state=self.state
        if name in {'get_meeting_request','get_mock_policy_case','get_mock_policy_document','get_mock_budget_case','get_mock_project_request'}:
            collection,key={
                'get_meeting_request':('meetings','request_id'),
                'get_mock_policy_case':('policy_cases','case_id'),
                'get_mock_policy_document':('policy_documents','document_id'),
                'get_mock_budget_case':('budget_cases','case_id'),
                'get_mock_project_request':('projects','project_id'),
            }[name]
            record=state.get(collection,{}).get(arguments[key])
            return _ok(**deepcopy(record)) if record is not None else _error('NOT_FOUND','指定虚构记录不存在。')
        if name in {'get_person_calendar','get_room_calendar'}:
            collection,key=('person_calendars','person_id') if name=='get_person_calendar' else ('room_calendars','room_id')
            record=state.get(collection,{}).get(arguments[key],{}).get(arguments['date'])
            return _ok(**deepcopy(record)) if record is not None else _error('NOT_FOUND','指定虚构日历不存在。')
        if name=='search_mock_policy_index':
            fields=('document_id','topic','department','effective_from','effective_until','approval_status')
            docs=[{k:d[k] for k in fields} for d in state.get('policy_documents',{}).values() if d['topic']==arguments['topic']]
            return _ok(documents=sorted(docs,key=lambda d:d['document_id']))
        if name=='get_mock_conversion_rates':
            rates=state.get('conversion_rates',{}).get(arguments['date'])
            return _ok(date=arguments['date'],rates=deepcopy(rates)) if rates is not None else _error('NOT_FOUND','无该日模拟比例。')
        if name in {'list_mock_expense_items','list_mock_project_tasks','list_mock_task_dependencies'}:
            collection,key,field={
                'list_mock_expense_items':('expenses','case_id','items'),
                'list_mock_project_tasks':('project_tasks','project_id','tasks'),
                'list_mock_task_dependencies':('project_dependencies','project_id','dependencies'),
            }[name]
            rows=state.get(collection,{}).get(arguments[key])
            return _ok(**{key:arguments[key],field:deepcopy(rows)}) if rows is not None else _error('NOT_FOUND','指定虚构集合不存在。')
        return _error('UNKNOWN_TOOL','无该只读工具。')
