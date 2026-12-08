"""Deterministic generation/export of harder synthetic enterprise Agent tasks.

Distinct scenario groups, state fixtures and IDs for train/dev/test. No
external teacher or production data; the optional reference export is clearly
labelled a synthetic rule policy. Private task JSONL is evaluator/rollout-
environment input only; never expose initial_state/expected/reference_steps
to a language model.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from datetime import date, timedelta
import hashlib
import json
from pathlib import Path
import random
from typing import Any

from .environment_v2 import ALL_TOOLS, VERSION, TaskEnvironmentV2, candidate_window
from .reference_v2 import (
    REFERENCE_POLICY_VERSION, efficiency_answer, fallback_answer, invoice_answer,
    matching_device, purchase_answer, transfer_answer, triage_answer,
    warranty_answer, warranty_history_span, window_answer,
)

FAMILIES = (
    "energy_invoice","area_efficiency","purchase_plan","maintenance_window",
    "meter_fallback","ticket_triage","stock_transfer","warranty_cost",
)
_SAFE_DISTRACTORS = ("resolve_device","list_devices","get_energy","get_stock",
                     "get_maintenance_history","resolve_part","get_ticket","get_tariff",
                     "get_warranty","get_production")
SCHEMA_VERSION = 2


def _hash(value: str, length: int=16) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:length]


def canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",",":"),allow_nan=False)


class Scenario:
    def __init__(self, family: str, seed: int, split: str, index: int):
        self.family,self.seed,self.split,self.index=family,seed,split,index
        self.entropy=f"{VERSION}:{split}:{seed}:{index}"
        self.r=random.Random(self.entropy)
        self.tag=_hash(self.entropy)
        region=self.r.choice({
            "train":["青桐实训厂","星河演练园","木兰教学楼"],
            "dev":["清泉演练园","雨竹模拟楼"],
            "test":["银杉验证站","南湖仿真园"],
        }[split])
        self.area=f"{region}-{self.r.choice(['动力','空调','装配','仓储','公用'])}区-{self.tag[:6].upper()}"
        first=date(2025,1,1)+timedelta(days=self.r.randint(40,600))
        count=self.r.choice([4,5,6,7])
        self.days=[(first+timedelta(days=i)).isoformat() for i in range(count)]
        self.start,self.end=self.days[0],self.days[-1]
        self.state: dict[str,Any]={"devices":[],"energy":{},"parts":[],"stock":{},"slots":{},"history":{},"tickets":{},
                                   "faults":[],"drafts":[],"joint_drafts":[]}
        self.steps: list[dict]=[]
        self.failures: dict[int,str]={}
        self.tools: set[str]={"calculate"}
        self.scope: dict={}
        self.constraints: dict={}
        self.verify_state: dict={"drafts":[],"joint_drafts":[]}
        self.max_calls: int|None=None
        self.variant=""
        self.expected:dict={}
        self.prompt=""

    def ident(self,prefix: str,label: str) -> str:
        return prefix+"-"+_hash(self.entropy+":"+label,12).upper()

    def device(self,label:str,*,area:str|None=None,alias:str|None=None)->dict:
        item={"id":self.ident("DV",label),"name":self.r.choice(["泵站负载","装配机","制冷机","输送线","风机"])+"-"+label,
              "area":area or self.area,"aliases":[alias] if alias else []}
        self.state["devices"].append(item)
        return item

    def part(self,label:str="part")->dict:
        name=self.r.choice(["过滤组件","定位轴承","传感器支架","密封件","输送带"])
        item={"id":self.ident("PT",label),"name":name,"aliases":[f"{self.area}-{name}-{self.tag[:5]}"]}
        self.state["parts"].append(item)
        return item

    def series(self)->dict:
        return {d:self.r.randint(24,390) for d in self.days}

    def read_energy(self,device:dict,series:dict|None=None)->dict:
        series=series if series is not None else self.series()
        self.state["energy"][device["id"]]=series
        return {"device_id":device["id"],"readings":[{"date":d,"kwh":v} for d,v in sorted(series.items())]}

    def call(self,name:str,*,failure:str|None=None,**arguments:str):
        self.tools.add(name)
        if failure:
            self.failures[len(self.steps)]=failure
        self.steps.append({"name":name,"arguments":arguments})

    def period_call(self,name:str,d:dict,*,start:str|None=None,end:str|None=None,failure:str|None=None):
        self.call(name,device_id=d["id"],start=start or self.start,end=end or self.end,failure=failure)

    def calc(self,expression:str):
        self.call("calculate",expression=expression)

    def finish(self)->dict:
        if not self.expected or not self.prompt:
            raise RuntimeError("incomplete advanced scenario")
        # Include some plausible irrelevant tools; shuffle public schemas. No
        # side-effect tool is exposed except the authorized mock draft family.
        choices=[n for n in _SAFE_DISTRACTORS if n not in self.tools]
        self.r.shuffle(choices)
        self.tools.update(choices[:self.r.randint(1,2)])
        order=sorted(self.tools)
        self.r.shuffle(order)
        context=self.r.choice(["模拟业务交接","合成企业验收事项","离线业务演练","台账复核练习"])
        key_order=list(self.expected)
        if self.r.random()<0.35:
            self.r.shuffle(key_order)
        prompt=(f"【{context}｜{self.area}】\n{self.prompt}\n"
                "仅在模拟任务中读取数据或创建明确授权的草稿；可用 calculate 做精确计算。"
                "最终只输出一个合法 JSON 对象，不要 Markdown 或解释文字；键名集合恰好为 "
                +", ".join(key_order)+"。数值为 JSON 数字，布尔值为 JSON 布尔类型，缺失按规则使用 null。")
        task={"id":f"enterprise-{self.split}-{self.tag}","split":self.split,"family":self.family,
              "group_id":f"enterprise-v2-{self.split}-{self.tag}","environment_version":VERSION,
              "prompt":prompt,"tools":[deepcopy(ALL_TOOLS[n]) for n in order],
              "initial_state":self.state,"reference_steps":self.steps,"expected":self.expected,
              "constraints":self.constraints,"tool_scope":self.scope,"verify_state":self.verify_state,
              "max_tool_calls":self.max_calls if self.max_calls is not None else len(self.steps)+2,
              # Independent resource reads can legitimately occur in parallel.
              # Fallback and draft prerequisites are enforced inside the env.
              "evidence_ordered":False,
              "provenance":{"source":VERSION,"synthetic":True,"seed":self.seed,"index":self.index,
                            "scenario_variant":self.variant,"difficulty":"advanced"}}
        # Observe actual required evidence from a fresh environment. Calculator
        # calls remain optional since equivalent arithmetic is valid.
        env=TaskEnvironmentV2(task)
        required=[]
        for i,step in enumerate(self.steps):
            out=env.call(**step)
            code=out.get("error",{}).get("code")
            if (i in self.failures and code!=self.failures[i]) or (i not in self.failures and out.get("ok") is not True):
                raise RuntimeError(f"reference call invalid: {self.family}:{step['name']}:{out}")
            if step["name"]!="calculate":
                item={**deepcopy(step),"success":out["ok"]}
                if code:
                    item["error_code"]=code
                required.append(item)
        task["required_calls"]=required
        for key,want in self.verify_state.items():
            if env.state[key]!=want:
                raise RuntimeError(f"reference state mismatch: {self.family}:{key}")
        return task


def _invoice(s:Scenario):
    alias=f"{s.area}的计量设备-{s.tag[:5]}"
    d=s.device("meter",alias=alias)
    e=s.read_energy(d)
    rates={day:s.r.randint(32,112) for day in s.days}
    s.state["tariffs"]={s.area:rates}
    tariff={"area":s.area,"rates":[{"date":day,"cents_per_kwh":rates[day]} for day in s.days]}
    total=sum(row["kwh"]*rates[row["date"]] for row in e["readings"])
    budget=max(0,total+s.r.choice([-1,0,s.r.randint(100,3000)]))
    s.constraints["budget_cents"]=budget
    s.variant="over_budget" if total>budget else "at_or_under"
    s.call("resolve_device",query=alias)
    s.period_call("get_energy",d)
    s.call("get_tariff",area=s.area,start=s.start,end=s.end)
    s.calc("+".join(f"{row['kwh']}*{rates[row['date']]}" for row in e["readings"]))
    s.expected=invoice_answer(e,tariff,budget)
    s.prompt=(f"请核算设备别名 [{alias}] 在 {s.start} 至 {s.end}（含首尾）的电费，电费预算 {budget} 分。"
              "先识别设备，再读取逐日电量和它所属区域的逐日电价。日电费=当日电量×当日电价，"
              "总电费=各日电费合计；最高电费日并列取最早日期，over_budget 仅在总电费严格超过预算时为 true。"
              "全部金额使用整数分，不把不同日期电价误用为平均价。")


def _efficiency(s:Scenario):
    count=s.r.choice([2,3])
    devices=[s.device(f"line{i}") for i in range(count)]
    s.device("distractor",area=s.area+"-相邻区")
    energies={}; production={}
    all_zero=s.r.random()<0.10
    some_zero=s.r.random()<0.25
    s.state["production"]={}
    s.call("list_devices",area=s.area)
    for i,d in enumerate(devices):
        energies[d["id"]]=s.read_energy(d)
        rows={}
        for day in s.days:
            units=s.r.randint(20,140)
            rejected=units if all_zero or (some_zero and i==0) else s.r.randint(0,min(units,25))
            rows[day]={"units":units,"rejected_units":rejected}
        s.state["production"][d["id"]]=rows
        production[d["id"]]={"device_id":d["id"],"records":[{"date":day,**rows[day]} for day in s.days]}
        s.period_call("get_energy",d)
        s.period_call("get_production",d)
    limit=s.r.choice(["1.25","2.5","3.75","5.0"])
    s.constraints["limit_kwh_per_unit"]=limit
    s.expected=efficiency_answer(s.area,devices,energies,production,limit)
    best=s.expected["best_device_id"]
    if best:
        total=sum(row["kwh"] for row in energies[best]["readings"])
        good=sum(row["units"]-row["rejected_units"] for row in production[best]["records"])
        s.calc(f"round({total}/{good},3)")
    s.variant="all_zero" if all_zero else "some_zero" if some_zero else "normal"
    s.prompt=(f"区域 [{s.area}] 需要对 {s.start} 至 {s.end}（含首尾）全部设备进行产能能效排名。"
              "先取得本区域设备，再逐台读取能耗和生产记录。合格件数=产量减不合格件数；"
              "每台能效=区间总kWh/区间总合格件数。总合格件数为零的设备不排名，zero_output_device_ids 按编号升序。"
              f"其余设备用未舍入的实际比值由小到大排名，完全相同按设备编号升序；超限指实际比值严格大于 {limit} kWh/件，over_limit_device_ids 按编号升序。"
              "best_kwh_per_unit 仅最终展示时四舍五入保留3位小数；无可排名设备时 ranked_device_ids=[]、best_device_id 与 best_kwh_per_unit 均为 null。")


def _purchase(s:Scenario):
    p=s.part()
    alias=p["aliases"][0]
    wanted=s.r.randint(20,60)
    mode=s.r.choice(["already_sufficient","selected","selected","no_eligible_offer"])
    avail=wanted+s.r.randint(0,20) if mode=="already_sufficient" else s.r.randint(0,wanted-1)
    reserved=s.r.randint(0,20)
    stock={"part_id":p["id"],"on_hand":avail+reserved,"reserved":reserved,"reorder_point":s.r.randint(0,25)}
    s.state["stock"][p["id"]]={k:v for k,v in stock.items() if k!="part_id"}
    max_days=s.r.randint(2,6)
    shortage=max(0,wanted-avail)
    q=max(shortage,s.r.randint(1,20))
    offers=[]
    for i in range(4):
        offers.append({"vendor_id":s.ident("VEN",f"vendor{i}"),"approved":i<2,
                       "lead_days":max_days if i<2 else max_days+1,
                       "min_order":q,"available_qty":q+s.r.randint(0,25),
                       "unit_price_cents":s.r.randint(100,1000),"shipping_cents":s.r.randint(0,500)})
    if s.r.random()<0.35:
        # Include actual total-cost ties with vendor-ID tie-break (same lead).
        for k in ("unit_price_cents","shipping_cents"):
            offers[1][k]=offers[0][k]
    offers[2]["unit_price_cents"]=1  # cheap but unapproved
    offers[3]["approved"]=True  # approved but late
    min_cost=min(q*o["unit_price_cents"]+o["shipping_cents"] for o in offers[:2])
    budget=min_cost+s.r.randint(0,3000) if mode!="no_eligible_offer" else max(0,min_cost-1)
    if shortage:
        s.state["vendor_offers"]={p["id"]:offers}
    req_id=s.ident("BUY","request")
    req={"request_id":req_id,"part_alias":alias,"quantity":wanted,"budget_cents":budget,"max_lead_days":max_days}
    s.state["purchase_requests"]={req_id:req}
    s.call("get_purchase_request",request_id=req_id)
    s.call("resolve_part",query=alias)
    s.call("get_stock",part_id=p["id"])
    s.tools.add("list_vendor_offers")
    if shortage:
        s.call("list_vendor_offers",part_id=p["id"])
    s.expected=purchase_answer(req,stock,offers if shortage else [])
    if s.expected["vendor_id"]:
        chosen=next(o for o in offers if o["vendor_id"]==s.expected["vendor_id"])
        s.calc(f"{s.expected['order_qty']}*{chosen['unit_price_cents']}+{chosen['shipping_cents']}")
    s.variant=s.expected["status"]
    s.prompt=(f"审查模拟采购申请 {req_id}，给出只读采购建议，不创建订单。先读取申请、解析物料别名并查库存。"
              "可用量=现有减预留，缺口=max(0,需求-可用)。没有缺口时 status=already_sufficient，无需查询报价。"
              "有缺口则查询全部报价；供应商须已审批、到货天数不超过申请上限、订购量=max(缺口,起订量)且不超过供货上限、"
              "总成本=订购量×单价+运费不超过预算。eligible_vendor_ids 列所有合格供应商编号升序。"
              "从合格供应商中选总成本最低者，平价先到货更快、仍相同先编号升序，status=selected。"
              "无合格供应商为 no_eligible_offer。未选供应商时 vendor_id=null、order_qty=0、total_cost_cents=0；"
              "budget_remaining_cents=预算减实际建议成本。")


def _slot(day:str,start:tuple[int,int],end:tuple[int,int],available:bool)->dict:
    return {"start":f"{day}T{start[0]:02d}:{start[1]:02d}","end":f"{day}T{end[0]:02d}:{end[1]:02d}","available":available}


def _maintenance(s:Scenario):
    alias=f"联合维护设备-{s.tag[:6]}"
    d=s.device("service",alias=alias)
    s.device("same-alias-other-area",area=s.area+"-相邻区",alias=alias)
    team=s.ident("TEAM","crew")
    day=s.start
    not_before=f"{day}T"+s.r.choice(["09:15","10:20","13:10","14:10"])
    duration=s.r.choice([30,45,60])
    mode=s.r.choice(["draft","draft","unavailable"])
    ds=[_slot(day,(8,0),(10,0),s.r.random()<0.65),
        _slot(day,(10,15),(12,0),s.r.random()<0.6),
        _slot(day,(13,0),(14,30),s.r.random()<0.65),
        _slot(day,(14,30),(16,30),True)]
    ts=[_slot(day,(8,30),(9,45),s.r.random()<0.65),
        _slot(day,(10,0),(11,45),s.r.random()<0.65),
        _slot(day,(13,30),(14,15),s.r.random()<0.65),
        _slot(day,(14,45),(16,0),True)]
    if mode=="unavailable":
        ts=[dict(x,available=False) for x in ts]
        # A genuine available but too-short interval can be a distractor.
        ts.append(_slot(day,(15,0),(15,15),True))
    ticket_id=s.ident("TKT","joint")
    ticket={"ticket_id":ticket_id,"device_alias":alias,"area":s.area,"date":day,
            "not_before":not_before,"duration_minutes":duration,"team_id":team}
    s.state["tickets"]={ticket_id:ticket}
    s.state["slots"]={d["id"]:{day:ds}}
    s.state["team_slots"]={team:{day:ts}}
    s.scope["create_joint_draft"]={"device_id":d["id"],"team_id":team,"date":day,
                                    "not_before":not_before,"duration_minutes":duration}
    s.call("get_ticket",ticket_id=ticket_id)
    s.call("resolve_device",query=alias)
    s.call("list_maintenance_slots",device_id=d["id"],date=day)
    s.call("list_team_slots",team_id=team,date=day)
    s.tools.add("create_joint_draft")
    s.expected=window_answer(ticket,d["id"],ds,ts)
    if s.expected["status"]=="draft":
        s.call("create_joint_draft",device_id=d["id"],team_id=team,start=s.expected["start"],end=s.expected["end"])
        s.verify_state["joint_drafts"]=[{k:v for k,v in s.expected.items() if k!="ticket_id"}]
    else:
        s.max_calls=5
    s.variant=s.expected["status"]
    s.prompt=(f"处理模拟维护工单 {ticket_id}。先读取工单，按指定区域筛选别名匹配项并确认唯一设备，"
              "再分别查询该设备和工单团队在指定日的可用时段。选两方 available=true 的共同区间中，"
              "不早于 not_before 且能连续覆盖 duration_minutes 的最早开始时刻；结束时刻恰好为开始加要求时长，而非整个候选时段。"
              "存在可行区间时实际调用模拟联合维护草稿工具一次（只创建草稿，不提交真实工单）并回报草稿编号，status=draft。"
              "不存在共同区间时不创建草稿，status=unavailable，start/end/draft_id=null。")


def _fallback(s:Scenario):
    d=s.device("meter")
    full=s.series()
    mode=s.r.choice(["primary","retry","backup"])
    e={"device_id":d["id"],"readings":[{"date":day,"kwh":full[day]} for day in s.days]}
    primary=deepcopy(full)
    s.tools.add("get_backup_energy")
    if mode=="backup":
        del primary[s.r.choice(s.days)]
        s.state["backup_energy"]={d["id"]:full}
        s.period_call("get_energy",d,failure="MISSING_DATA")
        s.period_call("get_backup_energy",d)
        e["source"]="backup"
    elif mode=="retry":
        args={"device_id":d["id"],"start":s.start,"end":s.end}
        s.state["faults"]=[{"name":"get_energy","arguments":args,"remaining":1,"code":"TEMPORARY_UNAVAILABLE",
                             "message":"模拟主电表暂时不可用，可按原参数重试一次。"}]
        s.period_call("get_energy",d,failure="TEMPORARY_UNAVAILABLE")
        s.period_call("get_energy",d)
    else:
        s.period_call("get_energy",d)
    s.state["energy"][d["id"]]=primary
    s.calc("+".join(str(full[day]) for day in s.days))
    s.expected=fallback_answer(e,int(mode=="retry"))
    s.variant=mode
    s.prompt=(f"对设备 {d['id']} 在 {s.start} 至 {s.end}（含首尾）的主电表读数进行稽核。"
              "先查询主电表；若 TEMPORARY_UNAVAILABLE 仅用原参数重试一次（retry_count=1），"
              "若 MISSING_DATA 则不重试/不填零，改用同设备同日期范围的备份电表。"
              "主表完整时禁止查备份。source 为 primary 或 backup，retry_count 为实际临时故障重试次数（正常或缺测为0）。"
              "报告总电量、日均kWh（四舍五入保留2位），峰值日期并列取最早。")


def _triage(s:Scenario):
    mode=s.r.choice(["unique","unique","unique","multiple","none"])
    alias=f"待核对设备-{s.tag[:6]}"
    count=1 if mode=="unique" else 2 if mode=="multiple" else 0
    candidates=[s.device(f"match{i}",alias=alias) for i in range(count)]
    s.device("other-area",area=s.area+"-相邻区",alias=alias)
    ticket_id=s.ident("TKT","triage")
    limit=s.r.randint(350,1500)
    ticket={"ticket_id":ticket_id,"device_alias":alias,"area":s.area,"start":s.start,"end":s.end,"energy_limit_kwh":limit}
    s.state["tickets"]={ticket_id:ticket}
    s.call("get_ticket",ticket_id=ticket_id)
    s.call("resolve_device",query=alias)
    s.tools.update({"get_energy","get_maintenance_history"})
    energy=history=None
    if count==1:
        d=candidates[0]
        energy=s.read_energy(d)
        records=[{"date":day,"status":s.r.choice(["completed","pending","canceled"]),"category":s.r.choice(["例行保养","检查"])}
                 for day in s.r.sample(s.days,s.r.randint(0,len(s.days)))]
        s.state["history"]={d["id"]:records}
        history={"records":records}
        s.period_call("get_energy",d)
        s.period_call("get_maintenance_history",d)
        s.calc("+".join(str(row["kwh"]) for row in energy["readings"]))
    else:
        # The task explicitly prohibits further query when ambiguity remains.
        s.max_calls=2
    s.expected=triage_answer(ticket,candidates,energy,history)
    s.variant=mode if count!=1 else s.expected["status"]
    s.prompt=(f"复核模拟反馈工单 {ticket_id}。读取工单所记录的设备别名、指定区域、日期区间及能耗阈值；"
              "按别名查候选并仅保留区域完全匹配项，candidate_ids 为这些编号的升序列表。"
              "若区域内候选不是恰好一个，不得查询任何设备读数或维护履历，status=clarification_required，"
              "device_id/total_kwh/completed_services/energy_over_limit 均为 null。"
              "若唯一，则查询工单闭区间内实际能耗与维护记录；只统计 completed 服务次数。"
              "energy_over_limit 为总电量严格大于工单阈值；超限或 completed_services=0 时 status=review，其余 normal。")


def _transfer(s:Scenario):
    p=s.part()
    target=s.ident("WH","target")
    quantity=s.r.randint(35,80)
    mode=s.r.choice(["already_sufficient","covered","covered","partial","unavailable"])
    shortage_target=0 if mode=="already_sufficient" else s.r.randint(20,quantity)
    avail=quantity+s.r.randint(0,15) if mode=="already_sufficient" else quantity-shortage_target
    reserve=s.r.randint(0,20); max_days=s.r.randint(2,5)
    warehouses=[{"warehouse_id":target,"on_hand":avail+reserve,"reserved":reserve,"safety_stock":s.r.randint(0,20),
                 "transfer_allowed":False,"lead_days":0}]
    for i in range(4):
        r=s.r.randint(0,10); floor=s.r.randint(5,20)
        if mode=="covered":
            movable=[shortage_target//2,shortage_target-shortage_target//2+s.r.randint(0,10),shortage_target+20,shortage_target+30][i]
        elif mode=="partial":
            movable=[shortage_target//3,shortage_target//4,shortage_target+20,shortage_target+30][i]
        elif mode=="unavailable":
            movable=[0,0,shortage_target+20,shortage_target+30][i]
        else:
            movable=s.r.randint(0,70)
        warehouses.append({"warehouse_id":s.ident("WH",f"donor{i}"),"on_hand":r+floor+movable,"reserved":r,
                           "safety_stock":floor,"transfer_allowed":i!=2,"lead_days":max_days+1 if i==3 else s.r.randint(1,max_days)})
    req_id=s.ident("MOVE","transfer")
    req={"request_id":req_id,"part_alias":p["aliases"][0],"target_warehouse_id":target,"quantity":quantity,"max_lead_days":max_days}
    s.state["transfer_requests"]={req_id:req}
    s.state["warehouse_stock"]={p["id"]:warehouses}
    s.call("get_transfer_request",request_id=req_id)
    s.call("resolve_part",query=p["aliases"][0])
    s.call("get_warehouse_stock",part_id=p["id"])
    s.expected=transfer_answer(req,warehouses,p["id"])
    if s.expected["allocations"]:
        s.calc("+".join(str(row["qty"]) for row in s.expected["allocations"]))
    s.variant=s.expected["status"]
    s.prompt=(f"对模拟调拨请求 {req_id} 计算只读调拨建议。先读请求、解析物料别名、读取该物料各库库存。"
              "目标库可用=现有减预留，shortage=max(0,需求-目标可用)。非目标库仅在 transfer_allowed=true 且 lead_days 不超过请求上限时参与；"
              "每库最多调出 max(0,现有-预留-安全库存)。按到达天数升序、同天按库编号升序依次分配，"
              "每次取可调出量与尚需量的较小值，并按实际分配顺序返回 allocations 数组（每项恰有 warehouse_id,qty，跳过零）。"
              "transferred_qty 为合计，remaining_shortage 为剩余。无需调拨 status=already_sufficient；"
              "完全满足 covered；部分满足 partial；有缺口但零调拨 unavailable。不能实际转移库存。")


def _warranty(s:Scenario):
    alias=f"保修设备-{s.tag[:6]}"
    d=s.device("covered-device",alias=alias)
    s.device("alias-in-other-area",area=s.area+"-相邻区",alias=alias)
    failure=date.fromisoformat(s.end)
    mode=s.r.choice(["covered","covered","outside_period","category_not_covered","service_missing"])
    start=(failure-timedelta(days=120)).isoformat()
    end=(failure+timedelta(days=90 if mode!="outside_period" else -1)).isoformat()
    category=s.r.choice(["电气故障","机械故障"]) if mode!="category_not_covered" else "外部耗材"
    case_id=s.ident("CASE","service")
    case={"case_id":case_id,"device_alias":alias,"area":s.area,"failure_date":failure.isoformat(),
          "category":category,"parts_cents":s.r.randint(1200,28000),"labor_cents":s.r.randint(700,18000)}
    warranty={"device_id":d["id"],"start_date":start,"end_date":end,
              "covered_categories":["电气故障","机械故障"],"parts_percent":s.r.choice([70,80,90,100]),
              "labor_percent":s.r.choice([40,60,75,100]),"deductible_cents":s.r.randint(300,3000),
              "cap_cents":s.r.randint(5000,35000),"service_interval_days":s.r.choice([15,30,45,60]),
              "required_service_category":"例行检查"}
    s.state["service_cases"]={case_id:case}; s.state["warranties"]={d["id"]:warranty}
    s.call("get_service_case",case_id=case_id)
    s.call("resolve_device",query=alias)
    s.call("get_warranty",device_id=d["id"])
    s.tools.add("get_maintenance_history")
    span=warranty_history_span(case,warranty)
    history=None
    if span:
        records=[{"date":(failure-timedelta(days=2)).isoformat(),"status":"completed" if mode=="covered" else "pending","category":"例行检查"},
                 {"date":(failure-timedelta(days=3)).isoformat(),"status":"completed","category":"清洁"}]
        s.state["history"]={d["id"]:records+[{"date":failure.isoformat(),"status":"completed","category":"例行检查"}]}
        history={"records":records}
        s.period_call("get_maintenance_history",d,start=span[0],end=span[1])
    s.calc(f"{case['parts_cents']}+{case['labor_cents']}")
    s.expected=warranty_answer(case,d["id"],warranty,history)
    s.variant=mode
    s.prompt=(f"根据模拟报修案例 {case_id} 计算内部保修费用估算（不提交报销或真实维修）。"
              "读取案例，按案例区域唯一匹配设备别名，再读取其保修条款。按以下优先次序判断："
              "故障日期不在有效期闭区间为 outside_period；日期有效但类别不在承保列表为 category_not_covered；"
              "上述两种状态不查保养，service_verified=null、covered_cents=0。"
              "日期和类别满足时，查询故障日前 service_interval_days 自然日（含起始但不含故障当天）的维护履历；"
              "存在 required_service_category 且状态 completed 才算 service_verified=true，否则 status=service_missing、covered_cents=0。"
              "保养满足则 status=covered，先按材料费×parts_percent/100 + 工时费×labor_percent/100 合计后四舍五入至整数分，"
              "再减免赔额且限定在0至cap_cents之间。quote_total_cents=材料+工时；out_of_pocket_cents=总费用减保修覆盖额。")


_BUILDERS={"energy_invoice":_invoice,"area_efficiency":_efficiency,"purchase_plan":_purchase,
           "maintenance_window":_maintenance,"meter_fallback":_fallback,"ticket_triage":_triage,
           "stock_transfer":_transfer,"warranty_cost":_warranty}


def generate_tasks_v2(count:int,seed:int=42,split:str="train")->list[dict]:
    if type(count) is not int or count<0 or type(seed) is not int or split not in {"train","dev","test"}:
        raise ValueError("count nonnegative integer, seed integer, split train/dev/test required")
    order=list(FAMILIES)
    random.Random(f"{VERSION}:{split}:{seed}:families").shuffle(order)
    tasks=[]
    for index in range(count):
        family=order[index%len(order)]
        scenario=Scenario(family,seed,split,index)
        _BUILDERS[family](scenario)
        tasks.append(scenario.finish())
    return tasks


def write_dataset(output_dir:Path,counts:dict[str,int],seed:int=42,*,export_reference:bool=False)->dict:
    """Fresh deterministic v2 artifacts with mandatory reference verification."""
    from .trajectory import reference_trajectory,verify
    from .factory import write_jsonl
    if set(counts)!={"train","dev","test"}:
        raise ValueError("train/dev/test counts required")
    output=Path(output_dir)
    output.mkdir(parents=True,exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError("choose a new (empty) v2 output directory")
    files=[]; stats={}; seen_id=set(); seen_group=set(); seen_prompt=set(); seen_state=set()
    for i,(split,n) in enumerate((("train",counts["train"]),("dev",counts["dev"]),("test",counts["test"]))):
        tasks=generate_tasks_v2(n,seed+100003*i,split)
        references=[]; branches=Counter(); families=Counter(); calls=0
        for task in tasks:
            fingerprints=((seen_id,task["id"]),(seen_group,task["group_id"]),
                          (seen_prompt,_hash(" ".join(task["prompt"].split()),64)),
                          (seen_state,_hash(canonical(task["initial_state"]),64)))
            for index,value in fingerprints:
                if value in index:
                    raise ValueError("v2 duplicate ID/group/prompt/state")
                index.add(value)
            messages=reference_trajectory(task)
            result=verify(task,messages)
            if result["passed"] is not True:
                raise ValueError(f"v2 reference did not pass: {task['id']}:{result['errors']}")
            if export_reference and split=="train":
                references.append({"messages":messages,"tools":task["tools"],"metadata":{
                    "id":task["id"],"split":split,"family":task["family"],"group_id":task["group_id"],
                    "source":"synthetic_reference_policy","schema_version":SCHEMA_VERSION,
                    "environment_version":VERSION,"reference_policy":REFERENCE_POLICY_VERSION,"verified":True}})
            families[task["family"]]+=1
            branches[f"{task['family']}:{task['provenance']['scenario_variant']}"]+=1
            calls+=len(task["reference_steps"])
        files.append(write_jsonl(output/f"rl_private_{split}.jsonl",tasks))
        if export_reference and split=="train":
            files.append(write_jsonl(output/"sft_train.jsonl",references))
        stats[split]={"rows":n,"reference_passed":n,"families":dict(sorted(families.items())),
                      "branches":dict(sorted(branches.items())),"reference_tool_calls":calls,
                      "average_reference_tool_calls":round(calls/n,3) if n else 0}
    manifest={"environment_version":VERSION,"reference_policy":REFERENCE_POLICY_VERSION,"schema_version":SCHEMA_VERSION,
              "seed":seed,"splits":stats,"files":files,
              "provenance":"Original deterministic synthetic enterprise fixtures; no external teacher or production data.",
              "privacy":"RL private files are evaluator-only; model receives only prompt and tools, and actual mock tool responses.",
              "limitations":["Reference replay correctness does not measure model ability.",
                             "Scenario groups, exact prompts and state hashes are disjoint; templates/families recur across splits.",
                             "Calculator is optional evidence; correct equivalent arithmetic accepted, actual required business reads mandatory."]}
    (output/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return manifest


def main(argv:list[str]|None=None)->int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,required=True)
    for split,n in (("train",800),("dev",80),("test",160)):
        parser.add_argument("--"+split,type=int,default=n)
    parser.add_argument("--seed",type=int,default=20261203)
    parser.add_argument("--export-reference",action="store_true")
    args=parser.parse_args(argv)
    manifest=write_dataset(args.output_dir,{s:getattr(args,s) for s in ("train","dev","test")},args.seed,export_reference=args.export_reference)
    print(json.dumps(manifest,ensure_ascii=False,indent=2))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
