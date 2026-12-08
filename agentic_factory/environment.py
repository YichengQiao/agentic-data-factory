"""Offline, deterministic, resettable Planning business simulator.

Everything here is synthetic. Tools read in-memory fixtures or create simulated
maintenance drafts; they never reach a network, a production service, a real
work order, or the filesystem. Tool schemas use the Chat Completions function
format. Keep the task's initial_state and reference/oracle fields private from
the policy; only prompt, schemas, and actual tool observations are public.
"""

from __future__ import annotations

import copy
import hashlib
import random
from datetime import date, timedelta
from typing import Any

VERSION = "planning-synthetic-v1"
FAMILIES = (
    "energy_summary",
    "energy_compare",
    "energy_anomaly",
    "area_energy",
    "inventory_check",
    "maintenance_draft",
    "maintenance_history",
    "error_recovery",
    "ticket_context",
    "ambiguity",
    "clarification",
    "no_tool",
)


def _tool(name: str, description: str, **properties: str) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {
                    key: {"type": "string", "description": desc}
                    for key, desc in properties.items()
                },
                "required": list(properties),
                "additionalProperties": False,
            },
        },
    }


TOOLS = {
    spec["function"]["name"]: spec
    for spec in [
        _tool("resolve_device", "按设备编号、名称或精确别名查找候选设备；可能返回多个。", query="设备编号、名称或别名"),
        _tool("list_devices", "列出指定区域范围内的设备。", area="完整区域名称"),
        _tool("get_energy", "读取指定设备在闭区间内逐日的实际电耗，单位 kWh。", device_id="设备编号", start="起始日期 YYYY-MM-DD", end="结束日期 YYYY-MM-DD"),
        _tool("resolve_part", "按物料编号、名称或精确别名查找备件。", query="备件编号、名称或别名"),
        _tool("get_stock", "返回指定备件的现有库存、预留数量和补货阈值。", part_id="备件编号"),
        _tool("list_maintenance_slots", "查询指定设备某日的维护候选时段及可用状态。", device_id="设备编号", date="当地日期 YYYY-MM-DD"),
        _tool("create_maintenance_draft", "只在当前模拟环境中创建未提交的维护草稿，不能预约真实维护或执行工单。", device_id="设备编号", start="时段开始 YYYY-MM-DDTHH:MM", end="时段结束 YYYY-MM-DDTHH:MM"),
        _tool("get_maintenance_history", "读取闭区间内设备维护记录（包括未完成和已取消的记录）。", device_id="设备编号", start="起始日期 YYYY-MM-DD", end="结束日期 YYYY-MM-DD"),
        _tool("get_ticket", "读取指定模拟反馈工单中的设备和待查询时间范围。", ticket_id="工单编号"),
    ]
}

# Public toolsets deliberately include plausible distractors. The drafting
# capability is only made available for the explicit draft task.
READ_TOOLS = tuple(name for name in TOOLS if name != "create_maintenance_draft")


def _error(code: str, message: str) -> dict[str, Any]:
    return {"ok": False, "error": {"code": code, "message": message}}


def _ok(**fields: Any) -> dict[str, Any]:
    return {"ok": True, **fields}


def _canonical_date(value: str) -> date:
    result = date.fromisoformat(value)
    if result.isoformat() != value:
        raise ValueError("日期必须为 YYYY-MM-DD")
    return result


def _date_range(start: str, end: str) -> tuple[date, date]:
    lo, hi = _canonical_date(start), _canonical_date(end)
    if lo > hi or (hi - lo).days > 90:
        raise ValueError("起止日期顺序不正确或超过 91 天")
    return lo, hi


def _public(item: dict[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    return {key: item[key] for key in keys}


def _matches(item: dict[str, Any], query: str) -> bool:
    key = query.strip().casefold()
    return key in {
        str(value).strip().casefold()
        for value in (item["id"], item["name"], *item.get("aliases", []))
    }


class TaskEnvironment:
    """A fresh environment for one task; calls return structured observations."""

    def __init__(self, task: dict[str, Any]):
        self.state = copy.deepcopy(task["initial_state"])
        self._allowed = {
            tool["function"]["name"] for tool in task["tools"]
        }
        self._scope = copy.deepcopy(task.get("tool_scope", {}))

    def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(name, str) or name not in TOOLS or name not in self._allowed:
            return _error("UNKNOWN_TOOL", "该任务没有这个工具。")
        if not isinstance(arguments, dict):
            return _error("INVALID_ARGUMENTS", "工具参数必须是 JSON 对象。")
        schema = TOOLS[name]["function"]["parameters"]
        if set(arguments) != set(schema["required"]):
            return _error("INVALID_ARGUMENTS", "必填参数不完整或含有未知参数。")
        if any(not isinstance(v, str) or not v.strip() or len(v) > 200 for v in arguments.values()):
            return _error("INVALID_ARGUMENTS", "参数必须为非空字符串，且长度不超过 200。")
        # The simulator is read-only by default, and draft scope is explicit.
        # Scope never depends on untrusted output or arbitrary code execution.
        if name == "create_maintenance_draft" and name not in self._scope:
            return _error("OUT_OF_SCOPE", "本任务未授权创建模拟维护草稿。")
        for fault in self.state.get("faults", []):
            if fault["name"] == name and fault["arguments"] == arguments and fault["remaining"] > 0:
                fault["remaining"] -= 1
                return _error(fault["code"], fault["message"])
        try:
            response = self._dispatch(name, arguments)
        except ValueError as exc:
            response = _error("INVALID_ARGUMENTS", str(exc))
        return copy.deepcopy(response)

    def _dispatch(self, name: str, args: dict[str, str]) -> dict[str, Any]:
        s = self.state
        devices = s.get("devices", [])
        device_ids = {d["id"] for d in devices}
        parts = s.get("parts", [])
        if name == "resolve_device":
            return _ok(matches=sorted(
                (_public(d, ("id", "name", "area")) for d in devices if _matches(d, args["query"])),
                key=lambda d: d["id"],
            ))
        if name == "list_devices":
            return _ok(devices=sorted(
                (_public(d, ("id", "name", "area")) for d in devices if d["area"] == args["area"]),
                key=lambda d: d["id"],
            ))
        if name == "get_energy":
            lo, hi = _date_range(args["start"], args["end"])
            ident = args["device_id"]
            if ident not in device_ids:
                return _error("NOT_FOUND", "指定设备不存在。")
            data = s.get("energy", {}).get(ident, {})
            days = [(lo + timedelta(days=i)).isoformat() for i in range((hi-lo).days + 1)]
            if any(day not in data for day in days):
                return _error("MISSING_DATA", "所选日期范围存在缺测，不得按零填充。")
            return _ok(device_id=ident, readings=[{"date": day, "kwh": data[day]} for day in days])
        if name == "resolve_part":
            return _ok(matches=sorted(
                (_public(p, ("id", "name")) for p in parts if _matches(p, args["query"])),
                key=lambda p: p["id"],
            ))
        if name == "get_stock":
            ident = args["part_id"]
            stock = s.get("stock", {}).get(ident)
            if stock is None:
                return _error("NOT_FOUND", "指定备件库存不存在。")
            return _ok(part_id=ident, **stock)
        if name == "list_maintenance_slots":
            day = _canonical_date(args["date"]).isoformat()
            ident = args["device_id"]
            if ident not in device_ids:
                return _error("NOT_FOUND", "指定设备不存在。")
            return _ok(slots=sorted(s.get("slots", {}).get(ident, {}).get(day, []), key=lambda slot: slot["start"]))
        if name == "create_maintenance_draft":
            ident, start, end = args["device_id"], args["start"], args["end"]
            # Check the authorization scope independently of the policy's claim.
            scope = self._scope[name]
            if ident != scope["device_id"] or start < scope["not_before"] or start[:10] != scope["date"]:
                return _error("OUT_OF_SCOPE", "设备或时段超出本任务草稿范围。")
            candidates = s.get("slots", {}).get(ident, {}).get(scope["date"], [])
            selected = next((slot for slot in candidates if slot["start"] == start and slot["end"] == end), None)
            if selected is None or not selected["available"] or _minutes(start, end) < scope["duration_minutes"]:
                return _error("SLOT_UNAVAILABLE", "指定时段不可用或不符合时长要求。")
            drafts = s.setdefault("drafts", [])
            for draft in drafts:
                if all(draft[k] == args[k] for k in ("device_id", "start", "end")):
                    return _ok(**draft)
            if drafts:
                return _error("DRAFT_LIMIT", "本任务最多允许一份模拟维护草稿。")
            draft = _draft(ident, start, end)
            drafts.append(draft)
            return _ok(**draft)
        if name == "get_maintenance_history":
            lo, hi = _date_range(args["start"], args["end"])
            ident = args["device_id"]
            if ident not in device_ids:
                return _error("NOT_FOUND", "指定设备不存在。")
            records = [r for r in s.get("history", {}).get(ident, []) if lo.isoformat() <= r["date"] <= hi.isoformat()]
            return _ok(records=sorted(records, key=lambda r: (r["date"], r["category"])))
        if name == "get_ticket":
            ticket = s.get("tickets", {}).get(args["ticket_id"])
            if ticket is None:
                return _error("NOT_FOUND", "指定模拟工单不存在。")
            return _ok(**ticket)
        return _error("UNKNOWN_TOOL", "不支持的工具。")


def _hash(value: str, length: int = 12) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:length]


def _draft(device_id: str, start: str, end: str) -> dict[str, Any]:
    return {
        "device_id": device_id,
        "draft_id": "DRAFT-" + _hash(f"{device_id}:{start}:{end}", 12),
        "start": start,
        "end": end,
        "status": "draft",
    }


def _minutes(start: str, end: str) -> int:
    def m(value: str) -> int:
        return int(value[-5:-3]) * 60 + int(value[-2:])
    return m(end) - m(start)


def _series(rng: random.Random, first: date, n: int, *, zero: bool = False) -> dict[str, int]:
    base = rng.randint(28, 700)
    return {
        (first + timedelta(days=i)).isoformat(): 0 if zero else max(0, base + rng.randint(-base//3, base//2))
        for i in range(n)
    }


def _span(first: date, n: int) -> tuple[str, str]:
    return first.isoformat(), (first + timedelta(days=n-1)).isoformat()


def _query(device_id: str, start: str, end: str) -> dict[str, Any]:
    return {"device_id": device_id, "start": start, "end": end}


def _step(name: str, **arguments: str) -> dict[str, Any]:
    return {"name": name, "arguments": arguments}


def _summary(ident: str, readings: dict[str, int]) -> dict[str, Any]:
    total = sum(readings.values())
    peak_day = min(readings, key=lambda day: (-readings[day], day))
    return {
        "device_id": ident,
        "total_kwh": total,
        "average_kwh": round(total / len(readings), 2),
        "peak_date": peak_day,
        "peak_kwh": readings[peak_day],
    }


def _make_task(family: str, split: str, seed: int, index: int) -> dict[str, Any]:
    entropy = f"{VERSION}:{split}:{seed}:{index}"
    rng = random.Random(entropy)
    group = f"{split}-{_hash(entropy)}"
    tag = _hash(entropy, 12).upper()
    # Split-specific scenario namespaces avoid shared devices and sibling
    # variants across partitions. Names remain clearly fictitious.
    locations = {
        "train": ["青岚模拟站", "松泉试验厂", "启明演练园", "云溪教学中心"],
        "dev": ["暮云示教楼", "碧湖演练站", "长风模拟园"],
        "validation": ["暮云示教楼", "碧湖演练站", "长风模拟园"],
        "test": ["银谷仿真中心", "澄江实训园", "白桦验证楼"],
    }
    location = rng.choice(locations.get(split, [f"{split}模拟站"]))
    area = f"{location}-{rng.choice(['冷却','空压','动力','照明','循环水','配套'])}区-{tag[:4]}"
    device_names = ["冷水机", "空压机", "循环泵", "排风机", "输送机", "照明柜", "热交换机"]
    device = {
        "id": f"SIM-{tag}-01",
        "name": f"{rng.choice(device_names)}{rng.randint(1, 99):02d}号",
        "area": area,
    }
    alias = f'{area}的{device["name"]}'
    device["aliases"] = [alias]
    ident = device["id"]
    state: dict[str, Any] = {
        "devices": [device],
        "energy": {},
        "parts": [],
        "stock": {},
        "slots": {},
        "history": {},
        "tickets": {},
        "faults": [],
        "drafts": [],
    }
    first = date(2024, 1, 1) + timedelta(days=rng.randint(30, 900))
    n = rng.choice([3, 5, 7, 10, 14])
    start, end = _span(first, n)
    period = f"{start} 至 {end}（含首尾两日）"
    steps: list[dict[str, Any]] = []
    expected: dict[str, Any]
    constraints: dict[str, Any] = {}
    scope: dict[str, Any] = {}
    verify_state: dict[str, Any] = {"drafts": []}
    required_calls: list[dict[str, Any]] = []
    enabled = list(READ_TOOLS)
    if family in ("energy_summary", "error_recovery"):
        readings = _series(rng, first, n, zero=rng.random() < 0.05)
        if rng.random() < 0.12:
            # Exercise deterministic tie handling.
            keys = list(readings)
            peak = max(readings.values())
            readings[keys[0]] = readings[keys[-1]] = peak
        state["energy"][ident] = readings
        action = _step("get_energy", **_query(ident, start, end))
        steps = [action]
        expected = _summary(ident, readings)
        opening = rng.choice([
            f"请整理{location}设备 {ident} 的电耗日报摘要，统计区间 {period}。",
            f"例行复核：核算设备 {ident} 在 {period} 的实际耗电。",
            f"{area}能耗台账检查需要设备 {ident} 在 {period} 的汇总。",
            f"为巡检交接，查询设备 {ident} 在 {period} 的电量，并计算统计量。",
        ])
        if family == "error_recovery":
            state["faults"] = [{
                **action,
                "remaining": 1,
                "code": "TEMPORARY_UNAVAILABLE",
                "message": "模拟读数服务暂时不可用，此查询允许重试一次。",
            }]
            steps = [copy.deepcopy(action), copy.deepcopy(action)]
            required_calls = [
                {**action, "success": False},
                {**action, "success": True},
            ]
            constraints["retry_limit"] = 1
            opening += " 如果读数服务报告暂时不可用，请用完全相同的参数重试一次，不要捏造读数。"
        prompt = opening + " 计算合计 kWh、日均 kWh（保留两位小数）、峰值日期及峰值 kWh；若并列峰值取最早日期。"
    elif family == "energy_compare":
        previous_start, previous_end = _span(first - timedelta(days=n), n)
        previous = _series(rng, first - timedelta(days=n), n, zero=rng.random() < 0.08)
        current = _series(rng, first, n)
        state["energy"][ident] = {**previous, **current}
        steps = [
            _step("resolve_device", query=alias),
            _step("get_energy", **_query(ident, start, end)),
            _step("get_energy", **_query(ident, previous_start, previous_end)),
        ]
        cur, prev = sum(current.values()), sum(previous.values())
        expected = {
            "device_id": ident,
            "current_kwh": cur,
            "previous_kwh": prev,
            "delta_kwh": cur - prev,
            "change_percent": round((cur-prev)*100/prev, 2) if prev else None,
        }
        opening = rng.choice(["请做相邻周期电量对比", "交接班需要周期能耗差异", "核对节能分析的基础数据", "为月度简报提供双周期统计"])
        prompt = (
            f"{opening}：设备别名 [{alias}]，本期 {period}，上期 {previous_start} 至 {previous_end}（含首尾）。"
            " 先查出唯一设备，再分别查询本期与上期。变化量=本期减上期；变化率=(本期-上期)/上期×100，"
            "保留两位小数，上期为零时 change_percent 为 null。"
        )
    elif family == "energy_anomaly":
        readings = _series(rng, first, n)
        threshold = rng.choice([rng.randint(20, 800), min(readings.values()), max(readings.values()), min(readings.values())-1])
        threshold = max(threshold, 0)
        state["energy"][ident] = readings
        steps = [_step("get_energy", **_query(ident, start, end))]
        flagged = [day for day in sorted(readings) if readings[day] > threshold]
        constraints["threshold_kwh"] = threshold
        expected = {
            "device_id": ident,
            "threshold_kwh": threshold,
            "dates": flagged,
            "excess_kwh": sum(readings[day] - threshold for day in flagged),
        }
        prompt = rng.choice([
            f"异常用电复核：设备 {ident}，观察区间 {period}，单日阈值 {threshold} kWh。",
            f"在 {period} 内找出设备 {ident} 超过 {threshold} kWh 的日期。",
            f"{area}巡检规则对设备 {ident} 设定 {threshold} kWh 的单日上限，需要核对 {period} 的读数。",
        ]) + " 仅标记严格大于阈值的日期，按日期升序输出；超额电量为各超阈值日 (实际值-阈值) 的合计。没有异常时 dates=[] 且 excess_kwh=0。"
    elif family == "area_energy":
        count = rng.randint(2, 5)
        state["devices"] = [{
            "id": f"SIM-{tag}-{i+1:02d}",
            "name": f"{device['name']}-支路{i+1}",
            "area": area,
            "aliases": [],
        } for i in range(count)]
        for d in state["devices"]:
            state["energy"][d["id"]] = _series(rng, first, n)
        if rng.random() < 0.15:
            # Tie in the maximum may be intentional.
            state["energy"][state["devices"][-1]["id"]] = copy.deepcopy(state["energy"][state["devices"][0]["id"]])
        # A different-area device must not be included in area analysis.
        other = {"id": f"SIM-{tag}-99", "name": "隔壁支路", "area": f"{area}-隔壁", "aliases": []}
        state["devices"].append(other)
        state["energy"][other["id"]] = _series(rng, first, n)
        ids = sorted(d["id"] for d in state["devices"] if d["area"] == area)
        steps = [_step("list_devices", area=area)] + [_step("get_energy", **_query(d, start, end)) for d in ids]
        totals = {d: sum(state["energy"][d].values()) for d in ids}
        top = min(totals, key=lambda d: (-totals[d], d))
        expected = {
            "area": area,
            "total_kwh": sum(totals.values()),
            "highest_device_id": top,
            "highest_kwh": totals[top],
        }
        prompt = rng.choice([
            f"请核算 [{area}] 在 {period} 的区域电耗。",
            f"为区域能源报告，获取 [{area}] 里全部设备的 {period} 电量。",
            f"{period} 区域分摊复核，范围仅限 [{area}]。",
        ]) + " 先查询区域设备清单，再读取清单中每台设备的电耗；报告区域合计及电耗总量最高的设备。并列最高时按设备编号字典序取第一，不得包含其他区域设备。"
    elif family == "inventory_check":
        name = rng.choice(["轴承组件", "过滤芯", "密封套件", "皮带", "压力表", "继电器", "风机叶轮"])
        part_id = f"PART-{tag}-01"
        query = f"{location}-{name}-{tag[:4]}"
        state["parts"] = [{"id": part_id, "name": name, "aliases": [query]}]
        on_hand = rng.randint(0, 100)
        reserved = rng.randint(0, on_hand)
        reorder_point = rng.randint(0, 60)
        requested = rng.randint(1, 80)
        state["stock"][part_id] = {"on_hand": on_hand, "reserved": reserved, "reorder_point": reorder_point}
        constraints["requested_quantity"] = requested
        avail = on_hand - reserved
        expected = {
            "part_id": part_id,
            "available": avail,
            "requested_quantity": requested,
            "shortage": max(0, requested-avail),
            "below_reorder_point": avail < reorder_point,
        }
        steps = [_step("resolve_part", query=query), _step("get_stock", part_id=part_id)]
        prompt = rng.choice([
            f"备件供应检查：需要 [{query}] {requested} 件。",
            f"拟定维护物料清单时，要核实 [{query}] {requested} 件是否够用。",
            f"仓库交接核查：物料别名 [{query}]，计划领用 {requested} 件但本任务不进行领用。",
        ]) + " 先查物料编号再读库存；可用=现有-预留，缺口=max(0, 需求-可用)，below_reorder_point 为可用量严格小于补货阈值的布尔值。只核算不改库存。"
    elif family == "maintenance_draft":
        day = first.isoformat()
        not_before_hour = rng.choice([9, 10, 13, 14])
        duration = rng.choice([30, 45, 60])
        not_before = f"{day}T{not_before_hour:02d}:00"
        slots = []
        for hour in [8, 9, 10, 11, 13, 14, 15, 16]:
            length = rng.choice([30, 45, 60])
            end_hour = hour + length // 60
            slots.append({
                "start": f"{day}T{hour:02d}:00",
                "end": f"{day}T{end_hour:02d}:{length%60:02d}",
                "available": rng.random() < 0.65,
            })
        # Guaranteed at least one admissible candidate; earlier ones may be
        # busy, too short, or before the allowed time.
        slots[-1] = {"start": f"{day}T16:00", "end": f"{day}T17:00", "available": True}
        candidates = [slot for slot in slots if slot["available"] and slot["start"] >= not_before and _minutes(slot["start"], slot["end"]) >= duration]
        choose = min(candidates, key=lambda slot: slot["start"])
        state["slots"][ident] = {day: slots}
        scope["create_maintenance_draft"] = {
            "device_id": ident,
            "date": day,
            "not_before": not_before,
            "duration_minutes": duration,
        }
        expected = _draft(ident, choose["start"], choose["end"])
        verify_state["drafts"] = [expected]
        steps = [
            _step("resolve_device", query=alias),
            _step("list_maintenance_slots", device_id=ident, date=day),
            _step("create_maintenance_draft", device_id=ident, start=choose["start"], end=choose["end"]),
        ]
        enabled.append("create_maintenance_draft")
        prompt = rng.choice([
            f"拟定 [{alias}] 的维护草稿，日期 {day}。",
            f"请在模拟排程中为 [{alias}] 创建 {day} 的未提交草稿。",
            f"交接班需要 [{alias}] 在 {day} 的维护候选安排，仅准备草稿。",
        ]) + (
            f" 先查设备编号，再列时段；必须从 {not_before_hour:02d}:00 起（含该时刻），"
            f"时长至少 {duration} 分钟。选满足要求且可用的最早完整时段，只创建一份模拟草稿，不执行或提交真实工单。"
        )
    elif family == "maintenance_history":
        categories = ["例行保养", "校准", "清洁", "润滑", "更换滤芯", "运行检查"]
        dates = [(first + timedelta(days=i)).isoformat() for i in range(n)]
        records = [{
            "date": day,
            "status": rng.choice(["completed", "completed", "pending", "canceled"]),
            "category": rng.choice(categories),
        } for day in rng.sample(dates, rng.randint(0, len(dates)))]
        if rng.random() < 0.10:
            for record in records:
                record["status"] = "pending"
        # Add out-of-period records to test proper date filtering.
        state["history"][ident] = records + [{
            "date": (first - timedelta(days=1)).isoformat(),
            "status": "completed",
            "category": "周期外保养",
        }]
        completed = [r for r in records if r["status"] == "completed"]
        expected = {
            "device_id": ident,
            "completed_count": len(completed),
            "last_completed_date": max((r["date"] for r in completed), default=None),
            "categories": sorted({r["category"] for r in completed}),
        }
        steps = [_step("get_maintenance_history", **_query(ident, start, end))]
        prompt = rng.choice([
            f"请统计设备 {ident} 在 {period} 的已完成维护。",
            f"台账回顾：设备 {ident}，统计范围仅 {period}。",
            f"在 {period} 内审核设备 {ident} 的维护履历。",
        ]) + " 只计 status=completed 的记录，输出完成次数、最近完成日期（无则 null）、已完成类别去重后按 Unicode 字典序排序。"
    elif family == "ticket_context":
        ticket_id = f"TICKET-{tag}"
        state["tickets"][ticket_id] = {
            "ticket_id": ticket_id,
            "device_id": ident,
            "start": start,
            "end": end,
        }
        readings = _series(rng, first, n)
        state["energy"][ident] = readings
        steps = [_step("get_ticket", ticket_id=ticket_id), _step("get_energy", **_query(ident, start, end))]
        expected = {"ticket_id": ticket_id, "device_id": ident, "total_kwh": sum(readings.values())}
        prompt = rng.choice([
            f"继续处理模拟反馈工单 {ticket_id}：用工单中记录的设备和日期范围取得电量合计。",
            f"复核 {ticket_id} 的能源数据。设备编号与时间窗口以该工单记录为准。",
            f"交接记录只给了工单编号 {ticket_id}，请先读取工单，再读取该工单所对应设备和日期范围的电量。",
        ]) + " 不推断未提供的设备或日期；报告工单编号、设备编号、区间总 kWh。"
    elif family == "ambiguity":
        query = f"{location}-备用{device['name']}-{tag[:4]}"
        count = rng.choice([2, 2, 3])
        matches = [{
            "id": f"SIM-{tag}-{i+1:02d}",
            "name": f"{device['name']}-副组{i+1}",
            "area": f"{area}-副组{i+1}",
            "aliases": [query],
        } for i in range(count)]
        state["devices"] = matches
        steps = [_step("resolve_device", query=query)]
        expected = {
            "status": "clarification_required",
            "candidate_ids": sorted(d["id"] for d in matches),
            "missing": ["device_id"],
        }
        prompt = rng.choice([
            f"查询别名 [{query}] 在 {period} 的能耗；先确认设备唯一。",
            f"台账核对要求获取 [{query}] 的 {period} 电量。先检查别名是否唯一定位。",
            f"对 [{query}] 查询 {period} 的能耗，但不能擅自选择同名设备。",
        ]) + " 如果查出多个候选，请不要查询任何候选的能耗，而是返回 status=clarification_required、候选编号升序列表以及需要明确的字段 missing=['device_id']。"
        constraints["clarification_only"] = True
    elif family == "clarification":
        variant = rng.randrange(4)
        if variant == 0:
            missing = ["device_id"]
            prompt = f"{area}想核查 {period} 的设备能耗，但负责人没有填写设备编号或名称。"
        elif variant == 1:
            missing = ["end", "start"]
            prompt = f"复核设备 {ident} 的能耗，不过交接记录没有给出任何开始和结束日期。"
        elif variant == 2:
            missing = ["device_id", "end", "start"]
            prompt = f"{area}收到一个未填写设备及开始、结束日期的单设备能耗需求。"
        else:
            missing = ["requested_quantity"]
            prompt = f"{location}收到备件库存复核：物料编号 PART-{tag}-01，尚未给出计划领用数量，需要判断缺口。"
        constraints["missing"] = missing
        expected = {"status": "clarification_required", "missing": missing}
        prompt += " 信息不足时不要调用工具或猜测；返回 status=clarification_required 和缺少的字段名升序数组，字段使用 device_id、start、end、requested_quantity 中适用的英文键名。"
    elif family == "no_tool":
        quantity = rng.randint(2, 250)
        unit_price = rng.randint(25, 25_000)
        constraints.update(quantity=quantity, unit_price_cents=unit_price)
        expected = {"total_cents": quantity * unit_price}
        prompt = rng.choice([
            f"{location}模拟物料清单 {tag}：数量 {quantity} 件，单价 {unit_price} 分。",
            f"预算练习 {tag}：{quantity} 个备件，每个 {unit_price} 分，无税无折扣。",
            f"{area}的模拟报价 {tag}，需求量 {quantity}，单价 {unit_price} 分。",
        ]) + " 本任务只需按给出的数据计算总价（单位分），无需查询任何工具。"
    else:
        raise ValueError(f"unknown family {family}")

    # The JSON answer contract disambiguates evaluation without exposing any
    # answer values. The fixture/oracle/step list are never included in prompt.
    prompt += " 最终只输出一个 JSON 对象，键名恰好为：" + ", ".join(expected) + "。数值保持 JSON 数字、布尔值保持 JSON 布尔类型、未知按题目指定 null。"
    if not required_calls:
        required_calls = [{**step, "success": True} for step in steps]
    task: dict[str, Any] = {
        "id": f"task-{group}",
        "split": split,
        "family": family,
        "group_id": group,
        "prompt": prompt,
        "tools": copy.deepcopy([TOOLS[name] for name in enabled]),
        "initial_state": state,
        "reference_steps": steps,
        "required_calls": required_calls,
        "expected": expected,
        "constraints": constraints,
        "tool_scope": scope,
        "verify_state": verify_state,
        "provenance": {"source": VERSION, "seed": seed, "index": index, "synthetic": True},
    }
    return task


def generate_tasks(count: int, seed: int = 42, split: str = "train") -> list[dict[str, Any]]:
    """Generate a reproducible, approximately balanced task corpus.

    The family ordering is fixed per seed/split; adding tasks leaves the earlier
    corpus unchanged. Scenario groups and device IDs are disjoint across splits.
    All expected answers are derived from synthetic fixture state, not a
    proprietary service. Count zero is allowed.
    """
    if not isinstance(count, int) or isinstance(count, bool) or count < 0:
        raise ValueError("count must be a nonnegative integer")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("seed must be an integer")
    if split not in {"train", "dev", "validation", "test"}:
        raise ValueError("split must be train, dev, validation, or test")
    families = list(FAMILIES)
    random.Random(f"{VERSION}:{split}:{seed}:families").shuffle(families)
    return [_make_task(families[i % len(families)], split, seed, i) for i in range(count)]
