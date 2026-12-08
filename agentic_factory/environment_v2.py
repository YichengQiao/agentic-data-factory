"""Versioned offline enterprise simulator; extends the original read-only tools.

All fixtures are invented. The only mutable effect is a task-local draft.
No tools access arbitrary files, execute code, or connect to a service.
The general calculator interprets a small bounded decimal arithmetic grammar.
"""
from __future__ import annotations

import ast
from copy import deepcopy
from datetime import datetime, timedelta
from decimal import Decimal, DecimalException, ROUND_HALF_UP, localcontext
from typing import Any, Mapping

from .environment import (
    TaskEnvironment, TOOLS as V1_TOOLS, _tool, _ok, _error, _hash,
    _date_range, _canonical_date,
)

VERSION = "planning-synthetic-v2"
TOOLS = {
    spec["function"]["name"]: spec
    for spec in [
        _tool("calculate", "计算十进制四则运算；支持括号和 round(表达式,0到6位小数)，四舍五入，返回 value 十进制字符串。", expression="不超过160字符的数字、四则运算、括号或round表达式"),
        _tool("get_tariff", "读取指定区域日期闭区间逐日电价（分/kWh）。", area="完整区域名称", start="起始日期 YYYY-MM-DD", end="结束日期 YYYY-MM-DD"),
        _tool("get_production", "读取设备逐日产量及其中不合格件数。", device_id="设备编号", start="起始日期 YYYY-MM-DD", end="结束日期 YYYY-MM-DD"),
        _tool("get_purchase_request", "读取模拟采购申请中的物料别名、需求量、预算及最长到货天数。", request_id="采购申请编号"),
        _tool("list_vendor_offers", "获取模拟备件报价，包括供货上限、起订量、含运费成本参数、审批状态和到货天数。", part_id="备件编号"),
        _tool("list_team_slots", "查询模拟维修团队某日的可用时段。", team_id="团队编号", date="当地日期 YYYY-MM-DD"),
        _tool("create_joint_draft", "只创建当前模拟任务内一份未提交的设备+团队维护草稿；先查询两方可用时段，不会预约真实资源。", device_id="设备编号", team_id="团队编号", start="开始 YYYY-MM-DDTHH:MM", end="结束 YYYY-MM-DDTHH:MM"),
        _tool("get_backup_energy", "主电表报告缺测后，读取同一设备同一日期范围的模拟备份读数。", device_id="设备编号", start="开始日期 YYYY-MM-DD", end="结束日期 YYYY-MM-DD"),
        _tool("get_transfer_request", "读取模拟调拨请求，包括物料别名、目标库、需求量和最晚到达天数。", request_id="调拨请求编号"),
        _tool("get_warehouse_stock", "返回指定备件各模拟仓库的库存、预留、安全库存、可调拨标记及到目标库的到达天数。", part_id="备件编号"),
        _tool("get_service_case", "读取模拟报修报价：设备别名及区域、故障日期、类别、材料及工时费用（分）。", case_id="报修案例编号"),
        _tool("get_warranty", "读取设备模拟保修条款：有效期、类别、报销比例、免赔额、限额及保养要求。", device_id="设备编号"),
    ]
}
ALL_TOOLS = {**V1_TOOLS, **TOOLS}
_ALLOWED_CALC_CHARS = set("0123456789.+-*/(), round")
_MAGNITUDE = Decimal("1e15")


def _bounded(number: Decimal) -> Decimal:
    if not number.is_finite() or abs(number) > _MAGNITUDE:
        raise ValueError("计算结果超出允许数值范围")
    return number


def calculate(expression: str) -> str:
    """Exact bounded decimal arithmetic, no eval, arbitrary names or code."""
    expression = expression.strip()
    if not expression or len(expression) > 160 or any(ch not in _ALLOWED_CALC_CHARS for ch in expression):
        raise ValueError("仅允许有限十进制四则运算语法")
    try:
        tree = ast.parse(expression, mode="eval")
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise ValueError("计算表达式语法错误") from exc
    if len(list(ast.walk(tree))) > 96:
        raise ValueError("计算表达式过于复杂")

    def visit(node: ast.AST, depth: int = 0) -> Decimal:
        if depth > 24:
            raise ValueError("计算嵌套过深")
        nxt = depth + 1
        if isinstance(node, ast.Constant) and type(node.value) in {int, float}:
            literal = ast.get_source_segment(expression, node)
            if literal is None or len(literal.replace(".", "")) > 18:
                raise ValueError("数值字面量太长")
            return _bounded(Decimal(literal))
        if isinstance(node, ast.UnaryOp) and type(node.op) in {ast.UAdd, ast.USub}:
            v = visit(node.operand, nxt)
            return _bounded(v if isinstance(node.op, ast.UAdd) else -v)
        if isinstance(node, ast.BinOp) and type(node.op) in {ast.Add, ast.Sub, ast.Mult, ast.Div}:
            a, b = visit(node.left, nxt), visit(node.right, nxt)
            if isinstance(node.op, ast.Add):
                return _bounded(a + b)
            if isinstance(node.op, ast.Sub):
                return _bounded(a - b)
            if isinstance(node.op, ast.Mult):
                return _bounded(a * b)
            if not b:
                raise ValueError("除数不能为零")
            return _bounded(a / b)
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "round"
                and len(node.args) == 2 and not node.keywords
                and isinstance(node.args[1], ast.Constant) and type(node.args[1].value) is int
                and 0 <= node.args[1].value <= 6):
            return _bounded(visit(node.args[0], nxt).quantize(Decimal(1).scaleb(-node.args[1].value), rounding=ROUND_HALF_UP))
        raise ValueError("计算仅允许数字、四则运算和有限 round")

    try:
        with localcontext() as ctx:
            ctx.prec = 42
            value = visit(tree.body)
            # Exact decimal string; suppress insignificant zeros and -0.
            return format(value.normalize(), "f") if value else "0"
    except (DecimalException, OverflowError) as exc:
        raise ValueError("计算超出允许精度或范围") from exc


def minute(value: str) -> datetime:
    result = datetime.fromisoformat(value)
    if result.strftime("%Y-%m-%dT%H:%M") != value:
        raise ValueError("时段必须使用 YYYY-MM-DDTHH:MM 格式")
    return result


def candidate_window(device_slots: list[dict], team_slots: list[dict],
                     not_before: str, duration_minutes: int) -> dict | None:
    """Earliest feasible exact-duration overlap of two synthetic calendars."""
    earliest = minute(not_before)
    duration = timedelta(minutes=duration_minutes)
    options = []
    for a in device_slots:
        if not a["available"]:
            continue
        for b in team_slots:
            if not b["available"]:
                continue
            start = max(minute(a["start"]), minute(b["start"]), earliest)
            end = min(minute(a["end"]), minute(b["end"]))
            if start + duration <= end:
                options.append((start, start + duration))
    if not options:
        return None
    start, end = min(options)
    return {"start": start.strftime("%Y-%m-%dT%H:%M"), "end": end.strftime("%Y-%m-%dT%H:%M")}


def joint_draft(device_id: str, team_id: str, start: str, end: str) -> dict:
    return {"device_id": device_id, "team_id": team_id, "start": start,
            "end": end, "draft_id": "JOINT-DRAFT-" + _hash(f"{device_id}:{team_id}:{start}:{end}", 16),
            "status": "draft"}


class TaskEnvironmentV2(TaskEnvironment):
    """V1-compatible, resettable extended business simulation."""
    def __init__(self, task: Mapping[str, Any]):
        if task.get("environment_version") != VERSION:
            raise ValueError("V2 task environment version mismatch")
        super().__init__(dict(task))
        self._missing_primary: set[tuple[str, str, str]] = set()
        self._device_slot_reads: set[tuple[str, str]] = set()
        self._team_slot_reads: set[tuple[str, str]] = set()

    def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(name, str):
            return _error("UNKNOWN_TOOL", "该任务没有这个工具。")
        # V1 read tools retain their exact prior schema and dispatch behavior.
        if name in V1_TOOLS:
            result = super().call(name, arguments)
            if name == "get_energy" and result.get("error", {}).get("code") == "MISSING_DATA":
                key = (arguments["device_id"], arguments["start"], arguments["end"])
                self._missing_primary.add(key)
            if name == "list_maintenance_slots" and result.get("ok") is True:
                self._device_slot_reads.add((arguments["device_id"], arguments["date"]))
            return result
        if name not in self._allowed or name not in TOOLS:
            return _error("UNKNOWN_TOOL", "该任务没有这个工具。")
        schema = TOOLS[name]["function"]["parameters"]
        if (not isinstance(arguments, dict) or set(arguments) != set(schema["required"])
                or any(not isinstance(v, str) or not v.strip() or len(v) > 200 for v in arguments.values())):
            return _error("INVALID_ARGUMENTS", "必填参数缺失、含未知项或不是非空字符串。")
        try:
            return deepcopy(self._dispatch_v2(name, arguments))
        except ValueError as exc:
            return _error("INVALID_EXPRESSION" if name == "calculate" else "INVALID_ARGUMENTS", str(exc))

    def _series(self, collection: str, ident: str, start: str, end: str, field: str | None = None):
        lo, hi = _date_range(start, end)
        data = self.state.get(collection, {}).get(ident, {})
        days = [(lo + timedelta(days=i)).isoformat() for i in range((hi-lo).days+1)]
        if any(day not in data for day in days):
            return None
        if field is None:
            return [{"date": day, **data[day]} for day in days]
        return [{"date": day, field: data[day]} for day in days]

    def _dispatch_v2(self, name: str, args: dict[str, str]) -> dict[str, Any]:
        s = self.state
        if name == "calculate":
            return _ok(value=calculate(args["expression"]))
        if name == "get_tariff":
            rates = self._series("tariffs", args["area"], args["start"], args["end"], "cents_per_kwh")
            if rates is None:
                return _error("MISSING_DATA", "指定区域日期范围电价缺失。")
            return _ok(area=args["area"], rates=rates)
        if name == "get_production":
            records = self._series("production", args["device_id"], args["start"], args["end"])
            if records is None:
                return _error("MISSING_DATA", "指定设备日期范围产量缺失。")
            return _ok(device_id=args["device_id"], records=records)
        if name in {"get_purchase_request", "get_transfer_request", "get_service_case", "get_warranty"}:
            collection, key = {
                "get_purchase_request": ("purchase_requests", "request_id"),
                "get_transfer_request": ("transfer_requests", "request_id"),
                "get_service_case": ("service_cases", "case_id"),
                "get_warranty": ("warranties", "device_id"),
            }[name]
            record = s.get(collection, {}).get(args[key])
            if record is None:
                return _error("NOT_FOUND", "指定模拟记录不存在。")
            return _ok(**record)
        if name in {"list_vendor_offers", "get_warehouse_stock"}:
            collection, key, id_key = {
                "list_vendor_offers": ("vendor_offers", "offers", "vendor_id"),
                "get_warehouse_stock": ("warehouse_stock", "warehouses", "warehouse_id"),
            }[name]
            entries = s.get(collection, {}).get(args["part_id"])
            if entries is None:
                return _error("NOT_FOUND", "指定模拟物料记录不存在。")
            return _ok(part_id=args["part_id"], **{key: sorted(entries, key=lambda row: row[id_key])})
        if name == "list_team_slots":
            day = _canonical_date(args["date"]).isoformat()
            slots = s.get("team_slots", {}).get(args["team_id"], {}).get(day)
            if slots is None:
                return _error("NOT_FOUND", "指定模拟维修团队排程不存在。")
            self._team_slot_reads.add((args["team_id"], day))
            return _ok(team_id=args["team_id"], slots=sorted(slots, key=lambda row: row["start"]))
        if name == "get_backup_energy":
            key = (args["device_id"], args["start"], args["end"])
            if key not in self._missing_primary:
                return _error("BACKUP_NOT_REQUIRED", "必须先读取同设备同日期范围的主电表并收到缺测结果。")
            readings = self._series("backup_energy", *key, "kwh")
            if readings is None:
                return _error("MISSING_DATA", "指定备份读数亦缺失。")
            return _ok(device_id=key[0], source="backup", readings=readings)
        if name == "create_joint_draft":
            scope = self._scope.get(name)
            if not scope or args["device_id"] != scope["device_id"] or args["team_id"] != scope["team_id"]:
                return _error("OUT_OF_SCOPE", "本任务未授权该设备及团队的模拟草稿。")
            start, end = minute(args["start"]), minute(args["end"])
            day = scope["date"]
            if ((args["device_id"], day) not in self._device_slot_reads
                    or (args["team_id"], day) not in self._team_slot_reads):
                return _error("PREREQUISITE", "需要先实际查询设备和团队的候选时段。")
            if (start.date().isoformat() != day or end.date().isoformat() != day
                    or start < minute(scope["not_before"])
                    or end-start != timedelta(minutes=scope["duration_minutes"])):
                return _error("OUT_OF_SCOPE", "所选时长或日期违反本任务草稿范围。")
            ds = s.get("slots", {}).get(args["device_id"], {}).get(day, [])
            ts = s.get("team_slots", {}).get(args["team_id"], {}).get(day, [])
            def covers(slots):
                return any(slot["available"] and minute(slot["start"]) <= start and minute(slot["end"]) >= end for slot in slots)
            if not covers(ds) or not covers(ts):
                return _error("SLOT_UNAVAILABLE", "设备与团队没有共同可用时段。")
            draft = joint_draft(**args)
            drafts = s.setdefault("joint_drafts", [])
            if drafts:
                if drafts == [draft]:
                    return _ok(**draft)
                return _error("DRAFT_LIMIT", "本任务最多一份模拟联合维护草稿。")
            drafts.append(draft)
            return _ok(**draft)
        return _error("UNKNOWN_TOOL", "不支持的模拟工具。")


def environment_for_task(task: Mapping[str, Any]) -> TaskEnvironment:
    """Explicit version dispatch, preserving existing v1 task semantics."""
    version = task.get("environment_version")
    if version == VERSION:
        return TaskEnvironmentV2(task)
    if version == "planning-synthetic-v3":
        from .environment_v3 import TaskEnvironmentV3
        return TaskEnvironmentV3(task)
    if version is None or version == "planning-synthetic-v1":
        return TaskEnvironment(dict(task))
    raise ValueError(f"unknown task environment_version: {version!r}")
