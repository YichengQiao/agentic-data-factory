"""Observed-data rule policy for the V2 synthetic enterprise families.

Reference answers are derived from actual mock observations and public task
constraints. The private expected answer is never read by this module.
Pure business rules are also used against generator fixtures to build oracles.
"""
from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal, ROUND_HALF_UP
from fractions import Fraction
from typing import Any, Mapping, Sequence

from .environment_v2 import candidate_window, joint_draft

REFERENCE_POLICY_VERSION = "enterprise-synthetic-rule-policy-v2"


def half_up(value: Fraction | Decimal | int, digits: int) -> int | float:
    if isinstance(value, Fraction):
        decimal = Decimal(value.numerator) / Decimal(value.denominator)
    else:
        decimal = Decimal(value)
    result = decimal.quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)
    return int(result) if digits == 0 else float(result)


def matching_device(matches: Sequence[dict], area: str) -> list[dict]:
    return sorted([d for d in matches if d["area"] == area], key=lambda d:d["id"])


def invoice_answer(energy: dict, tariff: dict, budget_cents: int) -> dict:
    readings = {r["date"]: r["kwh"] for r in energy["readings"]}
    rates = {r["date"]: r["cents_per_kwh"] for r in tariff["rates"]}
    if readings.keys() != rates.keys() or not readings:
        raise ValueError("inconsistent meter/tariff date coverage")
    costs = {day: readings[day]*rates[day] for day in readings}
    peak = min(costs, key=lambda d: (-costs[d], d))
    total = sum(costs.values())
    return {"device_id":energy["device_id"],"area":tariff["area"],"total_kwh":sum(readings.values()),
            "total_cost_cents":total,"highest_cost_date":peak,"highest_cost_cents":costs[peak],
            "over_budget":total > budget_cents}


def efficiency_answer(area: str, devices: Sequence[dict], energies: Mapping[str,dict],
                      production: Mapping[str,dict], limit: str) -> dict:
    ratios: dict[str,Fraction] = {}
    zero = []
    for item in devices:
        ident = item["id"]
        energy = sum(x["kwh"] for x in energies[ident]["readings"])
        good = sum(x["units"]-x["rejected_units"] for x in production[ident]["records"])
        if good == 0:
            zero.append(ident)
        else:
            ratios[ident] = Fraction(energy,good)
    ranked = sorted(ratios,key=lambda d:(ratios[d],d))
    best = ranked[0] if ranked else None
    threshold = Fraction(limit)
    return {"area":area,"ranked_device_ids":ranked,"best_device_id":best,
            "best_kwh_per_unit":half_up(ratios[best],3) if best else None,
            "zero_output_device_ids":sorted(zero),
            "over_limit_device_ids":sorted(d for d,r in ratios.items() if r>threshold)}


def purchase_answer(req: dict, stock: dict, offers: Sequence[dict]) -> dict:
    avail = stock["on_hand"]-stock["reserved"]
    shortage = max(0,req["quantity"]-avail)
    eligible = []
    if shortage:
        for offer in offers:
            quantity = max(shortage,offer["min_order"])
            cost = quantity*offer["unit_price_cents"] + offer["shipping_cents"]
            if (offer["approved"] and offer["lead_days"] <= req["max_lead_days"]
                    and quantity <= offer["available_qty"] and cost <= req["budget_cents"]):
                eligible.append((cost,offer["lead_days"],offer["vendor_id"],quantity))
    chosen = min(eligible) if eligible else None
    return {"request_id":req["request_id"],"part_id":stock["part_id"],"available_qty":avail,
            "shortage_qty":shortage,"status":"already_sufficient" if not shortage else "selected" if chosen else "no_eligible_offer",
            "eligible_vendor_ids":sorted(x[2] for x in eligible),"vendor_id":chosen[2] if chosen else None,
            "order_qty":chosen[3] if chosen else 0,"total_cost_cents":chosen[0] if chosen else 0,
            "budget_remaining_cents":req["budget_cents"]-(chosen[0] if chosen else 0)}


def window_answer(ticket: dict, device_id: str, device_slots: list[dict], team_slots: list[dict],
                  observed_draft: dict | None = None) -> dict:
    slot = candidate_window(device_slots,team_slots,ticket["not_before"],ticket["duration_minutes"])
    if slot is None:
        if observed_draft is not None:
            raise ValueError("reference draft exists without common availability")
        return {"ticket_id":ticket["ticket_id"],"device_id":device_id,"team_id":ticket["team_id"],
                "start":None,"end":None,"draft_id":None,"status":"unavailable"}
    draft = joint_draft(device_id,ticket["team_id"],slot["start"],slot["end"])
    if observed_draft is not None and any(observed_draft.get(k)!=v for k,v in draft.items()):
        raise ValueError("observed draft is inconsistent with the earliest joint window")
    return {"ticket_id":ticket["ticket_id"],**draft}


def fallback_answer(energy: dict, retry_count: int) -> dict:
    readings=energy["readings"]
    total=sum(r["kwh"] for r in readings)
    peak=min(readings,key=lambda r:(-r["kwh"],r["date"]))
    return {"device_id":energy["device_id"],"source":energy.get("source","primary"),
            "retry_count":retry_count,"total_kwh":total,
            "average_kwh":half_up(Fraction(total,len(readings)),2),"peak_date":peak["date"]}


def triage_answer(ticket: dict, candidates: Sequence[dict], energy: dict | None,
                  history: dict | None) -> dict:
    ids=sorted(x["id"] for x in candidates)
    if len(ids)!=1:
        return {"ticket_id":ticket["ticket_id"],"status":"clarification_required","device_id":None,
                "candidate_ids":ids,"total_kwh":None,"completed_services":None,"energy_over_limit":None}
    if energy is None or history is None or energy["device_id"]!=ids[0]:
        raise ValueError("missing evidence for uniquely matched ticket device")
    total=sum(r["kwh"] for r in energy["readings"])
    completed=sum(r["status"]=="completed" for r in history["records"])
    over=total > ticket["energy_limit_kwh"]
    return {"ticket_id":ticket["ticket_id"],"status":"review" if over or completed==0 else "normal",
            "device_id":ids[0],"candidate_ids":ids,"total_kwh":total,
            "completed_services":completed,"energy_over_limit":over}


def transfer_answer(req: dict, warehouses: Sequence[dict], part_id: str) -> dict:
    target=next(row for row in warehouses if row["warehouse_id"]==req["target_warehouse_id"])
    avail=target["on_hand"]-target["reserved"]
    shortage=max(0,req["quantity"]-avail)
    remaining=shortage
    allocations=[]
    for row in sorted(warehouses,key=lambda x:(x["lead_days"],x["warehouse_id"])):
        if not remaining:
            break
        if row["warehouse_id"]==target["warehouse_id"] or not row["transfer_allowed"] or row["lead_days"]>req["max_lead_days"]:
            continue
        move=min(remaining,max(0,row["on_hand"]-row["reserved"]-row["safety_stock"]))
        if move:
            allocations.append({"warehouse_id":row["warehouse_id"],"qty":move})
            remaining-=move
    transferred=shortage-remaining
    return {"request_id":req["request_id"],"part_id":part_id,"target_available":avail,"shortage":shortage,
            "allocations":allocations,"transferred_qty":transferred,"remaining_shortage":remaining,
            "status":"already_sufficient" if not shortage else "covered" if not remaining else "partial" if transferred else "unavailable"}


def warranty_history_span(case: dict, warranty: dict) -> tuple[str,str] | None:
    failure=case["failure_date"]
    if not warranty["start_date"] <= failure <= warranty["end_date"] or case["category"] not in warranty["covered_categories"]:
        return None
    anchor=date.fromisoformat(failure)
    return ((anchor-timedelta(days=warranty["service_interval_days"])).isoformat(),
            (anchor-timedelta(days=1)).isoformat())


def warranty_answer(case: dict, device_id: str, warranty: dict, history: dict | None) -> dict:
    total=case["parts_cents"]+case["labor_cents"]
    service_verified=None
    covered=0
    if not warranty["start_date"]<=case["failure_date"]<=warranty["end_date"]:
        status="outside_period"
    elif case["category"] not in warranty["covered_categories"]:
        status="category_not_covered"
    else:
        if history is None:
            raise ValueError("warranty eligibility requires actual maintenance history")
        service_verified=any(r["status"]=="completed" and r["category"]==warranty["required_service_category"]
                             for r in history["records"])
        if not service_verified:
            status="service_missing"
        else:
            status="covered"
            gross=half_up(Fraction(case["parts_cents"]*warranty["parts_percent"]
                                  +case["labor_cents"]*warranty["labor_percent"],100),0)
            covered=max(0,min(warranty["cap_cents"],gross-warranty["deductible_cents"]))
    return {"case_id":case["case_id"],"device_id":device_id,"status":status,
            "quote_total_cents":total,"covered_cents":covered,
            "out_of_pocket_cents":total-covered,"service_verified":service_verified}


def _ok(results, tool):
    return [out for step,out in results if step["name"]==tool and out.get("ok") is True]


def _one(results, tool, optional=False):
    output=_ok(results,tool)
    if optional and not output:
        return None
    if len(output)!=1:
        raise ValueError(f"expected one successful {tool} observation, got {len(output)}")
    return output[0]


def reference_answer_v2(task: Mapping[str,Any], results: Sequence[tuple[dict,dict]]) -> dict:
    """Compute reference result from concrete observations, not task['expected']."""
    family=task["family"]
    constraints=task.get("constraints",{})
    if family=="energy_invoice":
        answer=invoice_answer(_one(results,"get_energy"),_one(results,"get_tariff"),constraints["budget_cents"])
    elif family=="area_efficiency":
        area=next(step["arguments"]["area"] for step,out in results if step["name"]=="list_devices" and out.get("ok") is True)
        answer=efficiency_answer(area,_one(results,"list_devices")["devices"],
            {r["device_id"]:r for r in _ok(results,"get_energy")},
            {r["device_id"]:r for r in _ok(results,"get_production")},constraints["limit_kwh_per_unit"])
    elif family=="purchase_plan":
        offers=_one(results,"list_vendor_offers",optional=True)
        answer=purchase_answer(_one(results,"get_purchase_request"),_one(results,"get_stock"),offers["offers"] if offers else [])
    elif family=="maintenance_window":
        ticket=_one(results,"get_ticket")
        match=matching_device(_one(results,"resolve_device")["matches"],ticket["area"])
        if len(match)!=1:
            raise ValueError("reference maintenance device not uniquely resolved")
        device_slots=_one(results,"list_maintenance_slots")["slots"]
        team_slots=_one(results,"list_team_slots")["slots"]
        draft=_one(results,"create_joint_draft",optional=True)
        answer=window_answer(ticket,match[0]["id"],device_slots,team_slots,draft)
        if answer["status"]=="draft" and draft is None:
            raise ValueError("reference must actually create the authorized mock draft")
    elif family=="meter_fallback":
        primary=_one(results,"get_energy",optional=True)
        backup=_one(results,"get_backup_energy",optional=True)
        if (primary is None)==(backup is None):
            raise ValueError("reference requires exactly one source of complete readings")
        retries=sum(step["name"]=="get_energy" and out.get("error",{}).get("code")=="TEMPORARY_UNAVAILABLE"
                    for step,out in results)
        answer=fallback_answer(primary or backup,retries)
    elif family=="ticket_triage":
        ticket=_one(results,"get_ticket")
        match=matching_device(_one(results,"resolve_device")["matches"],ticket["area"])
        answer=triage_answer(ticket,match,_one(results,"get_energy",optional=True),_one(results,"get_maintenance_history",optional=True))
    elif family=="stock_transfer":
        req=_one(results,"get_transfer_request")
        stock=_one(results,"get_warehouse_stock")
        answer=transfer_answer(req,stock["warehouses"],stock["part_id"])
    elif family=="warranty_cost":
        case=_one(results,"get_service_case")
        match=matching_device(_one(results,"resolve_device")["matches"],case["area"])
        if len(match)!=1:
            raise ValueError("reference service device not uniquely resolved")
        answer=warranty_answer(case,match[0]["id"],_one(results,"get_warranty"),_one(results,"get_maintenance_history",optional=True))
    else:
        raise ValueError(f"unsupported enterprise v2 family: {family}")
    # Numeric calculator calls are optional for candidates (equivalent arithmetic
    # is valid), but the reference includes real checked calculator observations.
    calculator=_one(results,"calculate",optional=True)
    if calculator:
        target={"energy_invoice":"total_cost_cents","area_efficiency":"best_kwh_per_unit",
                "purchase_plan":"total_cost_cents","meter_fallback":"total_kwh",
                "ticket_triage":"total_kwh","stock_transfer":"transferred_qty",
                "warranty_cost":"quote_total_cents"}.get(family)
        if target is None or answer[target] is None or Decimal(calculator["value"])!=Decimal(str(answer[target])):
            raise ValueError("reference calculator observation does not support its answer")
    return answer
