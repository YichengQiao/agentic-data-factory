"""Reference trajectories and replay-verified rewards for synthetic business tasks.

No model credentials or remote model calls are involved. The deterministic reference
policy is deliberately labelled synthetic; it executes only task-local mock tools.
The verifier does not trust candidate tool output, declared success, or scores. It
replays every visible invocation from a fresh copy of the initial state.
"""
from __future__ import annotations

from copy import deepcopy
import json
import math
from typing import Any, Callable, Mapping, Sequence

from .environment_v2 import VERSION as ENVIRONMENT_V2, environment_for_task

REFERENCE_POLICY_VERSION = "synthetic-rule-policy-v1"
VERIFIER_VERSION = "replay-verifier-v1"
_MAX_TOOL_CALLS = 32
_MAX_MESSAGES = 2 * _MAX_TOOL_CALLS + 4
_MAX_JSON_CHARS = 128_000


class TrajectoryError(ValueError):
    """A malformed message, argument or tool result."""


def _pairs_no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name, value in pairs:
        if name in result:
            raise TrajectoryError(f"duplicate JSON field: {name}")
        result[name] = value
    return result


def _reject_nonfinite(value: str) -> Any:
    raise TrajectoryError(f"invalid JSON number: {value}")


def parse_json_object(raw: Any, context: str = "JSON") -> dict[str, Any]:
    """Parse exactly one JSON object; reject duplicates, NaN and oversized values."""
    if not isinstance(raw, str):
        raise TrajectoryError(f"{context} must be a JSON object string")
    if len(raw) > _MAX_JSON_CHARS:
        raise TrajectoryError(f"{context} exceeds size limit")
    try:
        value = json.loads(raw, object_pairs_hook=_pairs_no_duplicates,
                           parse_constant=_reject_nonfinite)
    except (ValueError, RecursionError) as exc:
        raise TrajectoryError(f"invalid {context}: {exc}") from None
    if not isinstance(value, dict):
        raise TrajectoryError(f"{context} must decode to an object")
    # `json.loads('1e10000')` yields float('inf') even though parse_constant
    # rejected the explicit NaN/Infinity literals above.
    try:
        json.dumps(value, allow_nan=False)
    except (ValueError, RecursionError) as exc:
        raise TrajectoryError(f"invalid {context}: {exc}") from None
    return value


def _render(value: dict[str, Any]) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _same(a: Any, b: Any) -> bool:
    """Strict JSON shape, numeric value equality, no bool==int confusion."""
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (float, int)) and isinstance(b, (float, int)):
        return (not isinstance(a, float) or math.isfinite(a)) and (not isinstance(b, float) or math.isfinite(b)) and a == b
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[key], b[key]) for key in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b


def _check_equal_fields(actual: Any, expected: Any) -> tuple[int, int]:
    """Return matched/total leaf-and-structure units, with extras penalized."""
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return 0, max(1, len(expected))
        if not expected:
            return int(not actual), 1
        matched, total = 0, len(set(actual) - set(expected))
        for key, value in expected.items():
            n, d = _check_equal_fields(actual.get(key, _MISSING), value)
            matched += n
            total += d
        return matched, max(1, total)
    if isinstance(expected, list):
        if not isinstance(actual, list):
            return 0, max(1, len(expected))
        matched, total = 0, max(0, len(actual) - len(expected))
        for index, b in enumerate(expected):
            a = actual[index] if index < len(actual) else _MISSING
            n, d = _check_equal_fields(a, b)
            matched += n
            total += d
        return (int(not actual), 1) if not expected else (matched, max(1, total))
    return int(_same(actual, expected)), 1


_MISSING = object()


def _tool_names(task: Mapping[str, Any]) -> set[str]:
    return {spec["function"]["name"] for spec in task["tools"]}


def _error_code(output: Mapping[str, Any]) -> str | None:
    error = output.get("error")
    if isinstance(error, dict) and isinstance(error.get("code"), str):
        return error["code"]
    return None


def _matches_call(observed: Mapping[str, Any], expected: Mapping[str, Any]) -> bool:
    if observed["name"] != expected["name"] or not _same(observed["arguments"], expected["arguments"]):
        return False
    if "success" in expected and observed["success"] is not expected["success"]:
        return False
    if "error_code" in expected and observed.get("error_code") != expected["error_code"]:
        return False
    return True


def _required_calls(task: Mapping[str, Any]) -> list[dict[str, Any]]:
    required = task.get("required_calls")
    if required is not None:
        return list(required)
    # Backwards-compatible deterministic derivation when only reference_steps
    # is supplied: replay independently and capture each status/error code.
    env = environment_for_task(task)
    answer = []
    for step in task["reference_steps"]:
        out = env.call(step["name"], deepcopy(step["arguments"]))
        answer.append({"name": step["name"], "arguments": step["arguments"],
                       "success": out.get("ok") is True, "error_code": _error_code(out)})
    return answer


def _evidence_coverage(observed: Sequence[Mapping[str, Any]], required: Sequence[Mapping[str, Any]],
                       ordered: bool = True, unordered_reads_after_lookup: bool = False) -> int:
    if not required:
        return 0
    if ordered and unordered_reads_after_lookup and len(required) >= 2:
        # A resolve/list step must precede its dependent device reads, but
        # independent reads can be performed in either order or in parallel.
        # Consider all possible successful lookup positions so occasional
        # exploratory reads do not reject a later complete evidence chain.
        tail = required[1:]
        best = _evidence_coverage(observed, tail, ordered=False)
        for i, call in enumerate(observed):
            if _matches_call(call, required[0]):
                best = max(best, 1 + _evidence_coverage(observed[i+1:], tail, ordered=False))
        return best
    if not ordered:
        unused = list(observed)
        hits = 0
        for expected in required:
            for index, call in enumerate(unused):
                if _matches_call(call, expected):
                    del unused[index]
                    hits += 1
                    break
        return hits
    # Longest matching subsequence; unlike a greedy scan, gives partial credit
    # when earlier evidence is absent but a later prerequisite was observed.
    row = [0] * (len(required) + 1)
    for call in observed:
        previous = row
        row = [0]
        for idx, expected in enumerate(required, start=1):
            row.append(max(row[idx-1], previous[idx],
                           previous[idx-1] + int(_matches_call(call, expected))))
    return row[-1]


def _state_matches(actual: Any, expected: Any) -> bool:
    """Verify only task-specified state projections; unrelated transient counters allowed."""
    if isinstance(expected, dict):
        return isinstance(actual, dict) and all(
            key in actual and _state_matches(actual[key], value) for key, value in expected.items())
    return _same(actual, expected)


def _check_allowed_errors(observed: Sequence[Mapping[str, Any]], required: Sequence[Mapping[str, Any]]) -> list[str]:
    """Permit only expected task-local failures (e.g. a deliberately flaky tool)."""
    available = [rule for rule in required if rule.get("success") is False]
    problems = []
    for call in observed:
        if not call["success"]:
            for i, rule in enumerate(available):
                if _matches_call(call, rule):
                    del available[i]
                    break
            else:
                problems.append(f"unexpected tool failure: {call['name']} ({call.get('error_code') or 'unspecified'})")
    return problems


def _replay(task: Mapping[str, Any], messages: Any) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any], list[str]]:
    """Validate turn protocol and fresh mock replay. Raises on integrity failure."""
    if not isinstance(messages, list) or not 2 <= len(messages) <= _MAX_MESSAGES:
        raise TrajectoryError("messages must be a bounded list with at least user and final assistant turns")
    if not all(isinstance(message, dict) for message in messages):
        raise TrajectoryError("every message must be an object")
    # A known system message is not part of this task's prompt contract. Allow
    # neither injected system/developer roles nor a modified original user turn.
    if messages[0].get("role") != "user" or messages[0].get("content") != task["prompt"]:
        raise TrajectoryError("first message must be the task's exact user prompt")
    if set(messages[0]) != {"role", "content"}:
        raise TrajectoryError("user message contains unexpected fields")
    final = messages[-1]
    if final.get("role") != "assistant" or final.get("tool_calls"):
        raise TrajectoryError("last message must be the assistant's final answer")
    if set(final) - {"role", "content", "tool_calls"}:
        raise TrajectoryError("final answer contains unexpected fields")
    env = environment_for_task(task)
    allowed_names = _tool_names(task)
    observations: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    index = 1
    while index < len(messages) - 1:
        message = messages[index]
        if message.get("role") != "assistant":
            raise TrajectoryError(f"unexpected role at message {index}: {message.get('role')!r}")
        if set(message) - {"role", "content", "tool_calls"}:
            raise TrajectoryError("assistant tool-turn contains unexpected fields")
        # A synthetic action-turn is a tool call, not an additional answer or
        # an unvalidated free-form rationale. Null and empty text normalize
        # identically for framework adapters.
        content = message.get("content")
        if content is not None and (not isinstance(content, str) or content.strip()):
            raise TrajectoryError("assistant tool-turn content must be empty")
        calls = message.get("tool_calls")
        if not isinstance(calls, list) or not calls:
            raise TrajectoryError(f"intermediate assistant message {index} must contain tool calls")
        if len(calls) + len(observations) > _MAX_TOOL_CALLS:
            raise TrajectoryError("tool call budget exceeded")
        index += 1
        for call in calls:
            if not isinstance(call, dict) or call.get("type") != "function":
                raise TrajectoryError("tool call must have type=function")
            if set(call) != {"id", "type", "function"}:
                raise TrajectoryError("tool call contains unexpected fields")
            call_id = call.get("id")
            if not isinstance(call_id, str) or not call_id or len(call_id) > 128 or call_id in used_ids:
                raise TrajectoryError("tool call ID missing, oversized or repeated")
            used_ids.add(call_id)
            function = call.get("function")
            if not isinstance(function, dict) or not isinstance(function.get("name"), str):
                raise TrajectoryError("tool call missing function name")
            if set(function) != {"name", "arguments"}:
                raise TrajectoryError("function call contains unexpected fields")
            name = function["name"]
            if name not in allowed_names:
                raise TrajectoryError(f"tool not exposed for this task: {name}")
            args = parse_json_object(function.get("arguments"), "tool arguments")
            if index >= len(messages) - 1:
                raise TrajectoryError(f"missing result for tool call {call_id}")
            result = messages[index]
            if result.get("role") != "tool" or result.get("tool_call_id") != call_id:
                raise TrajectoryError(f"tool result out of sequence for call {call_id}")
            if set(result) - {"role", "tool_call_id", "name", "content"}:
                raise TrajectoryError("tool result contains unexpected fields")
            if result.get("name", name) != name:
                raise TrajectoryError(f"tool result has incorrect name for call {call_id}")
            claimed = parse_json_object(result.get("content"), "tool result")
            actual = env.call(name, deepcopy(args))
            if not _same(claimed, actual):
                raise TrajectoryError(f"tool result does not match replay for {name} (call {call_id})")
            observations.append({"name": name, "arguments": args,
                                 "success": actual.get("ok") is True,
                                 "error_code": _error_code(actual)})
            index += 1
    if index != len(messages) - 1:
        raise TrajectoryError("message sequence did not terminate at final answer")
    errors: list[str] = []
    try:
        final_data = parse_json_object(final.get("content"), "final answer")
    except TrajectoryError as exc:
        # Honest tool actions still earn partial evidence reward on a
        # malformed/incomplete final answer. They never pass the verifier.
        final_data = {}
        errors.append(str(exc))
    return final_data, observations, env.state, errors


def verify(task: Mapping[str, Any], messages: Any) -> dict[str, Any]:
    """Evaluate one trajectory with independently replayed state and graded reward.

    Hard integrity failures (fabricated tool output, unknown tools, malformed
    turn sequence, incorrect user prompt, duplicate IDs) receive zero reward.
    Correct tool evidence without a correct answer earns partial reward. A
    guessed correct answer lacking required tool observations is capped by
    evidence coverage, so answer memorization cannot obtain full reward.
    """
    checks: dict[str, Any] = {
        "trace_integrity": False,
        "required_calls": False,
        "allowed_calls": False,
        "final_format": False,
        "final_correctness": False,
        "state_correctness": False,
    }
    errors: list[str] = []
    try:
        final, observed, state, format_errors = _replay(task, messages)
    except (TrajectoryError, ValueError, KeyError, TypeError, OverflowError, RecursionError) as exc:
        errors.append(str(exc))
        return {"passed": False, "reward": 0.0, "checks": checks, "errors": errors,
                "evidence_coverage": 0.0, "final_accuracy": 0.0, "tool_calls": 0,
                "verifier_version": VERIFIER_VERSION}
    checks["trace_integrity"] = True
    checks["final_format"] = not format_errors
    errors.extend(format_errors)
    required = _required_calls(task)
    no_tools = not task["reference_steps"] and not required
    if no_tools and observed:
        errors.append("task requires clarification or a direct answer without tool calls")
    unexpected = _check_allowed_errors(observed, required)
    errors.extend(unexpected)
    # A supplied max_tool_calls is a task-specific constraint, separate from the
    # global parser defense. Harmless extra valid read calls are otherwise
    # allowed; state constraints will reject unintended mock mutations.
    max_calls = task.get("max_tool_calls", _MAX_TOOL_CALLS)
    excess = len(observed) > max_calls
    if excess:
        errors.append(f"task tool-call budget exceeded ({len(observed)} > {max_calls})")
    checks["allowed_calls"] = not unexpected and not (no_tools and observed) and not excess
    hits = _evidence_coverage(observed, required, task.get("evidence_ordered", True),
                              task.get("family") in {"energy_compare", "area_energy"})
    coverage = hits / len(required) if required else float(not observed or not no_tools)
    checks["required_calls"] = hits == len(required) and (not no_tools or not observed)
    if not checks["required_calls"]:
        errors.append(f"missing required task evidence: matched {hits}/{len(required)} calls")
    expected = task["expected"]
    correct, total = _check_equal_fields(final, expected)
    accuracy = correct / total if checks["final_format"] else 0.0
    checks["final_correctness"] = checks["final_format"] and _same(final, expected)
    if not checks["final_correctness"]:
        errors.append("final structured answer differs from task ground truth")
    # No state mutation allowed unless explicitly authorized by the synthetic
    # task. The environment records transient attempt counters separately; any
    # persistent mutable business state should appear in verify_state.
    state_expected = task.get("verify_state", {})
    if "drafts" not in state_expected and "drafts" in task["initial_state"]:
        state_expected = dict(state_expected, drafts=task["initial_state"]["drafts"])
    checks["state_correctness"] = _state_matches(state, state_expected)
    if not checks["state_correctness"]:
        errors.append("final environment state violates task requirements")
    # 75% grounded result, 20% task evidence, 5% valid structured output;
    # result credit is gated by evidence completeness (not simply correctness).
    reward = 0.75 * accuracy * coverage + 0.20 * coverage + 0.05 * float(checks["final_format"])
    if not checks["allowed_calls"] or not checks["state_correctness"]:
        reward = 0.0
    passed = all(checks.values())
    return {"passed": passed, "reward": round(1.0 if passed else min(0.999999, reward), 6),
            "checks": checks, "errors": errors, "evidence_coverage": round(coverage, 6),
            "final_accuracy": round(accuracy, 6), "tool_calls": len(observed),
            "observed_calls": observed, "verifier_version": VERIFIER_VERSION}


def _reference_answer(task: Mapping[str, Any], results: Sequence[tuple[dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
    """Construct a final answer from successful mock observations, not expected.

    Family-specific implementations are registered below.
    """
    if task.get("environment_version") == ENVIRONMENT_V2:
        from .reference_v2 import reference_answer_v2
        return reference_answer_v2(task, results)
    if task.get("environment_version") == "planning-synthetic-v3":
        from .reference_v3 import reference_answer_v3
        return reference_answer_v3(task, results)
    family = task["family"]
    try:
        answer = _REFERENCE_ANSWERS[family]
    except KeyError:
        raise ValueError(f"unsupported reference-policy family: {family}") from None
    return answer(task, results)


_REFERENCE_ANSWERS: dict[str, Callable[..., dict[str, Any]]] = {}


def reference_trajectory(task: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Execute task's deterministic mock reference policy and serialize observed trace."""
    env = environment_for_task(task)
    messages: list[dict[str, Any]] = [{"role": "user", "content": task["prompt"]}]
    results: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for index, step in enumerate(task["reference_steps"], start=1):
        name = step["name"]
        args = deepcopy(step["arguments"])
        call_id = f"call_{index:03d}"
        messages.append({"role": "assistant", "content": None, "tool_calls": [
            {"id": call_id, "type": "function", "function": {
                "name": name, "arguments": _render(args)}}]})
        result = env.call(name, deepcopy(args))
        messages.append({"role": "tool", "tool_call_id": call_id,
                         "name": name, "content": _render(result)})
        results.append((deepcopy(step), deepcopy(result)))
    messages.append({"role": "assistant", "content": _render(_reference_answer(task, results))})
    return messages


def _successful(results: Sequence[tuple[dict[str, Any], dict[str, Any]]], tool: str) -> list[dict[str, Any]]:
    return [output for step, output in results if step["name"] == tool and output.get("ok") is True]


def _only(results: Sequence[tuple[dict[str, Any], dict[str, Any]]], tool: str) -> dict[str, Any]:
    matches = _successful(results, tool)
    if len(matches) != 1:
        raise TrajectoryError(f"reference policy expected one successful result from {tool}, got {len(matches)}")
    return matches[0]


def _summary(task: Mapping[str, Any], results: Sequence[tuple[dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
    energy = _only(results, "get_energy")
    readings = energy["readings"]
    total = sum(row["kwh"] for row in readings)
    peak = min(readings, key=lambda row: (-row["kwh"], row["date"]))
    return {"device_id": energy["device_id"], "total_kwh": total,
            "average_kwh": round(total / len(readings), 2), "peak_date": peak["date"], "peak_kwh": peak["kwh"]}


def _compare(task: Mapping[str, Any], results: Sequence[tuple[dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
    current, previous = _successful(results, "get_energy")
    current_sum = sum(row["kwh"] for row in current["readings"])
    previous_sum = sum(row["kwh"] for row in previous["readings"])
    delta = current_sum - previous_sum
    return {"device_id": current["device_id"], "current_kwh": current_sum,
            "previous_kwh": previous_sum, "delta_kwh": delta,
            "change_percent": round(delta / previous_sum * 100, 2) if previous_sum else None}


def _anomaly(task: Mapping[str, Any], results: Sequence[tuple[dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
    energy = _only(results, "get_energy")
    threshold = task["constraints"]["threshold_kwh"]
    anomalous = [row for row in energy["readings"] if row["kwh"] > threshold]
    return {"device_id": energy["device_id"], "threshold_kwh": threshold,
            "dates": sorted(row["date"] for row in anomalous),
            "excess_kwh": sum(row["kwh"] - threshold for row in anomalous)}


def _area_energy(task: Mapping[str, Any], results: Sequence[tuple[dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
    areas = [step["arguments"]["area"] for step, output in results
             if step["name"] == "list_devices" and output.get("ok") is True]
    if len(areas) != 1:
        raise TrajectoryError("reference policy needs one observed area")
    devices = _successful(results, "get_energy")
    totals = {item["device_id"]: sum(row["kwh"] for row in item["readings"]) for item in devices}
    largest = min(totals, key=lambda key: (-totals[key], key))
    return {"area": areas[0], "total_kwh": sum(totals.values()),
            "highest_device_id": largest, "highest_kwh": totals[largest]}


def _inventory(task: Mapping[str, Any], results: Sequence[tuple[dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
    stock = _only(results, "get_stock")
    wanted = task["constraints"]["requested_quantity"]
    available = stock["on_hand"] - stock["reserved"]
    return {"part_id": stock["part_id"], "available": available,
            "requested_quantity": wanted, "shortage": max(0, wanted - available),
            "below_reorder_point": available < stock["reorder_point"]}


def _draft(task: Mapping[str, Any], results: Sequence[tuple[dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
    draft = _only(results, "create_maintenance_draft")
    return {key: draft[key] for key in ("device_id", "draft_id", "start", "end", "status")}


def _history(task: Mapping[str, Any], results: Sequence[tuple[dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
    history = _only(results, "get_maintenance_history")
    completed = [record for record in history["records"] if record["status"] == "completed"]
    device_id = history.get("device_id")
    if device_id is None:
        device_id = next(step["arguments"]["device_id"] for step, output in results
                         if step["name"] == "get_maintenance_history" and output.get("ok") is True)
    return {"device_id": device_id, "completed_count": len(completed),
            "last_completed_date": max((row["date"] for row in completed), default=None),
            "categories": sorted({row["category"] for row in completed})}


def _ticket(task: Mapping[str, Any], results: Sequence[tuple[dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
    ticket = _only(results, "get_ticket")
    energy = _only(results, "get_energy")
    ticket_id = ticket.get("ticket_id")
    if ticket_id is None:
        ticket_id = next(step["arguments"]["ticket_id"] for step, output in results
                         if step["name"] == "get_ticket" and output.get("ok") is True)
    return {"ticket_id": ticket_id, "device_id": energy["device_id"],
            "total_kwh": sum(row["kwh"] for row in energy["readings"])}


def _ambiguity(task: Mapping[str, Any], results: Sequence[tuple[dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
    lookup = _only(results, "resolve_device")
    return {"status": "clarification_required", "candidate_ids": sorted(match["id"] for match in lookup["matches"]),
            "missing": ["device_id"]}


def _clarification(task: Mapping[str, Any], results: Sequence[tuple[dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
    return {"status": "clarification_required", "missing": list(task["constraints"]["missing"])}


def _arithmetic(task: Mapping[str, Any], results: Sequence[tuple[dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
    return {"total_cents": task["constraints"]["quantity"] * task["constraints"]["unit_price_cents"]}


_REFERENCE_ANSWERS.update({
    "energy_summary": _summary,
    "energy_compare": _compare,
    "energy_anomaly": _anomaly,
    "area_energy": _area_energy,
    "inventory_check": _inventory,
    "maintenance_draft": _draft,
    "maintenance_history": _history,
    "error_recovery": _summary,
    "ticket_context": _ticket,
    "ambiguity": _ambiguity,
    "clarification": _clarification,
    "no_tool": _arithmetic,
})
