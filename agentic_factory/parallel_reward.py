"""Optional training-only reward for proven V3 independent mock reads.

The evaluation verifier is unchanged. On eligible train-only fixtures the
shaped value is (1-w)*raw + w*efficiency, so complete valid serial traces
still score 1-w, safe efficient traces up to 1, and failures never receive
an efficiency component. Everything else (including default w=0) keeps raw
reward exactly. Never score public benchmarks or dev/test with this module.
"""
from __future__ import annotations

from collections import Counter
import math
from typing import Any, Mapping

from .environment_v3 import VERSION as V3, TOOLS
from .factory import canonical
from .office_parallel import ELIGIBLE, FIRST, MAX_PARALLEL_WIDTH, independent_tail
from .trajectory import parse_json_object, verify

VERSION = "v3-proven-independent-read-efficiency-v1"
MAX_WEIGHT = .1


def validate_parallel_weight(weight: float) -> float:
    if isinstance(weight, bool) or not isinstance(weight, (float, int)) or not math.isfinite(weight) or not 0 <= weight <= MAX_WEIGHT:
        raise ValueError(f"parallel reward weight must be finite in [0,{MAX_WEIGHT}]")
    return float(weight)


def _eligible(task: Mapping[str, Any]) -> bool:
    provenance = task.get("provenance")
    if (task.get("split") != "train" or task.get("environment_version") != V3 or task.get("family") not in ELIGIBLE
            or not isinstance(provenance, dict) or provenance.get("source") != V3 or provenance.get("synthetic") is not True
            or task.get("tool_scope") != {}):
        return False
    # Restrict shaping to exactly the versioned harmless local tool schemas,
    # not names that coincidentally match an unrelated environment.
    specs = task.get("tools")
    if not isinstance(specs, list) or not specs:
        return False
    names = set()
    for spec in specs:
        try:
            name = spec["function"]["name"]
            if name in names or spec != TOOLS[name]:
                return False
            names.add(name)
        except (KeyError, TypeError):
            return False
    return True


def _descriptor(name: str, args: dict) -> str:
    return canonical([name, args])


def _groups(messages: list[dict]) -> list[list[tuple[str, dict, dict]]]:
    """Parse only already-replay-verified canonical assistant+tool groups."""
    groups = [];i = 1
    while i < len(messages)-1:
        action = messages[i]; calls = action["tool_calls"]; i += 1
        group = []
        for call in calls:
            fn = call["function"];obs = messages[i];i += 1
            args = parse_json_object(fn["arguments"], "tool arguments")
            output = parse_json_object(obs["content"], "tool observation")
            group.append((fn["name"], args, output))
        groups.append(group)
    return groups


def _proof(task: Mapping[str, Any], outcome: Mapping[str, Any]) -> dict[str, Any]:
    zero = {"efficiency": 0.0, "independent_reads": None, "independent_read_turns": None,
            "minimum_read_turns": None, "independent_read_widths": []}
    def reject(reason: str) -> dict[str, Any]:
        return {**zero, "reason": reason}
    if outcome.get("task_id") != task.get("id") or outcome.get("status") != "passed" or outcome.get("passed") is not True or outcome.get("reward") != 1.0:
        return reject("raw_task_not_complete_pass")
    messages = outcome.get("messages")
    # A claimed pass or provided tool result is not trusted for the bonus.
    replay = verify(task, messages)
    if replay.get("passed") is not True or replay.get("reward") != 1.0:
        return reject("bonus_fresh_replay_failed")
    try:
        groups = _groups(messages)
        if len(groups) < 2 or len(groups[0]) != 1 or groups[0][0][0] != FIRST[task["family"]]:
            return reject("first_prerequisite_not_separate")
        head_name, head_args, head_obs = groups[0][0]
        if head_obs.get("ok") is not True:
            return reject("first_prerequisite_failed")
        tail = independent_tail(task["family"], head_obs)
        expected = Counter(_descriptor(name, args) for name,args in tail)
        if not (2 <= len(tail) <= 5) or any(v != 1 for v in expected.values()):
            return reject("unexpected_independent_group")
        # Verify that the actual fixture's mandatory reads match this proof,
        # not merely the names in the whitelist. Required evidence cannot be
        # bypassed by a successful-but-different synthetic tool invocation.
        mandatory = Counter(_descriptor(x["name"], x["arguments"]) for x in task["required_calls"]
                             if x.get("success") is True)
        if (len(task["required_calls"]) != len(tail)+1
                or mandatory != expected + Counter([_descriptor(head_name, head_args)])):
            return reject("required_read_set_not_proven")
        seen = set(); widths = []; calc_seen = set()
        for group in groups[1:]:
            if not group or len(group) > MAX_PARALLEL_WIDTH or any(out.get("ok") is not True for _,_,out in group):
                return reject("failed_or_oversize_read_group")
            # The budget fixture may use explicitly declared successful pure
            # arithmetic after all reads. It yields no extra efficiency and
            # cannot be mixed with evidence reads or repeated for bonus.
            if len(group)==1 and group[0][0]=="calculate" and task["family"]=="office_budget":
                calc = _descriptor(group[0][0],group[0][1])
                if seen != set(expected) or calc in calc_seen:
                    return reject("early_or_duplicate_calculation")
                calc_seen.add(calc); continue
            descriptors = [_descriptor(name,args) for name,args,_ in group]
            if any(d not in expected or d in seen for d in descriptors) or len(set(descriptors)) != len(descriptors):
                return reject("extra_duplicate_or_unproven_read")
            seen.update(descriptors);widths.append(len(group))
        if seen != set(expected) or sum(widths) != len(tail):
            return reject("independent_reads_incomplete")
        n = len(tail); min_turns = math.ceil(n/MAX_PARALLEL_WIDTH)
        saving = n-len(widths); max_saving = n-min_turns
        efficiency = saving/max_saving
        if not 0 <= efficiency <= 1:
            return reject("invalid_efficiency_count")
        return {"efficiency": efficiency, "reason": "proven_independent_read_efficiency" if efficiency else "valid_serial_reads",
                "independent_reads": n, "independent_read_turns": len(widths), "minimum_read_turns": min_turns,
                "independent_read_widths": widths}
    except (KeyError, TypeError, ValueError, IndexError, OverflowError):
        return reject("independent_group_proof_failed")


def parallel_training_reward(task: Mapping[str, Any], outcome: Mapping[str, Any], weight: float = 0.) -> dict[str, Any]:
    """Return raw and bounded shaped rewards; do not modify task or result."""
    w = validate_parallel_weight(weight)
    raw = outcome.get("reward")
    if isinstance(raw, bool) or not isinstance(raw,(int,float)) or not math.isfinite(raw) or not 0 <= raw <= 1:
        raise ValueError("raw task reward must be finite in [0,1]")
    raw = float(raw)
    common = {"version": VERSION, "weight": w, "raw_task_reward": raw}
    if not w or not _eligible(task):
        return {**common, "applied": False, "reason": "disabled" if not w else "not_eligible_train_v3", "efficiency": 0.,
                "efficiency_component": 0., "shaped_training_reward": raw}
    proof = _proof(task,outcome)
    component = w*proof["efficiency"]
    shaped = (1-w)*raw+component
    if not 0<=shaped<=1:
        raise RuntimeError("parallel shaping escaped bounded reward")
    return {**common, **proof, "applied": True, "efficiency_component": component, "shaped_training_reward": shaped}
