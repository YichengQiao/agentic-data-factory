"""Offline callback harness for authorized model evaluations on synthetic tasks.

The harness intentionally contains no remote model API, credential handling,
HTTP client or dynamic code loader. A caller supplies an already-authorized
local inference callback. Only the public user prompt, declared tools and
actually observed synthetic tool results reach the callback. A fresh simulator
executes each accepted tool action; a separate replay verifier scores complete
trajectories. Callback examples, even successful ones, are not automatically
eligible for training: use ``verified_model_row`` with explicit data rights.

Callbacks are trusted in-process code, not sandboxed code: the harness bounds
turns and tool invocations, but cannot interrupt an arbitrary hanging callback.
Inference must enforce its own per-call timeout and any global deadline.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from copy import deepcopy
import json
import math
import time
from typing import Any

from .environment_v2 import environment_for_task
from .trajectory import TrajectoryError, VERIFIER_VERSION, parse_json_object, verify

RUNNER_VERSION = "synthetic-model-callback-v1"
MODEL_DATA_SOURCE = "authorized_open_weight_model_callback"
_MAX_TOOL_CALLS = 32  # matches replay verifier bound
_MAX_TURNS = 33
_MAX_CONTENT_CHARS = 128_000
_MAX_ERROR_CHARS = 300


class AdapterError(ValueError):
    """Malformed callback result or rejected model dataset import."""


Responder = Callable[[list[dict[str, Any]], list[dict[str, Any]]], dict[str, Any]]


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


def _tools_for_model(task: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Copy exactly public OpenAI-style function schema fields."""
    tools = []
    names = set()
    if not isinstance(task["tools"], list):
        raise AdapterError("task tools must be a list")
    for raw in task["tools"]:
        if not isinstance(raw, dict) or raw.get("type") != "function":
            raise AdapterError("task contains a non-function tool")
        fn = raw.get("function")
        if not isinstance(fn, dict):
            raise AdapterError("tool function schema must be an object")
        name, description, parameters = fn.get("name"), fn.get("description"), fn.get("parameters")
        if not isinstance(name, str) or not name or name in names:
            raise AdapterError("function names must be unique nonempty strings")
        if not isinstance(description, str) or not isinstance(parameters, dict):
            raise AdapterError("function description/parameters malformed")
        names.add(name)
        clean = {"name": name, "description": description, "parameters": deepcopy(parameters)}
        if isinstance(fn.get("strict"), bool):
            clean["strict"] = fn["strict"]
        tools.append({"type": "function", "function": clean})
    return tools


def _deadline_passed(deadline_monotonic: float | None) -> bool:
    return deadline_monotonic is not None and time.monotonic() >= deadline_monotonic


def _assistant_message(raw: Any, allowed: set[str], used_ids: set[str],
                       total_calls: int, remaining_calls: int) -> tuple[dict[str, Any], list[tuple[str, str, dict[str, Any]]]]:
    """Normalize and validate an entire assistant turn before any tool action.

    Returns the canonical assistant turn and call tuples (id, name, arguments).
    No candidate-supplied tool results, arbitrary assistant fields, or hidden
    rationale can enter the canonical trajectory. Only empty tool-turn content
    and visible final content are allowed; callback-specific syntax (XML, etc.)
    should be parsed by the caller into this explicit protocol.
    """
    if not isinstance(raw, dict) or raw.get("role") != "assistant":
        raise AdapterError("responder must return one assistant message object")
    if set(raw) - {"role", "content", "tool_calls"}:
        raise AdapterError("assistant message contains unsupported fields")
    calls = raw.get("tool_calls", [])
    if calls is None:
        calls = []
    if not isinstance(calls, list):
        raise AdapterError("tool_calls must be a list")
    content = raw.get("content")
    if not calls:
        if not isinstance(content, str):
            raise AdapterError("final assistant message must have string content")
        if len(content) > _MAX_CONTENT_CHARS:
            raise AdapterError("final assistant content exceeds size limit")
        return {"role": "assistant", "content": content}, []
    if content is not None and (not isinstance(content, str) or content.strip()):
        raise AdapterError("assistant tool-turn content must be empty")
    if len(calls) > remaining_calls:
        raise _CallLimit("model tool-call budget exceeded")
    # Prevalidate all calls so one malformed member cannot execute part of a
    # parallel batch before the turn is rejected.
    normalized = []
    actions = []
    seen = set(used_ids)
    for offset, raw_call in enumerate(calls, start=1):
        if not isinstance(raw_call, dict) or raw_call.get("type") != "function":
            raise AdapterError("tool call must have type=function")
        if set(raw_call) - {"id", "type", "function"}:
            raise AdapterError("tool call contains unsupported fields")
        call_id = raw_call.get("id")
        if call_id is None:
            call_id = f"call_{total_calls + offset:03d}"
            suffix = 1
            while call_id in seen:
                call_id = f"call_{total_calls + offset:03d}_{suffix}"
                suffix += 1
        if not isinstance(call_id, str) or not call_id.strip() or len(call_id) > 128 or call_id in seen:
            raise AdapterError("tool call ID missing, oversized or repeated")
        seen.add(call_id)
        fn = raw_call.get("function")
        if not isinstance(fn, dict) or set(fn) != {"name", "arguments"}:
            raise AdapterError("function call must specify name and arguments only")
        name = fn["name"]
        if not isinstance(name, str) or name not in allowed:
            raise AdapterError("tool not declared for this synthetic task")
        raw_args = fn["arguments"]
        # Some local parser implementations produce a dict instead of the
        # OpenAI arguments string. Normalize the dict into strict JSON first.
        if isinstance(raw_args, dict):
            try:
                raw_args = _json(raw_args)
            except (ValueError, TypeError, OverflowError, RecursionError):
                raise AdapterError("function arguments are not JSON serializable") from None
        args = parse_json_object(raw_args, "tool arguments")
        normalized.append({"id": call_id, "type": "function", "function": {
            "name": name, "arguments": _json(args)}})
        actions.append((call_id, name, args))
    return {"role": "assistant", "content": None, "tool_calls": normalized}, actions


class _CallLimit(AdapterError):
    """A prospective tool batch would exceed the allowed tool-call budget."""


def run_task(task: Mapping[str, Any], respond: Responder, *, max_turns: int = 12,
             max_tool_calls: int = 24, deadline_monotonic: float | None = None) -> dict[str, Any]:
    """Interactively evaluate a trusted callback against an isolated task.

    ``respond(messages, tools)`` may call a local inference engine already
    authorized by its operator. The callback receives a deep copy of each
    model-facing field; it never receives task state, reference steps, answer
    keys, reward values, or the evaluator's identity metadata. Arguments are
    parsed strictly; actual tool outcomes come only from ``TaskEnvironment``.

    ``status`` is passed/rejected for complete trajectories; malformed
    callback output and callback exceptions report error; exhausting turn,
    tool or cooperative deadline reports limit. Incomplete episodes never
    produce successful or importable trajectories. An arbitrary in-process
    callback cannot be preempted, so callers must also set inference timeouts.
    """
    if type(max_turns) is not int or not 1 <= max_turns <= _MAX_TURNS:
        raise ValueError(f"max_turns must be 1..{_MAX_TURNS}")
    if type(max_tool_calls) is not int or not 0 <= max_tool_calls <= _MAX_TOOL_CALLS:
        raise ValueError(f"max_tool_calls must be 0..{_MAX_TOOL_CALLS}")
    if deadline_monotonic is not None and (isinstance(deadline_monotonic, bool) or
            not isinstance(deadline_monotonic, (int, float)) or not math.isfinite(deadline_monotonic)):
        raise ValueError("deadline_monotonic must be a finite monotonic-clock timestamp")
    if not callable(respond):
        raise TypeError("respond must be a callable")
    tools = _tools_for_model(task)
    messages: list[dict[str, Any]] = [{"role": "user", "content": task["prompt"]}]
    allowed = {item["function"]["name"] for item in tools}
    env = environment_for_task(task)
    used_ids: set[str] = set()
    turns = 0
    calls = 0
    budget = min(max_tool_calls, task.get("max_tool_calls", max_tool_calls))

    def finish(status: str, errors: list[str], verification: dict[str, Any] | None = None) -> dict[str, Any]:
        return {"task_id": task["id"], "status": status, "passed": status == "passed",
                "reward": verification["reward"] if verification is not None else 0.0,
                "messages": deepcopy(messages), "verification": verification,
                "errors": errors, "turns": turns, "tool_calls": calls,
                "runner_version": RUNNER_VERSION}

    while turns < max_turns:
        if _deadline_passed(deadline_monotonic):
            return finish("limit", ["cooperative inference deadline reached"])
        turns += 1
        try:
            candidate = respond(deepcopy(messages), deepcopy(tools))
        except Exception as exc:
            # Arbitrary provider/engine exception text can contain local paths,
            # internal context or credentials. Keep only exception category.
            return finish("error", [f"responder failed: {type(exc).__name__}"])
        if _deadline_passed(deadline_monotonic):
            return finish("limit", ["cooperative inference deadline reached"])
        try:
            assistant, actions = _assistant_message(candidate, allowed, used_ids, calls, budget - calls)
        except _CallLimit as exc:
            return finish("limit", [str(exc)])
        except (AdapterError, TrajectoryError) as exc:
            return finish("error", [str(exc)[:_MAX_ERROR_CHARS]])
        if not actions:
            messages.append(assistant)
            try:
                outcome = verify(task, messages)
            except Exception as exc:
                return finish("error", [f"replay verifier failed: {type(exc).__name__}"])
            status = "passed" if outcome["passed"] else "rejected"
            return finish(status, list(outcome.get("errors", [])), outcome)
        # Check the global deadline once more before executing a validated
        # batch. The only side effect is a mock-state mutation in this task.
        if _deadline_passed(deadline_monotonic):
            return finish("limit", ["cooperative inference deadline reached"])
        messages.append(assistant)
        for call_id, name, args in actions:
            if _deadline_passed(deadline_monotonic):
                return finish("limit", ["cooperative inference deadline reached"])
            try:
                output = env.call(name, deepcopy(args))
                serialized = _json(output)
            except Exception as exc:
                return finish("error", [f"synthetic tool execution failed: {type(exc).__name__}"])
            calls += 1
            used_ids.add(call_id)
            messages.append({"role": "tool", "name": name, "tool_call_id": call_id,
                             "content": serialized})
    return finish("limit", ["model turn budget exhausted before final answer"])


def verified_model_row(task: Mapping[str, Any], result: Mapping[str, Any],
                       provenance: Mapping[str, Any]) -> dict[str, Any]:
    """Return a train-only SFT record after fresh replay and explicit rights checks.

    ``provenance`` must assert a local open-weight model and permission to use
    its generated output for the downstream training purpose. The caller is
    responsible for actual license review; an assertion here is not proof of
    legal authorization. Evaluations on dev/test remain evaluation-only.
    Existing result ``passed``/``reward`` claims are never trusted as proof.
    The imported row is deliberately labelled differently from synthetic
    reference-policy output; private task keys and reward internals are omitted.
    """
    if task.get("split") != "train":
        raise AdapterError("only train-split episodes may be exported as training rows")
    if result.get("task_id") != task.get("id"):
        raise AdapterError("model episode does not belong to this task")
    if provenance.get("source") != "local_open_weight_model" or provenance.get("training_use_authorized") is not True:
        raise AdapterError("explicit local open-weight downstream training authorization required")
    model_info = {}
    for name in ("model_id", "model_revision", "license"):
        value = provenance.get(name)
        if not isinstance(value, str) or not value.strip() or len(value) > 300:
            raise AdapterError(f"provenance must specify {name}")
        model_info[name] = value
    if result.get("status") != "passed":
        raise AdapterError("only complete passing model episodes are eligible")
    messages = result.get("messages")
    outcome = verify(task, messages)
    if outcome.get("passed") is not True:
        raise AdapterError("fresh replay rejected model trajectory")
    # Preserve only canonical training content and explicitly selected source
    # metadata, never raw inference logs, unknown metadata or evaluator state.
    meta = {"id": task["id"], "split": task["split"], "family": task["family"],
            "group_id": task["group_id"], "source": MODEL_DATA_SOURCE,
            "schema_version": 1, "verified": True, "verifier_version": VERIFIER_VERSION,
            "model": dict(model_info, training_use_authorized=True)}
    return {"messages": deepcopy(messages), "tools": _tools_for_model(task), "metadata": meta}
