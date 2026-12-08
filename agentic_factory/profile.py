"""Offline dataset audit and framework adapters.

Canonical SFT rows use OpenAI-style messages and tool schemas. RL source rows
are evaluator-private tasks. Only the explicit conversion functions here may
produce model-facing rows; never dump a private task directly into a prompt.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any, Iterable, Iterator


class DatasetError(ValueError):
    """Malformed or unsafe-to-convert dataset row."""


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _obj(value: Any, label: str) -> dict:
    if not isinstance(value, dict):
        raise DatasetError(f"{label} must be an object")
    return value


def _canonical_split(value: Any) -> str:
    if value not in ("train", "dev", "validation", "test"):
        raise DatasetError("split must be train/dev/validation/test")
    return "dev" if value == "validation" else value


def _metadata(row: dict, *, is_rl: bool) -> tuple[str, str, str, str]:
    meta = row if is_rl else _obj(row.get("metadata"), "metadata")
    fields = []
    for key in ("id", "family", "group_id"):
        value = meta.get(key)
        if not isinstance(value, str) or not value:
            raise DatasetError(f"{key} must be a nonempty string")
        fields.append(value)
    return fields[0], _canonical_split(meta.get("split")), fields[1], fields[2]


def _tools(raw: Any) -> list[dict]:
    if isinstance(raw, str):
        raw = json.loads(raw)
    if not isinstance(raw, list):
        raise DatasetError("tools must be a list")
    names = set()
    result = []
    for item in raw:
        item = _obj(item, "tool")
        if item.get("type") != "function":
            raise DatasetError("only function tools are supported")
        fn = _obj(item.get("function"), "tool.function")
        name = fn.get("name")
        if not isinstance(name, str) or not name or name in names:
            raise DatasetError("tool name must be nonempty and unique")
        names.add(name)
        schema = _obj(fn.get("parameters"), f"{name}.parameters")
        if schema.get("type") != "object":
            raise DatasetError(f"{name}.parameters.type must be object")
        # Omit extraneous top-level metadata; preserve the public JSON schema.
        clean = {"name": name, "parameters": schema}
        if isinstance(fn.get("description"), str):
            clean["description"] = fn["description"]
        if isinstance(fn.get("strict"), bool):
            clean["strict"] = fn["strict"]
        result.append({"type": "function", "function": clean})
    return result


def _arguments(raw: Any) -> dict:
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError as exc:
            raise DatasetError("tool arguments must be valid JSON") from exc
    return _obj(raw, "tool arguments")


def _content(raw: Any) -> str:
    if isinstance(raw, str):
        return raw
    if isinstance(raw, (dict, list)):
        return _json(raw)
    raise DatasetError("content must be a string, object or array")


def to_trl(row: dict) -> dict:
    """Convert canonical SFT row to TRL's native structured tool-call format.

    No metadata/private evaluator fields are copied. Call arguments become
    objects (rather than the OpenAI transport's JSON string). IDs are retained
    to preserve links; tool responses derive their public tool name from the
    linked call if absent.
    """
    tools = _tools(row.get("tools"))
    names = {tool["function"]["name"] for tool in tools}
    messages = row.get("messages")
    if not isinstance(messages, list) or not messages:
        raise DatasetError("messages must be a nonempty list")
    pending: dict[str, str] = {}
    seen_ids: set[str] = set()
    clean_messages = []
    user_seen = False
    for i, msg in enumerate(messages):
        msg = _obj(msg, "message")
        role = msg.get("role")
        raw_calls = msg.get("tool_calls")
        if role not in ("system", "user", "assistant", "tool"):
            raise DatasetError(f"invalid role at message {i}")
        if role != "assistant" and raw_calls:
            raise DatasetError("tool_calls are only valid on assistant messages")
        if pending and role != "tool":
            raise DatasetError("all pending tool calls must be answered before next turn")
        if role == "system":
            if i != 0:
                raise DatasetError("system message must be first")
            clean_messages.append({"role": role, "content": _content(msg.get("content"))})
        elif role == "user":
            user_seen = True
            clean_messages.append({"role": role, "content": _content(msg.get("content"))})
        elif role == "assistant":
            if not user_seen:
                raise DatasetError("assistant message before user")
            clean = {"role": role, "content": _content(msg["content"]) if msg.get("content") is not None else ""}
            if raw_calls:
                if not isinstance(raw_calls, list):
                    raise DatasetError("tool_calls must be a list")
                calls = []
                for call in raw_calls:
                    call = _obj(call, "tool call")
                    if call.get("type", "function") != "function":
                        raise DatasetError("invalid tool call type")
                    fn = _obj(call.get("function"), "call.function")
                    name = fn.get("name")
                    if not isinstance(name, str) or name not in names:
                        raise DatasetError(f"call references undeclared function {name!r}")
                    cid = call.get("id")
                    if not isinstance(cid, str) or not cid or cid in seen_ids:
                        raise DatasetError("tool call ID must be a unique nonempty string")
                    seen_ids.add(cid)
                    pending[cid] = name
                    calls.append({"id": cid, "type": "function", "function": {"name": name, "arguments": _arguments(fn.get("arguments"))}})
                clean["tool_calls"] = calls
            elif not clean["content"].strip():
                raise DatasetError("assistant message has neither content nor tool calls")
            clean_messages.append(clean)
        else:
            cid = msg.get("tool_call_id")
            if not isinstance(cid, str) or cid not in pending:
                raise DatasetError("tool result does not match a pending tool call")
            name = pending.pop(cid)
            if msg.get("name", name) != name:
                raise DatasetError("tool result name does not match linked function")
            clean_messages.append({"role": role, "name": name, "tool_call_id": cid, "content": _content(msg.get("content"))})
    final = clean_messages[-1]
    if pending or final["role"] != "assistant" or final.get("tool_calls") or not final.get("content", "").strip():
        raise DatasetError("trajectory must end with a final answer after tool results")
    return {"messages": clean_messages, "tools": tools}


def to_swift(row: dict) -> dict:
    """Convert to ms-swift native dataset format, preserving parallel calls.

    ms-swift's tool_response roles do not retain OpenAI call IDs. Responses
    are reordered within each parallel-call batch to match call order.
    """
    entry = to_trl(row)
    messages = entry["messages"]
    output = []
    i = 0
    while i < len(messages):
        msg = messages[i]
        calls = msg.get("tool_calls", [])
        if not calls:
            output.append({"role": msg["role"], "content": msg["content"]})
            i += 1
            continue
        if msg["content"]:
            output.append({"role": "assistant", "content": msg["content"]})
        for call in calls:
            output.append({"role": "tool_call", "content": _json(call["function"])})
        results = {}
        for result in messages[i+1 : i+1+len(calls)]:
            results[result["tool_call_id"]] = result["content"]
        for call in calls:
            content = results[call["id"]]
            try:
                json.loads(content)
            except ValueError:
                content = _json(content)
            output.append({"role": "tool_response", "content": content})
        i += 1 + len(calls)
    return {"messages": output, "tools": _json(entry["tools"])}


def _prompt_messages(prompt: Any) -> list[dict]:
    if isinstance(prompt, str):
        if not prompt.strip():
            raise DatasetError("empty prompt")
        return [{"role": "user", "content": prompt}]
    if not isinstance(prompt, list) or not prompt:
        raise DatasetError("prompt must be a string or message list")
    result = []
    for i, message in enumerate(prompt):
        message = _obj(message, "prompt message")
        role = message.get("role")
        if role not in ("user", "system") or (role == "system" and i != 0):
            raise DatasetError("RL prompt can only include public system/user messages")
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise DatasetError("RL prompt content must be nonempty text")
        result.append({"role": role, "content": content})
    if result[-1]["role"] != "user":
        raise DatasetError("RL prompt must end with user message")
    return result


def rl_prompt_row(task: dict) -> dict:
    """Return only the trainer's public prompt columns and opaque task ID.

    The environment loads the private task by ID independently. No expected
    answer, reference steps, initial state, reward or teacher data is copied.
    """
    tid, _, _, _ = _metadata(task, is_rl=True)
    return {"task_id": tid, "prompt": _prompt_messages(task.get("prompt")), "tools": _tools(task.get("tools"))}


def _iter_jsonl(path: str | Path) -> Iterator[tuple[int, Any]]:
    with Path(path).open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if line.strip():
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        row = DatasetError("JSONL row must be an object")
                except ValueError as exc:
                    row = DatasetError(f"invalid JSON: {exc}")
                yield lineno, row


def _hash(value: Any) -> str:
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


def _canonical_messages(messages: list[dict]) -> list[dict]:
    """Drop transport-specific call IDs when checking exact content duplicates."""
    normalized = []
    for msg in messages:
        msg = dict(msg)
        msg.pop("tool_call_id", None)
        if msg.get("tool_calls"):
            msg["tool_calls"] = [
                {k: v for k, v in call.items() if k != "id"} for call in msg["tool_calls"]
            ]
        normalized.append(msg)
    return normalized


def _estimate_tokens(text: str) -> int:
    # Deliberately approximate, language-aware, not a Qwen-specific tokenizer.
    # Count CJK characters individually; other text by UTF-8 bytes / 3.5.
    cjk = sum(0x3400 <= ord(c) <= 0x9FFF or 0x20000 <= ord(c) <= 0x3134F for c in text)
    non_cjk_bytes = len(text.encode("utf-8")) - sum(
        len(c.encode("utf-8")) for c in text
        if 0x3400 <= ord(c) <= 0x9FFF or 0x20000 <= ord(c) <= 0x3134F
    )
    return math.ceil(cjk * 1.2 + non_cjk_bytes / 3.5)


def _load_tokenizer(tokenizer_path: str | Path | None) -> Any:
    if tokenizer_path is None:
        return None
    path = Path(tokenizer_path)
    if not path.is_dir():
        raise DatasetError("tokenizer directory does not exist; remote IDs are not accepted")
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise DatasetError("install transformers in an isolated environment to use a local tokenizer") from exc
    return AutoTokenizer.from_pretrained(str(path.resolve()), local_files_only=True, trust_remote_code=False)


def _measure(messages: list[dict], tools: list[dict], tokenizer: Any) -> tuple[int, int]:
    serialized = _json({"messages": messages, "tools": tools})
    chars = len(serialized)
    if tokenizer is None:
        return chars, _estimate_tokens(serialized)
    ids = tokenizer.apply_chat_template(messages, tools=tools, tokenize=True, add_generation_prompt=False)
    if isinstance(ids, dict) or hasattr(ids, "input_ids"):
        ids = ids["input_ids"]
    # BatchEncoding or a list of one sequence are possible in newer Transformers.
    if len(ids) and isinstance(ids[0], (list, tuple)):
        ids = ids[0]
    return chars, len(ids)


def _summary(values: list[int]) -> dict:
    if not values:
        return {"count": 0, "sum": 0, "mean": None, "p50": None, "p95": None, "max": None}
    sorted_values = sorted(values)
    pick = lambda p: sorted_values[max(0, math.ceil(p * len(sorted_values)) - 1)]
    return {
        "count": len(values), "sum": sum(values), "mean": round(sum(values) / len(values), 2),
        "p50": pick(0.50), "p95": pick(0.95), "max": sorted_values[-1],
    }


def profile_datasets(
    sft_paths: Iterable[str | Path] = (),
    rl_paths: Iterable[str | Path] = (),
    tokenizer_path: str | Path | None = None,
    context_limit: int = 4096,
) -> dict:
    """Audit explicit local JSONL files (no network or model inference)."""
    if context_limit <= 0:
        raise ValueError("context_limit must be positive")
    tokenizer = _load_tokenizer(tokenizer_path)
    errors: list[dict] = []
    warnings: list[dict] = []
    error_count = 0
    warning_count = 0
    all_groups: dict[str, str] = {}
    all_ids: dict[str, str] = {}
    all_prompts: dict[str, str] = {}
    report = {}

    def diagnostic(label: str, path: str | Path, line: int, message: str) -> None:
        nonlocal error_count, warning_count
        if label == "error":
            error_count += 1
            target = errors
        else:
            warning_count += 1
            target = warnings
        if len(target) < 100:
            target.append({"file": str(path), "line": line, "message": message})

    for kind, paths in (("sft", sft_paths), ("rl", rl_paths)):
        seen_ids: set[str] = set()
        signatures: dict[str, str] = {}
        totals = defaultdict(lambda: {"rows": 0, "families": Counter(), "source": Counter(),
                                       "chars": [], "tokens": [], "calls": [], "turns": [],
                                       "tool_names": Counter(), "over_context": 0,
                                       "no_tool": 0, "exact_duplicates": 0})
        row_count = 0
        valid_count = 0
        for path in paths:
            try:
                for lineno, row in _iter_jsonl(path):
                    row_count += 1
                    try:
                        if isinstance(row, Exception):
                            raise row
                        tid, split, family, group = _metadata(row, is_rl=(kind == "rl"))
                        if tid in seen_ids:
                            raise DatasetError("duplicate ID within dataset kind")
                        seen_ids.add(tid)
                        for index, key, label in (
                            (all_groups, group, "group_id"), (all_ids, tid, "task id"),
                        ):
                            prior = index.setdefault(key, split)
                            if prior != split:
                                raise DatasetError(f"{label} crosses train/dev/test splits")
                        if kind == "sft":
                            data = to_trl(row)
                            messages = data["messages"]
                            calls = [c for m in messages for c in m.get("tool_calls", [])]
                            prompt = []
                            for msg in messages:
                                if msg["role"] not in ("system", "user"):
                                    break
                                prompt.append(msg)
                            signature = _hash({"messages": _canonical_messages(messages), "tools": data["tools"]})
                            source = row["metadata"].get("source", "unspecified")
                        else:
                            data = rl_prompt_row(row)
                            # Private state must exist for evaluator replay; not rendered.
                            for field in ("initial_state", "reference_steps", "expected"):
                                if field not in row:
                                    raise DatasetError(f"RL evaluator field {field!r} is missing")
                            messages = data["prompt"]
                            calls = []
                            prompt = messages
                            signature = _hash({"prompt": messages, "initial_state": row["initial_state"], "tools": data["tools"]})
                            provenance = row.get("provenance")
                            source = row.get("source", provenance.get("source", "unspecified") if isinstance(provenance, dict) else "unspecified")
                        # Ignore differences in system prompts when looking for
                        # evaluation leakage of exact user requests.
                        prompt_sig = _hash([" ".join(m["content"].split()) for m in prompt if m["role"] == "user"])
                        prior = all_prompts.setdefault(prompt_sig, split)
                        if prior != split:
                            raise DatasetError("exact user prompt crosses train/dev/test splits")
                        stat = totals[split]
                        prior_content = signatures.get(signature)
                        if prior_content is not None:
                            stat["exact_duplicates"] += 1
                            diagnostic("warning", path, lineno, "exact duplicate trajectory/task")
                        signatures[signature] = split
                        chars, tokens = _measure(messages, data["tools"], tokenizer)
                        stat["rows"] += 1
                        stat["families"][family] += 1
                        stat["source"][str(source)] += 1
                        stat["chars"].append(chars)
                        stat["tokens"].append(tokens)
                        if kind == "sft":
                            stat["calls"].append(len(calls))
                            stat["turns"].append(sum(1 for m in messages if m["role"] == "assistant"))
                            stat["tool_names"].update(c["function"]["name"] for c in calls)
                            stat["no_tool"] += not calls
                        stat["over_context"] += tokens > context_limit
                        valid_count += 1
                    except (DatasetError, ValueError, TypeError, KeyError, IndexError) as exc:
                        diagnostic("error", path, lineno, str(exc))
            except OSError as exc:
                diagnostic("error", path, 0, str(exc))
        report[kind] = {"rows": row_count, "valid_rows": valid_count, "splits": {}}
        for split, stat in sorted(totals.items()):
            report[kind]["splits"][split] = {
                "rows": stat["rows"], "families": dict(stat["families"]), "source": dict(stat["source"]),
                "serialized_characters": _summary(stat["chars"]),
                "context_tokens": _summary(stat["tokens"]),
                "rows_over_context_limit": stat["over_context"],
                "exact_duplicates": stat["exact_duplicates"],
            }
            if kind == "sft":
                report[kind]["splits"][split].update({
                    "tool_calls": _summary(stat["calls"]),
                    "assistant_turns": _summary(stat["turns"]),
                    "tool_names": dict(stat["tool_names"]),
                    "no_tool_rows": stat["no_tool"],
                })
    return {
        "ok": not error_count, "context_limit": context_limit,
        "count_method": "local_chat_template" if tokenizer else "rough_cjk_and_utf8_json_estimate",
        "tokenizer_path": str(tokenizer_path) if tokenizer_path is not None else None,
        "error_count": error_count, "warning_count": warning_count,
        "errors": errors, "warnings": warnings, **report,
    }


def convert_file(input_path: str | Path, output_path: str | Path, fmt: str, split: str = "train") -> int:
    """Export only an explicitly selected split; reject malformed rows/overwrite."""
    converters = {"trl": to_trl, "swift": to_swift, "rl": rl_prompt_row}
    if fmt not in converters:
        raise DatasetError(f"unknown conversion format {fmt!r}")
    # Do a preflight for the complete source file, not just the selected split.
    # To detect overlap across different source files, use inspect on all files
    # together before any conversion.
    audit = (profile_datasets(rl_paths=[input_path]) if fmt == "rl"
             else profile_datasets(sft_paths=[input_path]))
    if not audit["ok"]:
        first = audit["errors"][0]
        raise DatasetError(f"preflight failed at {first['file']}:{first['line']}: {first['message']}")
    pattern = _canonical_split(split)
    records = []
    for lineno, row in _iter_jsonl(input_path):
        try:
            if isinstance(row, Exception):
                raise row
            _, row_split, _, _ = _metadata(row, is_rl=fmt == "rl")
            if row_split == pattern:
                records.append(_json(converters[fmt](row)))
        except (ValueError, TypeError, KeyError) as exc:
            raise DatasetError(f"{input_path}:{lineno}: {exc}") from exc
    if not records:
        raise DatasetError(f"no matching {pattern} rows in input")
    with Path(output_path).open("x", encoding="utf-8") as f:
        for record in records:
            f.write(record + "\n")
    return len(records)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    inspect = sub.add_parser("inspect", help="audit source JSONL files")
    inspect.add_argument("--sft", nargs="*", default=[])
    inspect.add_argument("--rl", nargs="*", default=[])
    inspect.add_argument("--tokenizer-path", type=Path, help="existing local tokenizer directory; never downloads")
    inspect.add_argument("--context-limit", type=int, default=4096)
    convert = sub.add_parser("convert", help="convert a selected split to trainer-facing JSONL")
    convert.add_argument("--input", required=True, type=Path)
    convert.add_argument("--output", required=True, type=Path)
    convert.add_argument("--format", required=True, choices=("trl", "swift", "rl"))
    convert.add_argument("--split", required=True, choices=("train", "dev", "validation", "test"))
    args = parser.parse_args(argv)
    try:
        if args.command == "inspect":
            if not (args.sft or args.rl):
                parser.error("inspect requires at least one --sft or --rl file")
            report = profile_datasets(args.sft, args.rl, args.tokenizer_path, args.context_limit)
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0 if report["ok"] else 1
        count = convert_file(args.input, args.output, args.format, args.split)
        print(json.dumps({"rows": count, "format": args.format, "split": args.split, "output": str(args.output)}))
        return 0
    except (OSError, ValueError, ImportError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
