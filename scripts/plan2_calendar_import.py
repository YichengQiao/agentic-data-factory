#!/usr/bin/env python3
"""Lossless public calendar trace import; no generation, replay or model scoring.

Select predeclared source row-number windows and validate only representation,
scope, and call/result linkage. Never execute any calendar operation. Published
decision summaries are retained as metadata, not model-facing supervision.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import unicodedata

REPO = "glouriousgautam/lilm1-tool-teacher-corpora"
REVISION = "0c2f11fae52f3827162621b65623744bc42da937"
LICENSE = "Apache-2.0"
CONFIG = "gemma-26b-a4b-calendar"
TEACHER = "unsloth/gemma-4-26B-A4B-it"
# Exact files already downloaded and pinned against the publisher's SHA.
SHARDS = {
    "train": ("train-000000001-000000500.parquet", "afd2ee655e4005df87c2fa31bc22a2383538c841a81117643f4103441179580c", 1, 500),
    "holdout": ("train-000004501-000005000.parquet", "d2dc217ac0b0c1756ac45d7a33884b4076ee4392820175500afab80a4bd37fe9", 4501, 5000),
}
SNAPSHOTS = {"train": ("viewer-0-64.json", 0, 64), "holdout": ("viewer-4800-32.json", 4800, 32)}
TOOLS = frozenset((
    "calculate_datetime", "get_current_datetime", "list_calendar_events",
    "search_calendar", "create_calendar_event", "update_calendar_event",
    "delete_calendar_event", "create_alarm", "update_alarm", "cancel_alarm",
    "snooze_alarm", "create_reminder", "update_reminder", "delete_reminder",
))
DOMAINS = frozenset((
    "alarm_management", "ambiguity_resolution", "calendar_event_management",
    "date_time_reasoning", "reminder_management", "schedule_modification",
))
RECORD_KEYS = frozenset((
    "blueprint_id", "domain", "pattern", "difficulty", "system_prompt",
    "tools", "user_request", "clarification", "clarified_user_response",
    "steps", "final_answer", "decision_summary",
))
# Strictly prevent hidden reasoning markup from entering model-facing messages.
PRIVATE_TAG = re.compile(r"<\s*/?\s*(?:think|analysis|reasoning|chain_of_thought)(?:\s|>)", re.I)


class Reject(ValueError):
    pass


def require(ok, reason):
    if not ok:
        raise Reject(reason)


def sha256(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def file_sha(p: Path) -> str:
    return sha256(p.read_bytes())


def canonical(obj) -> bytes:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def parse_json(text):
    def pairs(items):
        out = {}
        for key, val in items:
            require(key not in out, "duplicate_json_key")
            out[key] = val
        return out

    def bad_constant(_):
        raise Reject("nonfinite_json")

    require(isinstance(text, str), "invalid_json_text")
    try:
        return json.loads(text, object_pairs_hook=pairs, parse_constant=bad_constant)
    except json.JSONDecodeError as err:
        raise Reject("malformed_json") from err


def visible(text, *, empty=False):
    require(isinstance(text, str) and (empty or bool(text.strip())), "invalid_text")
    require(not PRIVATE_TAG.search(text), "private_reasoning_markup")
    return text


def prompt_group(text):
    # Only for overlap grouping. Never alter the source user message.
    normalized = " ".join(unicodedata.normalize("NFC", text).split()).casefold()
    return sha256(normalized.encode("utf-8"))


def validate_schema(s):
    """Accept only documented simple local schema vocabulary; fail closed otherwise."""
    require(isinstance(s, dict) and not set(s) - {"type", "description", "properties", "required", "additionalProperties", "nullable", "anyOf", "items", "enum"}, "unsupported_schema")
    if "description" in s:
        visible(s["description"], empty=True)
    if "nullable" in s:
        require(type(s["nullable"]) is bool, "invalid_nullable")
    if "type" in s:
        ts = s["type"] if isinstance(s["type"], list) else [s["type"]]
        require(bool(ts) and all(isinstance(t, str) and t in {"object", "array", "string", "integer", "number", "boolean", "null"} for t in ts), "unsupported_schema_type")
    else:
        require("anyOf" in s, "missing_schema_type")
        ts = []
    if "anyOf" in s:
        require(isinstance(s["anyOf"], list) and bool(s["anyOf"]), "invalid_anyof")
        for sub in s["anyOf"]:
            validate_schema(sub)
    if "properties" in s:
        require(isinstance(s["properties"], dict), "invalid_schema_properties")
        for key, child in s["properties"].items():
            visible(key)
            validate_schema(child)
    if "required" in s:
        require(isinstance(s["required"], list) and all(isinstance(k, str) and k in s.get("properties", {}) for k in s["required"]), "invalid_required")
    if "additionalProperties" in s:
        require(type(s["additionalProperties"]) is bool, "unsupported_additional_properties")
    if "items" in s:
        validate_schema(s["items"])
    if "enum" in s:
        require(isinstance(s["enum"], list) and bool(s["enum"]), "invalid_enum")


def conforms(obj, schema):
    if obj is None and schema.get("nullable") is True:
        return True
    if "anyOf" in schema and not any(conforms(obj, child) for child in schema["anyOf"]):
        return False
    types = schema.get("type")
    if types is not None:
        check = {
            "object": lambda x: type(x) is dict,
            "array": lambda x: type(x) is list,
            "string": lambda x: type(x) is str,
            "integer": lambda x: type(x) is int,
            "number": lambda x: type(x) in (int, float),
            "boolean": lambda x: type(x) is bool,
            "null": lambda x: x is None,
        }
        if not any(check[t](obj) for t in (types if isinstance(types, list) else [types])):
            return False
    if "enum" in schema and obj not in schema["enum"]:
        return False
    if type(obj) is dict:
        props = schema.get("properties", {})
        if not set(schema.get("required", ())) <= set(obj):
            return False
        if schema.get("additionalProperties") is False and not set(obj) <= set(props):
            return False
        if not all(conforms(obj[k], sub) for k, sub in props.items() if k in obj):
            return False
    if type(obj) is list and "items" in schema:
        return all(conforms(x, schema["items"]) for x in obj)
    return True


def normalize(row, split, source_file, *, source_method, viewer_row_idx=None):
    require(row.get("teacher_model") == TEACHER, "unexpected_teacher")
    row_no = row.get("row_no")
    require(type(row_no) is int and 1 <= row_no <= 5000, "invalid_source_row_no")
    raw = row.get("record_json")
    rec = parse_json(raw)
    require(isinstance(rec, dict) and set(rec) == RECORD_KEYS, "unexpected_record_fields")
    require(rec["domain"] in DOMAINS and rec["domain"] == row["domain"], "outside_calendar_scope")
    require(rec["pattern"] == row["pattern"], "source_pattern_mismatch")
    visible(rec["blueprint_id"])
    user = visible(rec["user_request"])
    system = visible(rec["system_prompt"])
    final = visible(rec["final_answer"])
    require(isinstance(rec["tools"], list) and bool(rec["tools"]), "invalid_tools")
    tools, by_name = [], {}
    for tool in rec["tools"]:
        require(isinstance(tool, dict) and set(tool) == {"type", "name", "description", "parameters", "strict"}, "invalid_tool_fields")
        name = tool["name"]
        require(tool["type"] == "function" and name in TOOLS and name not in by_name, "outside_calendar_tool_scope")
        require(type(tool["strict"]) is bool, "invalid_tool_strict")
        visible(tool["description"], empty=True)
        schema = tool["parameters"]
        validate_schema(schema)
        require(schema.get("type") == "object", "nonobject_tool_schema")
        by_name[name] = schema
        tools.append({"type": "function", "function": {k: v for k, v in tool.items() if k != "type"}})

    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    clarification = rec["clarification"]
    reply = rec["clarified_user_response"]
    if clarification is not None:
        visible(clarification)
        visible(reply)
    else:
        require(reply is None, "unattached_user_reply")
    inserted = False
    call_ids = set()
    require(isinstance(rec["steps"], list) and bool(rec["steps"]), "invalid_steps")
    for step in rec["steps"]:
        require(isinstance(step, dict) and set(step) == {"assistant_message", "calls", "outputs"}, "invalid_step_fields")
        content = step["assistant_message"]
        if content is not None:
            visible(content, empty=True)
        calls, outputs = step["calls"], step["outputs"]
        require(isinstance(calls, list) and isinstance(outputs, list), "invalid_step_call_output_lists")
        require(bool(calls) or isinstance(content, str) and bool(content.strip()), "empty_assistant_step")
        assistant = {"role": "assistant", "content": content or ""}
        pending = {}
        if calls:
            assistant["tool_calls"] = []
        for call in calls:
            require(isinstance(call, dict) and set(call) == {"type", "id", "call_id", "name", "arguments"}, "invalid_call_fields")
            name = call["name"]
            require(call["type"] == "function_call" and name in by_name, "undeclared_tool")
            cid = visible(call["call_id"])
            visible(call["id"])
            require(cid not in call_ids, "duplicate_call_id")
            call_ids.add(cid)
            args = parse_json(call["arguments"])
            require(type(args) is dict and conforms(args, by_name[name]), "arguments_schema_mismatch")
            visible(call["arguments"], empty=True)
            pending[cid] = name
            assistant["tool_calls"].append({"id": cid, "type": "function", "function": {"name": name, "arguments": args}})
        messages.append(assistant)
        for out in outputs:
            require(isinstance(out, dict) and set(out) == {"type", "call_id", "output"}, "invalid_output_fields")
            cid = out["call_id"]
            require(out["type"] == "function_call_output" and cid in pending, "unmatched_output")
            messages.append({"role": "tool", "name": pending.pop(cid), "tool_call_id": cid, "content": visible(out["output"], empty=True)})
        require(not pending, "missing_output")
        if clarification is not None and content == clarification:
            # Publisher explicitly places the clarification in a step. A reply
            # attaches immediately only when no tool calls intervene.
            require(not inserted and not calls and not outputs, "ambiguous_clarification")
            messages.append({"role": "user", "content": reply})
            inserted = True
    require(clarification is None or inserted, "unplaced_clarification")
    messages.append({"role": "assistant", "content": final})
    summary = rec["decision_summary"]
    require(summary is None or isinstance(summary, str), "invalid_public_summary")
    metadata = {
        "id": f"lilm1-calendar-{row_no:09d}",
        "family": rec["domain"],
        "split": split,
        "source_repo": REPO,
        "source_revision": REVISION,
        "source_rows_revision_pinned": source_method == "pinned_parquet",
        "source_license": LICENSE,
        "source_configuration": CONFIG,
        "source_row_no": row_no,
        "source_shard": source_file,
        "source_record_sha256": sha256(raw.encode("utf-8")),
        "prompt_group_sha256": prompt_group(user),
        "teacher_model": TEACHER,
        "source_blueprint_id": rec["blueprint_id"],
        "source_pattern": rec["pattern"],
        "source_method": source_method,
        "verified": False,
        "replay_verified": False,
        "publisher_decision_summary": summary,
        "publisher_decision_summary_model_input": False,
    }
    if viewer_row_idx is not None:
        metadata["viewer_row_idx"] = viewer_row_idx
    return {"messages": messages, "tools": tools, "metadata": metadata}


def parquet_rows(audit, split, limit):
    import pyarrow.parquet as pq
    name, digest, low, high = SHARDS[split]
    path = audit / name
    require(file_sha(path) == digest, "pinned_shard_hash_mismatch")
    table = pq.read_table(path, columns=["row_no", "record_json", "teacher_model", "domain", "pattern"])
    rows = table.to_pylist()
    row_numbers = [r["row_no"] for r in rows]
    require(len(row_numbers) == high - low + 1 and len(set(row_numbers)) == len(row_numbers) and set(row_numbers) == set(range(low, high + 1)), "unexpected_pinned_shard_row_numbers")
    ordered = sorted(rows, key=lambda r: r["row_no"])
    chosen = ordered[:limit] if split == "train" else ordered[-limit:]
    return [(r, None, name) for r in chosen], {"path": name, "sha256": digest, "source_rows": len(rows), "window_row_no": [r["row_no"] for r in chosen]}


def viewer_rows(audit, split, limit):
    name, offset, n = SNAPSHOTS[split]
    require(limit <= n, "snapshot_window_too_small")
    path = audit / name
    data = parse_json(path.read_text())
    rows = data["rows"]
    require(not data.get("partial") and data["num_rows_total"] == 5000 and len(rows) == n, "incomplete_viewer_snapshot")
    require([r["row_idx"] for r in rows] == list(range(offset, offset+n)), "unexpected_snapshot_indices")
    require(not any(r["truncated_cells"] for r in rows), "truncated_viewer_rows")
    chosen = rows[:limit] if split == "train" else rows[-limit:]
    return [(r["row"], r["row_idx"], name) for r in chosen], {"path": name, "sha256": file_sha(path), "snapshot_rows": len(rows), "window_viewer_indices": [r["row_idx"] for r in chosen]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--method", choices=["parquet", "viewer"], default="parquet")
    parser.add_argument("--train-limit", type=int, default=64)
    parser.add_argument("--holdout-limit", type=int, default=32)
    args = parser.parse_args()
    require(0 < args.train_limit <= 500 and 0 < args.holdout_limit <= 500, "invalid_window_limits")
    require(not args.out_dir.exists() or not any(args.out_dir.iterdir()), "nonempty_output_directory")
    card = args.audit_dir / "README.md"
    upstream_manifest = args.audit_dir / "manifest.json"
    require("license: apache-2.0" in card.read_text().lower() and CONFIG in card.read_text(), "publisher_card_mismatch")
    upstream = parse_json(upstream_manifest.read_text())
    require(upstream["model"] == TEACHER and upstream["status"] == "complete" and upstream["accepted_rows"] == 5000, "publisher_manifest_mismatch")
    if args.method == "parquet":
        source_method, read_rows = "pinned_parquet", parquet_rows
    else:
        # A viewer row snapshot cannot be revision pinned; never assert that it
        # equals the pinned Parquet bytes.
        source_method, read_rows = "viewer_snapshot_unpinned", viewer_rows
    eligible, rejects, source_files, examined = {}, {}, {}, {}
    for split, limit in (("train", args.train_limit), ("holdout", args.holdout_limit)):
        rows, evidence = read_rows(args.audit_dir, split, limit)
        source_files[split] = evidence
        examined[split] = len(rows)
        accepted, failures = [], Counter()
        for row, idx, source_file in rows:
            try:
                accepted.append(normalize(row, split, source_file, source_method=source_method, viewer_row_idx=idx))
            except Reject as err:
                failures[str(err)] += 1
        eligible[split], rejects[split] = accepted, failures

    # Preserve all structurally valid holdout groups; remove exact duplicate
    # prompt groups deterministically before writing, never compare answers.
    heldout_groups = set()
    heldout_source_ids = set()
    result = {}
    for split in ("holdout", "train"):
        seen_groups = set(heldout_groups) if split == "train" else set()
        seen_ids = set(heldout_source_ids) if split == "train" else set()
        rows = []
        for row in eligible[split]:
            meta = row["metadata"]
            group, source_id = meta["prompt_group_sha256"], meta["id"]
            if group in seen_groups:
                rejects[split]["duplicate_exact_prompt_group"] += 1
            elif source_id in seen_ids:
                rejects[split]["duplicate_source_row"] += 1
            else:
                seen_groups.add(group)
                seen_ids.add(source_id)
                rows.append(row)
        result[split] = rows
        if split == "holdout":
            heldout_groups, heldout_source_ids = seen_groups, seen_ids
    require(all(result.values()), "empty_split_after_structural_validation")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    for split in ("train", "holdout"):
        path = args.out_dir / f"{split}.jsonl"
        path.write_bytes(b"".join(canonical(r) + b"\n" for r in result[split]))
        files[split] = {
            "path": path.name, "rows": len(result[split]), "sha256": file_sha(path),
            "family_counts": dict(sorted(Counter(r["metadata"]["family"] for r in result[split]).items())),
        }
    manifest = {
        "status": "static_published_source_only",
        "source": {
            "repo": REPO, "revision": REVISION,
            "source_rows_revision_pinned": args.method == "parquet",
            "publisher_card_revision": REVISION, "license": LICENSE, "configuration": CONFIG,
            "teacher_model": TEACHER, "source_method": source_method,
            "source_card": f"https://huggingface.co/datasets/{REPO}/blob/{REVISION}/README.md",
            "card_sha256": file_sha(card), "publisher_manifest_sha256": file_sha(upstream_manifest),
            "publisher_audit_model_reported": upstream["configuration"].get("gemini_model"),
            "publisher_origin_note": "Publisher declares synthetic Gemma teacher data and describes its own audit configuration; this import does not independently certify upstream authorship or accuracy.",
        },
        "source_files": source_files,
        "source_schema_only": True,
        "allowed_tool_names": sorted(TOOLS),
        "replay_verified_rows": 0,
        "files": files,
        "examined": examined,
        "rejections": {s: dict(sorted(c.items())) for s, c in rejects.items()},
        "exact_prompt_group_overlap": 0,
        "prompt_group_definition": "sha256 of initial user request after NFC, casefold, whitespace collapse; this is not semantic decontamination",
        "data_policy": "Independent published source only; no pre-existing project corpora or model-generated additions. Format/structure/scope only; no score, semantic rewrite, inferred step order, or synthetic repair. No tool execution or independent replay claims. Publisher decision_summary is separate metadata only, not a training label.",
        "scope": "Static synthetic calendar/clock/reminder/alarm observations; never execute published calls or apply to real calendars.",
        "format": "native messages + OpenAI-style function schema; assistant arguments are JSON objects, tool observations unchanged",
    }
    (args.out_dir / "manifest.json").write_bytes(canonical(manifest) + b"\n")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
