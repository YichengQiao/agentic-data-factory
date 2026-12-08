#!/usr/bin/env python3
"""Replace a balanced subset of training-only V3 reference traces with independent read batches.

Only three locally authored V3 families with proven first-observation dependencies
are eligible. No new task, example identity, or model/teacher claim is created.
Do this after the actual Teacher merge; model-produced rows are never repacked.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agentic_factory.environment_v3 import VERSION as ENV_V3
from agentic_factory.office_parallel import ELIGIBLE, FIRST, MAX_PARALLEL_WIDTH, independent_tail
from agentic_factory.factory import atomic_text, write_jsonl
from agentic_factory.model_runner import run_task
from agentic_factory.trajectory import parse_json_object, verify
from scripts.qwen_native_sft import read_bound_jsonl, _validate_candidate, REFERENCE_SOURCE

VERSION = "v3-independent-local-read-batches-v2"


def _call(call: dict) -> tuple[str, dict]:
    fn = call["function"]
    args = fn["arguments"]
    return fn["name"], parse_json_object(args, "reference tool arguments") if isinstance(args, str) else args


def pack_row(row: dict, task: dict) -> dict:
    if task.get("split") != "train" or task.get("environment_version") != ENV_V3 or task.get("family") not in ELIGIBLE:
        raise ValueError("only eligible original V3 train tasks may be repacked")
    if row["metadata"].get("source") != REFERENCE_SOURCE:
        raise ValueError("actual teacher trajectories are immutable")
    if row["metadata"].get("parallel_repack") is not None:
        raise ValueError("reference already repacked")
    initial = verify(task, row["messages"])
    if initial.get("passed") is not True or initial.get("reward") != 1.0:
        raise ValueError("source reference failed fresh replay")
    messages = row["messages"]
    if len(messages) < 8 or len(messages) % 2 or messages[0]["role"] != "user" or messages[-1]["role"] != "assistant":
        raise ValueError("unexpected original serial message shape")
    action_turns = messages[1:-1:2]
    observations = messages[2:-1:2]
    if any(m["role"] != "assistant" or len(m.get("tool_calls", [])) != 1 for m in action_turns) or any(m["role"] != "tool" for m in observations):
        raise ValueError("source must have exact single-call action turns")
    calls = [m["tool_calls"][0] for m in action_turns]
    first_obs = parse_json_object(observations[0]["content"], "first observation")
    if _call(calls[0])[0] != FIRST[task["family"]] or [_call(c) for c in calls[1:]] != independent_tail(task["family"], first_obs):
        raise ValueError("later call arguments not derivable from first observation")
    if any(parse_json_object(m["content"], "tail observation").get("ok") is not True for m in observations[1:]):
        raise ValueError("only successful independent reads eligible")
    # Keep each parallel turn within the existing 256-token RL generation
    # budget on the native Qwen template. CPU tokenizer measurements showed a
    # five-call calendar group spans 293--306 tokens, whereas width 4 fits.
    # Split width 5 into 3+2 (never a trailing singleton); all arguments in
    # both groups remain derivable from the first observation alone.
    widths = [3, 2] if len(calls)-1 == 5 else [len(calls)-1]
    if not all(2 <= w <= MAX_PARALLEL_WIDTH for w in widths):
        raise ValueError("unsupported independent read width")
    packed = deepcopy(row)
    packed_messages = deepcopy(messages[:3]); offset = 1
    for width in widths:
        packed_messages.append({"role": "assistant", "content": action_turns[offset]["content"],
                                "tool_calls": deepcopy(calls[offset:offset+width])})
        packed_messages.extend(deepcopy(observations[offset:offset+width]))
        offset += width
    packed["messages"] = packed_messages + [deepcopy(messages[-1])]
    packed["metadata"]["parallel_repack"] = {"version": VERSION, "independent_reads": len(calls)-1,
        "parallel_call_widths": widths, "original_action_turns": len(action_turns), "new_action_turns": 1+len(widths)}
    result = verify(task, packed["messages"])
    if result.get("passed") is not True or result.get("reward") != 1.0:
        raise ValueError("parallel candidate failed fresh replay")
    # A second check through the actual callback runner, not just an offline
    # verifier, confirms one assistant turn can supply all independent calls.
    answers = iter([m for m in packed["messages"] if m["role"] == "assistant"])
    executed = run_task(task, lambda *_: next(answers), max_turns=16, max_tool_calls=24)
    if executed.get("passed") is not True or executed.get("reward") != 1.0:
        raise ValueError("parallel candidate failed callback replay")
    return packed


def repack_rows(tasks: list[dict], rows: list[dict], manifest: dict, *, fraction: float, seed: int) -> tuple[list[dict], dict]:
    if not (math.isfinite(fraction) and 0 < fraction <= 1) or type(seed) is not int:
        raise ValueError("invalid repack fraction or seed")
    by = {x["id"]: x for x in tasks}
    rb = {x["metadata"]["id"]: x for x in rows}
    if len(by) != len(tasks) or len(rb) != len(rows) or by.keys() != rb.keys():
        raise ValueError("source private/SFT identity mismatch")
    bins: dict[tuple[str, str], list[str]] = defaultdict(list)
    teachers = 0
    for tid, task in by.items():
        if (task.get("split") != "train" or task.get("environment_version") != ENV_V3
                or task.get("provenance", {}).get("synthetic") is not True):
            raise ValueError("all source tasks must be original V3 synthetic train")
        candidate = _validate_candidate(rb[tid], task, manifest, "source V3")
        if candidate.source_class == "teacher":
            teachers += 1
        elif task["family"] in ELIGIBLE:
            bins[(task["family"], task["provenance"]["scenario_variant"])].append(tid)
    selected: set[str] = set()
    by_branch = {}
    for key, ids in sorted(bins.items()):
        order = sorted(ids, key=lambda tid: hashlib.sha256(f"{seed}:{tid}".encode()).hexdigest())
        n = min(len(order), round(len(order)*fraction))
        selected.update(order[:n])
        by_branch["/".join(key)] = {"eligible": len(order), "repacked": n}
    outputs = []
    widths: Counter[int] = Counter()
    for old in rows:
        tid = old["metadata"]["id"]
        new = pack_row(old, by[tid]) if tid in selected else old
        _validate_candidate(new, by[tid], manifest, "repacked V3")
        if tid in selected:
            widths.update(new["metadata"]["parallel_repack"]["parallel_call_widths"])
        outputs.append(new)
    if not selected:
        raise ValueError("no independent-read references repacked")
    return outputs, {"rows": len(rows), "teacher_rows_unchanged": teachers,
                     "eligible_reference_rows": sum(map(len, bins.values())), "repacked_rows": len(selected),
                     "repack_fraction_target": fraction, "repacked_per_family": dict(Counter(by[x]["family"] for x in selected)),
                     "repacked_per_branch": by_branch, "parallel_call_widths": dict(widths),
                     "parallel_action_turns": sum(widths.values()),
                     "parallel_replay_passed": len(selected), "parallel_callback_passed": len(selected),
                     "all_output_replay_passed": len(rows), "row_identity_count_unchanged": True}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--fraction", type=float, default=.5)
    p.add_argument("--seed", type=int, default=2026120412)
    args = p.parse_args(argv)
    out = args.output_dir
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("new output directory must be empty")
    m = args.source_dir/"manifest.json"
    tasks, manifest, private_binding = read_bound_jsonl(args.source_dir/"rl_private_train.jsonl", m)
    rows, _, source_binding = read_bound_jsonl(args.source_dir/"sft_train.jsonl", m)
    outputs, stats = repack_rows(tasks, rows, manifest, fraction=args.fraction, seed=args.seed)
    files = [write_jsonl(out/"rl_private_train.jsonl", tasks), write_jsonl(out/"sft_train.jsonl", outputs)]
    if files[0]["sha256"] != private_binding["sha256"]:
        raise ValueError("private task bytes changed during repack")
    report = {"status": "cpu_repack_audited", "source": manifest["source"], "split": "train",
              "version": VERSION, "seed": args.seed, "rows": len(outputs), "teacher_rows": stats["teacher_rows_unchanged"],
              "reference_rows": len(outputs)-stats["teacher_rows_unchanged"], "files": files,
              "source_manifest_sha256": private_binding["manifest_sha256"], "source_sft_sha256": source_binding["sha256"],
              "source_private_sha256": private_binding["sha256"], "parallel_repack": stats,
              "limitations": ["Only same-ID synthetic references transformed; all model teacher, dev/test, public benchmark and RL train rows unchanged.",
                              "All batch arguments derive from the first successful read alone. No learned model data added. Width five is split into 3+2 to fit the existing 256-token RL turn budget in native-template CPU audit.",
                              "Multiple calls are in one assistant turn; local replay executes each independent read in order, not concurrent real actions."]}
    if "sources" in manifest:
        report["sources"] = manifest["sources"]  # retain exact model/collection lineage of immutable teacher rows
    atomic_text(out/"manifest.json", json.dumps(report, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
