"""Held-out robustness challenge in the original synthetic business simulator.

This is a deterministic, fresh-seed test dataset, not a new source of training
examples. Challenge transformations do not change business requirements, keys,
oracle answers, permitted tools, initial state, or reference actions. The
private task file is for an isolated test evaluator only.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
from typing import Any, Iterable

from .environment import FAMILIES, generate_tasks
from .trajectory import REFERENCE_POLICY_VERSION, VERIFIER_VERSION, reference_trajectory, verify


CHALLENGE_VERSION = "planning-heldout-robustness-v1"
CHALLENGE_SEED = 20_901_217
CHALLENGE_COUNT = 96
MARKER = " 最终只输出一个 JSON 对象，键名恰好为："
TYPE_RULE = "。数值保持 JSON 数字、布尔值保持 JSON 布尔类型、未知按题目指定 null。"
VARIANTS = (
    "ticket_envelope",
    "contract_first",
    "english_contract",
    "neutral_context",
    "structured_keys",
    "permuted_keys",
    "clause_list",
    "bilingual_handoff",
)


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _prompt_signature(text: str) -> str:
    return _digest(" ".join(text.split()).encode("utf-8"))


def _original_contract(task: dict) -> tuple[str, list[str], str]:
    """Extract the fixed public JSON-format contract, never the answer values."""
    try:
        body, tail = task["prompt"].rsplit(MARKER, 1)
    except ValueError as exc:
        raise ValueError("base task lacks the expected public output contract") from exc
    keys = list(task["expected"])
    # Detect generator schema drift instead of silently changing semantics.
    if tail != ", ".join(keys) + TYPE_RULE:
        raise ValueError("base task output-key contract changed")
    return body, keys, MARKER.strip() + tail


def _render_variant(task: dict, variant: str) -> tuple[str, list[str]]:
    body, keys, contract = _original_contract(task)
    order = list(keys)
    if variant == "ticket_envelope":
        prompt = f"【模拟业务工单｜执行说明】\n\n{body}\n\n【验收输出】\n{contract}"
    elif variant == "contract_first":
        prompt = f"请先阅读输出格式约定。\n{contract}\n\n实际任务：\n{body}"
    elif variant == "english_contract":
        key_text = ", ".join(keys)
        prompt = (
            f"业务请求：\n{body}\n\n"
            "Output contract: Return exactly one JSON object and no other text. "
            f"Use exactly these case-sensitive key names: {key_text}. "
            "Preserve numbers as JSON numbers, booleans as JSON booleans, "
            "and unknown values as null when the task specifies null."
        )
    elif variant == "neutral_context":
        prompt = (
            "归档背景：本练习的文档封面采用灰蓝色，仅属于版式记录，"
            "与下列业务任务的设备、查询条件、工具及结果无关。\n\n"
            f"待处理事项：\n{body}\n\n{contract}\n"
            "上方归档背景不属于结果字段，也不改变任何业务条件。"
        )
    elif variant == "structured_keys":
        prompt = (
            f"## 任务正文\n{body}\n\n"
            "## 输出格式（仅一个 JSON 对象，不附加文字）\n"
            "键名集合恰好为以下字段：\n"
            + "\n".join(f"- {key}" for key in keys)
            + "\n数值保持 JSON 数字、布尔值保持 JSON 布尔类型、未知按题目指定 null。"
        )
    elif variant == "permuted_keys":
        # Required field order has no JSON-object semantics.
        order = list(reversed(keys))
        prompt = f"{body}\n\n最终只输出一个 JSON 对象，键名恰好为：" + ", ".join(order) + TYPE_RULE
    elif variant == "clause_list":
        # Preserve each sentence, including its punctuation and literal IDs.
        sentences = body.split("。")
        clauses = [sentence + ("。" if i < len(sentences)-1 else "")
                   for i, sentence in enumerate(sentences) if sentence.strip()]
        prompt = "核对以下同一业务需求的各项内容：\n" + "\n".join("- " + sentence for sentence in clauses)
        prompt += "\n\n输出约定：\n" + contract
    elif variant == "bilingual_handoff":
        prompt = (
            "Handoff note / 交接说明：Complete the single simulated business request below.\n"
            f"-----\n{body}\n-----\n"
            f"Acceptance format / 验收格式：\n{contract}"
        )
    else:
        raise ValueError(f"unknown variant {variant!r}")
    if set(order) != set(keys):
        raise AssertionError("challenge variant changed required output keys")
    if prompt == task["prompt"]:
        raise AssertionError("challenge variant was not applied")
    return prompt, order


def _permute_tools(tools: list[dict], rng: random.Random) -> list[dict]:
    result = deepcopy(tools)
    if len(result) > 1:
        original = [tool["function"]["name"] for tool in result]
        rng.shuffle(result)
        if [tool["function"]["name"] for tool in result] == original:
            result = result[1:] + result[:1]
    return result


def _equivalent_tools(a: list[dict], b: list[dict]) -> bool:
    key = lambda tool: tool["function"]["name"]
    return sorted(a, key=key) == sorted(b, key=key)


def transform_task(base: dict, variant: str, challenge_seed: int = CHALLENGE_SEED) -> dict:
    """Apply a semantics-preserving public presentation change to a fresh task."""
    if base.get("split") != "test":
        raise ValueError("challenge transformation accepts only test split tasks")
    task = deepcopy(base)
    prompt, key_order = _render_variant(base, variant)
    base_id, base_group = base["id"], base["group_id"]
    tag = _digest(f"{CHALLENGE_VERSION}:{challenge_seed}:{base_group}".encode("utf-8"))[:20]
    task["id"] = f"challenge-task-{tag}"
    task["group_id"] = f"challenge-test-{tag}"
    task["prompt"] = prompt
    task["tools"] = _permute_tools(base["tools"], random.Random(f"{challenge_seed}:{base_id}:tools"))
    if not _equivalent_tools(task["tools"], base["tools"]):
        raise AssertionError("challenge changed tool/schema semantics")
    task["provenance"] = {
        **base["provenance"],
        "challenge_source": CHALLENGE_VERSION,
        "challenge_seed": challenge_seed,
        "perturbation": variant,
        "base_id": base_id,
        "base_group_id": base_group,
        "base_prompt_sha256": _prompt_signature(base["prompt"]),
        "required_keys": key_order,
        "tool_order_changed": task["tools"] != base["tools"],
        "output_key_order_changed": key_order != list(base["expected"]),
        "evaluation_only": True,
    }
    return task


def challenge_tasks(count: int = CHALLENGE_COUNT, seed: int = CHALLENGE_SEED) -> list[dict]:
    """Generate only fresh-seed deterministic test tasks."""
    if type(count) is not int or count <= 0:
        raise ValueError("challenge count must be a positive integer")
    base = generate_tasks(count, seed, "test")
    # The environment's family ordering repeats each len(FAMILIES) tasks.
    # A family-specific counter makes the assignment robust to a change in that
    # ordering while giving each family each perturbation once at count=96.
    seen: Counter[str] = Counter()
    tasks = []
    for row in base:
        family = row["family"]
        i = seen[family]
        seen[family] += 1
        variants = list(VARIANTS)
        random.Random(f"{CHALLENGE_VERSION}:{seed}:{family}:variants").shuffle(variants)
        tasks.append(transform_task(row, variants[i % len(variants)], seed))
    return tasks


def _read_exclusions(paths: Iterable[str | Path]) -> tuple[dict[str, set[str]], list[dict]]:
    indexes: dict[str, set[str]] = {"id": set(), "group": set(), "prompt": set(), "state": set(), "seed": set()}
    records = []
    for path in paths:
        p = Path(path)
        raw = p.read_bytes()
        rows = 0
        for lineno, line in enumerate(raw.decode("utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                task = json.loads(line)
                provenance = task.get("provenance", {})
                indexes["id"].add(task["id"])
                indexes["group"].add(task["group_id"])
                indexes["prompt"].add(_prompt_signature(task["prompt"]))
                indexes["state"].add(_digest(_canonical(task["initial_state"]).encode("utf-8")))
                if type(provenance.get("seed")) is int:
                    indexes["seed"].add(str(provenance["seed"]))
                rows += 1
            except (ValueError, TypeError, KeyError, AttributeError) as exc:
                raise ValueError(f"invalid private exclusion task {p}:{lineno}: {exc}") from exc
        records.append({"path": str(p), "rows": rows, "sha256": _digest(raw)})
    return indexes, records


def _check_disjoint(tasks: Iterable[dict], excluded: dict[str, set[str]], seed: int) -> None:
    if str(seed) in excluded["seed"]:
        raise ValueError("challenge seed overlaps an exclusion corpus")
    own = {key: set() for key in excluded}
    for task in tasks:
        p = task["provenance"]
        keys = {
            "id": (task["id"], p["base_id"]),
            "group": (task["group_id"], p["base_group_id"]),
            "prompt": (_prompt_signature(task["prompt"]), p["base_prompt_sha256"]),
            "state": (_digest(_canonical(task["initial_state"]).encode("utf-8")),),
        }
        if task["split"] != "test":
            raise ValueError("challenge row does not belong to test")
        for kind, values in keys.items():
            for value in set(values):
                if value in own[kind]:
                    raise ValueError(f"duplicated {kind} within challenge corpus")
                if value in excluded[kind]:
                    raise ValueError(f"challenge {kind} overlaps excluded corpus")
                own[kind].add(value)


def write_challenge(
    output_dir: str | Path,
    excluded_paths: Iterable[str | Path] = (),
    count: int = CHALLENGE_COUNT,
    seed: int = CHALLENGE_SEED,
) -> dict:
    """Produce evaluator-private JSONL + manifest; deterministic/no overwrite."""
    tasks = challenge_tasks(count, seed)
    indexes, excluded = _read_exclusions(excluded_paths)
    _check_disjoint(tasks, indexes, seed)
    family_counts = Counter(task["family"] for task in tasks)
    perturb_counts = Counter(task["provenance"]["perturbation"] for task in tasks)
    for task in tasks:
        result = verify(task, reference_trajectory(task))
        if result.get("passed") is not True:
            raise ValueError(f"challenge {task['id']} reference verification failed")
    # No reference trajectory (SFT messages) exported here. All task contents are
    # private evaluator fixtures with expected/state/reference_steps. JSONL
    # bytes are deterministic: the tool LIST order is retained while object
    # keys are canonicalized.
    raw = "".join(_canonical(task) + "\n" for task in tasks).encode("utf-8")
    manifest = {
        "version": CHALLENGE_VERSION,
        "split": "test",
        "evaluation_only": True,
        "seed": seed,
        "rows": len(tasks),
        "families": dict(sorted(family_counts.items())),
        "perturbations": dict(sorted(perturb_counts.items())),
        "tool_schema_order_changed": sum(task["provenance"]["tool_order_changed"] for task in tasks),
        "output_key_order_changed": sum(task["provenance"]["output_key_order_changed"] for task in tasks),
        "reference_policy": REFERENCE_POLICY_VERSION,
        "verifier": VERIFIER_VERSION,
        "reference_verification_passed": len(tasks),
        "excluded_corpora": excluded,
        "disjointness_checks": ["seed", "task_id", "group_id", "base/transformed user prompt", "initial_state hash"],
        "file": {"path": "rl_private_test.jsonl", "bytes": len(raw), "sha256": _digest(raw)},
        "privacy": "Synthetic evaluator-private state, reference steps, and expected answers. Only public prompt and tools are model-visible. Never train on these tasks.",
        "limitations": [
            "Reference-policy verification only; no Student model has been run or scored.",
            "Fresh synthetic scenarios from the same simulator families and public answer-key contract. Changes test prompt presentation and tool ordering, not fundamentally unseen objectives or production generalization.",
            "English variants are bilingual framing/output contracts, not a fully independent multilingual benchmark.",
            "Exact fingerprint/group/seed disjointness does not prove semantic or template-level independence.",
            "Use one fixed challenge manifest only for final evaluation, not iterative prompt tuning or hyperparameter selection.",
        ],
    }
    packed_manifest = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    files = {root / "rl_private_test.jsonl": raw, root / "manifest.json": packed_manifest}
    # Idempotent reproduction; reject partial/nonmatching preexisting data.
    existing = [path for path in files if path.exists()]
    if existing:
        if len(existing) != len(files) or any(path.read_bytes() != data for path, data in files.items()):
            raise FileExistsError("challenge output directory contains a partial or different dataset")
        return manifest
    for path, data in files.items():
        with path.open("xb") as f:
            f.write(data)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--exclude", nargs="*", type=Path, default=[])
    parser.add_argument("--count", type=int, default=CHALLENGE_COUNT)
    parser.add_argument("--seed", type=int, default=CHALLENGE_SEED)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(write_challenge(args.output_dir, args.exclude, args.count, args.seed), ensure_ascii=False, indent=2))
    except (OSError, ValueError) as exc:
        parser.exit(1, f"challenge error: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
