#!/usr/bin/env python3
"""Native BF16 Qwen3.6-27B mixed SFT on fresh-replay-verified local data.

This is a new experiment driver, not a mutation of historical pilots. It binds
all input files to explicit manifests, validates every candidate against its
private synthetic task, checks dev/test exclusions and native checkpoint bytes,
then samples without replacement with a configurable local-teacher proportion.
Only public assistant spans are supervised. No network or real tools are used.

Example (substitute actual immutable artifact paths):
  python scripts/qwen_native_sft.py --model-dir MODEL --output-dir NEW_RUN \
    --source MIXED_SFT MIXED_PRIVATE MIXED_MANIFEST \
    --dev V1_DEV V1_MANIFEST --dev V2_DEV V2_MANIFEST \
    --holdout V1_TEST V1_MANIFEST --holdout V2_TEST V2_MANIFEST \
    --holdout CHALLENGE_TEST CHALLENGE_MANIFEST \
    --train-samples 1600 --teacher-ratio 0.60 --eval-count 40
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import signal
import sys
import time
from typing import Any, Callable, Iterable, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from agentic_factory.trajectory import reference_trajectory, verify  # noqa: E402
from qwen_pilot import (  # noqa: E402
    Deadline, EncodedSFT, Journal, canonical, encode_sft, evaluate, gpu_memory,
    inject_lora, load_model, paired_metrics, qwen_eos_ids, sha256_file, stratified_order,
)

VERSION = "native-qwen36-bf16-mixed-sft-v1"
MODEL_REPO = "Qwen/Qwen3.6-27B"
MODEL_REVISION = "1cda14dd71a3f47115850eb790f416f165da1cb5"
REFERENCE_SOURCE = "synthetic_reference_policy"
TEACHER_SOURCES = frozenset({"authorized_open_weight_model_callback", "local_open_weight_model"})
ENV_V1 = "planning-synthetic-v1"
ENV_V2 = "planning-synthetic-v2"
ENV_V3 = "planning-synthetic-v3"
_SHA256 = re.compile(r"[0-9a-f]{64}")
_SHA1 = re.compile(r"[0-9a-f]{40}")
_NO_PRIVATE_ROLES = {"user", "assistant", "tool"}
MODEL_LICENSES = frozenset({"apache-2.0", "mit"})


class GateError(ValueError):
    """Preflight failure rather than silently dropping an invalid candidate."""


@dataclass(frozen=True)
class Candidate:
    row: dict
    task: dict
    source_class: str  # 'teacher' or 'reference'
    source_manifest: str

    @property
    def family(self) -> str:
        return self.task["family"]

    @property
    def branch(self) -> str:
        variant = self.task.get("provenance", {}).get("scenario_variant", "")
        return variant if isinstance(variant, str) else ""


def _hash(obj: Any) -> str:
    return hashlib.sha256(canonical(obj).encode("utf-8")).hexdigest()


def _prompt_hash(prompt: str) -> str:
    return hashlib.sha256(" ".join(prompt.split()).casefold().encode("utf-8")).hexdigest()


def _read_object(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise GateError(f"expected JSON object: {path.name}")
    return data


def _entries(manifest: Mapping[str, Any]) -> list[dict]:
    entries = manifest.get("files")
    if entries is None and isinstance(manifest.get("file"), dict):
        entry = dict(manifest["file"])
        # The challenge manifest binds exactly one dataset and stores its
        # count at top level, unlike the ordinary factory exports.
        if "rows" not in entry and type(manifest.get("rows")) is int:
            entry["rows"] = manifest["rows"]
        entries = [entry]
    if not isinstance(entries, list) or not entries:
        raise GateError("manifest has no file entries")
    if not all(isinstance(item, dict) for item in entries):
        raise GateError("manifest file entry is not an object")
    return entries


def read_bound_jsonl(path: Path, manifest_path: Path) -> tuple[list[dict], dict, dict]:
    """Read bytes once; require immutable path/length/row-count/SHA-256 binding."""
    path, manifest_path = Path(path), Path(manifest_path)
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    if not isinstance(manifest, dict):
        raise GateError("manifest must be an object")
    resolved = path.resolve()
    found = []
    for item in _entries(manifest):
        name = item.get("path", item.get("name"))
        if not isinstance(name, str) or not name:
            raise GateError("manifest entry lacks path")
        name_path = Path(name)
        if name_path.is_absolute() or ".." in name_path.parts:
            raise GateError("manifest path must be relative without traversal")
        if (manifest_path.parent/name_path).resolve() == resolved:
            found.append(item)
    if len(found) != 1:
        raise GateError(f"manifest does not uniquely bind input {path.name}")
    entry = found[0]
    if (type(entry.get("rows")) is not int or entry["rows"] < 0
            or type(entry.get("bytes")) is not int or entry["bytes"] < 0
            or not isinstance(entry.get("sha256"), str) or not _SHA256.fullmatch(entry["sha256"])):
        raise GateError(f"manifest entry has invalid rows/bytes/hash: {path.name}")
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != entry["sha256"] or len(raw) != entry["bytes"]:
        raise GateError(f"file hash/size mismatch: {path.name}")
    rows = []
    for i, line in enumerate(raw.splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except (ValueError, UnicodeError) as exc:
            raise GateError(f"invalid JSONL: {path.name}:{i}") from exc
        if not isinstance(row, dict):
            raise GateError(f"JSONL row must be an object: {path.name}:{i}")
        rows.append(row)
    if len(rows) != entry["rows"]:
        raise GateError(f"file row count mismatch: {path.name}")
    return rows, manifest, {
        "path": str(resolved), "rows": len(rows), "bytes": len(raw), "sha256": digest,
        "manifest": str(manifest_path.resolve()),
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
    }


def _task_meta(task: Mapping[str, Any], splits: set[str]) -> dict:
    for key in ("id", "group_id", "family", "prompt", "split"):
        if not isinstance(task.get(key), str) or not task[key].strip():
            raise GateError(f"private task lacks {key}")
    tid = task["id"]
    if task["split"] not in splits:
        raise GateError(f"unexpected private split for {tid!r}")
    provenance = task.get("provenance")
    if not isinstance(provenance, dict) or provenance.get("synthetic") is not True:
        raise GateError(f"private task is not explicitly synthetic: {tid!r}")
    src = provenance.get("source")
    env = task.get("environment_version") or ENV_V1
    if env not in (ENV_V1, ENV_V2, ENV_V3) or src != env:
        raise GateError(f"unsupported or inconsistent environment lineage: {tid!r}")
    if type(provenance.get("seed")) is not int:
        raise GateError(f"private task lacks reproducible seed: {tid!r}")
    if task["split"] == "train" and (provenance.get("evaluation_only") is True
                                      or provenance.get("challenge_source")):
        raise GateError(f"evaluation-only task in training file: {tid!r}")
    for key in ("initial_state", "expected", "reference_steps", "tools"):
        if key not in task:
            raise GateError(f"private task missing {key}: {tid!r}")
    if not isinstance(task["initial_state"], dict) or not isinstance(task["reference_steps"], list) or not isinstance(task["tools"], list):
        raise GateError(f"malformed private task: {tid!r}")
    return {
        "id": tid, "group_id": task["group_id"], "prompt": _prompt_hash(task["prompt"]),
        "state": _hash(task["initial_state"]), "source_seed": f"{src}:{provenance['seed']}",
        "environment_version": env,
    }


def _model_lineage(meta: Mapping[str, Any], manifest: Mapping[str, Any]) -> dict:
    info = meta.get("model")
    if not isinstance(info, dict):
        # Support explicitly labelled local_open_weight_model rows using the
        # same lineage fields at metadata level. No fallbacks to unknown source.
        info = meta
    if info.get("training_use_authorized") is not True:
        raise GateError("teacher row lacks explicit downstream training authorization")
    for key in ("model_id", "model_revision", "license"):
        value = info.get(key)
        if not isinstance(value, str) or not value.strip() or len(value) > 300:
            raise GateError(f"teacher row lacks {key}")
    if info["license"].casefold() not in MODEL_LICENSES:
        raise GateError("teacher model license not in reviewed permissive allowlist")
    # For an original collection export, model lineage must equal the config
    # it was bound to. Merged manifests can carry multiple source models and
    # are bound by each record + task hash instead.
    cfg = manifest.get("config")
    if isinstance(cfg, dict) and isinstance(cfg.get("model"), dict):
        cm = cfg["model"]
        if cm.get("source") != "local_open_weight_model" or cm.get("training_use_authorized") is not True:
            raise GateError("collection manifest lacks local authorized model lineage")
        for key in ("model_id", "model_revision", "license"):
            if cm.get(key) != info[key]:
                raise GateError(f"teacher row/collection lineage mismatch: {key}")
    return {key: info[key] for key in ("model_id", "model_revision", "license")}


def _validate_candidate(row: dict, task: dict, manifest: Mapping[str, Any],
                        manifest_name: str) -> Candidate:
    tid = task["id"]
    if set(row) != {"messages", "tools", "metadata"}:
        raise GateError(f"training row has private or unexpected fields: {tid!r}")
    meta = row["metadata"]
    if not isinstance(meta, dict):
        raise GateError("training row metadata must be object")
    for key in ("id", "split", "family", "group_id"):
        if meta.get(key) != task.get(key):
            raise GateError(f"row/task {key} mismatch: {tid!r}")
    if meta.get("split") != "train" or meta.get("verified") is not True:
        raise GateError(f"row is not verified train: {tid!r}")
    if meta.get("evaluation_only") is True or meta.get("replay_verified") is False:
        raise GateError(f"non-replay or evaluation row: {tid!r}")
    if meta.get("environment_version") is not None and meta["environment_version"] != (task.get("environment_version") or ENV_V1):
        raise GateError(f"row/task environment version mismatch: {tid!r}")
    source = meta.get("source")
    if source == REFERENCE_SOURCE:
        source_class = "reference"
    elif source in TEACHER_SOURCES:
        source_class = "teacher"
        info = _model_lineage(meta, manifest)
        collection = meta.get("collection")
        if collection is not None:
            if not isinstance(collection, dict) or collection.get("task_sha256") != _hash(task):
                raise GateError(f"teacher collection task hash mismatch: {tid!r}")
            if collection.get("task_source") != task.get("provenance", {}).get("source"):
                raise GateError(f"teacher collection task source mismatch: {tid!r}")
            if manifest.get("config_sha256") and collection.get("config_sha256") != manifest["config_sha256"]:
                raise GateError(f"teacher collection config hash mismatch: {tid!r}")
            # The assembler retains every original collection's config hash
            # and model/backend lineage when combining sources. Verify that a
            # collected row's lineage is actually represented there.
            if manifest.get("source") == "mixed_verified_reference_and_authorized_open_model":
                source_entries = manifest.get("sources")
                if not isinstance(source_entries, list):
                    raise GateError("merged source lacks collection lineage")
                matching = [e for e in source_entries if isinstance(e, dict)
                            and e.get("config_sha256") == collection.get("config_sha256")
                            and e.get("kind") == "teacher"]
                if len(matching) != 1 or not isinstance(matching[0].get("model"), dict):
                    raise GateError(f"teacher collection not bound in merged manifest: {tid!r}")
                lineage = matching[0]["model"]
                if (lineage.get("source") != "local_open_weight_model"
                        or lineage.get("training_use_authorized") is not True
                        or any(lineage.get(key) != info[key] for key in info)
                        or lineage.get("backend_id") != collection.get("backend_id")):
                    raise GateError(f"teacher model/backend lineage differs from merged manifest: {tid!r}")
    else:
        raise GateError(f"unsupported training source: {source!r}")
    if row["tools"] != task["tools"]:
        raise GateError(f"row tool list differs from simulator task: {tid!r}")
    messages = row["messages"]
    if (not isinstance(messages, list) or len(messages) < 2
            or any(not isinstance(m, dict) or m.get("role") not in _NO_PRIVATE_ROLES
                   or set(m) - {"role", "content", "tool_calls", "tool_call_id", "name"}
                   for m in messages)):
        raise GateError(f"private or unsupported SFT messages: {tid!r}")
    # The verifier itself performs protocol + fresh simulator replay, strict
    # tool observation equality, required evidence, final values and state.
    result = verify(task, messages)
    if result.get("passed") is not True or result.get("reward") != 1.0:
        raise GateError(f"fresh replay rejected training candidate: {tid!r}")
    return Candidate(row=row, task=task, source_class=source_class,
                     source_manifest=manifest_name)


def _load_private_pairs(pairs: Sequence[Sequence[Path]], splits: set[str],
                        replay: bool) -> tuple[list[dict], list[dict]]:
    tasks: list[dict] = []
    inputs = []
    ids = set()
    for p, manifest in pairs:
        rows, _, desc = read_bound_jsonl(Path(p), Path(manifest))
        inputs.append(desc)
        for task in rows:
            info = _task_meta(task, splits)
            if info["id"] in ids:
                raise GateError(f"duplicate private evaluation/holdout task: {info['id']!r}")
            ids.add(info["id"])
            if replay and verify(task, reference_trajectory(task)).get("passed") is not True:
                raise GateError(f"held-out dev task fails reference replay: {info['id']!r}")
            tasks.append(task)
    return tasks, inputs


def _exclusion_keys(task: Mapping[str, Any]) -> dict[str, set[str]]:
    split = task["split"]
    meta = _task_meta(task, {split})
    keys = {name: {meta[name]} for name in ("id", "group_id", "prompt", "state", "source_seed")}
    # Challenge rows may expose the base's identifier/group/prompt digest
    # privately for stronger contamination protection.
    prov = task["provenance"]
    for field, kind in (("base_id", "id"), ("base_group_id", "group_id"),
                        ("base_prompt_sha256", "prompt")):
        if isinstance(prov.get(field), str) and prov[field]:
            keys[kind].add(prov[field])
    return keys


def replay_gate(sources: Sequence[Sequence[Path]], dev_pairs: Sequence[Sequence[Path]],
                holdout_pairs: Sequence[Sequence[Path]] = ()) -> tuple[list[Candidate], list[dict], dict]:
    """Audit all source rows before selecting, then deduplicate without repeats."""
    if not sources or not dev_pairs:
        raise GateError("SFT requires manifest-bound train sources and held-out dev tasks")
    dev, dev_inputs = _load_private_pairs(dev_pairs, {"dev", "validation"}, replay=True)
    # Explicit holdout inputs may also include reserved RL train pools. These
    # are Train from the RL phase's perspective, but must remain SFT-excluded.
    holdout, holdout_inputs = _load_private_pairs(
        holdout_pairs, {"test", "dev", "validation", "train"}, replay=False)
    if not dev:
        raise GateError("held-out dev set must be nonempty")
    excluded: dict[str, set[str]] = defaultdict(set)
    dev_excluded: dict[str, set[str]] = defaultdict(set)
    # Never execute reference answer/tool loops for test; only fingerprints are
    # inspected for isolation. Dev references validate the simulator fixture.
    for task in dev:
        keys = _exclusion_keys(task)
        for kind, values in keys.items():
            excluded[kind].update(values)
            dev_excluded[kind].update(values)
    for task in holdout:
        keys = _exclusion_keys(task)
        for kind, values in keys.items():
            if values & dev_excluded[kind]:
                raise GateError(f"dev and separate holdout share {kind}")
            excluded[kind].update(values)

    candidates: list[Candidate] = []
    input_info = []
    rows_by_class = Counter()
    teachers: dict[str, dict] = {}
    by_id: dict[str, Candidate] = {}
    duplicate_ids = 0
    for sft_path, private_path, manifest_path in sources:
        rows, manifest, sft_desc = read_bound_jsonl(Path(sft_path), Path(manifest_path))
        private, manifest2, private_desc = read_bound_jsonl(Path(private_path), Path(manifest_path))
        if sft_desc["manifest_sha256"] != private_desc["manifest_sha256"] or manifest != manifest2:
            raise GateError("source manifest changed while being read")
        inputs = { "sft": sft_desc, "private_tasks": private_desc }
        private_map = {}
        for task in private:
            task_keys = _task_meta(task, {"train"})
            tid = task_keys["id"]
            if tid in private_map:
                raise GateError(f"duplicate private task in source: {tid!r}")
            for kind, values in _exclusion_keys(task).items():
                if values & excluded[kind]:
                    raise GateError(f"train/holdout {kind} overlap: {tid!r}")
            private_map[tid] = task
        matched = set()
        source_seen_ids = set()
        this_counts = Counter()
        for row in rows:
            meta = row.get("metadata")
            tid = meta.get("id") if isinstance(meta, dict) else None
            if not isinstance(tid, str) or tid not in private_map:
                raise GateError("SFT row has no matched manifest-bound private task")
            if tid in source_seen_ids:
                raise GateError(f"duplicate SFT identifier within source: {tid!r}")
            source_seen_ids.add(tid)
            matched.add(tid)
            candidate = _validate_candidate(row, private_map[tid], manifest,
                                            str(Path(manifest_path).resolve()))
            rows_by_class[candidate.source_class] += 1
            this_counts[candidate.source_class] += 1
            if candidate.source_class == "teacher":
                info = _model_lineage(meta, manifest)
                teachers[_hash(info)] = info
            old = by_id.get(tid)
            if old:
                if old.task != candidate.task:
                    raise GateError(f"same task ID has differing private state: {tid!r}")
                duplicate_ids += 1
                # Teacher evidence preferred over the deterministic reference.
                # For equally ranked records compare canonical digest so input
                # source order doesn't control the selection.
                priority = lambda c: (c.source_class != "teacher", _hash(c.row))
                if priority(candidate) < priority(old):
                    by_id[tid] = candidate
            else:
                by_id[tid] = candidate
        if matched != set(private_map):
            raise GateError("source private task file contains unpaired tasks")
        inputs["fresh_replayed"] = len(rows)
        inputs["rows_by_source_class"] = dict(this_counts)
        input_info.append(inputs)

    # Select at most one row per scenario group or identical public prompt,
    # preferring a verified model trajectory. Distinct private tasks sharing
    # one prompt are ambiguous in training context and are never both used.
    seen_group: set[str] = set()
    seen_prompt: set[str] = set()
    group_or_prompt_dedup = 0
    for c in sorted(by_id.values(), key=lambda c: (c.source_class != "teacher", _hash(c.row))):
        grp, ph = c.task["group_id"], _prompt_hash(c.task["prompt"])
        if grp in seen_group or ph in seen_prompt:
            group_or_prompt_dedup += 1
            continue
        seen_group.add(grp)
        seen_prompt.add(ph)
        candidates.append(c)
    if not candidates:
        raise GateError("zero fresh-replay-verified SFT candidates")
    if not any(c.source_class == "teacher" for c in candidates):
        raise GateError("mixed native SFT requires actual replay-verified local teacher rows")
    if not any(c.source_class == "reference" for c in candidates):
        raise GateError("mixed native SFT requires independent reference rows too")
    report = {
        "passed": True,
        "fresh_replayed_candidates": sum(rows_by_class.values()),
        "replayed_by_source_class": dict(rows_by_class),
        "unique_eligible_candidates": len(candidates),
        "unique_by_source_class": dict(Counter(c.source_class for c in candidates)),
        "unique_by_family": dict(Counter(c.family for c in candidates)),
        "duplicate_task_ids_deduplicated": duplicate_ids,
        "duplicate_group_or_prompt_deduplicated": group_or_prompt_dedup,
        "teacher_lineages": list(teachers.values()),
        "dev_tasks": len(dev), "dev_reference_replayed": len(dev),
        "dev_families": dict(Counter(t["family"] for t in dev)),
        "holdout_tasks_fingerprint_only": len(holdout),
        "holdout_splits_fingerprint_only": dict(Counter(t["split"] for t in holdout)),
        "holdout_exact_keys": {k: len(v) for k,v in excluded.items()},
        "source_inputs": input_info, "dev_inputs": dev_inputs,
        "holdout_inputs": holdout_inputs,
        "limitations": [
            "Exact task IDs, scenario groups, prompt/state fingerprints and generator seed checks are not semantic decontamination.",
            "Teacher rights assertions are recorded, not independent legal certification.",
            "Only synthetic simulator replay is verified; no real-world benchmark claims.",
        ],
    }
    return candidates, dev, report


def _balanced_order(items: Iterable[Candidate], seed: int) -> list[Candidate]:
    """Round-robin families and within-family scenario branches."""
    pools: dict[str, dict[str, list[Candidate]]] = defaultdict(lambda: defaultdict(list))
    for item in items:
        pools[item.family][item.branch].append(item)
    rng = random.Random(seed)
    families = sorted(pools)
    rng.shuffle(families)
    family_queues: dict[str, deque] = {}
    for family in families:
        branches = sorted(pools[family])
        rng.shuffle(branches)
        queues = {}
        for branch in branches:
            rows = sorted(pools[family][branch], key=lambda c: c.task["id"])
            rng.shuffle(rows)
            queues[branch] = deque(rows)
        ordered = []
        while queues:
            for branch in branches:
                if branch in queues:
                    ordered.append(queues[branch].popleft())
                    if not queues[branch]:
                        del queues[branch]
        family_queues[family] = deque(ordered)
    result = []
    while family_queues:
        for family in families:
            if family in family_queues:
                result.append(family_queues[family].popleft())
                if not family_queues[family]:
                    del family_queues[family]
    return result


def _parallel_call_widths(row: Mapping[str, Any]) -> list[int]:
    """Count actual same-assistant-turn calls, never inferred metadata labels."""
    return [len(m["tool_calls"]) for m in row["messages"]
            if m["role"] == "assistant" and isinstance(m.get("tool_calls"), list)
            and len(m["tool_calls"]) >= 2]


def select_mixed(candidates: Sequence[Candidate], count: int, teacher_ratio: float, seed: int,
                 encoder: Callable[[dict], Any] | None = None, *,
                 parallel_reference_quota: int = 0) -> tuple[list[tuple[Candidate, Any]], dict]:
    """Choose without replacement by family/branch, preserving requested ratio.

    The optional encoder returns None for an overlong trajectory. Such rows are
    skipped, never truncated or duplicated. If teacher capacity is inadequate,
    fill the gap with unique reference rows and explicitly report it. The
    optional reference-only parallel minimum reserves real multi-call rows
    balanced by family/branch within the available reference slots, after
    teacher selection. No overlong/previously tried row is retried or copied.
    A zero quota uses the original selection order unchanged.
    """
    if type(count) is not int or count <= 1 or not math.isfinite(teacher_ratio) or not 0 < teacher_ratio < 1:
        raise GateError("mixed SFT requires count >1 and teacher ratio strictly between 0 and 1")
    if type(parallel_reference_quota) is not int or not 0 <= parallel_reference_quota <= count:
        raise GateError("parallel reference quota must be an integer in [0, count]")
    if parallel_reference_quota and len({c.task["id"] for c in candidates}) != len(candidates):
        raise GateError("parallel reservation requires unique replay-gated candidates")
    wanted_teacher = min(count-1, max(1, round(count*teacher_ratio)))
    wanted_ref = count - wanted_teacher
    buckets = {
        "teacher": iter(_balanced_order((c for c in candidates if c.source_class == "teacher"), seed+23)),
        "reference": iter(_balanced_order((c for c in candidates if c.source_class == "reference"), seed+7)),
    }
    selected: dict[str, list[tuple[Candidate, Any]]] = {"teacher": [], "reference": []}
    skipped = Counter()
    tried = Counter()
    seen = set()
    reserved_considered = set()
    reserved_selected = set()
    reserved_target = 0

    def fill(kind: str, n: int, *, reserve: bool = False, pool: Any = None) -> None:
        while len(selected[kind]) < n:
            try:
                c = next(buckets[kind] if pool is None else pool)
            except StopIteration:
                return
            # The general reference iterator revisits the *same* pool used
            # for the independent reservation. Skip once, not re-encode,
            # including attempted but overlength reserved candidates.
            if not reserve and kind == "reference" and c.task["id"] in reserved_considered:
                continue
            if c.task["id"] in seen:
                raise GateError("selector received duplicate candidate identity")
            seen.add(c.task["id"])
            if reserve:
                reserved_considered.add(c.task["id"])
            tried[kind] += 1
            encoded = encoder(c.row) if encoder is not None else None
            if encoder is not None and encoded is None:
                skipped[kind] += 1
                continue
            selected[kind].append((c, encoded))
            if reserve:
                reserved_selected.add(c.task["id"])

    fill("teacher", wanted_teacher)
    if parallel_reference_quota:
        reserved_target = min(parallel_reference_quota, count-len(selected["teacher"]))
        parallel_pool = iter(_balanced_order(
            (c for c in candidates if c.source_class == "reference" and _parallel_call_widths(c.row)), seed+31))
        fill("reference", reserved_target, reserve=True, pool=parallel_pool)
    fill("reference", wanted_ref)
    if len(selected["teacher"]) < wanted_teacher:
        fill("reference", count-len(selected["teacher"]))
    if len(selected["reference"]) < wanted_ref:
        fill("teacher", count-len(selected["reference"]))
    total = sum(len(v) for v in selected.values())
    if total != count or not all(selected.values()):
        raise GateError(f"insufficient unique eligible mixed examples: {total}/{count}; "
                        f"teacher={len(selected['teacher'])}, reference={len(selected['reference'])}")
    # Reservation controls membership, not a front-loaded curriculum. Spread
    # the reserved rows over the reference queue in their original balanced
    # order, preserving the teacher/reference interleaving below.
    if reserved_selected:
        rq = deque(item for item in selected["reference"] if item[0].task["id"] in reserved_selected)
        oq = deque(item for item in selected["reference"] if item[0].task["id"] not in reserved_selected)
        n_ref, n_reserved = len(selected["reference"]), len(rq)
        ref_order = []; used_reserved = 0
        for pos in range(n_ref):
            if rq and (not oq or used_reserved < round((pos+1)*n_reserved/n_ref)):
                ref_order.append(rq.popleft()); used_reserved += 1
            else:
                ref_order.append(oq.popleft())
        selected["reference"] = ref_order
    # Interleave source queues approximately proportionally, so a deadline
    # interruption does not disproportionately omit one source.
    n_teacher = len(selected["teacher"])
    tqueue, rqueue = deque(selected["teacher"]), deque(selected["reference"])
    ordered = []
    seen_teacher = 0
    for pos in range(count):
        desired_prefix = round((pos+1)*n_teacher/count)
        if tqueue and (not rqueue or seen_teacher < desired_prefix):
            ordered.append(tqueue.popleft())
            seen_teacher += 1
        else:
            ordered.append(rqueue.popleft())
    source_family = Counter(f"{c.source_class}:{c.family}" for c,_ in ordered)
    parallel_source = Counter()
    parallel_turn_widths = Counter()
    parallel_turn_sources = Counter()
    parallel_reference_families = Counter()
    parallel_reference_branches = Counter()
    for c,_ in ordered:
        widths = _parallel_call_widths(c.row)
        if widths:
            parallel_source[c.source_class] += 1
            parallel_turn_widths.update(widths)
            parallel_turn_sources[c.source_class] += len(widths)
            if c.source_class == "reference":
                parallel_reference_families[c.family] += 1
                if c.branch:
                    parallel_reference_branches[f"{c.family}:{c.branch}"] += 1
    return ordered, {
        "requested": count, "selected": len(ordered), "teacher_ratio_requested": teacher_ratio,
        "teacher_target_rows": wanted_teacher, "reference_target_rows": wanted_ref,
        "teacher_rows": n_teacher, "reference_rows": count-n_teacher,
        "actual_teacher_ratio": n_teacher/count,
        "families": dict(Counter(c.family for c,_ in ordered)),
        "source_family": dict(source_family),
        "branches": dict(Counter(f"{c.family}:{c.branch}" for c,_ in ordered if c.branch)),
        "tried_by_source": dict(tried), "overlong_by_source": dict(skipped),
        "parallel_reference_quota_requested": parallel_reference_quota,
        "parallel_reference_reservation_target": reserved_target,
        "parallel_reference_rows_reserved": len(reserved_selected),
        "parallel_reference_rows_selected": parallel_source["reference"],
        "parallel_reference_quota_shortfall": max(0, parallel_reference_quota-parallel_source["reference"]),
        "parallel_rows_selected": sum(parallel_source.values()),
        "parallel_rows_by_source": dict(parallel_source),
        "parallel_reference_families": dict(parallel_reference_families),
        "parallel_reference_branches": dict(parallel_reference_branches),
        "parallel_action_turns_selected": sum(parallel_turn_widths.values()),
        "parallel_action_turns_by_source": dict(parallel_turn_sources),
        "parallel_call_widths": dict(parallel_turn_widths),
        "repeated_rows": 0,
    }


def validate_assistant_mask(encoded: EncodedSFT, eos_ids: Sequence[int],
                            expected_turns: int) -> None:
    """Fail closed if native tokenization silently loses assistant EOS/labels."""
    if len(eos_ids) != 2 or len(set(eos_ids)) != 2:
        raise GateError("expected the exact Qwen im_end/endoftext token pair")
    if len(encoded.input_ids) != len(encoded.labels) or not encoded.input_ids:
        raise GateError("invalid encoded input/label lengths")
    if encoded.labels[0] != -100 or encoded.assistant_turns != expected_turns:
        raise GateError("assistant mask header/turn count mismatch")
    active = [label for tok, label in zip(encoded.input_ids, encoded.labels)
              if label != -100]
    if (any(label != -100 and label != tok for tok, label in zip(encoded.input_ids, encoded.labels))
            or not active or len(active) != encoded.supervised):
        raise GateError("assistant mask token identity/count mismatch")
    # qwen_eos_ids returns im_end first. Native completed assistant turns
    # each contain exactly one of these real stop tokens; pad/endoftext
    # belongs to neither a target nor the unpadded training sequence.
    if active.count(eos_ids[0]) != expected_turns or eos_ids[1] in active:
        raise GateError("assistant-only mask does not contain exactly one im_end per assistant turn")


def load_native_tokenizer(model_dir: Path):
    """Local-only CPU tokenizer loader; no model or CUDA needed."""
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        str(Path(model_dir).resolve()), local_files_only=True, trust_remote_code=False, use_fast=True)
    if not tokenizer.is_fast or not tokenizer.chat_template:
        raise RuntimeError("official fast tokenizer and native chat template required")
    return tokenizer, qwen_eos_ids(tokenizer)


def prepare_encoded(candidates: Sequence[Candidate], tokenizer: Any, eos_ids: Sequence[int],
                    args: argparse.Namespace, deadline: Deadline) -> tuple[list, dict]:
    def checked_encode(row: dict) -> EncodedSFT | None:
        if deadline.remaining() <= args.reserve_save_seconds or deadline.requested_stop:
            raise RuntimeError("tokenization reached save reserve")
        encoded = encode_sft(tokenizer, row, args.max_seq_len)
        if encoded is not None:
            validate_assistant_mask(encoded, eos_ids,
                                    sum(m["role"] == "assistant" for m in row["messages"]))
        return encoded
    examples, selection = select_mixed(candidates, args.train_samples, args.teacher_ratio,
                                       args.seed, encoder=checked_encode,
                                       parallel_reference_quota=getattr(args, "parallel_reference_quota", 0))
    lengths = sorted(len(enc.input_ids) for _,enc in examples)
    return examples, {
        **selection, "total_tokens": sum(lengths),
        "supervised_tokens": sum(enc.supervised for _,enc in examples),
        "boundary_masked": sum(enc.boundary_masked for _,enc in examples),
        "length_mean": round(sum(lengths)/len(lengths), 2),
        "length_p95": lengths[math.ceil(.95*len(lengths))-1],
        "length_max": lengths[-1],
        "assistant_eos_per_turn_verified": True,
    }


def _checkpoint_hash(path: Path, cancelled: Callable[[], bool] | None = None) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            if cancelled is not None and cancelled():
                raise RuntimeError("checkpoint verification reached cooperative deadline")
            part = f.read(8*1024*1024)
            if not part:
                break
            digest.update(part)
    return digest.hexdigest()


def validate_native_checkpoint(model_dir: Path, revision: str = MODEL_REVISION,
                               cancelled: Callable[[], bool] | None = None) -> dict:
    """Verify publisher-bound native model files before any torch/GPU import."""
    model_dir = Path(model_dir).resolve()
    manifest_path = model_dir/"verified-checkpoint.json"
    manifest = _read_object(manifest_path)
    if (manifest.get("status") != "complete" or manifest.get("repo") != MODEL_REPO
            or manifest.get("revision") != revision or not _SHA1.fullmatch(revision)
            or manifest.get("license") != "Apache-2.0" or "quantization_config" not in manifest
            or manifest["quantization_config"] is not None):
        raise GateError("checkpoint is not the intended complete official native Qwen3.6-27B snapshot")
    entries = manifest.get("verified_files")
    if not isinstance(entries, list) or not entries:
        raise GateError("checkpoint manifest has no verified files")
    started = time.monotonic()
    seen: dict[str, dict] = {}
    total_bytes = 0
    for entry in entries:
        if not isinstance(entry, dict):
            raise GateError("malformed checkpoint file entry")
        name = entry.get("name")
        size = entry.get("size")
        digest = entry.get("sha256")
        if (not isinstance(name, str) or not name or Path(name).name != name or name in seen
                or name in (".", "..") or type(size) is not int or size <= 0
                or not isinstance(digest, str) or not _SHA256.fullmatch(digest)):
            raise GateError("invalid checkpoint file name/size/hash")
        file_path = model_dir/name
        if not file_path.is_file() or file_path.stat().st_size != size:
            raise GateError(f"checkpoint file missing or wrong size: {name}")
        if _checkpoint_hash(file_path, cancelled) != digest:
            raise GateError(f"checkpoint file checksum mismatch: {name}")
        if name.endswith(".safetensors") and entry.get("publisher_sha256") != digest:
            raise GateError(f"weight shard does not match recorded upstream SHA-256: {name}")
        seen[name] = entry
        total_bytes += size
    if manifest.get("bytes") != total_bytes:
        raise GateError("checkpoint total size mismatch")
    required = {"config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
                "generation_config.json", "model.safetensors.index.json"}
    if not required <= seen.keys():
        raise GateError("checkpoint missing required tokenizer/config/index files")
    config = _read_object(model_dir/"config.json")
    text = config.get("text_config")
    if (config.get("model_type") != "qwen3_5" or not isinstance(text, dict)
            or config.get("quantization_config") or text.get("quantization_config")
            or text.get("dtype", text.get("torch_dtype")) not in ("bfloat16", "bf16")):
        raise GateError("model config is not native BF16 Qwen3.5-family text architecture")
    index = _read_object(model_dir/"model.safetensors.index.json")
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise GateError("invalid safetensors weight index")
    shards = {name for name in seen if name.endswith(".safetensors")}
    if any(not isinstance(v, str) for v in weight_map.values()) or set(weight_map.values()) != shards:
        raise GateError("weight index/shard manifest mismatch")
    actual_shards = {p.name for p in model_dir.glob("*.safetensors")}
    if actual_shards != shards:
        raise GateError("unmanifested safetensors checkpoint content")
    dtypes = manifest.get("safetensors_tensor_dtypes")
    if (not isinstance(dtypes, dict) or type(dtypes.get("BF16")) is not int or dtypes["BF16"] <= 0
            or any(k.startswith(("F8", "F4")) or k in ("I8", "I4", "U8", "U4") for k in dtypes)
            or any(type(v) is not int or v <= 0 for v in dtypes.values())):
        raise GateError("checkpoint manifest has compressed or missing BF16 tensors")
    if manifest.get("tensor_count") != sum(dtypes.values()):
        raise GateError("checkpoint tensor count mismatch")
    # Verify actual headers without loading weight tensors into CPU/GPU RAM.
    header_dtypes = Counter()
    header_keys = set()
    for name in sorted(shards):
        if cancelled is not None and cancelled():
            raise RuntimeError("checkpoint header verification reached cooperative deadline")
        with (model_dir/name).open("rb") as f:
            raw_len = f.read(8)
            header_len = int.from_bytes(raw_len, "little")
            if len(raw_len) != 8 or not 0 < header_len < 100_000_000 or header_len > seen[name]["size"]-8:
                raise GateError(f"invalid safetensors header length: {name}")
            header = json.loads(f.read(header_len))
        if not isinstance(header, dict):
            raise GateError("safetensors header must be object")
        for key, tensor in header.items():
            if key == "__metadata__":
                continue
            if not isinstance(tensor, dict) or not isinstance(tensor.get("dtype"), str):
                raise GateError("invalid safetensors tensor entry")
            if key in header_keys or weight_map.get(key) != name:
                raise GateError("safetensors index/header key mismatch")
            header_keys.add(key)
            header_dtypes[tensor["dtype"]] += 1
    if header_keys != set(weight_map) or dict(header_dtypes) != dtypes:
        raise GateError("safetensors header dtypes/keys differ from file manifest")
    upstream_path = model_dir/"upstream-manifest.json"
    upstream_sha = None
    if upstream_path.is_file():
        upstream = _read_object(upstream_path)
        if (upstream.get("repo") != MODEL_REPO or upstream.get("revision") != revision
                or upstream.get("license") != "Apache-2.0"):
            raise GateError("upstream checkpoint metadata identity mismatch")
        source_files = upstream.get("files")
        if not isinstance(source_files, list) or not all(isinstance(v, dict) and isinstance(v.get("rfilename"), str) for v in source_files):
            raise GateError("invalid upstream checkpoint file list")
        source = {v["rfilename"]:v for v in source_files}
        if len(source) != len(source_files) or set(source) != set(seen):
            raise GateError("upstream/checkpoint file set mismatch")
        for name, entry in seen.items():
            original = source[name]
            if entry["size"] != original.get("size"):
                raise GateError(f"upstream file size mismatch: {name}")
            published = (original.get("lfs") or {}).get("sha256")
            if published and published != entry["sha256"]:
                raise GateError(f"upstream publisher digest mismatch: {name}")
            if name.endswith(".safetensors") and not published:
                raise GateError("weight shard missing upstream LFS digest")
        upstream_sha = sha256_file(upstream_path)
    return {
        "repo": MODEL_REPO, "revision": revision, "license": manifest["license"],
        "manifest": str(manifest_path), "manifest_sha256": sha256_file(manifest_path),
        "upstream_manifest_sha256": upstream_sha,
        "bytes": total_bytes, "verified_files": len(seen), "verified_weight_shards": len(shards),
        "safetensors_tensor_dtypes": dtypes,
        "tensor_count": manifest["tensor_count"], "config_sha256": seen["config.json"]["sha256"],
        "tokenizer_sha256": seen["tokenizer.json"]["sha256"],
        "hash_verification_seconds": round(time.monotonic()-started, 3),
        "precision": "verified native unquantized BF16 source",
    }


def _write_selected(path: Path, selected: Sequence[tuple[Candidate, Any]]) -> dict:
    with path.open("x", encoding="utf-8", newline="\n") as f:
        for c,_ in selected:
            f.write(canonical(c.row)+"\n")
    return {"path": str(path), "rows": len(selected), "bytes": path.stat().st_size,
            "sha256": sha256_file(path)}


def save_adapter(model: Any, path: Path, journal: Journal, *, base: Mapping[str, Any],
                 data: Mapping[str, Any], completed: int, train_tokens: int,
                 supervised_tokens: int, committed_rows: int | None = None) -> dict:
    """Adapter-only checkpoint; never overwrite previous good checkpoint."""
    if path.exists():
        raise FileExistsError(f"adapter path already exists: {path.name}")
    tmp = path.with_name(path.name+".tmp")
    if tmp.exists():
        raise FileExistsError(f"stale adapter temporary path: {tmp.name}")
    model.save_pretrained(tmp, safe_serialization=True, save_embedding_layers=False)
    if not (tmp/"adapter_model.safetensors").is_file() or not (tmp/"adapter_config.json").is_file():
        raise RuntimeError("PEFT adapter checkpoint files missing")
    files = [{"name": f.name, "bytes": f.stat().st_size, "sha256": sha256_file(f)}
             for f in sorted(tmp.iterdir()) if f.is_file()]
    meta = {
        "base_model": dict(base), "training_data": dict(data),
        "optimizer_steps_completed": completed, "processed_tokens": train_tokens,
        "supervised_tokens": supervised_tokens, "adapter_only": True,
        "committed_rows": committed_rows,
        "resume_limitation": "Weights-only PEFT checkpoint; optimizer/RNG state not saved. Suitable for adapter inference or new RL phase, not exact interrupted SFT continuation.",
        "files": files,
    }
    (tmp/"adapter-manifest.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2)+"\n",encoding="utf-8")
    os.rename(tmp, path)
    result = {"path": str(path), **meta, "adapter_manifest_sha256": sha256_file(path/"adapter-manifest.json")}
    journal.event("adapter_saved", path=str(path), step=completed,
                  adapter_sha256=next(f["sha256"] for f in files if f["name"] == "adapter_model.safetensors"))
    return result


class TrainingWindow:
    """Share the parent cancellation signal but leave time for post-dev."""
    def __init__(self, parent: Deadline, reserved_after: float):
        self.parent = parent
        self.end = parent.end-reserved_after

    @property
    def requested_stop(self) -> bool:
        return self.parent.requested_stop

    def remaining(self) -> float:
        return max(0.0, min(self.parent.remaining(), self.end-time.monotonic()))


def _write_progress(path: Path, progress: Mapping[str, Any]) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(dict(progress), ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    os.replace(temp, path)


def train_native(model: Any, params: list[Any], torch: Any,
                 examples: Sequence[tuple[Candidate, EncodedSFT]], args: argparse.Namespace,
                 deadline: Deadline | TrainingWindow, journal: Journal, *, base: Mapping[str, Any],
                 data: Mapping[str, Any]) -> dict:
    """Bounded token-weighted AdamW; commits/checkpoints only complete groups."""
    optimizer = torch.optim.AdamW(params, lr=args.learning_rate, weight_decay=0.0,
                                  foreach=False, fused=False)
    optimizer.zero_grad(set_to_none=True)
    acc = args.grad_accum
    dev = model.get_input_embeddings().weight.device
    started = time.monotonic()
    completed = tokens = supervised = consumed = discarded = 0
    losses: list[float] = []
    checkpoints = []
    committed_sources = Counter()
    committed_families = Counter()
    progress_path = args.output_dir/"sft-progress.json"

    def progress(status: str, error: str | None = None) -> dict:
        return {
            "status": status, "error": error,
            "optimizer_steps_requested": args.max_steps, "optimizer_steps_committed": completed,
            "microsteps_committed": completed*acc, "microsteps_executed": consumed,
            "uncommitted_microsteps": consumed-completed*acc,
            "committed_processed_tokens": tokens, "committed_supervised_tokens": supervised,
            "committed_sources": dict(committed_sources), "committed_families": dict(committed_families),
            "checkpoints": list(checkpoints),
            "latest_complete_adapter": checkpoints[-1] if checkpoints else None,
            "updated_utc": datetime.now(timezone.utc).isoformat(),
        }
    _write_progress(progress_path, progress("running"))
    try:
        for start in range(0, len(examples), acc):
            if deadline.remaining() <= args.reserve_save_seconds or deadline.requested_stop:
                break
            group = examples[start:start+acc]
            if len(group) != acc:
                break
            n_supervised = sum(enc.supervised for _,enc in group)
            if n_supervised <= 0:
                raise RuntimeError("optimizer group has no supervised tokens")
            step_tokens = step_supervised = 0
            weighted_loss = 0.0
            mikro = 0
            for c, enc in group:
                if deadline.remaining() <= args.reserve_save_seconds or deadline.requested_stop:
                    break
                ids = torch.tensor([enc.input_ids], dtype=torch.long, device=dev)
                labels = torch.tensor([enc.labels], dtype=torch.long, device=dev)
                out = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                            labels=labels, use_cache=False)
                loss = out.loss
                if loss is None or not bool(torch.isfinite(loss).item()):
                    raise RuntimeError("non-finite or missing assistant loss")
                val = float(loss.detach().item())
                # A global supervised-token mean within this accumulation
                # group, instead of equal weighting differently sized traces.
                scale = enc.supervised/n_supervised
                (loss*scale).backward()
                weighted_loss += val*scale
                mikro += 1
                consumed += 1
                step_tokens += len(enc.input_ids)
                step_supervised += enc.supervised
                journal.append("sft_microsteps.jsonl", {
                    "task_id": c.task["id"], "family": c.family, "source_class": c.source_class,
                    "microstep": consumed, "loss": val, "total_tokens": len(enc.input_ids),
                    "supervised_tokens": enc.supervised, "boundary_masked": enc.boundary_masked,
                })
                del ids, labels, out, loss
            if mikro != acc or deadline.requested_stop or deadline.remaining() <= args.reserve_save_seconds:
                discarded += mikro
                optimizer.zero_grad(set_to_none=True)
                break
            norm = torch.nn.utils.clip_grad_norm_(params, max_norm=1.0,
                                                  error_if_nonfinite=True, foreach=False)
            grad_norm = float(norm.item())
            if not math.isfinite(grad_norm):
                raise RuntimeError("non-finite gradient norm")
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            completed += 1
            tokens += step_tokens
            supervised += step_supervised
            losses.append(weighted_loss)
            committed_sources.update(c.source_class for c,_ in group)
            committed_families.update(c.family for c,_ in group)
            journal.event("sft_optimizer_step", optimizer_step=completed,
                          committed_microsteps=completed*acc, mean_loss=weighted_loss,
                          grad_norm=grad_norm, total_tokens=tokens,
                          supervised_tokens=supervised,
                          elapsed_seconds=round(time.monotonic()-started, 3))
            _write_progress(progress_path, progress("running"))
            if (args.checkpoint_every and (completed == 1 or completed % args.checkpoint_every == 0)
                    and completed < args.max_steps):
                cp = save_adapter(model, args.output_dir/f"adapter-step-{completed:05d}", journal,
                                  base=base, data=data, completed=completed,
                                  train_tokens=tokens, supervised_tokens=supervised,
                                  committed_rows=completed*acc)
                checkpoints.append({"path": cp["path"], "step": completed,
                                    "manifest_sha256": cp["adapter_manifest_sha256"]})
                _write_progress(progress_path, progress("running"))
        if completed:
            b_params = [p for name,p in model.named_parameters() if p.requires_grad and "lora_B" in name]
            if not any(bool(p.detach().abs().max().item() > 0) for p in b_params):
                raise RuntimeError("no LoRA B parameter actually updated")
        _write_progress(progress_path, progress("completed" if completed == args.max_steps else "partial"))
    except Exception as exc:
        # Never publish in-flight optimizer state on failure. The last
        # atomically published adapter checkpoint is safe for a new phase.
        _write_progress(progress_path, progress("error", f"{type(exc).__name__}: {str(exc)[:500]}"))
        raise
    finally:
        optimizer.zero_grad(set_to_none=True)
        del optimizer
        torch.cuda.empty_cache()
    model.gradient_checkpointing_disable()
    if hasattr(model, "disable_input_require_grads"):
        model.disable_input_require_grads()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = True
    if getattr(model.config, "text_config", None):
        model.config.text_config.use_cache = True
    model.eval()
    return {
        "optimizer_steps_requested": args.max_steps, "optimizer_steps_completed": completed,
        "microsteps_committed": completed*acc, "microsteps_executed": consumed,
        "discarded_partial_microsteps": discarded,
        "total_tokens": tokens, "supervised_tokens": supervised,
        "committed_sources": dict(committed_sources), "committed_families": dict(committed_families),
        "mean_loss": sum(losses)/len(losses) if losses else None,
        "first_loss": losses[0] if losses else None, "last_loss": losses[-1] if losses else None,
        "elapsed_seconds": round(time.monotonic()-started, 3),
        "adapter_updated": bool(completed), "checkpoints": checkpoints,
        "devices": gpu_memory(torch),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-dir", type=Path)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--source", nargs=3, action="append", type=Path, required=True,
                   metavar=("SFT_JSONL", "PRIVATE_TRAIN_JSONL", "MANIFEST_JSON"))
    p.add_argument("--dev", nargs=2, action="append", type=Path, required=True,
                   metavar=("PRIVATE_DEV_JSONL", "MANIFEST_JSON"))
    p.add_argument("--holdout", nargs=2, action="append", type=Path, default=[],
                   metavar=("PRIVATE_HOLDOUT_JSONL", "MANIFEST_JSON"),
                   help="Fingerprint only (test, challenge, reserved RL train); never evaluate or train these records")
    p.add_argument("--audit-only", action="store_true", help="Replay data and plan source balance without loading model or GPU")
    p.add_argument("--audit-tokenizer", action="store_true",
                   help="With --audit-only and --model-dir, run exact CPU tokenization/assistant-EOS gate; never load weights")
    p.add_argument("--expected-revision", default=MODEL_REVISION)
    p.add_argument("--train-samples", type=int, default=1600)
    p.add_argument("--teacher-ratio", type=float, default=.60)
    p.add_argument("--parallel-reference-quota", type=int, default=0,
                   help="Optional minimum of unique replay-gated reference rows with >=2 actual calls in the same assistant turn; default 0 preserves original selection")
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--eval-count", type=int, default=40)
    p.add_argument("--max-seq-len", type=int, default=4096)
    p.add_argument("--max-new-tokens", type=int, default=384)
    p.add_argument("--max-turns", type=int, default=16)
    p.add_argument("--budget-seconds", type=float, default=21600)
    p.add_argument("--deadline-utc")
    p.add_argument("--eval-budget-seconds", type=float, default=3600)
    p.add_argument("--reserve-save-seconds", type=float, default=120)
    p.add_argument("--post-eval-reserve-seconds", type=float,
                   help="Reserve global deadline for post-SFT dev; default min(eval budget, 15%% total budget)")
    p.add_argument("--max-memory-gib", type=int, default=35)
    p.add_argument("--learning-rate", type=float, default=5e-5)
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--checkpoint-every", type=int, default=200,
                   help="Save adapter-only after first update, then at interval; 0 disables periodic saves")
    p.add_argument("--seed", type=int, default=20261203)
    p.add_argument("--skip-baseline", action="store_true")
    args = p.parse_args(argv)
    if not args.audit_only and args.model_dir is None:
        p.error("--model-dir is required for actual training")
    if args.audit_tokenizer and (not args.audit_only or args.model_dir is None):
        p.error("--audit-tokenizer requires --audit-only and --model-dir")
    for key in ("train_samples", "grad_accum", "eval_count", "max_seq_len", "max_new_tokens",
                "max_turns", "max_memory_gib", "lora_rank"):
        if getattr(args,key) <= 0:
            p.error(f"{key} must be positive")
    for key in ("budget_seconds", "eval_budget_seconds", "reserve_save_seconds", "learning_rate"):
        if not math.isfinite(getattr(args,key)) or getattr(args,key) <= 0:
            p.error(f"{key} must be finite and positive")
    if (not 0 < args.teacher_ratio < 1 or args.train_samples <= 1
            or args.train_samples % args.grad_accum or args.checkpoint_every < 0
            or not 0 <= args.parallel_reference_quota <= args.train_samples
            or args.reserve_save_seconds >= args.budget_seconds
            or args.max_new_tokens >= args.max_seq_len):
        p.error("invalid mixed sample count, ratio, accumulation, checkpoint or budget")
    if args.post_eval_reserve_seconds is None:
        args.post_eval_reserve_seconds = min(args.eval_budget_seconds, args.budget_seconds*.15)
    if (not math.isfinite(args.post_eval_reserve_seconds) or args.post_eval_reserve_seconds < 0
            or args.post_eval_reserve_seconds + args.reserve_save_seconds >= args.budget_seconds):
        p.error("post-evaluation reserve and checkpoint reserve must fit total budget")
    if not _SHA1.fullmatch(args.expected_revision):
        p.error("expected revision must be exact 40-hex commit")
    args.max_steps = args.train_samples // args.grad_accum
    args.decompress_quantized = False  # impossible to opt-in in this native-only driver
    return args


def _json_settings(args: argparse.Namespace) -> dict:
    return json.loads(json.dumps(vars(args), default=str))


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    os.environ.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                       "HF_DATASETS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
                       "TOKENIZERS_PARALLELISM": "false"})
    deadline = Deadline(args.budget_seconds, args.deadline_utc)
    signal.signal(signal.SIGTERM, deadline.stop)
    signal.signal(signal.SIGINT, deadline.stop)
    started = time.monotonic()
    journal = Journal(args.output_dir)
    metrics: dict[str, Any] = {
        "version": VERSION, "status": "running", "started_utc": datetime.now(timezone.utc).isoformat(),
        "settings": _json_settings(args),
        "limitations": [
            "Native BF16 base, single-process model parallel, not a full-parameter or optimized distributed SFT run.",
            "All training rows must pass fresh synthetic replay; static public data is not accepted.",
            "Only held-out dev is evaluated here; test and challenge are fingerprint exclusions.",
        ],
    }
    journal.save_metrics(metrics)
    try:
        candidates, dev, gate = replay_gate(args.source, args.dev, args.holdout)
        metrics["replay_gate"] = gate
        journal.event("replay_gate", passed=True,
                      fresh_replayed=gate["fresh_replayed_candidates"], unique=gate["unique_eligible_candidates"],
                      source_counts=gate["unique_by_source_class"], dev=gate["dev_tasks"])
        journal.save_metrics(metrics)
        if len(dev) < args.eval_count:
            raise GateError(f"insufficient held-out dev tasks: {len(dev)}/{args.eval_count}")
        tasks = stratified_order(dev, args.seed+1)[:args.eval_count]
        metrics["eval_task_ids"] = [t["id"] for t in tasks]
        metrics["eval_families"] = dict(Counter(t["family"] for t in tasks))
        metrics["eval_split"] = sorted({t["split"] for t in tasks})
        if args.audit_only:
            if args.audit_tokenizer:
                tokenizer, eos_ids = load_native_tokenizer(args.model_dir)
                _, metrics["selection"] = prepare_encoded(candidates, tokenizer, eos_ids, args, deadline)
                metrics["tokenizer_audit"] = {
                    "eos_token_ids": eos_ids,
                    "tokenizer_sha256": sha256_file(args.model_dir/"tokenizer.json"),
                    "template_sha256": sha256_file(args.model_dir/"chat_template.jinja"),
                    "weights_loaded": False,
                }
                journal.event("tokenizer_audit_passed", **metrics["selection"], **metrics["tokenizer_audit"])
            else:
                _, metrics["selection_plan_without_tokenizer"] = select_mixed(
                    candidates, args.train_samples, args.teacher_ratio, args.seed,
                    parallel_reference_quota=args.parallel_reference_quota)
            metrics["status"] = "audit_only_passed"
            return 0
        if deadline.remaining() <= args.reserve_save_seconds:
            raise RuntimeError("data replay consumed training budget")
        base = validate_native_checkpoint(args.model_dir, args.expected_revision,
                                          cancelled=lambda: deadline.requested_stop or deadline.remaining() <= args.reserve_save_seconds)
        metrics["native_checkpoint"] = base
        journal.event("native_checkpoint_verified", **base)
        journal.save_metrics(metrics)
        if deadline.remaining() <= args.reserve_save_seconds:
            raise RuntimeError("model checksum verification consumed training budget")
        import torch
        import transformers
        import peft
        import accelerate
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA required for actual native BF16 training")
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        random.seed(args.seed)
        metrics["versions"] = {"torch": str(torch.__version__), "transformers": transformers.__version__,
                               "peft": peft.__version__, "accelerate": accelerate.__version__,
                               "cuda": torch.version.cuda}
        metrics["initial_devices"] = gpu_memory(torch)
        journal.event("start", versions=metrics["versions"], devices=metrics["initial_devices"])

        # Encode with the official local tokenizer before allocating model
        # weights; check complete assistant-only sequences and quota.
        tokenizer, eos_ids = load_native_tokenizer(args.model_dir)
        examples, metrics["selection"] = prepare_encoded(candidates, tokenizer, eos_ids, args, deadline)
        selected = _write_selected(args.output_dir/"selected_sft_train.jsonl", examples)
        metrics["selected_file"] = selected
        journal.event("mixed_selection", **metrics["selection"])
        journal.save_metrics(metrics)
        model, loaded_tokenizer = load_model(args, torch, journal)
        if tokenizer.chat_template != loaded_tokenizer.chat_template or qwen_eos_ids(tokenizer) != qwen_eos_ids(loaded_tokenizer):
            raise RuntimeError("tokenizer changed after training sequence encoding")
        del tokenizer
        tokenizer = loaded_tokenizer
        if model._pilot_precision_note != "native checkpoint loaded BF16":
            raise RuntimeError("unexpected non-native model load")
        metrics["loaded_model"] = {
            "parameters": sum(p.numel() for p in model.parameters()),
            "parameter_dtypes": sorted({str(p.dtype) for p in model.parameters()}),
            "precision_note": model._pilot_precision_note,
            "tokenizer_eos_token_ids": qwen_eos_ids(tokenizer),
            "config_sha256": base["config_sha256"],
        }
        journal.save_metrics(metrics)
        baseline = []
        if args.skip_baseline:
            metrics["baseline"] = {"skipped": True}
        else:
            baseline, metrics["baseline"] = evaluate(model, tokenizer, torch, tasks, args, deadline, journal, "baseline")
        journal.save_metrics(metrics)
        if deadline.remaining() <= args.reserve_save_seconds:
            raise RuntimeError("baseline consumed training budget")
        training_deadline = TrainingWindow(deadline, args.post_eval_reserve_seconds)
        metrics["training_window"] = {
            "seconds_available_after_baseline": round(training_deadline.remaining(), 3),
            "post_dev_reserved_seconds": args.post_eval_reserve_seconds,
            "adapter_save_reserve_seconds": args.reserve_save_seconds,
        }
        journal.event("training_window", **metrics["training_window"])
        if training_deadline.remaining() <= args.reserve_save_seconds:
            raise RuntimeError("baseline consumed reserved training window")
        model, params, metrics["lora"] = inject_lora(model, torch, args, journal)
        metrics["sft"] = train_native(model, params, torch, examples, args, training_deadline, journal,
                                      base=base, data=selected)
        journal.save_metrics(metrics)
        completed = metrics["sft"]["optimizer_steps_completed"]
        if completed:
            metrics["adapter"] = save_adapter(
                model, args.output_dir/"adapter", journal, base=base, data=selected,
                completed=completed, train_tokens=metrics["sft"]["total_tokens"],
                supervised_tokens=metrics["sft"]["supervised_tokens"],
                committed_rows=metrics["sft"]["microsteps_committed"])
            progress_path = args.output_dir/"sft-progress.json"
            if progress_path.is_file():
                progress = _read_object(progress_path)
                progress["latest_complete_adapter"] = {
                    "path": metrics["adapter"]["path"], "step": completed,
                    "manifest_sha256": metrics["adapter"]["adapter_manifest_sha256"],
                }
                _write_progress(progress_path, progress)
            journal.save_metrics(metrics)
            valid_baseline_ids = {r["task_id"] for r in baseline if not r.get("deadline_interrupted")}
            post_tasks = tasks if args.skip_baseline else [t for t in tasks if t["id"] in valid_baseline_ids]
            post, metrics["post_sft"] = evaluate(model, tokenizer, torch, post_tasks, args, deadline, journal, "post_sft")
            metrics["paired_comparison"] = paired_metrics(baseline, post)
            complete = (completed == args.max_steps and len(post_tasks) == len(tasks)
                        and len(post) == len(tasks) and not any(r.get("deadline_interrupted") for r in post)
                        and (args.skip_baseline or len(valid_baseline_ids) == len(tasks)))
            metrics["status"] = "completed" if complete else "partial"
        else:
            metrics["status"] = "partial_no_optimizer_update"
        metrics["final_devices"] = gpu_memory(torch)
        return 0 if metrics["status"] in ("completed", "partial") else 2
    except Exception as exc:
        metrics["status"] = "error"
        metrics["error"] = f"{type(exc).__name__}: {str(exc)[:900]}"
        # The independent progress journal survives training exceptions even
        # when train_native cannot return a summary. Retain last valid adapter
        # metadata rather than treating unfinished temp files as checkpoints.
        progress_path = args.output_dir/"sft-progress.json"
        if progress_path.is_file():
            try:
                metrics["sft_progress"] = _read_object(progress_path)
            except (OSError, ValueError):
                pass
        journal.event("error", error=metrics["error"])
        return 1
    finally:
        metrics["elapsed_seconds"] = round(time.monotonic()-started, 3)
        metrics["finished_utc"] = datetime.now(timezone.utc).isoformat()
        metrics["deadline_remaining_seconds"] = round(deadline.remaining(), 3)
        journal.save_metrics(metrics)
        journal.event("finish", status=metrics["status"], elapsed_seconds=metrics["elapsed_seconds"])


if __name__ == "__main__":
    raise SystemExit(main())
