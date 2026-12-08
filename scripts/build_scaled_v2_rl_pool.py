#!/usr/bin/env python3
"""Stage a branch-balanced train-only V2 pool (CPU, no model/network calls).

Use only our original synthetic scenario generators, not public benchmark
prompts/answers or teacher inference. The committed 2026-12-02/03 historical
artifacts are a frozen audit scope; new public evaluations are separate and
can be fingerprint-excluded later without importing their answers.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re
import sys
from typing import Iterable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agentic_factory.dataset_v2 import FAMILIES, Scenario, _BUILDERS
from agentic_factory.environment_v2 import VERSION
from agentic_factory.reference_v2 import REFERENCE_POLICY_VERSION
from agentic_factory.trajectory import VERIFIER_VERSION
from agentic_factory.factory import atomic_text, write_jsonl
from scripts.build_v2_rl_pool import (EXCLUDED_DIR_NAMES, FIELDS, Index, _jsonl,
                                         _sqlite_tasks, digest, file_digest,
                                         validate_new)

AUDIT_VERSION = 'v2-scaled-branch-balanced-v1'
BRANCHES = {
    'energy_invoice': ('at_or_under', 'over_budget'),
    'area_efficiency': ('all_zero', 'normal', 'some_zero'),
    'purchase_plan': ('already_sufficient', 'no_eligible_offer', 'selected'),
    'maintenance_window': ('draft', 'unavailable'),
    'meter_fallback': ('backup', 'primary', 'retry'),
    'ticket_triage': ('multiple', 'none', 'normal', 'review'),
    'stock_transfer': ('already_sufficient', 'covered', 'partial', 'unavailable'),
    'warranty_cost': ('category_not_covered', 'covered', 'outside_period', 'service_missing'),
}
AUDIT_ROOTS = (
    '20261202-reference-v1', '20261202-open-model-data', '20261202-rl-v1',
    '20261202-challenge', '20261202-gpu-run',
    '20261203-gpu-run', '20261203-native-sft-data', '20261203-v2-tasks',
    '20261203-v2-production', '20261203-v2-rl-train', '20261203-targeted-numerical',
    '20261203-teacher-calibration', '20261203-native-bf16-eval-fixed60',
    '20261203-public-teacher-data', 'smoke',
)


def published_paths(runs: Path, roots: Iterable[str]) -> list[Path]:
    """Audit existing known local corpora only; never scan public test packages."""
    files = []
    for name in sorted(set(roots)):
        if not (name == 'smoke' or re.fullmatch(r'2026120[23]-[A-Za-z0-9._-]+', name)):
            raise ValueError(f'audit root outside frozen local scope: {name}')
        root = runs/name
        if not root.is_dir():
            raise ValueError(f'missing prior corpus: {name}')
        for p in root.rglob('*'):
            if not p.is_file() or p.is_symlink():
                continue
            rel = p.relative_to(runs)
            if any(part in EXCLUDED_DIR_NAMES for part in rel.parts[:-1]):
                continue
            if p.suffix == '.jsonl' or p.name in {'manifest.json', 'jobs.sqlite3', 'teacher.sqlite3'}:
                files.append(p)
    return sorted(files)


def historical_index(runs: Path, roots: Iterable[str] = AUDIT_ROOTS) -> Index:
    roots = tuple(roots)
    index = Index()
    for path in published_paths(runs, roots):
        display = path.relative_to(runs)
        if path.suffix == '.jsonl':
            raw = path.read_bytes()
            index.add_file(path, 'jsonl', _jsonl(raw, path), digest(raw), display)
        elif path.name == 'manifest.json':
            raw = path.read_bytes()
            row = json.loads(raw)
            if not isinstance(row, dict):
                raise ValueError(f'prior manifest not object: {path}')
            index.add_file(path, 'manifest', [row], digest(raw), display)
        else:
            rows, sha = _sqlite_tasks(path)
            index.add_file(path, 'sqlite_jobs_task', rows, sha, display)
    for name in roots:
        if not any(Path(r['path']).parts[0] == name for r in index.files):
            raise ValueError(f'prior corpus has no auditable files: {name}')
    return index


def branch_quotas(count: int) -> dict[tuple[str, str], int]:
    if count <= 0 or count % len(FAMILIES):
        raise ValueError('count must be a positive multiple of V2 family count')
    per_family = count // len(FAMILIES)
    if per_family < max(map(len, BRANCHES.values())):
        raise ValueError('need enough tasks to cover every scenario branch')
    result = {}
    for fam in FAMILIES:
        base, remainder = divmod(per_family, len(BRANCHES[fam]))
        for i, branch in enumerate(BRANCHES[fam]):
            result[fam, branch] = base + int(i < remainder)
    return result


def stratified_tasks(count: int, seed: int, max_candidates: int) -> tuple[list[dict], dict]:
    quotas = branch_quotas(count)
    observed: Counter = Counter()
    chosen: Counter = Counter()
    tasks = []
    order = list(FAMILIES)
    random.Random(f'{VERSION}:train:{seed}:families').shuffle(order)
    # Preserve the exact V2 RNG/identity derivation; selection is only based
    # on scenario family/branch and fresh train seed, never benchmark scores.
    for index in range(max_candidates):
        family = order[index % len(order)]
        # Once an entire family quota is satisfied, skip its future fixtures.
        if all(chosen[family, b] >= quotas[family, b] for b in BRANCHES[family]):
            continue
        scenario = Scenario(family, seed, 'train', index)
        _BUILDERS[family](scenario)
        branch = scenario.variant
        key = family, branch
        if key not in quotas:
            raise ValueError(f'new unregistered branch: {key}')
        observed[key] += 1
        if chosen[key] < quotas[key]:
            task = scenario.finish()
            tasks.append(task)
            chosen[key] += 1
            if len(tasks) == count:
                return tasks, {
                    'branch_quotas': {':'.join(k): v for k, v in sorted(quotas.items())},
                    'branch_candidates_considered': {':'.join(k): v for k, v in sorted(observed.items())},
                    'candidate_fixtures_built': sum(observed.values()),
                    'last_candidate_index': index,
                    'candidate_limit': max_candidates,
                }
    missing = {':'.join(k): n-chosen[k] for k, n in quotas.items() if chosen[k] < n}
    raise ValueError(f'candidate limit reached before covering branch quotas: {missing}')


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs-dir', required=True, type=Path)
    p.add_argument('--output-dir', required=True, type=Path)
    p.add_argument('--count', type=int, default=6400)
    p.add_argument('--seed', type=int, default=2026120401)
    p.add_argument('--max-candidates', type=int, default=64000)
    a = p.parse_args(argv)
    runs = a.runs_dir.resolve(); out = a.output_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError('new output directory must be empty')
    if not runs.is_dir():
        raise ValueError(f'runs directory missing: {runs}')
    index = historical_index(runs)
    if a.seed in index.values['scenario_seed']:
        raise ValueError('new scenario seed was already used in prior artifacts')
    tasks, selection = stratified_tasks(a.count, a.seed, a.max_candidates)
    report = validate_new(tasks, index, a.seed)
    if report['branch_counts'] != selection['branch_quotas']:
        raise ValueError('verified counts do not match branch plan')
    record = write_jsonl(out/'rl_private_train.jsonl', tasks)
    manifest = {
        'audit_version': AUDIT_VERSION, 'split': 'train', 'source': VERSION,
        'seed': a.seed, 'rows': len(tasks), 'purpose': 'After-public-evaluation candidate RL pool; staged offline, no training launched.',
        'status': 'staged_cpu_only', 'reference_policy': REFERENCE_POLICY_VERSION,
        'verifier': VERIFIER_VERSION,
        'generator_sha256': file_digest(Path(__file__).resolve().parents[1]/'agentic_factory'/'dataset_v2.py'),
        'selection': selection, **report, 'file': record,
        'disjointness': {
            'passed': True, 'checks': list(FIELDS),
            'historical_local_roots': list(AUDIT_ROOTS),
            'prior_files': len(index.files),
            'prior_unique_fingerprints': {k: len(v) for k,v in index.values.items()},
            'prior_declared_scenario_seeds': sorted(index.values['scenario_seed']),
            'prior_source_seed_pairs': [list(x) for x in sorted(index.values['source_seed'])],
            'prior_files_by_kind': dict(Counter(x['kind'] for x in index.files)),
            'indexed_sources': index.files,
            'public_benchmark_policy': 'Official public benchmark roots are separate and intentionally NOT read by this training fixture generator. Before GPU use, compare against frozen public benchmark prompt/ID fingerprints if provided; public prompts/answers must never become training examples.',
            'limitations': [
                'Exact ID/group/normalized prompt/state and scenario seed disjointness is certified against frozen locally available 2026-12-02/03 run artifacts, including independent dev/test/eval and previous teacher DB tasks.',
                'Exact fingerprint separation does not imply semantic/template independence; V2 reusable task families recur. No claim of out-of-domain generalization.',
                'Records without private state or seed checked only through available fields. External/unexported corpora cannot be audited here.',
            ],
        },
        'privacy': 'Private train environment input; model only receives prompt/tools and genuine simulated tool observations, never private state, expected answer, reference plan, branch labels or manifest.',
        'training_note': 'Reference replay verifies environment/expected consistency, not policy success. No teacher generations, optimizer steps or live tools were used.',
    }
    atomic_text(out/'manifest.json', json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({
        'rows': len(tasks), 'families': report['families'], 'branches': report['branch_counts'],
        'reference_replay_passed': report['reference_replay_passed'],
        'prior_files': len(index.files), 'prior_unique_fingerprints': manifest['disjointness']['prior_unique_fingerprints'],
        'selection': selection, 'file': record, 'manifest': str(out/'manifest.json'),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
