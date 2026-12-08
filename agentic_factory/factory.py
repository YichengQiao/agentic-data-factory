"""Durable single-writer reference-trajectory generation and checked exports.

Private simulator state and evaluation truth never appear in SFT records.
The reference policy is explicitly labeled synthetic, not a proprietary teacher.
"""
from __future__ import annotations

import hashlib
import fcntl
import json
import os
import sqlite3
import time
from collections import Counter
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any, Iterable

SCHEMA_VERSION = 1
SOURCE = "synthetic_reference_policy"
SPLITS = ("train", "dev", "test")


@contextmanager
def writer_lock(run_dir: Path):
    """Reject concurrent writers rather than reclaim another worker's jobs."""
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / ".writer.lock").open("a+") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("run already has a writer; use status or wait") from exc
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def canonical(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_jsonl(path: Path) -> Iterable[dict]:
    with path.open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if line.strip():
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError(f"{path}:{n}: expected object")
                yield value


def atomic_text(path: Path, data: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8", newline="\n") as f:
        f.write(data)
    os.replace(temp, path)


def write_jsonl(path: Path, records: Iterable[dict]) -> dict:
    temp = path.with_name(path.name + ".tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    count = size = 0
    with temp.open("wb") as f:
        for item in records:
            line = (canonical(item) + "\n").encode("utf-8")
            f.write(line)
            h.update(line)
            count += 1
            size += len(line)
    os.replace(temp, path)
    return {"path": path.name, "rows": count, "bytes": size, "sha256": h.hexdigest()}


class RunStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS config (name TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS jobs (
                    task_id TEXT PRIMARY KEY, split TEXT NOT NULL, family TEXT NOT NULL,
                    group_id TEXT NOT NULL, task TEXT NOT NULL,
                    status TEXT NOT NULL CHECK(status IN ('queued','running','passed','rejected','error')),
                    trace TEXT, result TEXT, elapsed_ms INTEGER, updated REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS jobs_status ON jobs(status, split);
            """)

    def connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA busy_timeout=30000")
        return db

    def initialize(self, tasks: list[dict], config: dict) -> None:
        """Idempotent by full task content; do not silently mutate existing runs."""
        expect = canonical(config)
        with closing(self.connect()) as db, db:
            existing = db.execute("SELECT value FROM config WHERE name='run'").fetchone()
            if existing and existing[0] != expect:
                raise ValueError("run configuration differs; choose a new run directory")
            db.execute("INSERT OR IGNORE INTO config VALUES('run',?)", (expect,))
            for task in tasks:
                packed = canonical(task)
                old = db.execute("SELECT task FROM jobs WHERE task_id=?", (task["id"],)).fetchone()
                if old and old[0] != packed:
                    raise ValueError(f"task collision: {task['id']}")
                db.execute("""INSERT OR IGNORE INTO jobs(task_id,split,family,group_id,task,status,updated)
                              VALUES(?,?,?,?,?,'queued',?)""",
                           (task["id"], task["split"], task["family"], task["group_id"], packed, time.time()))
            if db.execute("SELECT count(*) FROM jobs").fetchone()[0] != len(tasks):
                raise ValueError("run task count mismatch")

    def process(self, limit: int | None = None, retry_errors: bool = False) -> dict:
        from .trajectory import reference_trajectory, verify
        with closing(self.connect()) as db, db:
            # Single writer. Resumed runs recover interrupted work; no external calls.
            db.execute("UPDATE jobs SET status='queued' WHERE status='running'")
            if retry_errors:
                db.execute("UPDATE jobs SET status='queued' WHERE status='error'")
        count = 0
        while limit is None or count < limit:
            with closing(self.connect()) as db, db:
                job = db.execute("SELECT task_id,task FROM jobs WHERE status='queued' ORDER BY task_id LIMIT 1").fetchone()
                if not job:
                    break
                db.execute("UPDATE jobs SET status='running',updated=? WHERE task_id=?", (time.time(), job[0]))
            start = time.monotonic()
            task = json.loads(job[1])
            messages = None
            try:
                messages = reference_trajectory(task)
                result = verify(task, messages)
                status = "passed" if result.get("passed") is True else "rejected"
            except Exception as exc:
                result = {"passed": False, "reward": 0, "errors": [f"{type(exc).__name__}: {exc}"]}
                status = "error"
            with closing(self.connect()) as db, db:
                db.execute("UPDATE jobs SET status=?,trace=?,result=?,elapsed_ms=?,updated=? WHERE task_id=?",
                           (status, canonical(messages) if messages is not None else None, canonical(result),
                            int((time.monotonic() - start) * 1000), time.time(), job[0]))
            count += 1
        return self.summary()

    def summary(self) -> dict:
        with closing(self.connect()) as db:
            status = dict(db.execute("SELECT status,count(*) FROM jobs GROUP BY status").fetchall())
            rows = db.execute("SELECT split,family,status,count(*) AS n FROM jobs GROUP BY split,family,status ORDER BY split,family,status").fetchall()
            elapsed = db.execute("SELECT coalesce(sum(elapsed_ms),0) FROM jobs").fetchone()[0]
        return {"total": sum(status.values()), "status": status, "groups": [dict(r) for r in rows], "processing_ms": elapsed}

    def rows(self, split: str) -> Iterable[sqlite3.Row]:
        with closing(self.connect()) as db:
            yield from db.execute("SELECT * FROM jobs WHERE split=? ORDER BY task_id", (split,))


def check_splits(tasks: Iterable[dict]) -> None:
    seen_ids: set[str] = set()
    seen_prompt: dict[str, str] = {}
    seen_group: dict[str, str] = {}
    for task in tasks:
        ident, split, group = task["id"], task["split"], task["group_id"]
        if split not in SPLITS or ident in seen_ids:
            raise ValueError(f"invalid/duplicate task id: {ident}")
        seen_ids.add(ident)
        ph = digest(" ".join(task["prompt"].split()).encode())
        if ph in seen_prompt:
            raise ValueError(f"duplicate prompt: {ident}, prior={seen_prompt[ph]}")
        seen_prompt[ph] = ident
        if group in seen_group and seen_group[group] != split:
            raise ValueError(f"split group leaked: {group}")
        seen_group[group] = split


def generate(run_dir: Path, counts: dict[str, int], seed: int, limit: int | None = None, retry_errors: bool = False) -> dict:
    from .environment import generate_tasks
    if set(counts) != set(SPLITS) or any(type(n) is not int or n < 0 for n in counts.values()):
        raise ValueError("provide non-negative train, dev, and test counts")
    tasks = [task for i, split in enumerate(SPLITS) for task in generate_tasks(counts[split], seed + 100_003*i, split)]
    check_splits(tasks)
    config = {"schema_version": SCHEMA_VERSION, "seed": seed, "counts": counts, "source": SOURCE}
    with writer_lock(run_dir):
        store = RunStore(run_dir / "jobs.sqlite3")
        store.initialize(tasks, config)
        return store.process(limit, retry_errors)


def export(run_dir: Path, allow_partial: bool = False) -> dict:
    with writer_lock(run_dir):
        return _export(run_dir, allow_partial)


def _export(run_dir: Path, allow_partial: bool = False) -> dict:
    from .environment import VERSION as ENV_VERSION
    from .trajectory import REFERENCE_POLICY_VERSION, VERIFIER_VERSION, verify
    db_path = run_dir / "jobs.sqlite3"
    if not db_path.is_file():
        raise FileNotFoundError(db_path)
    store = RunStore(db_path)
    summary = store.summary()
    pending = summary["status"].get("queued", 0) + summary["status"].get("running", 0)
    if pending and not allow_partial:
        raise ValueError(f"{pending} tasks not finished; run generate again or pass --allow-partial")
    exports = run_dir / "exports"
    files: list[dict] = []
    split_stats = {}
    for split in SPLITS:
        sft, rl, rejected = [], [], []
        families: Counter[str] = Counter()
        total_calls = 0
        for row in store.rows(split):
            task, result = json.loads(row["task"]), json.loads(row["result"]) if row["result"] else None
            if row["status"] == "passed":
                messages = json.loads(row["trace"])
                fresh = verify(task, messages)
                if fresh.get("passed") is not True:
                    raise ValueError(f"verification drift: {row['task_id']}")
                meta = {"id": task["id"], "split": split, "family": task["family"], "group_id": task["group_id"],
                        "source": SOURCE, "schema_version": SCHEMA_VERSION, "verified": True}
                sft.append({"messages": messages, "tools": task["tools"], "metadata": meta})
                rl.append(task)
                families[task["family"]] += 1
                total_calls += sum(len(m.get("tool_calls", [])) for m in messages if m.get("role") == "assistant")
            elif row["status"] in ("error", "rejected"):
                rejected.append({"id": row["task_id"], "split": split, "family": row["family"], "result": result})
        files.append(write_jsonl(exports / f"sft_{split}.jsonl", sft))
        files.append(write_jsonl(exports / f"rl_private_{split}.jsonl", rl))
        files.append(write_jsonl(exports / f"rejected_{split}.jsonl", rejected))
        split_stats[split] = {"verified": len(sft), "rejected": len(rejected), "families": dict(families), "tool_calls": total_calls}
    with closing(store.connect()) as db:
        config = json.loads(db.execute("SELECT value FROM config WHERE name='run'").fetchone()[0])
    manifest = {"schema_version": SCHEMA_VERSION, "config": config, "summary": summary, "splits": split_stats,
                "versions": {"environment": ENV_VERSION, "reference_policy": REFERENCE_POLICY_VERSION, "verifier": VERIFIER_VERSION},
                "files": files, "data_provenance": "Original deterministic synthetic business scenarios, no external teacher outputs or production logs.",
                "privacy_note": "RL private files contain simulator state and answer keys; only prompt+tools may be passed to any model. Do not train on dev/test.",
                "quality_note": "Verification against synthetic ground truth is not evidence of real-world model ability or benchmark improvement."}
    atomic_text(exports / "manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest


def audit(run_dir: Path) -> dict:
    """Recheck hashes, all replay results and export split integrity."""
    from .trajectory import verify
    exports = run_dir / "exports"
    manifest = json.loads((exports / "manifest.json").read_text(encoding="utf-8"))
    issues: list[str] = []
    checked = 0
    all_tasks = []
    for file in manifest["files"]:
        p = exports / file["path"]
        if p.parent != exports or not p.is_file() or digest(p.read_bytes()) != file["sha256"]:
            issues.append(f"missing or changed: {file['path']}")
    for split in SPLITS:
        tasks = list(read_jsonl(exports / f"rl_private_{split}.jsonl"))
        all_tasks.extend(tasks)
        lookup = {t["id"]: t for t in tasks}
        seen = set()
        for rec in read_jsonl(exports / f"sft_{split}.jsonl"):
            meta = rec.get("metadata", {})
            task = lookup.get(meta.get("id"))
            try:
                if (not task or meta.get("id") in seen or meta.get("split") != split or task["split"] != split
                        or meta.get("source") != SOURCE or rec["tools"] != task["tools"]
                        or set(rec) != {"messages", "tools", "metadata"}):
                    raise ValueError("metadata/identity/schema mismatch")
                seen.add(meta["id"])
                if verify(task, rec["messages"]).get("passed") is not True:
                    raise ValueError("trajectory failed replay")
                checked += 1
            except (ValueError, KeyError, TypeError) as exc:
                issues.append(f"{meta.get('id')}: {exc}")
        if seen != set(lookup):
            issues.append(f"{split}: SFT and RL IDs differ")
    try:
        check_splits(all_tasks)
    except ValueError as exc:
        issues.append(str(exc))
    result = {"passed": not issues, "verified_records": checked, "issues": issues}
    atomic_text(run_dir / "audit.json", json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return result
