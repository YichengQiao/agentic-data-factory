"""Resumable, replay-gated collection from explicitly authorized local models.

A single durable SQLite coordinator owns task status, attempts and manifest
snapshots. Concurrent isolated ``run_task`` episodes submit public-only model
requests to a *serialized* local microbatch callback. No HTTP, credentials,
remote inference, production tools, or model loading are implemented here.
The callback is trusted local code and must obey its own hard inference timeout;
cooperative deadline checks cannot preempt an arbitrary blocking Python call.

Only fresh replay-verified, train-split, synthetic task trajectories enter SFT.
Rejected/failed attempts are never training rows. Private simulator fixtures
remain evaluator-only. Running jobs are recovered after an interrupted process
under the single writer lock; successful/terminal tasks are never re-sampled.
"""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from concurrent.futures import Future, ThreadPoolExecutor, FIRST_COMPLETED, wait
from contextlib import closing
from copy import deepcopy
from dataclasses import dataclass
import json
import math
from pathlib import Path
import queue
import random
import sqlite3
import threading
import time
from typing import Any, Callable, Iterable, Mapping, Sequence

from .factory import canonical, digest, writer_lock, write_jsonl, atomic_text
from .model_runner import RUNNER_VERSION, run_task, verified_model_row
from .trajectory import TrajectoryError, VERIFIER_VERSION

COLLECTION_VERSION = "teacher-collection-v1"
TERMINAL_STATES = frozenset({"accepted", "rejected", "failed"})


class CollectionError(ValueError):
    """Invalid collection configuration or corrupt/inconsistent checkpoint."""


class TeacherPolicyError(Exception):
    """A sampled local model response is malformed (not engine failure)."""


class TeacherInfrastructureError(Exception):
    """Local inference execution failed or returned inconsistent batch results."""


class TeacherDeadlineError(Exception):
    """Inference stopped because the cooperative deadline was reached."""


@dataclass(frozen=True)
class BackendFailure:
    """Safe per-request signal; never include private exception text."""
    kind: str  # policy | infrastructure | deadline

    def __post_init__(self) -> None:
        if self.kind not in {"policy", "infrastructure", "deadline"}:
            raise ValueError("unsupported backend failure kind")


PublicRequest = dict[str, Any]  # exactly messages and tools (deep-copied)
LocalBatchBackend = Callable[[list[PublicRequest], float | None], Sequence[dict[str, Any] | BackendFailure]]


def _expired(deadline: float | None, cancelled: Callable[[], bool] | None = None) -> bool:
    return ((deadline is not None and time.monotonic() >= deadline)
            or (cancelled is not None and cancelled()))


def as_batch_backend(respond: Callable[[list[dict], list[dict]], dict]) -> LocalBatchBackend:
    """Adapt an existing approved local single-turn callback; no speedup implied.

    True batching is available when the caller supplies a backend that returns
    one assistant response per request in order from a batched local model.
    This simple adapter serializes individual responses within each batch.
    """
    def backend(requests: list[PublicRequest], deadline: float | None) -> list[dict | BackendFailure]:
        outputs = []
        for item in requests:
            if _expired(deadline):
                outputs.append(BackendFailure("deadline"))
                continue
            try:
                outputs.append(respond(item["messages"], item["tools"]))
            except (TrajectoryError, TeacherPolicyError):
                outputs.append(BackendFailure("policy"))
            except TeacherDeadlineError:
                outputs.append(BackendFailure("deadline"))
            except Exception:
                outputs.append(BackendFailure("infrastructure"))
        return outputs
    return backend


@dataclass
class _Request:
    public: PublicRequest
    answer: Future


class _MicrobatchBroker:
    """One local inference lane shared by multiple isolated episode workers."""

    def __init__(self, backend: LocalBatchBackend, size: int, wait_ms: float, deadline: float | None,
                 cancelled: Callable[[], bool] | None = None):
        self.backend, self.size, self.wait_seconds, self.deadline = backend, size, wait_ms / 1000.0, deadline
        self.cancelled = cancelled
        self.queue: queue.Queue[_Request | None] = queue.Queue()
        self.thread = threading.Thread(target=self._worker, name="local-teacher-batches", daemon=False)
        self.batch_calls = 0
        self.model_requests = 0
        self.batch_sizes: Counter[int] = Counter()
        self.backend_seconds = 0.0
        self.thread.start()

    def respond(self, messages: list[dict], tools: list[dict]) -> dict:
        if _expired(self.deadline, self.cancelled):
            raise TeacherDeadlineError()
        answer: Future = Future()
        # No task_id, fixture, expected, reward or reference step can be sent.
        self.queue.put(_Request({"messages": deepcopy(messages), "tools": deepcopy(tools)}, answer))
        # The trusted backend owns inference timeout and cancellation. Wait for
        # actual completion (do not detach a still-running model call).
        return answer.result()

    @staticmethod
    def _finish(request: _Request, output: dict | BackendFailure) -> None:
        if isinstance(output, BackendFailure):
            errors = {"policy": TeacherPolicyError, "infrastructure": TeacherInfrastructureError,
                      "deadline": TeacherDeadlineError}
            request.answer.set_exception(errors[output.kind]())
        else:
            # The public episode harness strictly validates assistant messages.
            request.answer.set_result(output)

    def _worker(self) -> None:
        closing_requested = False
        while not closing_requested:
            first = self.queue.get()
            if first is None:
                break
            batch = [first]
            window = time.monotonic() + self.wait_seconds
            while len(batch) < self.size:
                remaining = window - time.monotonic()
                if self.deadline is not None:
                    remaining = min(remaining, self.deadline - time.monotonic())
                try:
                    candidate = self.queue.get(timeout=max(0.0, remaining))
                except queue.Empty:
                    break
                if candidate is None:
                    closing_requested = True
                    break
                batch.append(candidate)
            if _expired(self.deadline, self.cancelled):
                for request in batch:
                    self._finish(request, BackendFailure("deadline"))
                continue
            self.batch_calls += 1
            self.model_requests += len(batch)
            self.batch_sizes[len(batch)] += 1
            started = time.monotonic()
            try:
                outputs = self.backend([request.public for request in batch], self.deadline)
                if not isinstance(outputs, (list, tuple)) or len(outputs) != len(batch):
                    outputs = [BackendFailure("infrastructure")] * len(batch)
            except BaseException:
                # A local backend that aborts its worker must still resolve
                # every waiting episode; otherwise the coordinator hangs.
                outputs = [BackendFailure("infrastructure")] * len(batch)
            finally:
                self.backend_seconds += time.monotonic() - started
            if _expired(self.deadline, self.cancelled):
                outputs = [BackendFailure("deadline")] * len(batch)
            for request, output in zip(batch, outputs):
                self._finish(request, output)

    def close(self) -> dict[str, Any]:
        self.queue.put(None)
        self.thread.join()
        return {"batch_calls": self.batch_calls, "model_requests": self.model_requests,
                "batch_sizes": {str(k): v for k, v in sorted(self.batch_sizes.items())},
                "backend_seconds": round(self.backend_seconds, 6)}


def _sha(value: Any) -> str:
    return digest(canonical(value).encode("utf-8"))


def _prompt_hash(prompt: str) -> str:
    return digest(" ".join(prompt.split()).encode("utf-8"))


def _identity(record: Mapping[str, Any]) -> dict[str, set[str]]:
    """Cross-format identity/lineage for private tasks or canonical SFT rows."""
    if "messages" in record and "metadata" in record:
        meta = record["metadata"]
        user = next(message for message in record["messages"] if message.get("role") == "user")
        ident, group, prompt = meta["id"], meta["group_id"], user["content"]
        provenance = meta.get("provenance", {})
        state = None
    else:
        ident, group, prompt = record["id"], record["group_id"], record["prompt"]
        provenance = record.get("provenance", {})
        state = record.get("initial_state")
    if not all(isinstance(value, str) and value for value in (ident, group, prompt)):
        raise CollectionError("invalid task identity, group or user prompt")
    keys = {"id": {ident}, "group": {group}, "prompt": {_prompt_hash(prompt)},
            "state": {_sha(state)} if isinstance(state, dict) and state else set(), "source_seed": set()}
    # A transformed held-out task retains its original scenario lineage.
    for key, field in (("id", "base_id"), ("group", "base_group_id"), ("prompt", "base_prompt_sha256")):
        if isinstance(provenance.get(field), str) and provenance[field]:
            keys[key].add(provenance[field])
    if isinstance(provenance.get("source"), str) and type(provenance.get("seed")) is int:
        keys["source_seed"].add(f"{provenance['source']}:{provenance['seed']}")
    return keys


def read_exclusions(paths: Iterable[str | Path]) -> tuple[dict[str, set[str]], list[dict[str, Any]]]:
    """Build a deterministic blacklist from explicit train/dev/test corpora.

    Use private dev/test task files to also guard fixture/source-seed overlap;
    SFT-only exclusion rows can provide ID, group and normalized prompt hashes.
    Exclusion files are never passed to inference.
    """
    indexes: dict[str, set[str]] = {key: set() for key in ("id", "group", "prompt", "state", "source_seed")}
    lineage = []
    for location in paths:
        path = Path(location)
        count = 0
        # Read/hash exactly the same bytes to avoid a mutable-file TOCTOU.
        raw = path.read_bytes()
        for line in raw.decode("utf-8").splitlines():
            if not line.strip():
                continue
            try:
                keys = _identity(json.loads(line))
            except (ValueError, TypeError, KeyError, AttributeError, StopIteration) as exc:
                raise CollectionError(f"malformed exclusion file: {path.name}") from exc
            for field, values in keys.items():
                indexes[field].update(values)
            count += 1
        lineage.append({"rows": count, "sha256": digest(raw)})
    # Location-independent, order-independent file lineage for resumability.
    lineage = sorted({canonical(x): x for x in lineage}.values(), key=lambda x: (x["sha256"], x["rows"]))
    return indexes, lineage


def deterministic_queue(tasks: Iterable[dict], *, seed: int, exclusions: Mapping[str, set[str]] | None = None) -> list[dict]:
    """Validate synthetic train records, then deterministic family interleaving."""
    if type(seed) is not int:
        raise CollectionError("queue seed must be an integer")
    pools: dict[str, list[dict]] = defaultdict(list)
    seen_ids, seen_prompts = set(), set()
    for task in tasks:
        if not isinstance(task, dict) or task.get("split") != "train" or task.get("provenance", {}).get("synthetic") is not True:
            raise CollectionError("teacher collection accepts original synthetic train tasks only")
        if any(key not in task for key in ("id", "family", "group_id", "prompt", "tools", "initial_state", "expected", "reference_steps", "verify_state")):
            raise CollectionError("private synthetic task schema incomplete")
        if not isinstance(task["family"], str) or not task["family"]:
            raise CollectionError("invalid task family")
        keys = _identity(task)
        if keys["id"] & seen_ids or keys["prompt"] & seen_prompts:
            raise CollectionError("duplicate task identity or user prompt in collection")
        seen_ids.update(keys["id"])
        seen_prompts.update(keys["prompt"])
        for field, values in keys.items():
            if exclusions and values & exclusions.get(field, set()):
                raise CollectionError(f"collection task overlaps excluded corpus by {field}")
        pools[task["family"]].append(deepcopy(task))
    if not pools:
        raise CollectionError("teacher collection requires nonempty train tasks")
    rng = random.Random(seed)
    families = sorted(pools)
    rng.shuffle(families)
    buffers = {}
    for family in families:
        rows = sorted(pools[family], key=lambda row: row["id"])
        rng.shuffle(rows)
        buffers[family] = deque(rows)
    result = []
    while buffers:
        for family in families:
            if family not in buffers:
                continue
            result.append(buffers[family].popleft())
            if not buffers[family]:
                del buffers[family]
    return result


def _lineage(provenance: Mapping[str, Any]) -> dict[str, Any]:
    """Explicit rights assertion and immutable model/backend lineage."""
    if provenance.get("source") != "local_open_weight_model" or provenance.get("training_use_authorized") is not True:
        raise CollectionError("explicit local open-weight downstream training authorization required")
    selected = {"source": "local_open_weight_model", "training_use_authorized": True}
    for key in ("model_id", "model_revision", "license", "backend_id"):
        value = provenance.get(key)
        if not isinstance(value, str) or not value.strip() or len(value) > 300:
            raise CollectionError(f"model lineage must specify {key}")
        selected[key] = value
    for key in ("precision", "adapter_sha256", "sampling_policy", "model_config_sha256", "tokenizer_sha256"):
        if key in provenance:
            value = provenance[key]
            if not isinstance(value, str) or not value.strip() or len(value) > 500:
                raise CollectionError(f"invalid optional model lineage field: {key}")
            selected[key] = value
    return selected


def _config(tasks: Sequence[dict], provenance: Mapping[str, Any], exclusions: list[dict], seed: int,
            max_turns: int, max_tool_calls: int, max_infrastructure_failures: int) -> dict[str, Any]:
    if type(max_turns) is not int or not 1 <= max_turns <= 33:
        raise CollectionError("max_turns must be 1..33")
    if type(max_tool_calls) is not int or not 0 <= max_tool_calls <= 32:
        raise CollectionError("max_tool_calls must be 0..32")
    if type(max_infrastructure_failures) is not int or not 1 <= max_infrastructure_failures <= 20:
        raise CollectionError("max_infrastructure_failures must be 1..20")
    return {"collection_version": COLLECTION_VERSION, "runner_version": RUNNER_VERSION,
            "verifier_version": VERIFIER_VERSION, "synthetic_train_only": True,
            "model": _lineage(provenance), "queue_seed": seed, "tasks": len(tasks),
            "ordered_tasks_sha256": _sha(tasks), "exclusions": exclusions,
            "max_turns": max_turns, "max_tool_calls": max_tool_calls,
            "max_infrastructure_failures": max_infrastructure_failures}


_SCHEMA = """
CREATE TABLE IF NOT EXISTS collection (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS jobs (
  seq INTEGER PRIMARY KEY, task_id TEXT UNIQUE NOT NULL, family TEXT NOT NULL, group_id TEXT NOT NULL,
  task TEXT NOT NULL, task_sha256 TEXT NOT NULL,
  status TEXT NOT NULL CHECK(status IN ('queued','running','accepted','rejected','retryable','failed')),
  attempts INTEGER NOT NULL DEFAULT 0, infrastructure_failures INTEGER NOT NULL DEFAULT 0,
  current_result TEXT, accepted_row TEXT, updated REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS jobs_status_sequence ON jobs(status, seq);
CREATE TABLE IF NOT EXISTS sessions (
  session_id INTEGER PRIMARY KEY, started REAL NOT NULL, ended REAL, runtime TEXT NOT NULL, metrics TEXT
);
CREATE TABLE IF NOT EXISTS attempts (
  task_id TEXT NOT NULL, attempt_number INTEGER NOT NULL, session_id INTEGER NOT NULL,
  started REAL NOT NULL, ended REAL, disposition TEXT NOT NULL,
  outcome TEXT, PRIMARY KEY(task_id,attempt_number),
  FOREIGN KEY(task_id) REFERENCES jobs(task_id), FOREIGN KEY(session_id) REFERENCES sessions(session_id)
);
"""


class _Store:
    def __init__(self, directory: Path):
        self.directory = directory
        self.path = directory / "teacher.sqlite3"

    def connect(self, readonly: bool = False) -> sqlite3.Connection:
        if readonly:
            db = sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True, timeout=30)
        else:
            db = sqlite3.connect(self.path, timeout=30)
            # Rollback journal is deliberately used for shared-workspace files;
            # a single writer coordinates all inference workers, not SQLite WAL.
            db.execute("PRAGMA journal_mode=DELETE")
            db.execute("PRAGMA synchronous=FULL")
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA busy_timeout=30000")
        db.execute("PRAGMA foreign_keys=ON")
        return db

    def initialize(self, db: sqlite3.Connection, tasks: Sequence[dict], config: dict) -> None:
        db.executescript(_SCHEMA)
        packed = canonical(config)
        with db:
            row = db.execute("SELECT value FROM collection WHERE key='config'").fetchone()
            if row:
                if row[0] != packed:
                    raise CollectionError("immutable task/model/settings/exclusion configuration differs; use a new collection directory")
            else:
                db.execute("INSERT INTO collection VALUES('config',?)", (packed,))
                for seq, task in enumerate(tasks):
                    db.execute("INSERT INTO jobs(seq,task_id,family,group_id,task,task_sha256,status,updated) VALUES(?,?,?,?,?,?,'queued',?)",
                               (seq, task["id"], task["family"], task["group_id"], canonical(task), _sha(task), time.time()))
            stored = db.execute("SELECT seq,task_id,task_sha256 FROM jobs ORDER BY seq").fetchall()
            if len(stored) != len(tasks) or any(row["seq"] != i or row["task_id"] != task["id"] or row["task_sha256"] != _sha(task)
                                                   for i, (row, task) in enumerate(zip(stored, tasks))):
                raise CollectionError("checkpoint task queue mismatch")

    def config(self, db: sqlite3.Connection) -> dict:
        row = db.execute("SELECT value FROM collection WHERE key='config'").fetchone()
        if not row:
            raise CollectionError("collection checkpoint not initialized")
        return json.loads(row[0])

    def resume(self, db: sqlite3.Connection, retry_infrastructure: bool) -> int:
        """Only called under exclusive writer lock; no live job is reclaimed."""
        with db:
            now = time.time()
            recovered = db.execute("UPDATE attempts SET disposition='interrupted',ended=? WHERE disposition='running'", (now,)).rowcount
            db.execute("UPDATE jobs SET status='queued',updated=? WHERE status='running'", (now,))
            db.execute("UPDATE sessions SET ended=?,metrics=? WHERE ended IS NULL", (now, canonical({"status": "interrupted"})))
            if retry_infrastructure:
                db.execute("UPDATE jobs SET status='queued',updated=? WHERE status='retryable'", (now,))
        return recovered

    def start_session(self, db: sqlite3.Connection, runtime: dict) -> int:
        with db:
            item = db.execute("INSERT INTO sessions(started,runtime) VALUES(?,?)", (time.time(), canonical(runtime)))
        return int(item.lastrowid)

    def reserve_many(self, db: sqlite3.Connection, session: int, count: int) -> list[dict]:
        # Reserve an entire worker wave in one durable transaction, *then*
        # submit it. On shared storage this avoids one fsync per task causing
        # the microbatch window to expire before other workers are launched.
        reserved = []
        with db:
            for row in db.execute("SELECT * FROM jobs WHERE status='queued' ORDER BY seq LIMIT ?", (count,)).fetchall():
                task = json.loads(row["task"])
                if _sha(task) != row["task_sha256"]:
                    raise CollectionError("private checkpoint task integrity failed")
                attempt = row["attempts"] + 1
                db.execute("UPDATE jobs SET status='running',attempts=?,updated=? WHERE task_id=?", (attempt, time.time(), row["task_id"]))
                db.execute("INSERT INTO attempts(task_id,attempt_number,session_id,started,disposition) VALUES(?,?,?,?,'running')",
                           (row["task_id"], attempt, session, time.time()))
                reserved.append({"seq": row["seq"], "task": task, "attempt": attempt, "task_sha256": row["task_sha256"],
                                 "infrastructure_failures": row["infrastructure_failures"]})
        return reserved

    def finish(self, db: sqlite3.Connection, job: dict, result: dict, config: dict) -> str:
        task = job["task"]
        disposition = _disposition(result)
        accepted = None
        failures = job["infrastructure_failures"]
        if disposition == "accepted":
            try:
                accepted = _accepted_row(task, result, config, job["attempt"], job["task_sha256"])
            except (ValueError, KeyError, TypeError):
                # A claimed success is never accepted on the callback's word.
                disposition = "rejected"
                result = {**result, "status": "rejected", "passed": False, "reward": 0.0,
                          "errors": ["fresh replay/import gate rejected claimed success"]}
        if disposition == "infrastructure":
            failures += 1
            status = "failed" if failures >= config["max_infrastructure_failures"] else "retryable"
        elif disposition == "interrupted":
            # Deadline interruptions are retryable, but not a model failure or
            # an infrastructure retry-budget debit. Next invocation resumes.
            status = "retryable"
        else:
            status = disposition
        with db:
            check = db.execute("SELECT status,attempts FROM jobs WHERE task_id=?", (task["id"],)).fetchone()
            if not check or check["status"] != "running" or check["attempts"] != job["attempt"]:
                raise CollectionError("attempt checkpoint ownership mismatch")
            db.execute("UPDATE jobs SET status=?,infrastructure_failures=?,current_result=?,accepted_row=?,updated=? WHERE task_id=?",
                       (status, failures, canonical(result), canonical(accepted) if accepted else None, time.time(), task["id"]))
            db.execute("UPDATE attempts SET disposition=?,ended=?,outcome=? WHERE task_id=? AND attempt_number=?",
                       (disposition, time.time(), canonical(_public_outcome(result)), task["id"], job["attempt"]))
        return status

    def end_session(self, db: sqlite3.Connection, session: int, metrics: dict) -> None:
        with db:
            db.execute("UPDATE sessions SET ended=?,metrics=? WHERE session_id=?", (time.time(), canonical(metrics), session))

    def summary(self, db: sqlite3.Connection) -> dict[str, Any]:
        statuses = Counter({row[0]: row[1] for row in db.execute("SELECT status,count(*) FROM jobs GROUP BY status")})
        attempts = Counter({row[0]: row[1] for row in db.execute("SELECT disposition,count(*) FROM attempts GROUP BY disposition")})
        families = {row[0]: row[1] for row in db.execute("SELECT family,count(*) FROM jobs WHERE status='accepted' GROUP BY family ORDER BY family")}
        rewards = []
        for row in db.execute("SELECT current_result FROM jobs WHERE status IN ('accepted','rejected')"):
            rewards.append(float(json.loads(row[0])["reward"]))
        terminal_model = statuses["accepted"] + statuses["rejected"]
        return {"tasks": sum(statuses.values()), "status_counts": {key: statuses[key] for key in sorted(statuses)},
                "accepted": statuses["accepted"], "rejected": statuses["rejected"], "failed": statuses["failed"],
                "pending": statuses["queued"] + statuses["running"] + statuses["retryable"],
                "model_outcomes": terminal_model, "completed": sum(statuses[key] for key in TERMINAL_STATES) == sum(statuses.values()),
                "pass_rate_among_model_outcomes": statuses["accepted"] / terminal_model if terminal_model else None,
                "mean_reward_among_model_outcomes": math.fsum(rewards) / len(rewards) if rewards else None,
                "accepted_families": families, "attempts": sum(attempts.values()), "attempt_dispositions": dict(sorted(attempts.items()))}


def _public_outcome(result: Mapping[str, Any]) -> dict[str, Any]:
    # Rejected artifacts contain compact diagnostics, never raw malformed
    # model completion, private fixture, expected answers or callback logs.
    return {"task_id": result.get("task_id"), "status": result.get("status"),
            "reward": float(result.get("reward", 0.0)), "passed": result.get("passed") is True,
            "turns": int(result.get("turns", 0)), "tool_calls": int(result.get("tool_calls", 0)),
            "error_kinds": _error_kinds(result.get("errors", []))}


def _error_kinds(errors: Iterable[Any]) -> list[str]:
    kinds = []
    for error in errors:
        text = str(error)
        if text.startswith("responder failed: "):
            kind = text.split(": ", 1)[1]
            # Recognize only known local categories, no arbitrary text.
            kinds.append(kind if kind in {"TeacherPolicyError", "TeacherInfrastructureError", "TeacherDeadlineError", "TrajectoryError"} else "responder_error")
        elif text in {"cooperative inference deadline reached", "generation deadline reached"}:
            kinds.append("deadline")
        elif "budget" in text:
            kinds.append("budget")
        elif text.startswith(("synthetic tool execution failed:", "replay verifier failed:")):
            kinds.append("runner_error")
        elif "fresh replay/import gate" in text:
            kinds.append("fresh_replay_failed")
        else:
            kinds.append("verification_or_protocol_failure")
    return sorted(set(kinds))


def _disposition(result: Mapping[str, Any]) -> str:
    if result.get("status") == "passed" and result.get("passed") is True:
        return "accepted"
    errors = _error_kinds(result.get("errors", []))
    if "deadline" in errors or "TeacherDeadlineError" in errors:
        return "interrupted"
    if any(key in errors for key in ("TeacherInfrastructureError", "responder_error", "runner_error")):
        return "infrastructure"
    return "rejected"


def _accepted_row(task: Mapping[str, Any], result: Mapping[str, Any], config: Mapping[str, Any],
                  attempt: int, task_sha256: str) -> dict:
    row = verified_model_row(task, result, config["model"])
    row["metadata"]["collection"] = {"version": COLLECTION_VERSION,
        "config_sha256": _sha(config), "task_sha256": task_sha256,
        "task_source": task.get("provenance", {}).get("source"), "attempt": attempt,
        "backend_id": config["model"]["backend_id"]}
    return row


def _episode(task: dict, broker: _MicrobatchBroker, config: dict, deadline: float | None,
             cancelled: Callable[[], bool] | None = None) -> dict:
    try:
        result = run_task(task, broker.respond, max_turns=config["max_turns"], max_tool_calls=config["max_tool_calls"],
                          deadline_monotonic=deadline)
        if _expired(deadline, cancelled) and result.get("status") not in {"passed", "rejected"}:
            # A local parser/engine may stop while its deadline expires. That
            # is an interrupted attempt, not a terminal model-quality failure.
            result = {**result, "status": "limit", "passed": False, "reward": 0.0,
                      "errors": ["cooperative inference deadline reached"]}
        return result
    except Exception:
        return {"task_id": task["id"], "status": "error", "passed": False, "reward": 0.0,
                "messages": [], "verification": None, "errors": ["replay verifier failed: runner error"], "turns": 0, "tool_calls": 0}


def collect_teacher(directory: str | Path, tasks: Iterable[dict], provenance: Mapping[str, Any],
                    backend: LocalBatchBackend, *, seed: int = 42, excluded_paths: Iterable[str | Path] = (),
                    max_turns: int = 12, max_tool_calls: int = 24, max_infrastructure_failures: int = 3,
                    workers: int = 1, batch_size: int = 1, batch_wait_ms: float = 15.0,
                    max_new_attempts: int | None = None, deadline_monotonic: float | None = None,
                    retry_infrastructure: bool = True, cancelled: Callable[[], bool] | None = None) -> dict[str, Any]:
    """Create/resume a collection; caller must provide the same immutable task/model config.

    Queue order is deterministic independent of input ordering. Worker/batch
    settings and deadline can vary between sessions (recorded in session
    history); they may change model numerical/sampling behavior, so no claim
    of bitwise reproduction is made. A retryable job is attempted at most
    once per invocation. No terminal successful/rejected/failed job is rerun.
    """
    if not callable(backend):
        raise CollectionError("local batch backend must be callable")
    if cancelled is not None and not callable(cancelled):
        raise CollectionError("cancelled must be a cooperative stop callback")
    if type(workers) is not int or not 1 <= workers <= 128 or type(batch_size) is not int or not 1 <= batch_size <= workers:
        raise CollectionError("workers must be 1..128 and batch_size 1..workers")
    if not isinstance(batch_wait_ms, (int, float)) or not math.isfinite(batch_wait_ms) or not 0 <= batch_wait_ms <= 1000:
        raise CollectionError("batch_wait_ms must be finite and 0..1000")
    if max_new_attempts is not None and (type(max_new_attempts) is not int or max_new_attempts < 0):
        raise CollectionError("max_new_attempts must be nonnegative")
    if deadline_monotonic is not None and (isinstance(deadline_monotonic, bool) or not isinstance(deadline_monotonic, (int, float)) or not math.isfinite(deadline_monotonic)):
        raise CollectionError("deadline_monotonic must be a finite timestamp")
    blacklist, exclusion_lineage = read_exclusions(excluded_paths)
    ordered = deterministic_queue(tasks, seed=seed, exclusions=blacklist)
    config = _config(ordered, provenance, exclusion_lineage, seed, max_turns, max_tool_calls, max_infrastructure_failures)
    directory = Path(directory)
    store = _Store(directory)
    with writer_lock(directory), closing(store.connect()) as db:
        store.initialize(db, ordered, config)
        recovered = store.resume(db, retry_infrastructure)
        runtime = {"workers": workers, "batch_size": batch_size, "batch_wait_ms": batch_wait_ms,
                   "max_new_attempts": max_new_attempts, "retry_infrastructure": retry_infrastructure,
                   "deadline_seconds_at_start": max(0.0, deadline_monotonic - time.monotonic()) if deadline_monotonic is not None else None}
        session = store.start_session(db, runtime)
        started = time.monotonic()
        launched = 0
        outcomes: Counter[str] = Counter()
        broker = _MicrobatchBroker(backend, batch_size, batch_wait_ms, deadline_monotonic, cancelled)
        try:
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="teacher-episode") as pool:
                pending: dict[Future, dict] = {}
                while True:
                    slots = workers - len(pending)
                    if max_new_attempts is not None:
                        slots = min(slots, max_new_attempts - launched)
                    if slots > 0 and not _expired(deadline_monotonic, cancelled):
                        for job in store.reserve_many(db, session, slots):
                            future = pool.submit(_episode, job["task"], broker, config, deadline_monotonic, cancelled)
                            pending[future] = job
                            launched += 1
                    if not pending:
                        break
                    done, _ = wait(pending, return_when=FIRST_COMPLETED)
                    for future in sorted(done, key=lambda item: pending[item]["seq"]):
                        job = pending.pop(future)
                        result = future.result()
                        status = store.finish(db, job, result, config)
                        outcomes[status] += 1
        finally:
            batch_metrics = broker.close()
            metrics = {"session_id": session, "launched": launched, "finished": sum(outcomes.values()),
                       "outcomes": dict(outcomes), "recovered_interrupted_jobs": recovered,
                       "deadline_reached": _expired(deadline_monotonic), "cancelled": cancelled is not None and cancelled(),
                       "elapsed_seconds": round(time.monotonic()-started, 6),
                       **batch_metrics}
            store.end_session(db, session, metrics)
        return {**store.summary(db), "config_sha256": _sha(config), "last_session": metrics}


def teacher_status(directory: str | Path) -> dict[str, Any]:
    """Read durable status (no model loading or inference)."""
    store = _Store(Path(directory))
    with closing(store.connect(readonly=True)) as db:
        db.execute("BEGIN")  # consistent read snapshot while writer commits
        config = store.config(db)
        sessions = [{"session_id": row["session_id"], "runtime": json.loads(row["runtime"]),
                     "metrics": json.loads(row["metrics"]) if row["metrics"] else None}
                    for row in db.execute("SELECT * FROM sessions ORDER BY session_id")]
        return {**store.summary(db), "config_sha256": _sha(config), "config": config, "sessions": sessions}


def export_teacher(directory: str | Path) -> dict[str, Any]:
    """Fresh-replay every accepted row; atomic files, manifest published last."""
    directory = Path(directory)
    store = _Store(directory)
    exports = directory / "exports"
    with writer_lock(directory), closing(store.connect(readonly=True)) as db:
        config = store.config(db)
        records, private, rejected, pending = [], [], [], []
        for row in db.execute("SELECT * FROM jobs ORDER BY seq"):
            task = json.loads(row["task"])
            if row["task_sha256"] != _sha(task) or task["split"] != "train" or task.get("provenance", {}).get("synthetic") is not True:
                raise CollectionError("checkpoint task integrity or split failed")
            if row["status"] == "accepted":
                result = json.loads(row["current_result"])
                fresh = _accepted_row(task, result, config, row["attempts"], row["task_sha256"])
                if canonical(fresh) != row["accepted_row"]:
                    raise CollectionError("stored accepted row differs from fresh replay/lineage")
                records.append(fresh)
                private.append(task)
            else:
                item = {"id": task["id"], "family": task["family"], "group_id": task["group_id"], "split": "train",
                        "status": row["status"], "attempts": row["attempts"], "infrastructure_failures": row["infrastructure_failures"],
                        "last_outcome": _public_outcome(json.loads(row["current_result"])) if row["current_result"] else None}
                (rejected if row["status"] in {"rejected", "failed"} else pending).append(item)
        attempts = [{"task_id": row["task_id"], "attempt": row["attempt_number"], "session_id": row["session_id"],
                     "disposition": row["disposition"], "outcome": json.loads(row["outcome"]) if row["outcome"] else None}
                    for row in db.execute("SELECT attempts.* FROM attempts JOIN jobs USING(task_id) ORDER BY jobs.seq,attempt_number")]
        files = [write_jsonl(exports / name, rows) for name, rows in (
            ("sft_teacher_train.jsonl", records), ("rl_private_train.jsonl", private),
            ("rejected.jsonl", rejected), ("pending.jsonl", pending), ("attempts.jsonl", attempts))]
        sessions = [{"session_id": row["session_id"], "runtime": json.loads(row["runtime"]),
                     "metrics": json.loads(row["metrics"]) if row["metrics"] else None}
                    for row in db.execute("SELECT * FROM sessions ORDER BY session_id")]
        manifest = {"collection_version": COLLECTION_VERSION, "config_sha256": _sha(config), "config": config,
                    **store.summary(db), "sessions": sessions, "files": files,
                    "data_provenance": "Explicitly authorized local open-weight model outputs on synthetic train tasks. Rights assertion is not independent legal review.",
                    "privacy_note": "Only sft_teacher_train.jsonl is training-ready. rl_private_train.jsonl is evaluator-private; expose only prompt/tools and executed observations. Rejected/pending/attempt diagnostics are not SFT.",
                    "quality_note": "Replay acceptance verifies synthetic tasks, not general-world model capability. Exclusion protection is exact ID/group/prompt/state/source-seed checks, not semantic near-duplicate detection."}
        manifest["dataset_sha256"] = _sha({"config_sha256": manifest["config_sha256"], "files": files})
        atomic_text(exports / "manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        return manifest


def audit_teacher_export(directory: str | Path) -> dict[str, Any]:
    """Independently audit a published snapshot's hashes, identity and replay.

    Audit uses the export files, not the SQLite success flags. A crash midway
    through a new multi-file export, accidental edit, or stale manifest is
    detectable; rerun ``export_teacher`` to publish a coherent snapshot.
    """
    exports = Path(directory) / "exports"
    manifest = json.loads((exports / "manifest.json").read_text(encoding="utf-8"))
    issues = []
    expected_names = {"sft_teacher_train.jsonl", "rl_private_train.jsonl", "rejected.jsonl", "pending.jsonl", "attempts.jsonl"}
    by_name = {}
    for entry in manifest.get("files", []):
        name = entry.get("path")
        if name not in expected_names or name in by_name:
            issues.append("invalid or duplicate manifest file name")
            continue
        by_name[name] = entry
    config = manifest.get("config", {})
    config_hash = _sha(config)
    if config_hash != manifest.get("config_sha256"):
        issues.append("config hash mismatch")
    if manifest.get("dataset_sha256") != _sha({"config_sha256": config_hash, "files": manifest.get("files", [])}):
        issues.append("aggregate dataset hash mismatch")
    if set(by_name) != expected_names:
        issues.append("manifest missing required file entries")
    data = {}
    for name in sorted(by_name):
        path = exports / name
        entry = by_name[name]
        if not path.is_file():
            issues.append(f"missing {name}")
            continue
        raw = path.read_bytes()
        if digest(raw) != entry.get("sha256") or len(raw) != entry.get("bytes"):
            issues.append(f"file hash/size mismatch: {name}")
            continue
        try:
            rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
            if len(rows) != entry.get("rows") or not all(isinstance(row, dict) for row in rows):
                raise ValueError("row mismatch")
            data[name] = rows
        except (ValueError, UnicodeError):
            issues.append(f"malformed rows: {name}")
    checked = 0
    if set(data) == expected_names:
        sft, private = data["sft_teacher_train.jsonl"], data["rl_private_train.jsonl"]
        if len(sft) != len(private) or len(sft) != manifest.get("accepted"):
            issues.append("accepted count mismatch")
        seen_ids = set()
        seen_prompts = set()
        for record, task in zip(sft, private):
            try:
                keys = _identity(task)
                if keys["id"] & seen_ids or keys["prompt"] & seen_prompts:
                    raise CollectionError("duplicate accepted scenario")
                if task["split"] != "train" or task.get("provenance", {}).get("synthetic") is not True:
                    raise CollectionError("accepted record contains non-train/non-synthetic task")
                fresh = _accepted_row(task, {"task_id": task["id"], "status": "passed", "messages": record["messages"]},
                                      config, record["metadata"]["collection"]["attempt"], _sha(task))
                if canonical(record) != canonical(fresh):
                    raise CollectionError("accepted row replay/lineage mismatch")
                seen_ids.update(keys["id"])
                seen_prompts.update(keys["prompt"])
                checked += 1
            except (ValueError, TypeError, KeyError, AttributeError):
                issues.append("accepted trajectory or lineage failed fresh audit")
        if len(data["rejected.jsonl"]) != manifest.get("rejected", 0) + manifest.get("failed", 0):
            issues.append("rejected/failed count mismatch")
        if len(data["pending.jsonl"]) != manifest.get("pending"):
            issues.append("pending count mismatch")
        if len(data["attempts.jsonl"]) != manifest.get("attempts"):
            issues.append("attempt count mismatch")
        nonaccepted = [row.get("id") for name in ("rejected.jsonl", "pending.jsonl") for row in data[name]]
        if len(set(nonaccepted)) != len(nonaccepted) or set(nonaccepted) & seen_ids:
            issues.append("accepted/rejected/pending identity overlap")
    return {"passed": not issues, "replayed_accepted": checked, "dataset_sha256": manifest.get("dataset_sha256"), "issues": issues}
