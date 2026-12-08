#!/usr/bin/env python3
"""Conservative, bounded import of licensed public static tool-use traces.

Only the publisher's designated SFT splits are accepted, preferably from an
exact pinned Hugging Face revision (public Dataset Viewer fallback explicitly
records its unpinned snapshot). No credentials, model inference, tool execution, remote
code, production data, or unfiltered corpus is saved. The corpus is *static*:
structural validation is NOT task outcome/replay verification.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any, Iterable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from urllib.parse import urlencode

# Running a standalone script by path inside this repository.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from agentic_factory.profile import DatasetError, profile_datasets, to_trl, to_swift  # noqa: E402

DATASET = "nvidia/Nemotron-SFT-Agentic-v4"
REVISION = "18b60c5a9925a85b6c45a6b6ca53e57a18701a51"
DATASET_CARD = f"https://huggingface.co/datasets/{DATASET}/blob/{REVISION}/README.md"
RESOLVE = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/data"
SPLITS = ("tool_calling", "knowledge_agent")
TEACHERS = ("Qwen/Qwen3.5-397B-A17B", "zai-org/GLM-5.2")
LICENSE = "OpenMDW-1.1"
SOURCE = "public_teacher_static"
IMPORT_VERSION = "nemotron-v4-conservative-sft-v1"
MAX_LINE_BYTES = 2 * 1024 * 1024

# Positive allowlist, intentionally conservative. Every advertised tool (not
# merely called ones) must be approved; no arbitrary web/shell/SQL/network
# tools, communication, payments, purchases, authentication or production
# operations. The simulated scheduling category is limited to lookup.
TOOL_FAMILIES = {
    "weather_lookup": {
        "current_weather", "get_current_weather", "get_weather", "weather_forecast",
        "get_weather_forecast", "forecast_weather", "get_forecast", "get_daily_forecast",
        "get_hourly_forecast", "daily_forecast", "hourly_forecast", "forecast_daily",
        "forecast_hourly", "get_daily_weather", "get_hourly_weather", "get_weather_by_location",
        "get_weather_by_city", "get_weather_by_zip", "historical_weather", "get_historical_weather",
        "get_weather_history", "weather", "forecast", "get_air_quality", "air_quality",
        "get_air_quality_index", "get_aqi", "get_weather_alerts", "weather_alerts",
        "weather_current", "weather_forecast_daily", "weather_forecast_hourly",
    },
    "date_time_lookup": {
        "get_current_time", "get_current_date", "get_time", "get_date", "get_timezone",
        "get_timezone_info", "get_date_time", "get_datetime", "get_local_time",
        "get_current_datetime", "current_time", "current_date", "convert_time_zone",
        "convert_timezone", "get_holiday", "get_holidays", "get_public_holidays",
        "list_holidays", "get_holiday_by_date", "get_timezones", "get_time_zone",
        "get_world_time", "world_time", "get_time_by_timezone", "get_date_info",
        "get_calendar", "get_calendar_events", "list_calendar_events",
        "calendar_list_events", "calendar_get_event", "get_schedule", "get_event",
        "list_events", "list_meetings", "find_available_slots", "get_available_slots",
        "get_freebusy", "get_free_busy", "check_availability", "get_meeting_details",
        "get_working_hours",
    },
    "calculation": {
        "calculate", "calculator", "math_calculator", "convert_units", "unit_conversion",
        "get_unit_conversion", "convert_unit", "calculate_date_difference", "date_difference",
        "calculate_percentage", "calculate_distance", "get_distance", "get_currency_exchange_rate",
        "convert_currency", "get_exchange_rate", "get_exchange_rates", "currency_converter",
        "get_currency_rates", "get_currency_info", "get_currency", "get_number_fact",
        "get_math_fact", "get_date_fact", "get_trivia_fact", "get_random_number",
    },
    "general_lookup": {
        "get_country_info", "get_country_details", "get_country", "get_countries",
        "list_countries", "get_country_by_name", "get_country_by_code", "get_country_by_iso",
        "get_capital", "get_city_info", "get_city", "get_city_details", "get_public_holiday",
        "search_books", "get_book_details", "get_book_info", "get_book", "search_book",
        "search_movies", "search_movie", "get_movie_details", "get_movie_info", "get_movie",
        "get_movie_by_id", "search_tv_shows", "get_tv_show_details", "get_tv_show",
        "get_flight_status", "get_airport_info", "get_airport_details",
        "get_airline_info", "get_airline_details", "get_flight_schedule",
        "get_flight_schedules", "get_train_schedule", "get_train_timetable",
        "get_train_status", "get_bus_schedule", "get_bus_timetable",
        "get_museum_info", "get_museum_details", "search_museums",
        "search_public_libraries", "get_library_info", "search_library_catalog",
        "get_dictionary_definition", "get_definition", "dictionary_lookup",
        "get_synonyms", "get_antonyms", "get_word_definition",
    },
    "office_document_lookup": {
        "search_documents", "retrieve_documents", "get_document", "get_document_by_id",
        "retrieve_document", "list_documents", "search_knowledge_base", "lookup_policy",
        "get_policy", "get_policy_document", "list_policies", "search_policies",
        "search_policy", "retrieve_policy", "find_document", "find_documents",
        "get_document_content", "get_document_metadata", "search_document",
        "search_internal_documents", "search_knowledge", "get_knowledge",
        "search_company_documents", "list_policy_documents", "retrieve_knowledge",
        "retrieve_knowledge_base", "lookup_document",
    },
}
TOOL_KIND = {name: family for family, names in TOOL_FAMILIES.items() for name in names}

# Secondary rejection on *the retained text* including tool schemas and
# observations. Filtering is not a certificate of safety; scope is additionally
# constrained by positive domain checks and a human audit is recommended.
DENY = re.compile(
    r"\b(?:"
    r"hack(?:ing|er)?|exploit(?:s|ation)?|malware|ransomware|phishing|botnet|"
    r"cyber(?:security|attack|crime)?|penetration\s+test|credential|password|passcode|"
    r"authentication|authenticate|access\s+control|administrator|admin\s+account|"
    r"log\s*in|sign\s*in|security\s+policy|security\s+incident|"
    r"secret\s+key|private\s+key|api[ _-]?key|access[ _-]?token|authorization\s*[:=]|"
    r"ssh|telnet|port\s+scan|nmap|metasploit|shell\s+command|execute\s+command|"
    r"sql\s+injection|injection\s+attack|bypass\s+(?:security|authentication)|"
    r"vulnerabilit(?:y|ies)|ddos|doxx|surveillance|stalk(?:ing|er)|"
    r"bioweapon|biological\s+agent|pathogen|virus|viral|bacteri(?:a|um)|"
    r"genom(?:e|ic)|genet(?:ic|ically)|dna|rna|plasmid|virology|toxin|"
    r"culture\s+medium|chemical\s+weapon|synthesis|laboratory\s+protocol|"
    r"medical\s+(?:diagnosis|advice)|drug\s+(?:dosage|manufacture)|"
    r"weapon(?:s|ization)?|firearm|gun|ammunition|explosive|bomb|detonat(?:e|or|ion)|"
    r"assassinat(?:e|ion)|terrorism|poison|attack\s+plan|combat|missile|nuclear|"
    r"murder|homicide|shooting|torture|military|armed\s+forces|warfare|"
    r"self[ -]?harm|suicid(?:e|al)|"
    r"credit\s+card|debit\s+card|social\s+security\s+number|passport\s+number|"
    r"bank\s+account|routing\s+number|private\s+address|"
    r"adult\s+content|sexual\s+content|"
    r"bfcl|toolbench|toolgrad|tau2[-_ ]?bench|tau[-_ ]?bench|mcpmark|toolathlon|"
    r"benchmark\s+(?:test|evaluation)|evaluation\s+dataset|test\s+split|"
    r"gpt[- ]?[345]|chatgpt|claude|gemini|openai"
    r")\b|"
    r"<\s*/?think\b|<\s*/?analysis\b|\b(?:hidden|private)\s+(?:reasoning|chain.of.thought)|"
    r"攻击|漏洞|入侵|密码|病毒|病原体|武器|爆炸物|生物实验|基因编辑|炸弹|私钥|凭据",
    re.IGNORECASE,
)
PII = re.compile(
    r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b|"
    r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|"
    r"172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b|"
    r"\b\d{3}[- ]\d{2}[- ]\d{4}\b|"
    r"\b(?:\+?1[- .]?)?\(?\d{3}\)?[- .]\d{3}[- .]\d{4}\b|"
    r"\b(?:sk|pk)[-_][A-Za-z0-9_-]{16,}\b|"
    r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----",
    re.IGNORECASE,
)
OFFICE = re.compile(
    r"\b(?:office|meeting|conference|calendar|schedule|agenda|"
    r"expense|reimbursement|travel\s+policy|holiday|annual\s+leave|paid\s+leave|"
    r"vacation|time\s+off|work\s+hours|working\s+hours|"
    r"document|spreadsheet|report|inventory|procurement|office\s+supplies|"
    r"equipment|onsite|remote\s+work|hybrid\s+work|room\s+booking|"
    r"training\s+course|employee\s+handbook|workplace|"
    r"knowledge\s+base|expense\s+policy)\b",
    re.IGNORECASE,
)
NO_TOOL_SCOPE = re.compile(
    r"\b(?:weather|forecast|temperature|calendar|date|time\s+zone|holiday|"
    r"meeting|schedule|agenda|office|document|report|inventory|calculate|"
    r"arithmetic|sum|percentage|convert|unit|distance|book|library|"
    r"dictionary|word\s+definition|public\s+transport|train\s+schedule)\b",
    re.IGNORECASE,
)
FAILURE = re.compile(
    r"\b(?:unable\s+to\s+(?:retrieve|fetch|complete|access|find|get|provide)|"
    r"could\s+not\s+(?:retrieve|fetch|complete|access|find|get)|"
    r"failed\s+to\s+(?:retrieve|fetch|complete|access|get)|"
    r"tool\s+(?:failed|error)|service\s+unavailable|request\s+failed)\b",
    re.IGNORECASE,
)


class Reject(ValueError):
    """A rejected source row; no content or potentially sensitive text logged."""


def canonical(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fingerprint_prompt(messages: list[dict]) -> str:
    text = "\n".join(" ".join(str(m.get("content", "")).split()).casefold()
                     for m in messages if m.get("role") == "user")
    return sha256(text.encode("utf-8"))


def safety_check(value: str) -> None:
    if DENY.search(value):
        raise Reject("excluded_sensitive_topic")
    if PII.search(value):
        raise Reject("excluded_pii_pattern")


def _schema_has_reference(value: Any) -> bool:
    if isinstance(value, dict):
        return any(k in ("$ref", "$dynamicRef", "$recursiveRef") or _schema_has_reference(v)
                   for k, v in value.items())
    if isinstance(value, list):
        return any(_schema_has_reference(v) for v in value)
    return False


def _validate_args(entry: dict) -> None:
    # Optional dependency is deliberately local; never fetch external schemas.
    import jsonschema
    schemas = {}
    for tool in entry["tools"]:
        fn = tool["function"]
        schema = fn["parameters"]
        if _schema_has_reference(schema):
            raise Reject("schema_reference")
        try:
            jsonschema.Draft7Validator.check_schema(schema)
        except jsonschema.SchemaError as exc:
            raise Reject("invalid_json_schema") from exc
        schemas[fn["name"]] = jsonschema.Draft7Validator(schema)
    for msg in entry["messages"]:
        for call in msg.get("tool_calls", []):
            fn = call["function"]
            if not schemas[fn["name"]].is_valid(fn["arguments"]):
                raise Reject("invalid_tool_arguments")


def _content_length_estimate(entry: dict) -> int:
    # Rough English/UTF-8 JSON estimate only, not tokenizer. Tight cap to
    # leave chat-template overhead at 4k.
    return math.ceil(len(canonical(entry).encode("utf-8")) / 3.0)


def normalize_row(raw: dict, *, source_split: str, raw_index: int, raw_sha256: str,
                  source_hash_kind: str = "pinned_jsonl_line_bytes") -> dict:
    """Return a strictly scoped SFT-only row with provenance, or reject."""
    if source_split not in SPLITS:
        raise Reject("not_public_sft_split")
    if not isinstance(raw, dict):
        raise Reject("invalid_row")
    uid = raw.get("uuid")
    if not isinstance(uid, str) or not re.fullmatch(r"[a-fA-F0-9-]{36}", uid):
        raise Reject("invalid_uuid")
    used = raw.get("used_in", [])
    if not isinstance(used, list) or any(not isinstance(x, str) or re.search(r"test|eval|benchmark", x, re.I) for x in used):
        raise Reject("possible_evaluation_source")
    tools = raw.get("tools")
    messages = raw.get("messages")
    if not isinstance(tools, list) or not 1 <= len(tools) <= 20:
        raise Reject("toolset_size")
    if not isinstance(messages, list) or not 2 <= len(messages) <= 32:
        raise Reject("message_count")
    try:
        names = [t["function"]["name"].casefold() for t in tools]
    except (TypeError, KeyError, AttributeError) as exc:
        raise Reject("invalid_toolset") from exc
    if any(name not in TOOL_KIND for name in names):
        raise Reject("tool_outside_positive_allowlist")
    user_text = "\n".join(m.get("content", "") or "" for m in messages if isinstance(m, dict)
                          and m.get("role") == "user" and isinstance(m.get("content"), str))
    if not user_text.strip():
        raise Reject("empty_user")
    if any(TOOL_KIND[name] == "office_document_lookup" for name in names) and not OFFICE.search(user_text):
        raise Reject("office_topic_not_confirmed")

    # Whitelist only public conversation fields. reasoning_content is discarded
    # before retention, not transformed into model-visible text.
    safe_messages = []
    for message in messages:
        if not isinstance(message, dict):
            raise Reject("invalid_message")
        role = message.get("role")
        if role not in ("system", "user", "assistant", "tool"):
            raise Reject("invalid_role")
        clean = {"role": role}
        if message.get("content") is not None:
            clean["content"] = message["content"]
        elif role in ("system", "user", "tool"):
            raise Reject("empty_content")
        if role == "system" and clean.get("content") == "":
            # Empty system messages convey no instruction.
            continue
        if role == "assistant" and message.get("tool_calls"):
            calls = []
            for source_call in message["tool_calls"]:
                try:
                    call = {
                        "id": source_call["id"],
                        "type": source_call.get("type", "function"),
                        "function": {
                            "name": source_call["function"]["name"],
                            "arguments": source_call["function"]["arguments"],
                        },
                    }
                except (TypeError, KeyError, AttributeError) as exc:
                    raise Reject("invalid_tool_call") from exc
                calls.append(call)
            clean["tool_calls"] = calls
        if role == "tool":
            clean["tool_call_id"] = message.get("tool_call_id")
            if message.get("name") is not None:
                clean["name"] = message["name"]
        safe_messages.append(clean)
    try:
        normalized = to_trl({"messages": safe_messages, "tools": tools})
    except (DatasetError, ValueError, TypeError, KeyError) as exc:
        raise Reject("invalid_trajectory_structure") from exc
    # Do not retain arbitrary assistant rationale tags or unsafe content.
    safety_check(canonical(normalized))
    _validate_args(normalized)
    calls = [c for msg in normalized["messages"] for c in msg.get("tool_calls", [])]
    if not calls and not NO_TOOL_SCOPE.search(user_text):
        raise Reject("no_tool_scope_not_confirmed")
    for message in normalized["messages"]:
        if message.get("role") != "tool":
            continue
        try:
            observation = json.loads(message["content"])
        except (ValueError, TypeError):
            continue
        if isinstance(observation, dict) and (
            observation.get("ok") is False or observation.get("success") is False
            or str(observation.get("status", "")).casefold() in ("error", "failed", "failure")
            or bool(observation.get("error"))
        ):
            raise Reject("explicit_tool_error")
    final = normalized["messages"][-1]["content"]
    if FAILURE.search(final):
        raise Reject("reported_failure")
    if len(final.strip()) < 8:
        raise Reject("final_too_short")
    if _content_length_estimate(normalized) > 3800:
        raise Reject("length_budget")
    # Determine family by actual model calls where present; otherwise no-tool
    # selection example is labelled as such (still scoped to harmless tools).
    invoked = {TOOL_KIND[c["function"]["name"].casefold()] for c in calls}
    family = "public_no_tool" if not invoked else "public_" + (next(iter(invoked)) if len(invoked) == 1 else "multi_tool")
    row_id = "public-nv4-" + uid.casefold()
    group = fingerprint_prompt(normalized["messages"])
    row = {
        **normalized,
        "metadata": {
            "id": row_id,
            "split": "train",
            "family": family,
            "group_id": "public-prompt-" + group[:24],
            "source": SOURCE,
            "source_dataset": DATASET,
            "source_revision": REVISION,
            "source_revision_pin": source_hash_kind == "pinned_jsonl_line_bytes",
            "source_split": source_split,
            "source_row_index": raw_index,
            "source_uuid": uid,
            "source_raw_sha256": raw_sha256,
            "source_hash_kind": source_hash_kind,
            "source_license": LICENSE,
            "source_teacher_pool": list(TEACHERS),
            "per_row_teacher": "not_observed",
            "structural_valid": True,
            "replay_verified": False,
            "verified": False,
            "quality_status": "static_schema_and_scope_screened_not_outcome_verified",
            "modifications": ["removed_reasoning_content", "normalized_public_message_schema", "removed_empty_system_message_if_present"],
        },
    }
    # The trainer-facing canonical format mirrors the existing transport
    # representation: arguments serialized to a JSON object string.
    for msg in row["messages"]:
        for call in msg.get("tool_calls", []):
            call["function"]["arguments"] = canonical(call["function"]["arguments"])
    to_trl(row)
    return row


def _load_holdout_hashes(paths: Iterable[Path]) -> set[str]:
    hashes = set()
    for path in paths:
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    if isinstance(row.get("messages"), list):
                        messages = row["messages"]
                    elif isinstance(row.get("prompt"), str):
                        messages = [{"role": "user", "content": row["prompt"]}]
                    elif isinstance(row.get("prompt"), list):
                        messages = row["prompt"]
                    else:
                        raise ValueError(f"unsupported holdout row in {path}")
                    hashes.add(fingerprint_prompt(messages))
    return hashes


def _range_request(split: str, start: int, size: int, retries: int = 4) -> tuple[bytes, int, str]:
    url = f"{RESOLVE}/{split}.jsonl"
    last = "unknown"
    for attempt in range(retries):
        request = Request(url, headers={
            "Range": f"bytes={start}-{start+size-1}",
            "Accept-Encoding": "identity",
            "User-Agent": "AgenticDataFactory/1.0 licensed-public-sft",
        })
        try:
            # No authorization header, no token read. Bounded range required.
            with urlopen(request, timeout=45) as response:
                if response.status != 206:
                    raise ValueError(f"range not honored: HTTP {response.status}")
                content_range = response.headers.get("Content-Range", "")
                match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", content_range)
                if not match:
                    raise ValueError("invalid Content-Range")
                a, b, total = map(int, match.groups())
                length = b-a+1
                if a != start or length > size or b >= total:
                    raise ValueError("unexpected byte range")
                # The caller caps cumulative fetched bytes and validates size.
                data = response.read(length+1)
                if len(data) != length:
                    raise ValueError("short or oversized range response")
                return data, total, response.headers.get("ETag", "")
        except HTTPError as exc:
            last = f"HTTP {exc.code}"
            if exc.code in (401, 403, 404):
                raise RuntimeError(f"public dataset range unavailable: {last}") from exc
            if exc.code == 429:
                try:
                    delay = min(120, max(30, int(exc.headers.get("Retry-After", "30"))))
                except ValueError:
                    delay = 60
            else:
                delay = 5 * (attempt+1)
        except (URLError, TimeoutError, OSError, ValueError) as exc:
            last = type(exc).__name__ + ":" + str(exc)[:100]
            delay = 5 * (attempt+1)
        print(f"range retry [{split}:{start}] {last}", file=sys.stderr, flush=True)
        if attempt+1 < retries:
            time.sleep(delay)
    raise RuntimeError(f"range request failed [{split}:{start}] {last}")


def _write_jsonl(path: Path, rows: Iterable[dict]) -> dict:
    with path.open("x", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(canonical(row)+"\n")
    b = path.read_bytes()
    return {"name": path.name, "rows": b.count(b"\n"), "bytes": len(b), "sha256": sha256(b)}


def curate(output: Path, *, target: int, max_download_mib: int, chunk_mib: int,
           splits: Iterable[str], holdout_paths: Iterable[Path]) -> dict:
    if target <= 0 or max_download_mib <= 0 or chunk_mib <= 0:
        raise ValueError("target, download budget and chunk size must be positive")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("choose a new empty output directory")
    output.mkdir(parents=True, exist_ok=True)
    holdout_paths = list(holdout_paths)
    holdout = _load_holdout_hashes(holdout_paths)
    prompts, ids = set(), set()
    rejection = Counter()
    accepted: list[dict] = []
    downloaded = 0
    examined = 0
    sources = []
    error = None
    for split in splits:
        if split not in SPLITS:
            raise ValueError("split not in publisher's SFT tracks")
        offset = 0
        index = 0
        tail = b""
        long_line = False
        etag = None
        while len(accepted) < target and downloaded < max_download_mib*2**20:
            ask = min(chunk_mib*2**20, max_download_mib*2**20-downloaded)
            try:
                chunk, total, new_etag = _range_request(split, offset, ask)
                if etag is not None and new_etag != etag:
                    raise RuntimeError("source ETag changed during import")
                etag = new_etag
            except RuntimeError as exc:
                error = str(exc)
                print(f"source interrupted: {error}", file=sys.stderr, flush=True)
                break
            downloaded += len(chunk)
            offset += len(chunk)
            data = tail + chunk
            lines = data.split(b"\n")
            tail = lines.pop()
            if long_line:
                if lines:
                    lines.pop(0)
                    index += 1
                    rejection["oversized_source_line"] += 1
                    examined += 1
                    long_line = False
                else:
                    tail = b""
                    continue
            if offset == total and tail:
                lines.append(tail)
                tail = b""
            if len(tail) > MAX_LINE_BYTES:
                tail = b""
                long_line = True
            for line in lines:
                if len(accepted) >= target:
                    break
                raw_index = index
                index += 1
                examined += 1
                if not line or len(line) > MAX_LINE_BYTES:
                    rejection["invalid_or_oversized_line"] += 1
                    continue
                try:
                    raw = json.loads(line)
                    row = normalize_row(raw, source_split=split, raw_index=raw_index, raw_sha256=sha256(line))
                    ident = row["metadata"]["id"]
                    prompt = fingerprint_prompt(row["messages"])
                    if ident in ids or prompt in prompts:
                        raise Reject("duplicate")
                    if prompt in holdout:
                        raise Reject("local_holdout_overlap")
                    ids.add(ident)
                    prompts.add(prompt)
                    accepted.append(row)
                except Reject as exc:
                    rejection[str(exc)] += 1
                except (ValueError, TypeError, KeyError, RecursionError, UnicodeDecodeError):
                    rejection["parse_or_schema_error"] += 1
            print(f"{split}: scanned={examined}, accepted={len(accepted)}, downloaded={downloaded/2**20:.1f} MiB", flush=True)
            if offset >= total:
                break
        sources.append({"split": split, "pinned_url": f"{RESOLVE}/{split}.jsonl", "etag": etag,
                        "bytes_requested_successfully": offset, "rows_examined_in_split": index})
        if len(accepted) >= target or downloaded >= max_download_mib*2**20:
            break
    return _finalize(output, target, accepted, examined, rejection, downloaded, sources,
                     error, holdout, holdout_paths, method="pinned_range")


def _finalize(output: Path, target: int, accepted: list[dict], examined: int,
              rejection: Counter, downloaded: int, sources: list[dict],
              error: str | None, holdout: set[str], holdout_paths: list[Path],
              method: str) -> dict:
    if not accepted:
        # Explicit failure manifest, no empty corpus masquerading as training
        # data. A subsequent retry uses a separate output directory.
        failure = {
            "import_version": IMPORT_VERSION, "status": "no_accepted_rows",
            "dataset": DATASET, "revision_observed": REVISION, "dataset_card": DATASET_CARD,
            "license": LICENSE, "teacher_pool": list(TEACHERS), "method": method,
            "target": target, "accepted": 0, "target_met": False,
            "examined": examined, "rejections": dict(rejection),
            "successful_response_bytes": downloaded, "source_fetches": sources,
            "interruption": error, "holdout_exact_prompts_checked": len(holdout),
            "holdout_files": [str(path) for path in holdout_paths],
            "structural_valid_rows": 0, "replay_verified_rows": 0, "files": [],
            "note": "No training dataset produced. No rejected, partial, or unfiltered rows retained.",
        }
        (output/"manifest.json").write_text(json.dumps(failure, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
        raise RuntimeError(f"zero accepted rows; scanned={examined}, manifest={output/'manifest.json'}")
    datafile = output/"sft_public_static_train.jsonl"
    files = [_write_jsonl(datafile, accepted)]
    files.append(_write_jsonl(output/"swift_public_static_train.jsonl", (to_swift(r) for r in accepted)))
    report = profile_datasets([datafile])
    if not report["ok"]:
        raise RuntimeError(f"import profile failed: {report['error_count']} structural errors")
    (output/"profile.json").write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n",encoding="utf-8")
    manifest = {
        "import_version": IMPORT_VERSION,
        "status": "complete" if len(accepted) >= target else "partial",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": DATASET, "revision": REVISION, "dataset_card": DATASET_CARD,
        "license": LICENSE, "license_url": "https://openmdw.ai/license/1-1/",
        "copyright_notice": "NVIDIA Corporation, Nemotron-SFT-Agentic-v4",
        "attribution": "Persona grounding from NVIDIA Nemotron-Personas-USA (CC BY 4.0).",
        "teacher_pool": list(TEACHERS), "per_row_teacher_unknown": True,
        "source_split_intent": "Publisher's tool_calling / knowledge_agent SFT tracks; no test/evaluation split imported.",
        "retrieval_method": method,
        "revision_note": ("Raw JSONL requested at exact Git revision."
                          if method == "pinned_range" else
                          "Dataset Viewer public search indexes the publisher's public split. Viewer rows are not revision-pinned; the observed source repo revision and each canonical row digest are recorded without claiming byte equivalence to pinned JSONL."),
        "target": target, "accepted": len(accepted), "target_met": len(accepted) >= target,
        "examined": examined, "rejections": dict(rejection), "downloaded_bytes": downloaded,
        "source_fetches": sources, "interruption": error,
        "families": dict(Counter(row["metadata"]["family"] for row in accepted)),
        "holdout_exact_prompts_checked": len(holdout),
        "holdout_files": [str(path) for path in holdout_paths],
        "structural_valid_rows": report["sft"]["valid_rows"],
        "replay_verified_rows": 0,
        "limitations": [
            "Static publisher trajectories; no original simulator or real tool execution. Cannot claim outcome accuracy, reward validation, or production generalization.",
            "Conservative positive tool allowlist, lexical exclusions and PII screening do not prove every accepted row is free of sensitive content or rights issues. Review before training.",
            "Bounded selection biased by source file order or benign search terms and allowlist. No representativeness claims.",
            "Exact local holdout comparison does not prove no cross-benchmark semantic contamination.",
            "Remove reasoning_content; preserve public messages/calls and normalize tool arguments. Per-row generating teacher was not supplied.",
        ],
        "files": files,
    }
    notice = (
        "# Attribution and redistribution notice\n\n"
        "Source: NVIDIA Corporation, Nemotron-SFT-Agentic-v4.\n"
        f"Dataset card: {DATASET_CARD}\n"
        "Released under OpenMDW-1.1: https://openmdw.ai/license/1-1/\n"
        "Persona grounding: NVIDIA Nemotron-Personas-USA (CC BY 4.0): "
        "https://huggingface.co/datasets/nvidia/Nemotron-Personas-USA\n\n"
        "Changes: benign scope selection, removal of reasoning_content, "
        "normalization of tool fields and arguments, removal of empty system messages.\n"
        "Keep all applicable NVIDIA origin/copyright notices and attach the official "
        "license copy and applicable third-party notices before redistributing. "
        "This is an internal curated static candidate corpus, not a rights certification.\n"
    )
    (output/"NOTICE.md").write_text(notice, encoding="utf-8")
    (output/"manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+"\n",encoding="utf-8")
    return manifest


# The public dataset viewer offers a documented text search endpoint. It avoids
# transferring the entire large data file when network throughput is constrained.
# A query is chosen from a fixed benign vocabulary, never a hidden/private API.
VIEWER_QUERIES = (
    ("tool_calling", "current_weather"),
    ("tool_calling", "get_timezone"),
    ("tool_calling", "get_holiday"),
    ("tool_calling", "get_weather_forecast"),
    ("tool_calling", "calculate"),
    ("tool_calling", "get_current_time"),
    ("tool_calling", "convert_units"),
    ("tool_calling", "get_calendar_events"),
    ("knowledge_agent", "meeting room"),
    ("knowledge_agent", "annual leave"),
)


def _viewer_fetch(split: str, query: str, offset: int, length: int, timeout_s: int) -> tuple[dict, int, str]:
    url = "https://datasets-server.huggingface.co/search?" + urlencode({
        "dataset": DATASET, "config": "default", "split": split,
        "query": query, "offset": offset, "length": length,
    })
    # Disable .curlrc and netrc. No credentials or model endpoints. Avoid
    # aggressive retries; one bounded public request per slice.
    try:
        result = subprocess.run(
            ["curl", "-q", "--no-netrc", "-fsS", "--compressed",
             "--max-time", str(timeout_s), "--max-filesize", str(16*2**20), url],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout_s+5,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("viewer request timed out") from exc
    if result.returncode:
        # Do not print raw network bodies or arbitrarily retry rate limits.
        raise RuntimeError(f"viewer request failed (curl exit {result.returncode})")
    if len(result.stdout) > 16*2**20:
        raise RuntimeError("viewer body exceeded decoded byte cap")
    try:
        payload = json.loads(result.stdout)
        if not isinstance(payload["rows"], list):
            raise ValueError("rows not list")
    except (KeyError, ValueError) as exc:
        raise RuntimeError("invalid viewer response") from exc
    return payload, len(result.stdout), url


def curate_viewer(output: Path, *, target: int, max_pages: int,
                  page_size: int, request_timeout: int,
                  holdout_paths: Iterable[Path]) -> dict:
    if target <= 0 or max_pages <= 0 or not 1 <= page_size <= 100 or request_timeout <= 0:
        raise ValueError("invalid viewer bounds")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("choose a new empty output directory")
    output.mkdir(parents=True, exist_ok=True)
    holdout_paths = list(holdout_paths)
    holdout = _load_holdout_hashes(holdout_paths)
    prompts, ids = set(), set()
    rejection = Counter()
    accepted: list[dict] = []
    examined = downloaded = 0
    sources = []
    errors = []
    for page_num in range(max_pages):
        split, query = VIEWER_QUERIES[page_num % len(VIEWER_QUERIES)]
        offset = (page_num // len(VIEWER_QUERIES)) * page_size
        try:
            payload, body_bytes, url = _viewer_fetch(split, query, offset, page_size, request_timeout)
        except RuntimeError as exc:
            errors.append(f"{split}:{query}:{offset} {exc}")
            print(errors[-1], file=sys.stderr, flush=True)
            continue
        downloaded += body_bytes
        source_count = 0
        for wrapper in payload["rows"]:
            examined += 1
            try:
                if wrapper.get("truncated_cells"):
                    raise Reject("viewer_truncated")
                raw = wrapper["row"]
                index = wrapper["row_idx"]
                if type(index) is not int:
                    raise Reject("invalid_viewer_index")
                row = normalize_row(raw, source_split=split, raw_index=index,
                                    raw_sha256=sha256(canonical(raw).encode("utf-8")),
                                    source_hash_kind="canonical_viewer_row_json")
                row["metadata"]["source_viewer_query"] = query
                ident = row["metadata"]["id"]
                prompt = fingerprint_prompt(row["messages"])
                if ident in ids or prompt in prompts:
                    raise Reject("duplicate")
                if prompt in holdout:
                    raise Reject("local_holdout_overlap")
                ids.add(ident)
                prompts.add(prompt)
                accepted.append(row)
                source_count += 1
            except Reject as exc:
                rejection[str(exc)] += 1
            except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
                rejection["parse_or_schema_error"] += 1
            if len(accepted) >= target:
                break
        sources.append({"split": split, "query": query, "offset": offset,
                        "rows_returned": len(payload["rows"]), "accepted": source_count,
                        "decoded_response_bytes": body_bytes, "url": url,
                        "viewer_partial": payload.get("partial")})
        print(f"viewer [{query}] examined={examined}, accepted={len(accepted)}", flush=True)
        if len(accepted) >= target:
            break
    return _finalize(output, target, accepted, examined, rejection, downloaded, sources,
                     "; ".join(errors) if errors else None, holdout, holdout_paths,
                     method="public_dataset_viewer_search")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target", type=int, default=1500)
    parser.add_argument("--method", choices=("range", "viewer"), default="range")
    parser.add_argument("--max-download-mib", type=int, default=256)
    parser.add_argument("--chunk-mib", type=int, default=8)
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=["tool_calling"])
    parser.add_argument("--holdout", nargs="*", type=Path, default=[])
    parser.add_argument("--max-pages", type=int, default=10)
    parser.add_argument("--page-size", type=int, default=20)
    parser.add_argument("--request-timeout", type=int, default=60)
    args = parser.parse_args()
    if args.method == "viewer":
        result = curate_viewer(args.output, target=args.target, max_pages=args.max_pages,
                               page_size=args.page_size, request_timeout=args.request_timeout,
                               holdout_paths=args.holdout)
    else:
        result = curate(args.output, target=args.target, max_download_mib=args.max_download_mib,
                        chunk_mib=args.chunk_mib, splits=args.splits, holdout_paths=args.holdout)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
