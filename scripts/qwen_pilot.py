#!/usr/bin/env python3
"""Bounded, offline Qwen3.5-27B LoRA/Agent evaluation pilot.

Run as a single process with explicit CUDA_VISIBLE_DEVICES (one GPU for the
2B smoke pilot; several for 27B). Only local public safetensors/tokenizer are loaded. No proprietary teacher,
network API, hidden reasoning collection, shell tools, or production access.
The private evaluation scenarios never enter SFT or model prompts.

Assistant supervision is computed from native chat-template prefix rendering
and tokenizer character offsets, rather than matching arbitrary token markers
that could also occur in user/tool messages.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import re
import signal
import sys
import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

# Support direct `python scripts/qwen_pilot.py` from any working directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agentic_factory.trajectory import TrajectoryError, parse_json_object

VERSION = "qwen35-bf16-lora-pilot-v2-eos"
_TOOL = re.compile(r"<tool_call>\s*<function=([A-Za-z_][A-Za-z0-9_]{0,63})>\s*(.*?)</function>\s*</tool_call>", re.DOTALL)
_PARAM = re.compile(r"<parameter=([A-Za-z_][A-Za-z0-9_]{0,63})>\s*(.*?)\s*</parameter>", re.DOTALL)
_EOS_SUFFIXES = ("<|im_end|>", "<|endoftext|>")


def canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))


def qwen_eos_ids(tokenizer: Any) -> list[int]:
    """Resolve the two *exact* Qwen conversation stop tokens from the tokenizer.

    Some official Qwen3.5 checkpoints lack generation_config.json, while their
    text_config eos_token_id denotes only end-of-text. Native chat completes
    at im_end, so relying solely on the fallback generation config would let
    decoding continue into hallucinated subsequent roles/tool responses.
    Resolve both registered tokens, validate roundtrip identity and atomicity;
    never hide any emitted suffix in the response parser.
    """
    ids: list[int] = []
    for marker in _EOS_SUFFIXES:
        token = tokenizer.convert_tokens_to_ids(marker)
        if isinstance(token, bool) or not isinstance(token, int) or token < 0:
            raise ValueError(f"Qwen EOS marker is missing: {marker}")
        if tokenizer.convert_ids_to_tokens(token) != marker:
            raise ValueError(f"Qwen EOS marker did not roundtrip: {marker}")
        encoded = tokenizer(marker, add_special_tokens=False)["input_ids"]
        if list(encoded) != [token]:
            raise ValueError(f"Qwen EOS marker is not a single token: {marker}")
        ids.append(token)
    if len(set(ids)) != len(ids) or tokenizer.eos_token_id not in ids:
        raise ValueError("Qwen EOS token metadata is inconsistent")
    return ids


def normalize_qwen_messages(messages: list[dict]) -> list[dict]:
    """Convert canonical OpenAI argument JSON to dicts for the Qwen XML template."""
    normalized = copy.deepcopy(messages)
    for message in normalized:
        for call in message.get("tool_calls", []) or []:
            fn = call["function"]
            if isinstance(fn["arguments"], str):
                fn["arguments"] = parse_json_object(fn["arguments"], "tool arguments")
            elif not isinstance(fn["arguments"], dict):
                raise TrajectoryError("tool arguments must be an object")
    return normalized


def render(tokenizer: Any, messages: list[dict], tools: list[dict], generation: bool = False) -> str:
    result = tokenizer.apply_chat_template(
        normalize_qwen_messages(messages), tools=tools,
        tokenize=False, add_generation_prompt=generation, enable_thinking=False,
    )
    if not isinstance(result, str):
        raise ValueError("chat template did not render a string")
    return result


@dataclass(frozen=True)
class EncodedSFT:
    input_ids: list[int]
    labels: list[int]
    supervised: int
    assistant_turns: int
    boundary_masked: int


def encode_sft(tokenizer: Any, record: Mapping[str, Any], max_seq_len: int) -> EncodedSFT | None:
    """Return full untruncated sequence, label only assistant response/EOS tokens.

    Re-render exact generation prompt and completed prefix for each assistant
    turn. The Qwen3.5 template includes blank think header in both modes. Token
    offsets avoid BPE retokenization ambiguities at message boundaries. If a
    token straddles a boundary, mask it rather than accidentally train on
    prompt/user/tool text. Absent prefix consistency is a fatal template error.
    """
    messages, tools = record["messages"], record["tools"]
    if not isinstance(messages, list) or len(messages) < 2 or messages[-1]["role"] != "assistant":
        raise ValueError("SFT requires a complete transcript")
    full = render(tokenizer, messages, tools)
    spans: list[tuple[int, int]] = []
    for i, msg in enumerate(messages):
        if msg["role"] != "assistant":
            continue
        if i == 0:
            raise ValueError("assistant cannot precede the user")
        before = render(tokenizer, messages[:i], tools, generation=True)
        after = render(tokenizer, messages[:i+1], tools)
        if not full.startswith(before) or not full.startswith(after) or not after.startswith(before):
            raise ValueError("native chat-template prefixes inconsistent; cannot safely mask assistant labels")
        if len(after) <= len(before):
            raise ValueError("empty assistant completion span")
        if spans and len(before) < spans[-1][1]:
            raise ValueError("overlapping assistant spans")
        spans.append((len(before), len(after)))
    if not spans:
        raise ValueError("no supervised assistant turns")
    encoded = tokenizer(full, add_special_tokens=False, return_offsets_mapping=True)
    ids = list(encoded["input_ids"])
    offsets = list(encoded["offset_mapping"])
    if len(ids) != len(offsets) or not ids:
        raise ValueError("fast tokenizer offset mapping missing or malformed")
    if len(ids) > max_seq_len:
        return None
    labels = [-100] * len(ids)
    counts = [0] * len(spans)
    boundary_masked = 0
    for index, raw in enumerate(offsets):
        start, end = list(raw)
        if not 0 <= start <= end <= len(full):
            raise ValueError("tokenizer returned invalid character offsets")
        if start == end:
            continue
        for t, (lo, hi) in enumerate(spans):
            if lo <= start and end <= hi:
                labels[index] = int(ids[index])
                counts[t] += 1
                break
            if start < hi and lo < end:
                boundary_masked += 1
    if not all(counts):
        raise ValueError("a complete assistant turn has no supervised tokens")
    if labels[0] != -100:
        raise ValueError("first context token unexpectedly supervised")
    return EncodedSFT([int(x) for x in ids], labels, sum(counts), len(spans), boundary_masked)


def parse_qwen_response(text: str, tools: list[dict], max_calls: int = 24) -> dict:
    """Strict native Qwen XML calls or exactly one JSON object final answer.

    The official template permits ordinary prose before a tool call, not
    suffix text. It is ignored and never retained in the eval transcript.
    Thinking tags, other markup, duplicate parameters, unexpected text,
    unknown tools, and malformed calls are rejected. In this simulator all
    tool parameters are simple strings; complex XML/nested values are not
    accepted. Real tool outcomes are obtained only by executing TaskEnvironment.
    """
    if not isinstance(text, str) or len(text) > 128_000:
        raise TrajectoryError("invalid/oversize model completion")
    text = text.strip()
    for marker in _EOS_SUFFIXES:
        if text.endswith(marker):
            text = text[:-len(marker)].rstrip()
            break
    if any(marker in text for marker in ("<|", "<think>", "</think>", "<tool_response>", "</tool_response>")):
        raise TrajectoryError("unexpected chat control marker")
    if "<tool_call>" not in text:
        final = parse_json_object(text, "final answer")
        return {"role": "assistant", "content": canonical(final)}
    pos = text.index("<tool_call>")
    prefix = text[:pos]
    if "<" in prefix or ">" in prefix or len(prefix) > 4096:
        raise TrajectoryError("unexpected markup in tool-call prefix")
    allowed = {spec["function"]["name"]: spec["function"]["parameters"] for spec in tools}
    calls = []
    while pos < len(text):
        if len(calls) >= max_calls:
            raise TrajectoryError("too many tool calls in one response")
        block = _TOOL.match(text, pos)
        if not block:
            raise TrajectoryError("malformed tool call or forbidden suffix")
        name, body = block.groups()
        if name not in allowed:
            raise TrajectoryError("unknown tool")
        schema = allowed[name]
        args: dict[str, str] = {}
        j = 0
        body = body.strip()
        while j < len(body):
            parameter = _PARAM.match(body, j)
            if not parameter:
                raise TrajectoryError("malformed tool parameter")
            key, value = parameter.groups()
            value = value.strip()
            if key in args:
                raise TrajectoryError("duplicate tool parameter")
            if key not in schema.get("properties", {}) or schema["properties"][key].get("type") != "string":
                raise TrajectoryError("unknown/non-string parameter")
            if not value or len(value) > 200 or "<" in value or ">" in value or "\x00" in value:
                raise TrajectoryError("invalid tool parameter value")
            args[key] = value
            j = parameter.end()
            while j < len(body) and body[j].isspace():
                j += 1
        if set(args) != set(schema.get("required", [])):
            raise TrajectoryError("required tool parameters missing")
        calls.append({
            "type": "function", "function": {"name": name, "arguments": canonical(args)},
        })
        pos = block.end()
        while pos < len(text) and text[pos].isspace():
            pos += 1
    if not calls:
        raise TrajectoryError("empty tool-call sequence")
    return {"role": "assistant", "content": "", "tool_calls": calls}


def read_jsonl(path: Path) -> list[dict]:
    records = []
    with path.open("r", encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if line.strip():
                try:
                    item = json.loads(line)
                except ValueError as e:
                    raise ValueError(f"invalid JSONL at {path.name}:{n}") from e
                if not isinstance(item, dict):
                    raise ValueError(f"expected object at {path.name}:{n}")
                records.append(item)
    return records


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def validate_datasets(train: list[dict], evaluation: list[dict]) -> None:
    """Check split/source and ID/group/prompt isolation before any weight load."""
    ids: set[str] = set()
    group_splits: dict[str, str] = {}
    prompts: set[str] = set()

    def check(meta: Mapping[str, Any], prompt: str, split: str) -> None:
        ident, group = meta["id"], meta["group_id"]
        if not all(isinstance(i, str) and i for i in (ident, group, prompt, meta["family"])):
            raise ValueError("invalid dataset metadata")
        if ident in ids:
            raise ValueError("duplicate dataset identifier")
        ids.add(ident)
        if group_splits.setdefault(group, split) != split:
            raise ValueError("scenario group leaks across train and evaluation")
        ph = hashlib.sha256(" ".join(prompt.split()).encode("utf-8")).hexdigest()
        if ph in prompts:
            raise ValueError("duplicate prompt across datasets")
        prompts.add(ph)

    for row in train:
        if set(row) != {"messages", "tools", "metadata"}:
            raise ValueError("SFT row has private or unsupported fields")
        meta = row["metadata"]
        if meta.get("split") != "train" or meta.get("source") != "synthetic_reference_policy" or meta.get("verified") is not True:
            raise ValueError("only verified train synthetic SFT records allowed")
        msgs = row["messages"]
        if not isinstance(msgs, list) or len(msgs) < 2 or msgs[0]["role"] != "user":
            raise ValueError("invalid SFT transcript")
        if any(m.get("role") not in {"user", "assistant", "tool"} or set(m) - {"role", "content", "tool_calls", "tool_call_id", "name"} for m in msgs):
            raise ValueError("unsupported/private SFT message")
        check(meta, msgs[0]["content"], "train")
    for task in evaluation:
        split = task.get("split")
        if split not in {"dev", "validation", "test"} or task.get("provenance", {}).get("synthetic") is not True:
            raise ValueError("evaluation requires private held-out synthetic tasks")
        for key in ("initial_state", "expected", "reference_steps", "tools"):
            if key not in task:
                raise ValueError(f"evaluation task missing {key}")
        check(task, task["prompt"], split)
    if not train or not evaluation:
        raise ValueError("training and evaluation datasets must both be nonempty")


def stratified_order(records: list[dict], seed: int) -> list[dict]:
    """Deterministic family round-robin with shuffled examples within each family."""
    pools: dict[str, list[dict]] = defaultdict(list)
    for item in records:
        family = item.get("metadata", item)["family"]
        pools[family].append(item)
    rng = random.Random(seed)
    families = sorted(pools)
    rng.shuffle(families)
    queues = {}
    for family in families:
        items = sorted(pools[family], key=lambda r: r.get("metadata", r)["id"])
        rng.shuffle(items)
        queues[family] = deque(items)
    result = []
    while queues:
        for family in families:
            queue = queues.get(family)
            if queue:
                result.append(queue.popleft())
                if not queue:
                    del queues[family]
    return result


def gpu_memory(torch: Any) -> list[dict]:
    stats = []
    for i in range(torch.cuda.device_count()):
        free, total = torch.cuda.mem_get_info(i)
        mib = 1024**2
        stats.append({
            "device": i, "name": torch.cuda.get_device_name(i),
            "total_mib": round(total/mib, 1), "free_mib": round(free/mib, 1),
            "allocated_mib": round(torch.cuda.memory_allocated(i)/mib, 1),
            "peak_allocated_mib": round(torch.cuda.max_memory_allocated(i)/mib, 1),
            "reserved_mib": round(torch.cuda.memory_reserved(i)/mib, 1),
        })
    return stats


class Deadline:
    def __init__(self, budget_seconds: float, deadline_utc: str | None):
        wall_remaining = budget_seconds
        if deadline_utc:
            absolute = datetime.fromisoformat(deadline_utc.replace("Z", "+00:00"))
            if absolute.tzinfo is None:
                raise ValueError("--deadline-utc must include a timezone")
            wall_remaining = min(wall_remaining, (absolute - datetime.now(timezone.utc)).total_seconds())
        if wall_remaining <= 0:
            raise ValueError("pilot deadline already passed")
        self.end = time.monotonic() + wall_remaining
        self.requested_stop = False

    def stop(self, *_: Any) -> None:
        self.requested_stop = True
        self.end = min(self.end, time.monotonic())

    def remaining(self) -> float:
        return max(0.0, self.end - time.monotonic())


class Journal:
    def __init__(self, directory: Path):
        directory.mkdir(parents=True, exist_ok=True)
        if any(directory.iterdir()):
            raise FileExistsError("output directory must be new or empty")
        self.directory = directory

    def append(self, file: str, payload: Mapping[str, Any]) -> None:
        with (self.directory / file).open("a", encoding="utf-8") as f:
            f.write(canonical(dict(payload)) + "\n")
            f.flush()
        if file == "events.jsonl":
            # Compact actual progress without dumping private eval state.
            print(canonical(dict(payload)), flush=True)

    def event(self, kind: str, **fields: Any) -> None:
        self.append("events.jsonl", {"event": kind, "utc": datetime.now(timezone.utc).isoformat(), **fields})

    def save_metrics(self, metrics: Mapping[str, Any]) -> None:
        dest = self.directory / "metrics.json"
        temp = dest.with_suffix(".tmp")
        temp.write_text(json.dumps(dict(metrics), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(temp, dest)


class QwenResponder:
    """Generate one visible turn, then parse to canonical assistant message."""

    def __init__(self, model: Any, tokenizer: Any, torch: Any, args: argparse.Namespace, deadline: float,
                 *, capture_tokens: bool = False, sample: bool = False, cancelled: Any = None):
        self.model, self.tokenizer, self.torch = model, tokenizer, torch
        self.args, self.deadline = args, deadline
        self.capture_tokens, self.sample = capture_tokens, sample
        self.eos_token_ids = qwen_eos_ids(tokenizer)
        self.cancelled = cancelled or (lambda: False)
        self.token_turns: list[dict[str, list[int]]] = []
        self.prompt_tokens = 0
        self.generated_tokens = 0
        self.generation_calls = 0
        self.generation_seconds = 0.0
        self.last_error: str | None = None

    def __call__(self, messages: list[dict], tools: list[dict]) -> dict:
        from transformers import GenerationConfig, StoppingCriteria, StoppingCriteriaList
        t = self.torch
        text = render(self.tokenizer, messages, tools, generation=True)
        encoded = self.tokenizer(text, return_tensors="pt", add_special_tokens=False)
        length = encoded["input_ids"].shape[-1]
        if length + self.args.max_new_tokens > self.args.max_seq_len:
            raise TrajectoryError("context limit reached; no truncation")
        if time.monotonic() >= self.deadline or self.cancelled():
            raise TrajectoryError("generation deadline reached")

        deadline = self.deadline
        cancelled = self.cancelled
        class TimeLimit(StoppingCriteria):
            def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> Any:
                return t.full((input_ids.shape[0],), (time.monotonic() >= deadline or cancelled()), dtype=t.bool, device=input_ids.device)

        dev = self.model.get_input_embeddings().weight.device
        data = {k: v.to(dev) for k, v in encoded.items() if k in {"input_ids", "attention_mask"}}
        started = time.monotonic()
        self.generation_calls += 1
        self.prompt_tokens += int(length)
        try:
            # A fresh config prevents model-default sampling penalties/forced
            # tokens from silently changing the policy. RL uses raw T=1
            # categorical sampling so recomputed log-probabilities match it.
            original = self.model.generation_config
            eos = self.eos_token_ids
            pad = self.tokenizer.pad_token_id
            if pad is None:
                pad = self.tokenizer.eos_token_id
            config = GenerationConfig(
                do_sample=self.sample, max_new_tokens=self.args.max_new_tokens,
                eos_token_id=eos, pad_token_id=pad, bos_token_id=original.bos_token_id,
                use_cache=True, num_beams=1,
                temperature=1.0, top_k=0, top_p=1.0, typical_p=1.0,
                repetition_penalty=1.0, no_repeat_ngram_size=0,
                forced_bos_token_id=None, forced_eos_token_id=None,
                suppress_tokens=None, begin_suppress_tokens=None, bad_words_ids=None,
                max_time=max(0.001, self.deadline-time.monotonic()),
            )
            with t.inference_mode():
                generated = self.model.generate(
                    **data, generation_config=config,
                    stopping_criteria=StoppingCriteriaList([TimeLimit()]),
                )
            completion = generated[0, length:].detach().cpu()
            self.generated_tokens += int(completion.shape[-1])
            if self.capture_tokens:
                # Only explicit opt-in for local on-policy objectives; never
                # persist these raw model token sequences in evaluation logs.
                self.token_turns.append({
                    "input_ids": [int(v) for v in data["input_ids"][0].detach().cpu().tolist()],
                    "generated_ids": [int(v) for v in completion.tolist()],
                })
            result = self.tokenizer.decode(completion, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            if time.monotonic() >= self.deadline or self.cancelled():
                raise TrajectoryError("generation deadline reached")
            return parse_qwen_response(result, tools)
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {str(exc)[:600]}"
            if isinstance(exc, t.cuda.OutOfMemoryError):
                t.cuda.empty_cache()
            raise
        finally:
            self.generation_seconds += time.monotonic() - started

    def stats(self) -> dict:
        return {
            "prompt_tokens": self.prompt_tokens, "generated_tokens": self.generated_tokens,
            "generation_calls": self.generation_calls, "generation_seconds": round(self.generation_seconds, 3),
            "last_generation_error": self.last_error, "eos_token_ids": self.eos_token_ids,
        }


def summarize_eval(results: list[dict], planned: int) -> dict:
    groups: dict[str, list[dict]] = defaultdict(list)
    for result in results:
        groups[result["family"]].append(result)

    def score(items: list[dict]) -> dict:
        n = len(items)
        passed = sum(item["passed"] is True for item in items)
        return {
            "attempted": n, "passed": passed,
            "pass_rate": round(passed/n, 6) if n else None,
            "mean_reward": round(sum(float(i["reward"]) for i in items)/n, 6) if n else None,
            "status": dict(Counter(str(i["status"]) for i in items)),
            "generated_tokens": sum(int(i["generation"]["generated_tokens"]) for i in items),
        }
    return {"planned": planned, **score(results), "families": {family: score(items) for family, items in sorted(groups.items())}}


def evaluate(model: Any, tokenizer: Any, torch: Any, tasks: list[dict], args: argparse.Namespace,
             deadline: Deadline, journal: Journal, phase: str) -> tuple[list[dict], dict]:
    from agentic_factory.model_runner import run_task
    model.eval()
    results = []
    phase_end = min(deadline.end - args.reserve_save_seconds, time.monotonic() + args.eval_budget_seconds)
    journal.event("evaluation_start", phase=phase, tasks=len(tasks), seconds_available=round(max(0, phase_end-time.monotonic()), 1))
    for task in tasks:
        if time.monotonic() >= phase_end or deadline.requested_stop:
            break
        start = time.monotonic()
        responder = QwenResponder(model, tokenizer, torch, args, phase_end, cancelled=lambda: deadline.requested_stop)
        outcome = run_task(task, responder, max_turns=args.max_turns, max_tool_calls=24, deadline_monotonic=phase_end)
        row = {
            **outcome, "family": task["family"], "split": task["split"],
            "elapsed_seconds": round(time.monotonic()-start, 3), "generation": responder.stats(),
            "deadline_interrupted": time.monotonic() >= phase_end or deadline.requested_stop,
        }
        journal.append(f"{phase}.jsonl", row)
        journal.event("evaluation_task", phase=phase, task_id=task["id"], family=task["family"],
                      status=row["status"], passed=row["passed"], reward=row["reward"], elapsed_seconds=row["elapsed_seconds"],
                      prompt_tokens=responder.prompt_tokens, generated_tokens=responder.generated_tokens,
                      error=responder.last_error or (row.get("errors") or [None])[0])
        results.append(row)
    summary = summarize_eval(results, len(tasks))
    journal.event("evaluation_end", phase=phase, attempted=summary["attempted"], passed=summary["passed"], mean_reward=summary["mean_reward"])
    return results, summary


def load_model(args: argparse.Namespace, torch: Any, journal: Journal) -> tuple[Any, Any]:
    from transformers import AutoConfig, AutoTokenizer, AutoModelForImageTextToText
    path = str(args.model_dir.resolve())
    cfg = AutoConfig.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    if getattr(cfg, "model_type", None) != "qwen3_5" or not getattr(cfg, "text_config", None):
        raise ValueError("model must be a local Qwen3.5/Qwen3.6 multimodal-family checkpoint")
    quant = getattr(cfg, "quantization_config", None)
    if isinstance(quant, dict):
        quant_method = quant.get("quant_method")
    else:
        quant_method = getattr(quant, "quant_method", None)
    if quant_method and not getattr(args, "decompress_quantized", False):
        raise ValueError("quantized checkpoint needs explicit --decompress-quantized")
    quant_kwargs = {}
    precision_note = "native checkpoint loaded BF16"
    if getattr(args, "decompress_quantized", False):
        if quant_method != "compressed-tensors":
            raise ValueError("--decompress-quantized supports only compressed-tensors checkpoints")
        from transformers import CompressedTensorsConfig
        quant_kwargs["quantization_config"] = CompressedTensorsConfig(run_compressed=False)
        precision_note = "decompressed quantized checkpoint, original quantization loss retained (NOT native BF16 source)"
    if torch.cuda.device_count() < 1:
        raise RuntimeError("select at least one CUDA device")
    if torch.cuda.device_count() == 1:
        # Dense checkpoint guard, so a 27B BF16 load cannot accidentally OOM
        # a single 40GB GPU. Compressed weights also need several GPUs when
        # explicitly dequantized.
        weight_bytes = sum(p.stat().st_size for p in args.model_dir.glob("*.safetensors"))
        free, _ = torch.cuda.mem_get_info(0)
        if weight_bytes > free - 5 * 1024**3 or getattr(args, "decompress_quantized", False):
            raise RuntimeError("checkpoint does not fit one GPU with headroom; select multiple CUDA devices")
    if not all(torch.cuda.get_device_capability(i)[0] >= 8 for i in range(torch.cuda.device_count())):
        raise RuntimeError("BF16 pilot requires Ampere or later GPUs")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False, use_fast=True)
    if not tokenizer.is_fast or not tokenizer.chat_template:
        raise RuntimeError("official fast tokenizer + native chat template required")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    resolved_eos = qwen_eos_ids(tokenizer)
    max_memory = {}
    for i in range(torch.cuda.device_count()):
        free, _ = torch.cuda.mem_get_info(i)
        usable_gib = min(args.max_memory_gib, int(free / (1024**3)) - 2)
        if usable_gib < 10:
            raise RuntimeError(f"GPU {i} has insufficient available memory")
        max_memory[i] = f"{usable_gib}GiB"
    # No host/disk offload. Validate actual device map and parameters after loading.
    journal.event("model_load_start", model_type=cfg.model_type, visible_devices=len(max_memory), max_memory=max_memory,
                  precision_note=precision_note, source_quantization_method=str(quant_method) if quant_method else None,
                  tokenizer_eos_token_ids=resolved_eos)
    model = AutoModelForImageTextToText.from_pretrained(
        path, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        dtype=torch.bfloat16, device_map=({"": 0} if len(max_memory) == 1 else "balanced"), max_memory=max_memory,
        low_cpu_mem_usage=True, attn_implementation="sdpa", **quant_kwargs,
    )
    device_map = {name: str(device) for name, device in (getattr(model, "hf_device_map", {}) or {}).items()}
    noncuda = [(name, str(p.device)) for name,p in model.named_parameters() if p.device.type != "cuda"]
    if any(d in ("cpu", "disk", "meta") for d in device_map.values()) or noncuda:
        # An absent hf_device_map is allowed if all actual parameters are on
        # CUDA (some Transformers single-device loaders skip the dispatch map).
        # A real host/meta parameter or host/disk mapping is never ignored.
        raise RuntimeError(f"model has host/disk/meta offloaded parameters: {noncuda[:6]}; map={device_map}")
    actual_parameter_devices = Counter(str(p.device) for p in model.parameters())
    if not device_map:
        device_map = {"(actual parameter devices)": ",".join(sorted(actual_parameter_devices))}
    model.eval()
    journal.event("model_load_end", model_class=type(model).__name__, parameters=sum(p.numel() for p in model.parameters()),
                  parameter_dtypes=sorted({str(p.dtype) for p in model.parameters()}), precision_note=precision_note,
                  device_map=device_map, actual_parameter_devices=dict(actual_parameter_devices), devices=gpu_memory(torch))
    model._pilot_precision_note = precision_note
    return model, tokenizer


def inject_lora(model: Any, torch: Any, args: argparse.Namespace, journal: Journal) -> tuple[Any, list[Any], dict]:
    from peft import LoraConfig, TaskType, get_peft_model
    names = {"q_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    targets = sorted(name for name, module in model.named_modules()
                     if name.startswith("model.language_model.") and name.rsplit(".",1)[-1] in names and isinstance(module, torch.nn.Linear))
    if not targets:
        raise RuntimeError("no expected Qwen3.5 text-only projection modules")
    cfg = LoraConfig(r=args.lora_rank, lora_alpha=2*args.lora_rank, lora_dropout=0.0,
                     bias="none", task_type=TaskType.CAUSAL_LM, target_modules=targets)
    model = get_peft_model(model, cfg)
    params = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    if not params or any(("lora_A" not in name and "lora_B" not in name) or "visual" in name or p.device.type != "cuda" for name, p in params):
        raise RuntimeError("unexpected trainable non-text adapter/host parameter")
    stats = {
        "rank": args.lora_rank, "alpha": 2*args.lora_rank, "target_modules": len(targets),
        "target_suffix_counts": dict(Counter(name.rsplit(".",1)[-1] for name in targets)),
        "trainable_parameters": sum(p.numel() for _, p in params),
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "adapter_dtypes": sorted({str(p.dtype) for _, p in params}),
    }
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    if getattr(model.config, "text_config", None):
        model.config.text_config.use_cache = False
    model.train()
    journal.event("lora_ready", **stats, devices=gpu_memory(torch))
    return model, [p for _, p in params], stats


def select_training(tokenizer: Any, train: list[dict], args: argparse.Namespace, deadline: Deadline,
                    journal: Journal) -> list[tuple[dict, EncodedSFT]]:
    chosen: list[tuple[dict, EncodedSFT]] = []
    needed = args.max_steps * args.grad_accum
    skipped = 0
    for record in stratified_order(train, args.seed):
        if len(chosen) >= needed or deadline.remaining() <= args.reserve_save_seconds:
            break
        encoded = encode_sft(tokenizer, record, args.max_seq_len)
        if encoded is None:
            skipped += 1
            continue
        chosen.append((record["metadata"], encoded))
    journal.event("sft_selection", selected=len(chosen), requested=needed, skipped_overlong=skipped,
                  tokens=sum(len(enc.input_ids) for _, enc in chosen), supervised_tokens=sum(enc.supervised for _, enc in chosen),
                  families=dict(Counter(meta["family"] for meta, _ in chosen)),
                  boundary_masked=sum(enc.boundary_masked for _,enc in chosen))
    return chosen


def train_lora(model: Any, parameters: list[Any], torch: Any, examples: list[tuple[dict, EncodedSFT]],
               args: argparse.Namespace, deadline: Deadline, journal: Journal) -> dict:
    optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate, weight_decay=0.0, foreach=False, fused=False)
    optimizer.zero_grad(set_to_none=True)
    acc = args.grad_accum
    dev = model.get_input_embeddings().weight.device
    completed = microsteps = tokens = supervised = 0
    losses: list[float] = []
    step_losses: list[float] = []
    start = time.monotonic()
    for meta, enc in examples:
        if deadline.remaining() <= args.reserve_save_seconds:
            break
        # Avoid training partial/truncated input. Only assistant labels are set.
        input_ids = torch.tensor([enc.input_ids], dtype=torch.long, device=dev)
        attention = torch.ones_like(input_ids)
        labels = torch.tensor([enc.labels], dtype=torch.long, device=dev)
        micro_started = time.monotonic()
        outputs = model(input_ids=input_ids, attention_mask=attention, labels=labels, use_cache=False)
        loss = outputs.loss
        if loss is None or not bool(torch.isfinite(loss).item()):
            raise RuntimeError("non-finite or absent SFT loss")
        loss_value = float(loss.detach().item())
        (loss / acc).backward()
        del outputs, loss, input_ids, attention, labels
        microsteps += 1
        tokens += len(enc.input_ids)
        supervised += enc.supervised
        losses.append(loss_value)
        step_losses.append(loss_value)
        journal.append("sft_microsteps.jsonl", {
            "id": meta["id"], "family": meta["family"], "microstep": microsteps,
            "loss": loss_value, "tokens": len(enc.input_ids), "supervised_tokens": enc.supervised,
            "elapsed_seconds": round(time.monotonic()-micro_started, 3),
        })
        if microsteps % acc != 0:
            continue
        norm = torch.nn.utils.clip_grad_norm_(parameters, max_norm=1.0, error_if_nonfinite=True, foreach=False)
        grad_norm = float(norm.item())
        if not math.isfinite(grad_norm):
            raise RuntimeError("non-finite gradient norm")
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        completed += 1
        journal.event("sft_optimizer_step", optimizer_step=completed, microsteps=microsteps,
                      mean_loss=sum(step_losses)/len(step_losses), grad_norm=grad_norm,
                      total_tokens=tokens, supervised_tokens=supervised,
                      elapsed_seconds=round(time.monotonic()-start,3))
        step_losses.clear()
        if completed >= args.max_steps:
            break
    # An interrupted partial accumulation is not applied; reported separately.
    optimizer.zero_grad(set_to_none=True)
    del optimizer
    torch.cuda.empty_cache()
    if completed:
        b_params = [p for name,p in model.named_parameters() if p.requires_grad and "lora_B" in name]
        nonzero_b = any(bool(p.detach().abs().max().item() > 0) for p in b_params[:min(8, len(b_params))])
        if not nonzero_b:
            # Check all only if initial targets happened to see zero gradient.
            nonzero_b = any(bool(p.detach().abs().max().item() > 0) for p in b_params)
        if not nonzero_b:
            raise RuntimeError("optimizer updated no LoRA B parameters")
    model.gradient_checkpointing_disable()
    if hasattr(model, "disable_input_require_grads"):
        model.disable_input_require_grads()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = True
    if getattr(model.config, "text_config", None):
        model.config.text_config.use_cache = True
    model.eval()
    result = {
        "optimizer_steps_requested": args.max_steps, "optimizer_steps_completed": completed,
        "microsteps": microsteps, "discarded_partial_microsteps": microsteps % acc,
        "total_tokens": tokens, "supervised_tokens": supervised, "mean_loss": sum(losses)/len(losses) if losses else None,
        "first_loss": losses[0] if losses else None, "last_loss": losses[-1] if losses else None,
        "elapsed_seconds": round(time.monotonic()-start, 3),
        "adapter_updated": bool(completed), "devices": gpu_memory(torch),
    }
    journal.event("sft_end", **result)
    return result


def paired_metrics(before: list[dict], after: list[dict]) -> dict:
    # Compare common attempted task IDs; never compare different denominators.
    b = {r["task_id"]: r for r in before if not r.get("deadline_interrupted", False)}
    a = {r["task_id"]: r for r in after if not r.get("deadline_interrupted", False)}
    ids = sorted(b.keys() & a.keys())
    if not ids:
        return {"paired_count": 0, "pass_rate_delta": None, "mean_reward_delta": None}
    count = len(ids)
    base_pass = sum(b[i]["passed"] is True for i in ids)
    post_pass = sum(a[i]["passed"] is True for i in ids)
    return {
        "paired_count": count, "baseline_passed": base_pass, "post_sft_passed": post_pass,
        "baseline_pass_rate": base_pass/count, "post_sft_pass_rate": post_pass/count,
        "pass_rate_delta": (post_pass-base_pass)/count,
        "mean_reward_delta": sum(float(a[i]["reward"])-float(b[i]["reward"]) for i in ids)/count,
        "improved_passes": sum(not b[i]["passed"] and a[i]["passed"] for i in ids),
        "regressed_passes": sum(b[i]["passed"] and not a[i]["passed"] for i in ids),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model-dir", "train-jsonl", "eval-jsonl", "output-dir"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--max-steps", type=int, default=24)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--eval-count", type=int, default=12)
    p.add_argument("--max-seq-len", type=int, default=4096)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--max-turns", type=int, default=10)
    p.add_argument("--budget-seconds", type=float, default=1800)
    p.add_argument("--deadline-utc")
    p.add_argument("--eval-budget-seconds", type=float, default=600)
    p.add_argument("--reserve-save-seconds", type=float, default=60)
    p.add_argument("--max-memory-gib", type=int, default=36)
    p.add_argument("--learning-rate", type=float, default=5e-5)
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-baseline", action="store_true")
    p.add_argument("--decompress-quantized", action="store_true", help="Explicitly load a compressed-tensors model decompressed (not native BF16; quantization loss retained)")
    args = p.parse_args(argv)
    for key in ("max_steps","grad_accum","eval_count","max_seq_len","max_new_tokens","max_turns","max_memory_gib","lora_rank"):
        if getattr(args,key) <= 0:
            p.error(f"{key} must be positive")
    for key in ("budget_seconds","eval_budget_seconds","reserve_save_seconds","learning_rate"):
        if not math.isfinite(getattr(args,key)) or getattr(args,key) <= 0:
            p.error(f"{key} must be finite and positive")
    if args.max_new_tokens >= args.max_seq_len or args.reserve_save_seconds >= args.budget_seconds:
        p.error("generation and save reserve must fit their respective budgets")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    # Force all Hugging Face operations local before importing model libraries.
    os.environ.update({"HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1","HF_DATASETS_OFFLINE":"1",
                       "HF_HUB_DISABLE_TELEMETRY":"1","TOKENIZERS_PARALLELISM":"false"})
    deadline = Deadline(args.budget_seconds, args.deadline_utc)
    signal.signal(signal.SIGTERM, deadline.stop)
    signal.signal(signal.SIGINT, deadline.stop)
    start = time.monotonic()
    train, evaluation = read_jsonl(args.train_jsonl), read_jsonl(args.eval_jsonl)
    validate_datasets(train, evaluation)
    tasks = stratified_order(evaluation, args.seed+1)[:args.eval_count]
    journal = Journal(args.output_dir)
    metrics: dict[str, Any] = {
        "pilot_version": VERSION, "status": "running",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "data_source": "original synthetic verified trajectories",
        "model_dir": str(args.model_dir.resolve()),
        "train_file": {"path": str(args.train_jsonl.resolve()), "rows": len(train), "sha256": sha256_file(args.train_jsonl)},
        "eval_file": {"path": str(args.eval_jsonl.resolve()), "rows": len(evaluation), "sha256": sha256_file(args.eval_jsonl)},
        "eval_task_ids": [t["id"] for t in tasks], "eval_split": sorted({t["split"] for t in tasks}),
        "settings": {k: str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        "limitations": ["Small synthetic in-family smoke trial; not real business or public Agent benchmark",
                        "Single-process GPU model parallelism; not optimized distributed training",
                        "When decompression is requested, original quantization error remains",
                        "No RL training, no external teacher model, no production data"],
    }
    journal.save_metrics(metrics)
    try:
        import torch
        import transformers
        import peft
        import accelerate
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for this actual BF16 model pilot")
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        random.seed(args.seed)
        metrics["versions"] = {"torch": str(torch.__version__), "transformers": transformers.__version__,
                               "peft": peft.__version__, "accelerate": accelerate.__version__, "cuda": torch.version.cuda}
        metrics["initial_devices"] = gpu_memory(torch)
        journal.event("start", versions=metrics["versions"], devices=metrics["initial_devices"])
        model, tokenizer = load_model(args, torch, journal)
        metrics["loaded_model"] = {"parameters": sum(p.numel() for p in model.parameters()),
                                   "parameter_dtypes": sorted({str(p.dtype) for p in model.parameters()}),
                                   "precision_note": model._pilot_precision_note,
                                   "tokenizer_eos_token_ids": qwen_eos_ids(tokenizer),
                                   "config_sha256": sha256_file(args.model_dir / "config.json")}
        journal.save_metrics(metrics)
        if deadline.remaining() <= args.reserve_save_seconds:
            raise RuntimeError("model loading consumed available time budget")
        examples = select_training(tokenizer, train, args, deadline, journal)
        if len(examples) < args.grad_accum:
            raise RuntimeError("insufficient eligible train examples for one optimizer update")
        baseline: list[dict] = []
        if not args.skip_baseline:
            baseline, metrics["baseline"] = evaluate(model, tokenizer, torch, tasks, args, deadline, journal, "baseline")
            journal.save_metrics(metrics)
            # Empty/timed-out baseline provides no valid paired comparison.
        else:
            metrics["baseline"] = {"skipped": True}
        if deadline.remaining() <= args.reserve_save_seconds:
            raise RuntimeError("baseline exhausted training time budget")
        model, parameters, metrics["lora"] = inject_lora(model, torch, args, journal)
        metrics["sft"] = train_lora(model, parameters, torch, examples, args, deadline, journal)
        journal.save_metrics(metrics)
        if metrics["sft"]["optimizer_steps_completed"]:
            adapter = args.output_dir / "adapter"
            model.save_pretrained(adapter, safe_serialization=True, save_embedding_layers=False)
            files = [{"name": p.name, "bytes": p.stat().st_size, "sha256": sha256_file(p)} for p in sorted(adapter.iterdir()) if p.is_file()]
            metrics["adapter"] = {"path": str(adapter), "files": files, "adapter_only": True}
            journal.event("adapter_saved", path=str(adapter), files=[{"name": x["name"],"bytes":x["bytes"]} for x in files])
            journal.save_metrics(metrics)
            # Use the identical planned tasks; if deadline ended baseline early,
            # evaluate only tasks it attempted, preserving paired denominator.
            post_tasks = tasks if args.skip_baseline else [t for t in tasks if t["id"] in {r["task_id"] for r in baseline if not r.get("deadline_interrupted", False)}]
            post, metrics["post_sft"] = evaluate(model, tokenizer, torch, post_tasks, args, deadline, journal, "post_sft")
            metrics["paired_comparison"] = paired_metrics(baseline, post)
            complete = metrics["sft"]["optimizer_steps_completed"] == args.max_steps and len(post) == len(tasks) and (args.skip_baseline or len(baseline) == len(tasks))
            metrics["status"] = "completed" if complete else "partial"
        else:
            metrics["status"] = "partial_no_optimizer_update"
        metrics["final_devices"] = gpu_memory(torch)
        return 0 if metrics["status"] in ("completed", "partial") else 2
    except Exception as exc:
        metrics["status"] = "error"
        metrics["error"] = f"{type(exc).__name__}: {str(exc)[:1000]}"
        journal.event("error", error=metrics["error"])
        # Actual partial events remain on disk even if training fails.
        return 1
    finally:
        metrics["elapsed_seconds"] = round(time.monotonic()-start, 3)
        metrics["finished_utc"] = datetime.now(timezone.utc).isoformat()
        metrics["deadline_remaining_seconds"] = round(deadline.remaining(), 3)
        journal.save_metrics(metrics)
        journal.event("finish", status=metrics["status"], elapsed_seconds=metrics["elapsed_seconds"])


if __name__ == "__main__":
    raise SystemExit(main())
