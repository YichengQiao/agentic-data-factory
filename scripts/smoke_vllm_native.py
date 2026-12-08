#!/usr/bin/env python3
"""Local vLLM 0.23.0 native BF16 / LoRA first-turn smoke, NOT evaluation.

Fixed newly authored synthetic train-only requests; no train/eval files,
reference answers, tools executed, API credentials, downloads or HTTP server.
A successful generate() is not evidence of reward, RL correctness or HF logits
parity. Keep the GPU run inside an external hard timeout.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gc
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import sys
import time
from typing import Any, Mapping

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agentic_factory.environment_v3 import TOOLS
from scripts.qwen_native_grpo import validate_adapter_manifest, validate_native_manifest
from scripts.qwen_pilot import parse_qwen_response, qwen_eos_ids, render, sha256_file
from agentic_factory.factory import atomic_text, canonical

VERSION = "qwen36-native-vllm023-offline-first-turn-smoke-v1"
PHASES = ("base", "sft", "rl")
LORA_TARGETS = {"q_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
MODEL_LAYER_RE = re.compile(r"model\.language_model\.layers\.[0-9]+\.(?:mlp|self_attn)\.[a-z_]+\.weight")
LORA_KEY_RE = re.compile(r"base_model\.model\.(model\.language_model\.layers\.[0-9]+\.(?:mlp|self_attn)\.[a-z_]+)\.lora_([AB])\.weight")
CONTEXT = 4096
MAX_NEW = 256
SEED = 2026120408


def fixtures() -> list[dict[str, Any]]:
    """Only first-turn user inputs and read-only tool schemas; no answers/state."""
    cases = [
        ("calendar-a", "查询虚构会议申请 SMOKE-MEET-A41 的参加人、时长和候选时间窗。", ("get_meeting_request", "get_person_calendar", "get_room_calendar")),
        ("calendar-b", "只读取虚构人员 SMOKE-PERSON-B17 在 2026-12-18 的忙碌时间。", ("get_meeting_request", "get_person_calendar", "get_room_calendar")),
        ("policy-a", "列出主题 SMOKE-OFFICE-SUPPLIES 的虚构版本化政策索引。", ("get_mock_policy_case", "search_mock_policy_index", "get_mock_policy_document")),
        ("policy-b", "读取编号 SMOKE-POLICY-B22 的虚构办公用品政策适用条件。", ("get_mock_policy_case", "search_mock_policy_index", "get_mock_policy_document")),
        ("budget-a", "查阅模拟预算核算申请 SMOKE-BUDGET-A58 的条目与分类，不做支付。", ("get_mock_budget_case", "list_mock_expense_items", "get_mock_conversion_rates", "calculate")),
        ("budget-b", "读取 2026-12-21 当日虚构记账单位 U1/U2/U3 的换算比例。", ("get_mock_budget_case", "list_mock_expense_items", "get_mock_conversion_rates", "calculate")),
        ("project-a", "读取虚构项目 SMOKE-PROJECT-A73 的请求信息，以便下一轮排程。", ("get_mock_project_request", "list_mock_project_tasks", "list_mock_task_dependencies")),
        ("project-b", "列出虚构项目 SMOKE-PROJECT-B86 任务依赖关系。", ("get_mock_project_request", "list_mock_project_tasks", "list_mock_task_dependencies")),
    ]
    # Every tool in this fixture is a V3 local read-only function declaration.
    # No environment/state is instantiated and no function is ever dispatched.
    pre = "这是用于训练管线连通性检查的虚构办公场景。请按原生函数调用格式读取指定模拟信息，勿猜测、勿修改或外联；如果已有完整信息，仅输出最终 JSON 对象。\n"
    return [{"id": f"vllm-smoke-train-{name}", "split": "train", "family": name.split("-")[0],
             "messages": [{"role": "user", "content": pre + query}],
             "tools": [json.loads(canonical(TOOLS[t])) for t in names]}
            for name, query, names in cases]


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def safetensors_header(path: Path) -> dict:
    with path.open("rb") as f:
        raw = f.read(8); n = int.from_bytes(raw, "little")
        if len(raw) != 8 or not 0 < n <= min(100_000_000, path.stat().st_size-8):
            raise ValueError(f"malformed safetensors header: {path.name}")
        head = json.loads(f.read(n))
    if not isinstance(head, dict):
        raise ValueError("safetensors header must be an object")
    return head


def native_target_shapes(model_dir: Path) -> dict[str, tuple[int, int]]:
    """Inspect only actual weight headers; never deserialize tensor bodies."""
    weights = json.loads((model_dir/"model.safetensors.index.json").read_text())["weight_map"]
    shapes = {}
    targets = {k: v for k, v in weights.items() if MODEL_LAYER_RE.fullmatch(k)
               and k.split(".")[-2] in LORA_TARGETS}
    for name in sorted(set(targets.values())):
        header = safetensors_header(model_dir/name)
        for k, shard in targets.items():
            if shard != name:
                continue
            item = header[k]
            shape = item["shape"]
            if item["dtype"] != "BF16" or len(shape) != 2 or any(type(i) is not int or i <= 0 for i in shape):
                raise ValueError(f"unexpected native target tensor: {k}")
            shapes[k] = tuple(shape)
    if set(shapes) != set(targets) or not shapes or {k.split(".")[-2] for k in shapes} != LORA_TARGETS:
        raise ValueError("native target-module set incomplete")
    return shapes


def audit_lora_config(directory: Path, target_shapes: Mapping[str, tuple[int, int]], *, tp: int = 2) -> dict:
    """Exact PEFT config/header checks for the existing projection-only LoRAs.

    This checks disk shapes, not vLLM's packed-module mapping, kernel correctness,
    or actual activation. Those remain runtime smoke checks.
    """
    cfg = json.loads((directory/"adapter_config.json").read_text())
    rank = cfg.get("r")
    if (cfg.get("peft_type") != "LORA" or cfg.get("task_type") != "CAUSAL_LM"
        or type(rank) is not int or rank != 16 or cfg.get("lora_alpha") != 32
        or cfg.get("target_modules") is None or set(cfg["target_modules"]) != LORA_TARGETS
        or len(cfg["target_modules"]) != len(LORA_TARGETS) or cfg.get("bias") != "none"
        or cfg.get("inference_mode") is not True or cfg.get("lora_dropout") != 0
        or any(cfg.get(k) for k in ("fan_in_fan_out", "use_dora", "use_rslora", "use_qalora",
                                    "lora_bias", "modules_to_save", "rank_pattern", "alpha_pattern",
                                    "target_parameters", "trainable_token_indices", "layer_replication",
                                    "layers_to_transform", "layers_pattern", "alora_invocation_tokens",
                                    "use_bdlora", "megatron_config"))):
        raise ValueError("adapter is not the pinned plain rank-16 alpha-32 projection-only PEFT LoRA")
    header = safetensors_header(directory/"adapter_model.safetensors")
    found: dict[str, set[str]] = {}
    dtypes = Counter()
    for key, item in header.items():
        if key == "__metadata__":
            continue
        m = LORA_KEY_RE.fullmatch(key)
        if not m:
            raise ValueError("unexpected/non-language-projection LoRA parameter: " + key)
        base, side = m.group(1) + ".weight", m.group(2)
        if base not in target_shapes:
            raise ValueError("adapter target not present in native tensor index: " + base)
        output, input_dim = target_shapes[base]
        expected = [rank, input_dim] if side == "A" else [output, rank]
        if list(item["shape"]) != expected or item["dtype"] not in {"F32", "F16", "BF16"}:
            raise ValueError("LoRA A/B shape or dtype mismatch: " + key)
        if input_dim % tp or output % tp or rank % tp:
            raise ValueError("LoRA tensor not divisible by requested TP2: " + key)
        found.setdefault(base, set()).add(side)
        dtypes[item["dtype"]] += 1
    if set(found) != set(target_shapes) or any(sides != {"A", "B"} for sides in found.values()):
        raise ValueError("incomplete A/B pairs or projection coverage")
    return {"status": "static_passed_not_runtime", "peft_version": cfg.get("peft_version"),
            "rank": rank, "alpha": cfg["lora_alpha"], "target_modules": sorted(LORA_TARGETS),
            "target_pairs": len(found), "tensor_count": 2*len(found), "disk_dtypes": dict(dtypes),
            "inference_lora_dtype": "bfloat16", "tp": tp}


def audit_sources(model_dir: Path, adapter_dirs: dict[str, Path], phases: list[str]) -> dict:
    # Native SFT already did a full publisher rehash. Match its pinned manifest,
    # current sizes, metadata, tokenizer hashes and every actual shard header.
    base = validate_native_manifest(model_dir)
    target_shapes = native_target_shapes(model_dir)
    adapters = {}
    for phase, directory in adapter_dirs.items():
        lineage = validate_adapter_manifest(directory, base)
        if lineage["previous_native_rl"] != (phase == "rl"):
            raise ValueError(f"wrong SFT/RL phase for {phase} adapter")
        # Keep only non-dataset manifest binding and optimizer step count.
        # Do not read the training_data.path or any private/eval transcript.
        adapters[phase] = {
            "path": str(directory.resolve()), "manifest_sha256": lineage["manifest_sha256"],
            "adapter_sha256": lineage["adapter_sha256"], "optimizer_steps": lineage["prior_optimizer_steps"],
            "initial_sft_adapter_sha256": lineage["initial_sft_adapter_sha256"],
            "initial_sft_adapter_manifest_sha256": lineage["initial_sft_adapter_manifest_sha256"],
            "static_lora": audit_lora_config(directory, target_shapes),
        }
    if {"sft", "rl"} <= adapters.keys():
        if (adapters["sft"]["adapter_sha256"] != adapters["rl"]["initial_sft_adapter_sha256"]
            or adapters["sft"]["manifest_sha256"] != adapters["rl"]["initial_sft_adapter_manifest_sha256"]):
            raise ValueError("RL adapter lineage does not anchor the selected native SFT adapter")
    return {"base": base, "adapters": adapters, "requested_phases": phases,
            "verification_scope": "native manifest/sizes/small-file SHA256/actual shard headers; previous SFT full publisher rehash; actual adapter file SHA256 and A/B shapes; not a new full weight-body rehash"}


def prepare_prompts(tokenizer, rows, *, max_new=MAX_NEW):
    prompts = []
    for row in rows:
        if row["split"] != "train" or set(row) != {"id", "split", "family", "messages", "tools"}:
            raise ValueError("non-train/extra fields in smoke fixture")
        text = render(tokenizer, row["messages"], row["tools"], generation=True)
        ids = list(tokenizer(text, add_special_tokens=False)["input_ids"])
        if not ids or any(type(i) is not int or i < 0 for i in ids) or len(ids)+max_new > CONTEXT:
            raise ValueError("empty/invalid/oversize smoke prompt")
        prompts.append({"prompt_token_ids": ids})
    if len(rows) != 8 or len({row["id"] for row in rows}) != 8 or len({digest(p) for p in prompts}) != 8:
        raise ValueError("expected eight distinct rendered fixtures")
    return prompts


def lora_key(obj):
    if obj is None:
        return None
    return (obj.lora_name, int(obj.lora_int_id), str(Path(obj.lora_path).resolve()))


def summarize_outputs(rows, prompts, outputs, tokenizer, expected_lora, eos, max_new=MAX_NEW):
    """Check actual output cardinality/order, adapter metadata and native format.

    We do not repair outputs or call tools. Request metadata is acknowledgment,
    not a numerical proof that all adapter operations affected the logits.
    """
    if not rows or len(outputs) != len(rows) or len(prompts) != len(rows):
        raise RuntimeError("actual output cardinality mismatch")
    if len(outputs) != len(rows) or len({o.request_id for o in outputs}) != len(rows):
        raise RuntimeError("actual output cardinality/request ID mismatch")
    result = []
    target = lora_key(expected_lora)
    for row, prompt, output in zip(rows, prompts, outputs):
        actual_prompt = list(output.prompt_token_ids or [])
        if actual_prompt != prompt["prompt_token_ids"] or output.finished is not True:
            raise RuntimeError("vLLM changed prompt IDs/order or did not finish request")
        if len(output.outputs) != 1:
            raise RuntimeError("expected one actual generated completion")
        completion = output.outputs[0]
        ids = list(completion.token_ids)
        if len(ids) > max_new or any(type(i) is not int or i < 0 for i in ids):
            raise RuntimeError("invalid generated token length/IDs")
        meta = [lora_key(x) for x in (getattr(output, "lora_request", None),
                                      getattr(completion, "lora_request", None)) if x is not None]
        acknowledged = (not meta) if target is None else bool(meta) and all(x == target for x in meta)
        stop = completion.stop_reason
        if stop is not None and not isinstance(stop, (int, str)):
            raise RuntimeError("invalid completion stop reason")
        text = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        item = {"id": row["id"], "split": "train", "family": row["family"],
                "prompt_tokens": len(actual_prompt), "generated_tokens": len(ids),
                "prompt_token_sha256": digest(actual_prompt), "completion_token_sha256": digest(ids),
                "raw_completion_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                "native_eos_tokens": [i for i in ids if i in eos],
                "finish_reason": completion.finish_reason, "stop_reason": stop,
                "lora_acknowledged": acknowledged, "lora_request_metadata": meta,
                "parse_ok": False}
        if completion.finish_reason not in ("stop", "length"):
            item["completion_status"] = "unexpected_finish_reason"
        elif completion.finish_reason == "length":
            item["completion_status"] = "length_limit"
        else:
            item["completion_status"] = "stop"
        try:
            if not ids:
                raise ValueError("empty generated completion")
            parsed = parse_qwen_response(text, row["tools"])
            item["parse_ok"] = True
            item["parsed_public_message"] = parsed
            item["native_kind"] = "tool_call" if parsed.get("tool_calls") else "json_final"
        except Exception as exc:
            # Parser diagnostics only; no raw invalid output or hidden reasoning.
            item["parse_error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
        result.append(item)
    return result


def engine_kwargs(model_dir, *, use_lora, memory_fraction):
    kw = {"model": str(model_dir.resolve()), "tokenizer": str(model_dir.resolve()),
          "model_impl": "vllm", "trust_remote_code": False, "dtype": "bfloat16",
          "load_format": "safetensors", "tensor_parallel_size": 2,
          "distributed_executor_backend": "mp", "gpu_memory_utilization": memory_fraction,
          "max_model_len": CONTEXT, "max_num_seqs": 8, "max_num_batched_tokens": CONTEXT,
          "language_model_only": True, "limit_mm_per_prompt": {"image": 0, "video": 0},
          "enforce_eager": True, "enable_prefix_caching": False,
          "generation_config": "vllm", "disable_log_stats": True, "seed": SEED,
          "enable_lora": use_lora}
    if use_lora:
        kw.update(max_lora_rank=16, max_loras=1, max_cpu_loras=2, lora_dtype="bfloat16")
    return kw


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--sft-adapter", type=Path)
    p.add_argument("--rl-adapter", type=Path)
    p.add_argument("--phases", nargs="+", choices=PHASES, default=list(PHASES))
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--audit-only", action="store_true", help="CPU manifest/header checks only, no torch/vLLM imports")
    p.add_argument("--gpu-memory-utilization", type=float, default=.90)
    p.add_argument("--budget-seconds", type=int, default=1200)
    a = p.parse_args(argv)
    if len(set(a.phases)) != len(a.phases) or not .80 <= a.gpu_memory_utilization <= .92 or not 60 <= a.budget_seconds <= 3600:
        p.error("invalid phase/resource bounds")
    adapter_dirs = {k: v for k, v in (("sft", a.sft_adapter), ("rl", a.rl_adapter)) if v is not None and k in a.phases}
    if set(adapter_dirs) != set(a.phases)-{"base"}:
        p.error("each requested adapter phase requires its verified adapter directory")
    rows = fixtures()
    os.environ.update({"HF_HUB_OFFLINE":"1", "TRANSFORMERS_OFFLINE":"1", "HF_DATASETS_OFFLINE":"1",
                       "HF_HUB_DISABLE_TELEMETRY":"1", "TOKENIZERS_PARALLELISM":"false",
                       "VLLM_NO_USAGE_STATS":"1", "DO_NOT_TRACK":"1",
                       "VLLM_WORKER_MULTIPROC_METHOD":"spawn"})
    a.output_dir.mkdir(parents=True, exist_ok=False)
    then = time.monotonic()
    report = {"version": VERSION, "status": "running", "scope": "offline first-turn smoke only",
              "fixture_source": "newly authored synthetic train-only inputs; zero answer/eval files",
              "fixture_sha256": digest(rows), "fixture_count": len(rows), "requested_phases": a.phases,
              "actual_gpu_generation": False, "phases": {}, "error": None}
    def save():
        report["wall_seconds"] = round(time.monotonic()-then, 3)
        atomic_text(a.output_dir/"metrics.json", json.dumps(report, ensure_ascii=False, indent=2)+"\n")
    atomic_text(a.output_dir/"smoke-inputs.train-only.json", json.dumps(rows, ensure_ascii=False, indent=2)+"\n")
    save()
    engine = None
    cancelled = [False]
    def cancel(*_):
        cancelled[0] = True
    signal.signal(signal.SIGTERM, cancel); signal.signal(signal.SIGINT, cancel)
    phase = None
    def check_budget():
        if cancelled[0] or time.monotonic() - then >= a.budget_seconds:
            raise TimeoutError("cooperative smoke time budget/cancellation reached")
    try:
        report["source_audit"] = audit_sources(a.model_dir, adapter_dirs, a.phases)
        save()
        if a.audit_only:
            report["status"] = "audit_only_passed"
            save()
            return 0
        check_budget()
        # Require an explicit two-device allocation before importing CUDA.
        visible = os.getenv("CUDA_VISIBLE_DEVICES", "").split(",")
        if len(visible) != 2 or len(set(visible)) != 2 or not all(v.strip() for v in visible):
            raise ValueError("set CUDA_VISIBLE_DEVICES to exactly two distinct free GPU IDs")
        import torch, transformers, vllm
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams
        from vllm.lora.request import LoRARequest
        report["versions"] = {"python": sys.version.split()[0], "torch": torch.__version__,
                              "torch_cuda": torch.version.cuda, "transformers": transformers.__version__,
                              "vllm": vllm.__version__}
        if (vllm.__version__ != "0.23.0" or transformers.__version__ != "5.8.0"
            or not torch.__version__.startswith("2.11.0+") or torch.version.cuda != "13.0"):
            raise RuntimeError("unexpected smoke runtime version; use separately installed pinned 102 venv")
        if not torch.cuda.is_available() or torch.cuda.device_count() != 2:
            raise RuntimeError("exactly two CUDA devices required")
        gpus = []
        for i in range(2):
            props = torch.cuda.get_device_properties(i)
            free, total = torch.cuda.mem_get_info(i)
            gpus.append({"logical_index": i, "name": props.name, "compute_capability": [props.major, props.minor],
                         "free_bytes_before_engine": free, "total_bytes": total})
        report["gpus"] = gpus
        save()
        if any("A100" not in x["name"] or x["compute_capability"] != [8,0]
               or x["free_bytes_before_engine"] < x["total_bytes"]*a.gpu_memory_utilization for x in gpus):
            raise RuntimeError("TP2 A100 free-memory preflight failed; no engine started")
        tokenizer = AutoTokenizer.from_pretrained(str(a.model_dir.resolve()), local_files_only=True,
                                                  trust_remote_code=False, use_fast=True)
        eos = qwen_eos_ids(tokenizer)
        prompts = prepare_prompts(tokenizer, rows)
        report["prompt_token_counts"] = [len(x["prompt_token_ids"]) for x in prompts]
        report["prompt_token_sha256"] = digest(prompts)
        report["eos_ids"] = eos
        report["sampling"] = {"temperature": 0, "top_p": 1, "top_k": 0, "min_p": 0,
                              "max_tokens": MAX_NEW, "stop_token_ids": eos,
                              "skip_special_tokens": False, "thinking": False, "seed": SEED}
        kw = engine_kwargs(a.model_dir, use_lora=bool(adapter_dirs), memory_fraction=a.gpu_memory_utilization)
        report["engine_config"] = kw
        report["status"] = "engine_initializing"
        save()
        check_budget()
        start = time.monotonic()
        engine = LLM(**kw)
        report["engine_load_seconds"] = round(time.monotonic()-start, 3)
        report["status"] = "engine_ready"
        save()
        for phase in a.phases:
            check_budget()
            current = report["phases"][phase] = {"status": "generating", "planned_requests": len(rows),
                                                "actual_requests": None, "generated_tokens": None}
            save()
            adapter = None if phase == "base" else LoRARequest(
                f"qwen36-{phase}-smoke-{report['source_audit']['adapters'][phase]['adapter_sha256'][:12]}",
                PHASES.index(phase), str(adapter_dirs[phase].resolve()))
            params = SamplingParams(temperature=0, top_p=1, top_k=0, min_p=0, max_tokens=MAX_NEW,
                                    stop_token_ids=eos, seed=SEED, skip_special_tokens=False,
                                    detokenize=True, spaces_between_special_tokens=False)
            start = time.monotonic()
            output = engine.generate(prompts, params, lora_request=adapter, use_tqdm=False)
            elapsed = time.monotonic()-start
            report["actual_gpu_generation"] = True
            current["generation_seconds"] = round(elapsed, 3)
            current["actual_requests"] = len(output)
            save()
            completions = summarize_outputs(rows, prompts, output, tokenizer, adapter, eos)
            token_count = sum(x["generated_tokens"] for x in completions)
            result_file = a.output_dir/f"{phase}-actual-generations.json"
            atomic_text(result_file, json.dumps(completions, ensure_ascii=False, indent=2)+"\n")
            current.update(status="generated", generated_tokens=token_count, batch_tokens_per_second=round(token_count/max(elapsed,.001),3),
                           parse_ok=sum(x["parse_ok"] for x in completions),
                           native_kinds=dict(Counter(x["native_kind"] for x in completions if x["parse_ok"])),
                           finish_reasons=dict(Counter(str(x["finish_reason"]) for x in completions)),
                           lora_acknowledged=sum(x["lora_acknowledged"] for x in completions),
                           rows_file=result_file.name, rows_sha256=sha256_file(result_file))
            if current["lora_acknowledged"] != len(rows):
                current["status"] = "generated_but_adapter_metadata_mismatch"
            if "base" in report["phases"] and phase != "base":
                base_path = a.output_dir/"base-actual-generations.json"
                if base_path.is_file():
                    base = json.loads(base_path.read_text())
                    current["greedy_token_sequences_different_from_base"] = sum(
                        x["completion_token_sha256"] != y["completion_token_sha256"] for x,y in zip(completions,base))
            save()
            print(json.dumps({"event":"smoke_phase", "phase":phase, **current}, ensure_ascii=False), flush=True)
        mismatch = any(x["status"] != "generated" for x in report["phases"].values())
        report["status"] = "generated_but_adapter_metadata_mismatch" if mismatch else "completed"
        report["protocol_all_valid_and_stopped"] = all(x["parse_ok"] == len(rows) and x["finish_reasons"] == {"stop": len(rows)}
                                                       for x in report["phases"].values())
        save()
        return 2 if mismatch else 0
    except Exception as exc:
        if phase is not None and phase in report["phases"]:
            report["phases"][phase].update(status="failed", error=f"{type(exc).__name__}: {str(exc)[:600]}")
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {str(exc)[:1000]}"
        save()
        print(json.dumps({"event":"smoke_failed", "phase":phase, "error":report["error"]}, ensure_ascii=False), flush=True)
        return 2
    finally:
        if engine is not None:
            del engine
            gc.collect()
        save()


if __name__ == "__main__":
    raise SystemExit(main())
