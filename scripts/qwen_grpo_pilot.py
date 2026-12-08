#!/usr/bin/env python3
"""Bounded local Qwen grouped on-policy RL pilot (GRPO-style, not full GRPO).

Consumes private *train* synthetic tasks, but sends only user prompt, public
function schemas and actual isolated tool observations to the local model.
Each group samples G complete rollouts from one unchanged policy; a separate
replay verifier produces rewards. Population-standardized advantages then
weight per-episode mean sampled assistant-token log probabilities. There is
one update per nonzero-spread complete group; no clipping/critic/KL is claimed.

The script uses only local, official model weights and a new/explicit local
LoRA adapter. It never contacts a model service, launches remote workers, or
executes arbitrary real-world tools. The default pilot should use a small
Qwen3.5 model first; large BF16 27B scoring is an experimental memory load.
Use an external hard timeout in addition to the cooperative deadline.
"""
from __future__ import annotations

import argparse
from collections import Counter
import math
import os
from pathlib import Path
import random
import signal
import sys
import time
from typing import Any, Mapping

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agentic_factory.factory import check_splits
from agentic_factory.grpo import Episode, GRPO_VERSION, SampledTurn, update_group
from agentic_factory.model_runner import run_task

try:
    from .qwen_pilot import (Deadline, Journal, QwenResponder, gpu_memory, inject_lora,
                             load_model, read_jsonl, sha256_file, stratified_order)
except ImportError:  # direct python scripts/qwen_grpo_pilot.py
    from qwen_pilot import (Deadline, Journal, QwenResponder, gpu_memory, inject_lora,
                            load_model, read_jsonl, sha256_file, stratified_order)

VERSION = "qwen35-local-grouped-rl-pilot-v2-checkpointed"


def validate_train_tasks(tasks: list[dict]) -> None:
    """Reject dev/test, non-synthetic tasks and broken isolation before model load."""
    if not tasks:
        raise ValueError("RL pilot requires nonempty train tasks")
    for task in tasks:
        if task.get("split") != "train" or task.get("provenance", {}).get("synthetic") is not True:
            raise ValueError("RL pilot accepts only synthetic train-split tasks")
        if any(key not in task for key in ("id", "family", "group_id", "prompt", "tools",
                                           "initial_state", "expected", "reference_steps", "verify_state")):
            raise ValueError("private synthetic task schema incomplete")
    check_splits(tasks)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model-dir", "rl-jsonl", "output-dir"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--adapter-dir", type=Path, help="continue an existing local text LoRA adapter; otherwise attach new LoRA")
    p.add_argument("--max-groups", type=int, default=4)
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--max-updates", type=int, default=4)
    p.add_argument("--max-turns", type=int, default=8)
    p.add_argument("--max-tool-calls", type=int, default=16)
    p.add_argument("--max-seq-len", type=int, default=2048)
    p.add_argument("--max-new-tokens", type=int, default=192)
    p.add_argument("--budget-seconds", type=float, default=1800)
    p.add_argument("--deadline-utc")
    p.add_argument("--reserve-save-seconds", type=float, default=90)
    p.add_argument("--min-gpus", type=int, default=1)
    p.add_argument("--max-memory-gib", type=int, default=36)
    p.add_argument("--decompress-quantized", action="store_true", help="explicit compressed-tensors decompression, quantization loss retained (not QLoRA)")
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--learning-rate", type=float, default=1e-5)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--no-scoring-checkpointing", action="store_true", help="use uncheckpointed eval-mode scoring (more memory; small-model diagnostic only)")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)
    for key in ("max_groups", "max_updates", "max_seq_len", "max_new_tokens", "min_gpus", "max_memory_gib", "lora_rank"):
        if getattr(args, key) <= 0:
            p.error(f"{key} must be positive")
    if not 2 <= args.group_size <= 16:
        p.error("group_size must be 2..16")
    if not 1 <= args.max_turns <= 33 or not 0 <= args.max_tool_calls <= 32:
        p.error("max_turns must be 1..33; max_tool_calls 0..32")
    for key in ("budget_seconds", "reserve_save_seconds", "learning_rate", "max_grad_norm"):
        value = getattr(args, key)
        if not math.isfinite(value) or value <= 0:
            p.error(f"{key} must be finite and positive")
    if args.max_new_tokens >= args.max_seq_len or args.reserve_save_seconds >= args.budget_seconds:
        p.error("generation and checkpoint reserve must fit their respective limits")
    if not 0 <= args.seed < 2**31:
        p.error("seed must be in [0, 2**31)")
    return args


def _attach_adapter(model: Any, torch: Any, args: argparse.Namespace, journal: Journal) -> tuple[Any, list[Any], dict]:
    if args.adapter_dir is None:
        model, parameters, stats = inject_lora(model, torch, args, journal)
    else:
        from peft import PeftModel
        if not args.adapter_dir.is_dir():
            raise ValueError("existing local adapter_dir must be a directory")
        model = PeftModel.from_pretrained(model, str(args.adapter_dir.resolve()), is_trainable=True, local_files_only=True)
        named = [(name, param) for name, param in model.named_parameters() if param.requires_grad]
        if not named or any(("lora_A" not in name and "lora_B" not in name) or "visual" in name.lower()
                            or param.device.type != "cuda" for name, param in named):
            raise RuntimeError("existing adapter has unexpected trainable non-text/host parameters")
        parameters = [p for _, p in named]
        stats = {"trainable_parameters": sum(p.numel() for p in parameters),
                 "total_parameters": sum(p.numel() for p in model.parameters()),
                 "adapter_dtypes": sorted({str(p.dtype) for p in parameters}),
                 "continued_adapter": str(args.adapter_dir.resolve())}
        journal.event("lora_loaded", **stats)
    # Rollouts start in eval mode with checkpointing disabled (KV cache).
    # The scorer temporarily enables non-reentrant activation checkpointing
    # in train mode only after guarding zero dropout and checking empirical
    # train/eval raw-policy equivalence. It always restores eval afterward.
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    if hasattr(model, "disable_input_require_grads"):
        model.disable_input_require_grads()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = True
    if getattr(model.config, "text_config", None) is not None:
        model.config.text_config.use_cache = True
    model.eval()
    return model, parameters, stats


def _save_adapter(model: Any, tokenizer: Any, journal: Journal, number: int) -> str:
    """Write a new adapter-only checkpoint under the output directory."""
    relative = f"adapter-step-{number:04d}"
    target = journal.directory / relative
    temp = journal.directory / (relative + ".partial")
    if target.exists() or temp.exists():
        raise FileExistsError("checkpoint already exists")
    temp.mkdir()
    model.save_pretrained(str(temp), safe_serialization=True)
    tokenizer.save_pretrained(str(temp))
    os.replace(temp, target)
    journal.event("adapter_checkpoint", step=number, path=relative)
    return relative


def _episode_from_responder(outcome: Mapping[str, Any], responder: Any) -> Episode:
    turns = tuple(SampledTurn(tuple(turn["input_ids"]), tuple(turn["generated_ids"]))
                  for turn in responder.token_turns if turn["generated_ids"])
    # Never quietly train on a subset of sampled actions or associate logprobs
    # with a different tokenizer rendering than the rollout actually used.
    episode = Episode(outcome, turns)
    if episode.assistant_tokens != responder.generated_tokens:
        raise RuntimeError("captured sampled token total differs from generation count")
    return episode


def _infrastructure_failure(outcome: Mapping[str, Any], episode: Episode) -> bool:
    # Some malformed model output is a genuine negative policy sample. An
    # engine/driver failure, by contrast, is not evidence of model behavior.
    for error in outcome.get("errors", []):
        if error.startswith("responder failed:") and error != "responder failed: TrajectoryError":
            return True
        if error.startswith(("synthetic tool execution failed:", "replay verifier failed:")):
            return True
    return episode.assistant_tokens == 0


def _group_summary(index: int, task: Mapping[str, Any], episodes: list[Episode], reason: str) -> dict:
    rewards = [episode.reward for episode in episodes]
    return {"group_index": index, "task_id": task["id"], "family": task["family"],
            "rollouts": len(episodes), "rewards": rewards,
            "mean_reward": math.fsum(rewards) / len(rewards) if rewards else None,
            "assistant_tokens": [episode.assistant_tokens for episode in episodes],
            "updated": False, "reason": reason, "loss": None, "grad_norm": None}


def train_groups(model: Any, tokenizer: Any, parameters: list[Any], torch: Any, tasks: list[dict],
                 args: argparse.Namespace, deadline: Deadline, journal: Journal) -> dict:
    optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate, weight_decay=0.0,
                                  foreach=False, fused=False)
    dev = model.get_input_embeddings().weight.device
    started = time.monotonic()
    updates = 0
    checkpoints = []
    summaries = []
    outcomes: list[dict] = []
    stop_reason = "group_budget_exhausted"
    mode_verified = False
    selected = stratified_order(tasks, args.seed)[:args.max_groups]
    for group_idx, task in enumerate(selected, start=1):
        work_deadline = deadline.end - args.reserve_save_seconds
        if time.monotonic() >= work_deadline or deadline.requested_stop:
            stop_reason = "cooperative_deadline"
            break
        model.eval()
        optimizer.zero_grad(set_to_none=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        journal.event("group_start", group_index=group_idx, task_id=task["id"], family=task["family"], expected_rollouts=args.group_size)
        episodes = []
        invalid_group = False
        for rollout_idx in range(args.group_size):
            if time.monotonic() >= work_deadline or deadline.requested_stop:
                invalid_group = True
                break
            # Rollout policies remain identical for the entire group; separate
            # seeds make stochastic completions independently sampled.
            sample_seed = args.seed + group_idx * args.group_size + rollout_idx
            torch.manual_seed(sample_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(sample_seed)
            responder = QwenResponder(model, tokenizer, torch, args, work_deadline,
                                      capture_tokens=True, sample=True, cancelled=lambda: deadline.requested_stop)
            begin = time.monotonic()
            outcome = run_task(task, responder, max_turns=args.max_turns,
                               max_tool_calls=args.max_tool_calls, deadline_monotonic=work_deadline)
            episode = _episode_from_responder(outcome, responder)
            elapsed = time.monotonic() - begin
            episodes.append(episode)
            invalid = _infrastructure_failure(outcome, episode)
            # Visible synthetic interaction trace only. Never log raw tokens,
            # hidden reasoning, evaluator fixture/answer or arbitrary engine logs.
            row = {**outcome, "family": task["family"], "split": "train",
                   "group_index": group_idx, "rollout_index": rollout_idx,
                   "seed": sample_seed, "assistant_tokens": episode.assistant_tokens,
                   "elapsed_seconds": round(elapsed, 3), "infrastructure_failure": invalid}
            journal.append("rollouts.jsonl", row)
            outcomes.append({key: row[key] for key in ("status", "passed", "reward", "assistant_tokens", "infrastructure_failure")})
            journal.event("group_rollout", group_index=group_idx, rollout_index=rollout_idx,
                          task_id=task["id"], status=outcome["status"], reward=episode.reward,
                          assistant_tokens=episode.assistant_tokens, infrastructure_failure=invalid,
                          elapsed_seconds=round(elapsed, 3))
            if invalid:
                invalid_group = True
                break
            # Responder retains only CPU token IDs/statistics. Free leftover
            # rollout KV/allocator blocks before the next sample or score.
            del responder
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        if deadline.requested_stop or time.monotonic() >= work_deadline:
            info = _group_summary(group_idx, task, episodes, "deadline_before_complete_group_update")
            stop_reason = "cooperative_deadline"
        elif invalid_group or len(episodes) != args.group_size:
            info = _group_summary(group_idx, task, episodes, "infrastructure_failure_or_incomplete_group")
            stop_reason = "infrastructure_failure_or_incomplete_group"
        else:
            try:
                update = update_group(model, optimizer, episodes, device=dev,
                                      max_grad_norm=args.max_grad_norm, deadline_monotonic=work_deadline,
                                      cancelled=lambda: deadline.requested_stop,
                                      checkpoint_scoring=not args.no_scoring_checkpointing,
                                      verify_mode=not mode_verified)
            except Exception as exc:
                # Do not report an unconfirmed optimizer step or disguise an
                # engine error as no reward variance. Stop rather than sample
                # from a potentially partially failed optimizer state.
                info = _group_summary(group_idx, task, episodes, f"update_failed:{type(exc).__name__}")
                journal.append("groups.jsonl", info)
                summaries.append(info)
                stop_reason = "update_failed"
                break
            info = {**update, "group_index": group_idx, "family": task["family"]}
            if "mode_probe" in info:
                mode_verified = True
                journal.event("scoring_mode_verified", **info["mode_probe"])
            if info["updated"]:
                updates += 1
                journal.event("rl_optimizer_step", group_index=group_idx, optimizer_step=updates,
                              loss=info["loss"], grad_norm=info["grad_norm"], rewards=info["rewards"])
                # Persist the honest, actual checkpoint after each completed
                # optimizer step. Save reserve remains outside rollout work.
                try:
                    checkpoints.append(_save_adapter(model, tokenizer, journal, updates))
                except Exception as exc:
                    info["checkpoint_error"] = type(exc).__name__
                    stop_reason = "checkpoint_failed"
        journal.append("groups.jsonl", info)
        summaries.append(info)
        journal.event("group_end", group_index=group_idx, updated=info["updated"], reason=info["reason"],
                      rewards=info["rewards"], mean_reward=info["mean_reward"],
                      optimizer_steps_completed=updates, loss=info["loss"], grad_norm=info["grad_norm"])
        if stop_reason in {"cooperative_deadline", "infrastructure_failure_or_incomplete_group", "checkpoint_failed"}:
            break
        if updates >= args.max_updates:
            stop_reason = "update_budget_exhausted"
            break
    summary = {
        "groups_planned": len(selected), "groups_attempted": len(summaries),
        "complete_groups": sum(s["rollouts"] == args.group_size for s in summaries),
        "eligible_groups": sum("advantages" in s for s in summaries),
        "rollouts": len(outcomes), "rollout_statuses": dict(Counter(row["status"] for row in outcomes)),
        "rollout_passed": sum(row["passed"] is True for row in outcomes),
        "rollout_mean_reward": math.fsum(row["reward"] for row in outcomes) / len(outcomes) if outcomes else None,
        "sampled_assistant_tokens": sum(row["assistant_tokens"] for row in outcomes),
        "identical_reward_groups": sum(s["reason"] == "identical_rewards" for s in summaries),
        "optimizer_steps_completed": updates, "checkpoints": checkpoints,
        "stop_reason": stop_reason, "elapsed_seconds": round(time.monotonic()-started, 3),
        "devices": gpu_memory(torch),
    }
    journal.event("rl_end", **summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    os.environ.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
                       "HF_HUB_DISABLE_TELEMETRY": "1", "TOKENIZERS_PARALLELISM": "false"})
    deadline = Deadline(args.budget_seconds, args.deadline_utc)
    signal.signal(signal.SIGTERM, deadline.stop)
    signal.signal(signal.SIGINT, deadline.stop)
    tasks = read_jsonl(args.rl_jsonl)
    validate_train_tasks(tasks)
    journal = Journal(args.output_dir)
    metrics: dict[str, Any] = {
        "version": VERSION, "objective": GRPO_VERSION,
        "sampling_distribution": "raw softmax; temperature=1, no top-k/top-p/repetition transforms",
        "data_sha256": sha256_file(args.rl_jsonl), "data_tasks": len(tasks), "train_split_only": True,
        "model_dir": str(args.model_dir.resolve()), "input_adapter": str(args.adapter_dir.resolve()) if args.adapter_dir else None,
        "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "quality_note": "Training-rollout rewards are not held-out evaluation or evidence of a generalized agentic gain.",
        "scoring_note": "Tail logits only when model supports pruning; guarded checkpointed train-mode scoring unless explicitly disabled. Rollouts remain eval-mode. Same raw-policy objective.",
        "status": "initializing", "training": None,
    }
    journal.save_metrics(metrics)
    try:
        import torch
        if torch.cuda.device_count() < args.min_gpus:
            raise RuntimeError("insufficient explicitly selected GPUs for this pilot")
        torch.manual_seed(args.seed)
        random.seed(args.seed)
        if deadline.remaining() <= args.reserve_save_seconds:
            metrics["status"] = "deadline_before_model_load"
            return 0
        model, tokenizer = load_model(args, torch, journal)
        metrics["precision_note"] = getattr(model, "_pilot_precision_note", "unknown")
        if deadline.remaining() <= args.reserve_save_seconds:
            metrics["status"] = "deadline_after_model_load"
            return 0
        model, parameters, adapter = _attach_adapter(model, torch, args, journal)
        metrics["adapter"] = adapter
        metrics["training"] = train_groups(model, tokenizer, parameters, torch, tasks, args, deadline, journal)
        stop = metrics["training"]["stop_reason"]
        metrics["status"] = stop if stop in {"update_failed", "checkpoint_failed", "infrastructure_failure_or_incomplete_group"} else "completed"
        return 0 if metrics["status"] == "completed" else 1
    except Exception as exc:
        metrics["status"] = "error"
        metrics["error_type"] = type(exc).__name__
        journal.event("error", error_type=type(exc).__name__)
        print(f"RL pilot failed: {type(exc).__name__}", file=sys.stderr)
        return 1
    finally:
        journal.save_metrics(metrics)


if __name__ == "__main__":
    raise SystemExit(main())
