"""Minimal grouped on-policy policy-gradient primitives for synthetic tasks.

This is a transparent GRPO-*style* pilot, not a drop-in implementation of the
full clipped GRPO/PPO objective from published frameworks. A complete group is
sampled from one unchanged policy; its rewards are standardized within that
group. A single policy-gradient update then uses only the exact sampled
assistant token log-probabilities, normalized by episode token count. There
is no learned critic, PPO ratio, repeated optimization epoch, or reference KL.

PyTorch is imported lazily so offline data generation/audit remains dependency
free. No model/provider network access is implemented here.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import inspect
import math
import time
from typing import Any, Callable, Mapping, Sequence

GRPO_VERSION = "grouped-on-policy-reinforce-v2-checkpointed"


@dataclass(frozen=True)
class SampledTurn:
    """Exact token IDs used by the sampling distribution at one assistant turn."""
    prompt_ids: tuple[int, ...]
    generated_ids: tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.prompt_ids or not self.generated_ids:
            raise ValueError("both token prefix and sampled assistant tokens must be nonempty")
        if any(type(x) is not int or x < 0 for x in self.prompt_ids + self.generated_ids):
            raise ValueError("token IDs must be nonnegative integers")

    @property
    def generated_count(self) -> int:
        return len(self.generated_ids)


@dataclass(frozen=True)
class Episode:
    """A model-runner result plus its sampled assistant token sequences."""
    result: Mapping[str, Any]
    sampled_turns: tuple[SampledTurn, ...]

    @property
    def reward(self) -> float:
        raw = self.result["reward"]
        if isinstance(raw, bool) or not isinstance(raw, (float, int)) or not math.isfinite(raw) or not 0 <= raw <= 1:
            raise ValueError("episode rewards must be finite numbers in [0, 1]")
        return float(raw)

    @property
    def assistant_tokens(self) -> int:
        return sum(turn.generated_count for turn in self.sampled_turns)


def group_advantages(rewards: Sequence[float], *, tolerance: float = 1e-8) -> list[float]:
    """Population-standardized, group-centered advantages (zero if no spread)."""
    if len(rewards) < 2:
        raise ValueError("group must contain at least two independently sampled rollouts")
    if not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be finite and positive")
    for reward in rewards:
        if isinstance(reward, bool) or not isinstance(reward, (float, int)) or not math.isfinite(reward) or not 0 <= reward <= 1:
            raise ValueError("group rewards must be finite numbers in [0, 1]")
    center = math.fsum(rewards) / len(rewards)
    variance = math.fsum((reward - center) ** 2 for reward in rewards) / len(rewards)
    std = math.sqrt(variance)
    if std <= tolerance:
        return [0.0] * len(rewards)
    return [(reward - center) / std for reward in rewards]


def assistant_prediction_slice(prompt_length: int, generated_length: int) -> slice:
    """Causal-logit positions that predict sampled assistant tokens, not prefix.

    For input ``[p0, p1, g0, g1]``, logits at positions 1 and 2 predict g0
    and g1. The user/tool/history prefix contributes context, never objective
    target tokens. The generated EOS (if sampled) remains a valid action.
    """
    if type(prompt_length) is not int or type(generated_length) is not int or prompt_length <= 0 or generated_length <= 0:
        raise ValueError("token lengths must be positive integers")
    return slice(prompt_length - 1, prompt_length + generated_length - 1)


def logits_keep_keyword(model: Any) -> str | None:
    """Detect an explicitly supported causal LM tail-logit argument.

    PEFT forwarding can expose only **kwargs, so also inspect the underlying
    model's forward signature. Do not guess support from arbitrary kwargs or
    swallow a model's internal TypeError.
    """
    candidates = [model]
    base = getattr(model, "get_base_model", None)
    if callable(base):
        underlying = base()
        if underlying is not model:
            candidates.append(underlying)
    for candidate in candidates:
        try:
            names = inspect.signature(candidate.forward).parameters
        except (TypeError, ValueError, AttributeError):
            continue
        for key in ("logits_to_keep", "num_logits_to_keep"):
            if key in names:
                return key
    return None


def _forward_tail_logits(model: Any, ids: Any, mask: Any, keep: int) -> Any:
    keyword = logits_keep_keyword(model)
    kwargs = {keyword: keep} if keyword is not None else {}
    out = model(input_ids=ids, attention_mask=mask, use_cache=False, **kwargs)
    logits = out.logits
    if logits.ndim != 3 or logits.shape[0] != 1:
        raise ValueError("model did not return single-sequence causal logits")
    if logits.shape[1] not in (ids.shape[1], keep):
        raise ValueError("unexpected causal logits length (neither full sequence nor requested tail)")
    # Some wrappers accept but ignore a pruning argument. Shape-check and
    # fall back safely to the exact full-forward tail rather than misindexing.
    return logits[:, -keep:, :]


def sampled_logprob_sum(model: Any, turn: SampledTurn, *, device: Any) -> Any:
    """Differentiable sum of raw-policy log P(generated_token | exact prefix).

    Intended behavior distribution: temperature 1, no top-k/top-p filtering,
    no repetition penalty, forced tokens or similar generation transforms.
    The runner must hold weights fixed between sampling and this score.
    Scores from a truncated/temperature-modified distribution must not use
    this implementation without corresponding renormalization.
    """
    import torch
    import torch.nn.functional as F

    full_ids = turn.prompt_ids + turn.generated_ids
    ids = torch.tensor([full_ids], dtype=torch.long, device=device)
    mask = torch.ones_like(ids)
    n_prompt, n_generated = len(turn.prompt_ids), len(turn.generated_ids)
    # Need the predecessor of the first generated token, and predictors of
    # all following generated tokens. Last sequence position predicts an
    # unobserved token, so retain n_generated+1 tail logits and discard last.
    selected = _forward_tail_logits(model, ids, mask, n_generated + 1)[0, :-1, :]
    targets = ids[0, n_prompt:].to(selected.device)
    # CE on exactly sampled targets, computed in fp32 for numerical stability.
    return -F.cross_entropy(selected.float(), targets, reduction="sum")


def guard_zero_stochastic_training(model: Any) -> None:
    """Reject known stochastic/train-state-changing modules/configs.

    Qwen's non-reentrant activation checkpointing executes only in training
    mode. Switching to train for score recomputation is allowed only when
    train/eval represent the same (dropout-free) policy; an empirical probe
    below additionally checks this on the current model.
    """
    import torch

    def check_value(label: str, value: Any) -> None:
        if isinstance(value, (int, float)) and not isinstance(value, bool) and float(value) != 0.0:
            raise ValueError(f"checkpointed scoring requires zero stochastic probability: {label}")

    for name, module in model.named_modules():
        if isinstance(module, torch.nn.modules.dropout._DropoutNd):
            check_value(f"{name}.p", module.p)
        if isinstance(module, (torch.nn.modules.batchnorm._BatchNorm, torch.nn.RReLU)):
            raise ValueError(f"checkpointed scoring disallows train/eval stochastic/stateful module: {name}")
        for attribute, value in vars(module).items():
            normalized = attribute.lower()
            if "dropout" in normalized or normalized in {"drop_path_rate", "drop_prob", "stochastic_depth_prob"}:
                check_value(f"{name}.{attribute}", value)

    def check_config(prefix: str, value: Any) -> None:
        if isinstance(value, Mapping):
            for key, item in value.items():
                if "dropout" in str(key).lower() or str(key).lower() in {"drop_path_rate", "drop_prob", "stochastic_depth_prob"}:
                    check_value(f"{prefix}.{key}", item)
                check_config(f"{prefix}.{key}", item)
        elif isinstance(value, (list, tuple)):
            for index, item in enumerate(value):
                check_config(f"{prefix}[{index}]", item)

    cfg = getattr(model, "config", None)
    if cfg is not None and callable(getattr(cfg, "to_dict", None)):
        check_config("config", cfg.to_dict())
    for name, config in (getattr(model, "peft_config", {}) or {}).items():
        check_value(f"peft_config.{name}.lora_dropout", getattr(config, "lora_dropout", 0.0))


@contextmanager
def _score_mode(model: Any, checkpoint_scoring: bool):
    """Train mode only inside checkpointed score/backward; restore eval."""
    if not checkpoint_scoring:
        model.eval()
        yield
        return
    if not callable(getattr(model, "gradient_checkpointing_enable", None)) or not callable(getattr(model, "gradient_checkpointing_disable", None)):
        raise ValueError("model has no activation-checkpointing interface")
    guard_zero_stochastic_training(model)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    try:
        if callable(getattr(model, "enable_input_require_grads", None)):
            model.enable_input_require_grads()
        model.train()
        yield
    finally:
        model.eval()
        model.gradient_checkpointing_disable()
        if callable(getattr(model, "disable_input_require_grads", None)):
            model.disable_input_require_grads()


def verify_scoring_mode(model: Any, turn: SampledTurn, *, device: Any,
                        logprob_tolerance: float = 0.05) -> dict[str, Any]:
    """Check raw-policy distribution matches across eval/train to BF16 tolerance.

    On a short actual sampled prefix (no evaluator truth), compare last-token
    log-softmax vectors between eval and checkpointed train, and repeated
    train calls. Zero configured dropout is necessary; a probe mismatch is
    fatal, never silently accepted. The probe does not modify parameters.
    """
    import torch
    import torch.nn.functional as F

    # Limit the probe to 48 real context tokens and one vocab-size vector.
    ids = torch.tensor([turn.prompt_ids[:48]], dtype=torch.long, device=device)
    mask = torch.ones_like(ids)

    def distribution() -> Any:
        with torch.no_grad():
            last = _forward_tail_logits(model, ids, mask, 1)[0, -1, :]
            return F.log_softmax(last.float(), dim=-1).detach().cpu()

    model.eval()
    before = distribution()
    with _score_mode(model, True):
        train_a = distribution()
        train_b = distribution()
    if not all(bool(torch.isfinite(value).all()) for value in (before, train_a, train_b)):
        raise ValueError("nonfinite raw-policy log probabilities in score-mode probe")
    delta = float((before - train_a).abs().max())
    repeat_delta = float((train_a - train_b).abs().max())
    if delta > logprob_tolerance or repeat_delta > 1e-5:
        raise ValueError(f"checkpointed train/eval policy mismatch: max logprob delta={delta:.6g}, repeat={repeat_delta:.6g}")
    return {"max_eval_train_logprob_delta": delta, "max_train_repeat_logprob_delta": repeat_delta,
            "eval_train_tolerance": logprob_tolerance, "probe_prefix_tokens": int(ids.shape[1]),
            "tail_logits_keyword": logits_keep_keyword(model), "zero_stochastic_config": True}


def _expired(deadline_monotonic: float | None, cancelled: Callable[[], bool] | None = None) -> bool:
    return ((deadline_monotonic is not None and time.monotonic() >= deadline_monotonic)
            or (cancelled is not None and cancelled()))


def update_group(model: Any, optimizer: Any, episodes: Sequence[Episode], *, device: Any,
                 max_grad_norm: float = 1.0, deadline_monotonic: float | None = None,
                 cancelled: Callable[[], bool] | None = None,
                 checkpoint_scoring: bool = False, verify_mode: bool = True) -> dict[str, Any]:
    """Perform at most one update from a complete same-task on-policy group.

    The caller must finish sampling all episodes before calling this function,
    and not change model params or use a different dropout policy in between.
    Episode token counts normalize each episode equally, instead of allowing
    longer responses to dominate. Each turn is scored/backpropagated separately
    to bound graph memory. An incomplete/expired/nonfinite group never changes
    optimizer/model state via ``optimizer.step``. The caller must enforce an
    independent external hard timeout for blocking GPU work.
    """
    if len(episodes) < 2:
        raise ValueError("expected a complete group with at least two rollouts")
    if not math.isfinite(max_grad_norm) or max_grad_norm <= 0:
        raise ValueError("max_grad_norm must be finite and positive")
    task_ids = {ep.result.get("task_id") for ep in episodes}
    if len(task_ids) != 1 or None in task_ids:
        raise ValueError("all group rollouts must belong to the same task")
    rewards = [ep.reward for ep in episodes]
    advantages = group_advantages(rewards)
    tokens = [ep.assistant_tokens for ep in episodes]
    info: dict[str, Any] = {"task_id": next(iter(task_ids)), "rollouts": len(episodes),
                            "rewards": rewards, "advantages": advantages,
                            "assistant_tokens": tokens, "updated": False,
                            "mean_reward": math.fsum(rewards) / len(rewards),
                            "loss": None, "grad_norm": None, "reason": None}
    # No moving reward floor or fabricated progress: no spread means no group
    # policy-gradient signal. Do not call zero_grad or optimizer.step.
    if not any(advantages):
        info["reason"] = "identical_rewards"
        return info
    # A callback that never sampled a token is not a valid policy action.
    # Discard the entire group instead of treating an infrastructure failure
    # as a negative model sample. Parser failures *after* generation are
    # valid sampled actions and retain their exact token IDs.
    if any(n == 0 for n in tokens):
        info["reason"] = "rollout_without_sampled_tokens"
        return info
    if _expired(deadline_monotonic, cancelled):
        info["reason"] = "deadline_before_update"
        return info
    import torch

    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable:
        raise ValueError("no trainable parameters; load or attach a training adapter")
    # The score-mode guard/probe ensures activation checkpointing does not
    # silently change the sampled policy. No-cache recomputation remains the
    # same assistant-token-only objective.
    model.eval()
    optimizer.zero_grad(set_to_none=True)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    info["scoring_checkpointing"] = checkpoint_scoring
    info["tail_logits_keyword"] = logits_keep_keyword(model)
    if checkpoint_scoring and verify_mode:
        info["mode_probe"] = verify_scoring_mode(model, episodes[0].sampled_turns[0], device=device)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    full_loss = 0.0
    try:
        with _score_mode(model, checkpoint_scoring):
            for episode, advantage, token_count in zip(episodes, advantages, tokens):
                if not advantage:
                    continue
                weight = -advantage / (len(episodes) * token_count)
                for turn in episode.sampled_turns:
                    if _expired(deadline_monotonic, cancelled):
                        info["reason"] = "deadline_during_scoring"
                        return info
                    logprob_sum = sampled_logprob_sum(model, turn, device=device)
                    loss = weight * logprob_sum
                    scalar = float(loss.detach().float().cpu())
                    if not math.isfinite(scalar):
                        info["reason"] = "nonfinite_loss"
                        return info
                    full_loss += scalar
                    loss.backward()
                    # Release each turn's graph before computing the next.
                    del loss, logprob_sum
                # Keep accumulated parameter gradients (same group objective),
                # but return freed activation/logit blocks to the allocator.
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        info["loss"] = full_loss
        if _expired(deadline_monotonic, cancelled):
            info["reason"] = "deadline_before_optimizer_step"
            return info
        norm = torch.nn.utils.clip_grad_norm_(trainable, max_grad_norm, foreach=False)
        norm_value = float(norm.detach().float().cpu())
        if not math.isfinite(norm_value):
            info["reason"] = "nonfinite_gradient"
            return info
        info["grad_norm"] = norm_value
        if norm_value == 0.0:
            info["reason"] = "zero_gradient"
            return info
        if _expired(deadline_monotonic, cancelled):
            info["reason"] = "deadline_before_optimizer_step"
            return info
        optimizer.step()
        info["updated"] = True
        return info
    finally:
        # No stale partial gradients may survive a skipped/expired update.
        optimizer.zero_grad(set_to_none=True)
        model.eval()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
