"""Clipped token-wise GRPO for local synthetic Agent rollouts.

Unlike the earlier single-step REINFORCE pilot, this objective retains old
behavior-policy token log probabilities from sampling, uses importance-ratio
clipping, and optionally repeats optimizer epochs over a frozen group. An
optional frozen reference adapter supplies sampled-token nonnegative KL
estimates; beta=0 is explicitly reference-free. No critic is trained.

One independent environment episode per sample; only actual sampled assistant
tokens contribute to the objective. No network, untrusted code execution, or
model provider/credential handling. PyTorch is imported lazily.
"""
from __future__ import annotations
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
import math
import random
from typing import Any, Callable, ContextManager, Mapping, Sequence

from .factory import check_splits
from .grpo import (SampledTurn, group_advantages, _forward_tail_logits, _score_mode,
                   _expired, verify_scoring_mode, logits_keep_keyword)

VERSION = "native-bf16-clipped-grpo-v1"
DEFAULT_PRIORITY = frozenset({"energy_compare", "area_energy", "energy_anomaly", "error_recovery",
                              "area_efficiency", "energy_invoice", "purchase_plan", "stock_transfer",
                              "meter_fallback", "warranty_cost", "maintenance_window", "ticket_triage"})


@dataclass(frozen=True)
class BehaviorTurn:
    sample: SampledTurn
    old_logprobs: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.old_logprobs) != self.sample.generated_count:
            raise ValueError("old behavior logprob count does not match sampled assistant tokens")
        if any(isinstance(x, bool) or not isinstance(x, (float, int)) or not math.isfinite(x) or x > 1e-6
               for x in self.old_logprobs):
            raise ValueError("old behavior logprobs must be finite nonpositive values")


@dataclass(frozen=True)
class BehaviorEpisode:
    result: Mapping[str, Any]
    turns: tuple[BehaviorTurn, ...]
    training_reward: float | None = None
    reward_shaping: Mapping[str, Any] | None = None

    @property
    def raw_task_reward(self) -> float:
        reward = self.result["reward"]
        if isinstance(reward, bool) or not isinstance(reward, (int, float)) or not math.isfinite(reward) or not 0 <= reward <= 1:
            raise ValueError("episode reward must be finite in [0,1]")
        return float(reward)

    @property
    def reward(self) -> float:
        """Optimization reward; raw verifier outcome is never overwritten."""
        raw = self.raw_task_reward
        reward = raw if self.training_reward is None else self.training_reward
        if isinstance(reward, bool) or not isinstance(reward, (int, float)) or not math.isfinite(reward) or not 0 <= reward <= 1:
            raise ValueError("training reward must be finite in [0,1]")
        return float(reward)

    @property
    def token_count(self) -> int:
        return sum(turn.sample.generated_count for turn in self.turns)


def sampled_token_logprobs(model: Any, sample: SampledTurn, *, device: Any) -> Any:
    """Causal logprob vector for exactly the sampled assistant token positions."""
    import torch
    import torch.nn.functional as F
    ids = torch.tensor([sample.prompt_ids + sample.generated_ids], dtype=torch.long, device=device)
    attention = torch.ones_like(ids)
    n = sample.generated_count
    # Predict first new token from last prefix position; discard the final
    # logits row (predicts an unsampled next token). Tail pruning is optional.
    logits = _forward_tail_logits(model, ids, attention, n + 1)[0, :-1, :]
    targets = ids[0, len(sample.prompt_ids):].to(logits.device)
    return -F.cross_entropy(logits.float(), targets, reduction="none")


def behavior_logprobs_from_scores(scores: Sequence[Any], generated_ids: Sequence[int]) -> tuple[float, ...]:
    """Read actual sampling-distribution logprobs from HF generate scores.

    Caller uses a fresh temperature=1, unfiltered categorical generation
    config, no forced/suppressed tokens. HF scores are the post-processor
    sampling logits at each actual decoding step, not re-tokenized text.
    Avoid stacking all vocabulary tensors (only one scalar per step survives).
    """
    import torch
    if len(scores) != len(generated_ids) or not generated_ids:
        raise ValueError("generation score sequence does not match actual sampled tokens")
    values = []
    with torch.no_grad():
        for score, token in zip(scores, generated_ids):
            if score.ndim != 2 or score.shape[0] != 1 or type(token) is not int or not 0 <= token < score.shape[1]:
                raise ValueError("unexpected single-sequence generation score shape/token")
            logit = score[0].float()
            values.append(logit[token] - torch.logsumexp(logit, dim=0))
        # All score tensors normally live on the LM head's device, but accept
        # different devices robustly without moving the vocabulary matrices.
        first = values[0].device
        result = tuple(float(x) for x in torch.stack([x.to(first) for x in values]).cpu().tolist())
    if any(not math.isfinite(x) or x > 1e-6 for x in result):
        raise ValueError("nonfinite behavior token logprob")
    return result


def clipped_token_terms(new_logprobs: Any, old_logprobs: Any, advantage: float, *,
                        epsilon: float = .2, beta: float = 0., reference_logprobs: Any = None) -> dict[str, Any]:
    """Per-token clipped GRPO loss and diagnostics; autograd on new only.

    `min(r*A,clip(r)*A)` works for BOTH advantage signs. Reference penalty
    uses the nonnegative sampled-token k3 estimator exp(ref-new)-(ref-new)-1
    as in common GRPO implementations. With rollout reuse it is an estimate
    evaluated on old samples, not an exact full-vocabulary distribution KL.
    """
    import torch
    if not math.isfinite(epsilon) or not 0 < epsilon < 1:
        raise ValueError("epsilon must be finite in (0,1)")
    if not math.isfinite(beta) or beta < 0 or not math.isfinite(advantage):
        raise ValueError("beta must be nonnegative and advantage finite")
    if new_logprobs.ndim != 1 or old_logprobs.shape != new_logprobs.shape or not new_logprobs.numel():
        raise ValueError("new/old logprobs must be matching nonempty vectors")
    old = old_logprobs.detach().to(new_logprobs.device, dtype=torch.float32)
    new = new_logprobs.float()
    logratio = new - old
    ratio = torch.exp(logratio)
    clipped_ratio = torch.clamp(ratio, 1. - epsilon, 1. + epsilon)
    policy = -torch.minimum(ratio * advantage, clipped_ratio * advantage)
    outside = (ratio < 1. - epsilon) | (ratio > 1. + epsilon)
    clipped = ((ratio > 1. + epsilon) & (advantage > 0.)) | ((ratio < 1. - epsilon) & (advantage < 0.))
    approximate_old_kl = torch.expm1(logratio) - logratio
    reference_kl = torch.zeros_like(new)
    if beta > 0.:
        if reference_logprobs is None or reference_logprobs.shape != new_logprobs.shape:
            raise ValueError("positive beta requires matching frozen reference token logprobs")
        reference = reference_logprobs.detach().to(new.device, dtype=torch.float32)
        delta = reference - new
        reference_kl = torch.expm1(delta) - delta
    loss = policy + beta * reference_kl
    return {"loss": loss, "policy": policy, "ratio": ratio, "logratio": logratio,
            "ratio_outside": outside, "objective_clipped": clipped,
            "approx_old_kl": approximate_old_kl, "reference_kl": reference_kl}


def validate_train_pool(tasks: Sequence[dict]) -> None:
    if not tasks:
        raise ValueError("nonempty synthetic training task pool required")
    for task in tasks:
        if task.get("split") != "train" or task.get("provenance", {}).get("synthetic") is not True:
            raise ValueError("GRPO scheduler accepts only synthetic train tasks")
        if any(key not in task for key in ("id", "family", "group_id", "prompt", "tools", "initial_state", "expected")):
            raise ValueError("private training task schema incomplete")
        if not isinstance(task["family"], str) or not task["family"]:
            raise ValueError("invalid task family")
    check_splits(tasks)


class DifficultyScheduler:
    """Deterministic weighted family queue, adapts only on actual train rollouts.

    Harder structural families/explicit priorities get higher initial weight;
    observed nonzero reward-spread rate modifies subsequent family weights
    with bounded smoothing. Each task is consumed once, no oracle answer or
    held-out score informs selection. This is curriculum scheduling, not a
    change to the reward or an assertion of optimal dataset distribution.
    """
    def __init__(self, tasks: Sequence[dict], *, seed: int = 42,
                 priority_families: Sequence[str] = tuple(sorted(DEFAULT_PRIORITY)),
                 priority_weight: float = 2., adaptive: bool = True):
        validate_train_pool(tasks)
        if type(seed) is not int or not math.isfinite(priority_weight) or not 1 <= priority_weight <= 10:
            raise ValueError("invalid curriculum seed or priority weight")
        pools = defaultdict(list)
        for task in tasks:
            pools[task["family"]].append(task)
        self.rng = random.Random(seed)
        self.families = sorted(pools)
        self.rng.shuffle(self.families)
        self.queues = {}
        self.base_weights = {}
        self.credits = defaultdict(float)
        self.groups = Counter()
        self.nonzero = Counter()
        self.adaptive = adaptive
        priority = set(priority_families)
        for family in self.families:
            pool = sorted(pools[family],key=lambda task:task["id"])
            self.rng.shuffle(pool)
            self.queues[family] = deque(pool)
            depth = sum(len(task.get("required_calls",task.get("reference_steps",[]))) for task in pool) / len(pool)
            # Static task structure, never answer values or held-out outcomes.
            weight = 1. + min(2., depth / 3.)
            if family in priority:
                weight *= priority_weight
            self.base_weights[family] = weight

    def _weight(self, family: str) -> float:
        if not self.adaptive:
            return self.base_weights[family]
        # Beta(1,1) smoothing; factor in [0.75,2.25]. Preserve exploration.
        spread = (1 + self.nonzero[family]) / (2 + self.groups[family])
        return self.base_weights[family] * (.75 + 1.5 * spread)

    def next(self) -> tuple[dict, dict] | None:
        active = [family for family in self.families if self.queues[family]]
        if not active:
            return None
        weights = {family:self._weight(family) for family in active}
        for family in active:
            self.credits[family] += weights[family]
        chosen = max(active,key=lambda family:self.credits[family])
        self.credits[chosen] -= sum(weights.values())
        task = self.queues[chosen].popleft()
        return task, {"selected_family":chosen,"weight":round(weights[chosen],4),
                      "family_groups_before":self.groups[chosen],"family_nonzero_before":self.nonzero[chosen]}

    def observe(self, family: str, rewards: Sequence[float]) -> None:
        if family not in self.queues:
            raise ValueError("unknown training family")
        advantages = group_advantages(rewards)
        self.groups[family] += 1
        if any(advantages): self.nonzero[family] += 1

    def summary(self) -> dict:
        return {family:{"initial_weight":round(self.base_weights[family],4),"complete_groups":self.groups[family],
                       "nonzero_spread_groups":self.nonzero[family],"remaining":len(self.queues[family])}
                for family in self.families}


def _reference_scores(model: Any, episodes: Sequence[BehaviorEpisode], *, device: Any,
                      reference_context: Callable[[],ContextManager[Any]], deadline: float | None,
                      cancelled: Callable[[],bool] | None) -> list[list[tuple[float,...]]] | None:
    import torch
    result = []
    with reference_context(), torch.no_grad():
        model.eval()
        for episode in episodes:
            turns = []
            for turn in episode.turns:
                if _expired(deadline,cancelled): return None
                vector = sampled_token_logprobs(model,turn.sample,device=device)
                values = tuple(float(x) for x in vector.detach().cpu().tolist())
                if len(values) != turn.sample.generated_count or any(not math.isfinite(x) for x in values):
                    raise ValueError("invalid frozen reference logprobs")
                turns.append(values)
                del vector
            result.append(turns)
    return result


def update_group(model: Any, optimizer: Any, episodes: Sequence[BehaviorEpisode], *, device: Any,
                 epochs: int = 2, epsilon: float = .2, beta: float = 0., max_grad_norm: float = 1.,
                 checkpoint_scoring: bool = True, verify_mode: bool = True,
                 old_mean_tolerance: float = .05, old_max_tolerance: float = .35,
                 reference_context: Callable[[],ContextManager[Any]] | None = None,
                 deadline_monotonic: float | None = None, cancelled: Callable[[],bool] | None = None,
                 after_update: Callable[[dict],None] | None = None) -> dict[str,Any]:
    """Optimize one complete frozen behavior group with up to `epochs` steps.

    Caller must not change weights during group sampling. Old probabilities
    come from the generated tokens' actual behavior scores. First-epoch
    recomputation must agree closely with those scores before any update.
    Reuse the SAME old/reference vectors and group advantages across epochs;
    do not recompute old after a step (that silently disables ratio clipping).
    Each episode contributes equally, using all its generated token counts.
    """
    if type(epochs) is not int or not 1 <= epochs <= 8:
        raise ValueError("optimization epochs must be 1..8")
    if not 0 < epsilon < 1 or not math.isfinite(beta) or beta < 0 or not math.isfinite(max_grad_norm) or max_grad_norm <= 0:
        raise ValueError("invalid GRPO objective settings")
    if not 0 < old_mean_tolerance <= old_max_tolerance or not math.isfinite(old_max_tolerance):
        raise ValueError("invalid old/new numerical consistency tolerances")
    if beta > 0 and reference_context is None:
        raise ValueError("positive beta requires frozen reference context")
    task_ids = {episode.result.get("task_id") for episode in episodes}
    if len(episodes) < 2 or len(task_ids) != 1 or None in task_ids:
        raise ValueError("complete group from the same task required")
    rewards = [episode.reward for episode in episodes]
    advantages = group_advantages(rewards)
    counts = [episode.token_count for episode in episodes]
    info = {"task_id":episodes[0].result.get("task_id"),"rollouts":len(episodes),"rewards":rewards,
            "advantages":advantages,"assistant_tokens":counts,"mean_reward":math.fsum(rewards)/len(rewards),
            "epochs_requested":epochs,"epochs":[],"optimizer_steps":0,"reason":None,
            "epsilon":epsilon,"beta":beta,"scoring_checkpointing":checkpoint_scoring}
    if not any(advantages):
        info["reason"] = "identical_rewards"
        return info
    if any(count == 0 for count in counts):
        info["reason"] = "rollout_without_sampled_tokens"
        return info
    if _expired(deadline_monotonic,cancelled):
        info["reason"] = "deadline_before_update"
        return info
    import torch
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable: raise ValueError("no trainable policy adapter parameters")
    model.eval()
    optimizer.zero_grad(set_to_none=True)
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    info["tail_logits_keyword"] = logits_keep_keyword(model)
    if checkpoint_scoring and verify_mode:
        info["mode_probe"] = verify_scoring_mode(model,episodes[0].turns[0].sample,device=device)
    refs = None
    if beta > 0:
        refs = _reference_scores(model,episodes,device=device,reference_context=reference_context,
                                 deadline=deadline_monotonic,cancelled=cancelled)
        if refs is None:
            info["reason"] = "deadline_during_reference_scoring"
            return info
        if {id(p) for p in model.parameters() if p.requires_grad} != {id(p) for p in trainable}:
            raise ValueError("reference adapter context failed to restore policy trainable parameters")
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    optimizer_in_progress=False
    try:
        for epoch in range(1,epochs+1):
            if _expired(deadline_monotonic,cancelled):
                info["reason"] = "deadline_before_epoch"
                break
            optimizer.zero_grad(set_to_none=True)
            total_tokens = 0
            sums = defaultdict(float)
            max_delta = 0.
            failure = None
            with _score_mode(model, checkpoint_scoring):
                for i,(episode,adv,count) in enumerate(zip(episodes,advantages,counts)):
                    # Evaluate every sampled token for diagnostics/first-epoch
                    # alignment, including zero-adv episodes. Zero terms simply
                    # need not backpropagate if beta=0.
                    weight = 1. / (len(episodes)*count)
                    for j,turn in enumerate(episode.turns):
                        if _expired(deadline_monotonic,cancelled):
                            failure = "deadline_during_scoring";break
                        new = sampled_token_logprobs(model,turn.sample,device=device)
                        old = torch.tensor(turn.old_logprobs,dtype=torch.float32,device=new.device)
                        ref = torch.tensor(refs[i][j],dtype=torch.float32,device=new.device) if refs is not None else None
                        terms = clipped_token_terms(new,old,adv,epsilon=epsilon,beta=beta,reference_logprobs=ref)
                        loss = terms["loss"].sum()*weight
                        n = turn.sample.generated_count
                        if not all(bool(torch.isfinite(terms[key]).all()) for key in ("loss","ratio","logratio","approx_old_kl","reference_kl")):
                            failure = "nonfinite_objective"; break
                        # Aggregate in one small tensor/CPU read; avoid retaining
                        # vocabulary logits or graph beyond this backward.
                        stats = torch.stack([loss.detach(), terms["policy"].detach().sum()*weight,
                            terms["ratio"].detach().sum(), terms["ratio_outside"].float().sum(),
                            terms["objective_clipped"].float().sum(), terms["approx_old_kl"].detach().sum(),
                            terms["reference_kl"].detach().sum(), terms["logratio"].detach().abs().sum(),
                            terms["logratio"].detach().abs().max()]).cpu().tolist()
                        if any(not math.isfinite(value) for value in stats):
                            failure = "nonfinite_objective";break
                        for key,value in zip(("loss","policy_loss","ratio","ratio_outside","objective_clipped","approx_old_kl","reference_kl","abs_delta"),stats[:-1]):
                            sums[key] += float(value)
                        max_delta = max(max_delta,float(stats[-1]));total_tokens += n
                        if epoch == 1 and max_delta > old_max_tolerance:
                            failure = "behavior_logprob_max_mismatch";break
                        if adv != 0. or beta > 0.: loss.backward()
                        del new,old,ref,terms,loss,stats
                    if failure: break
                    if torch.cuda.is_available(): torch.cuda.empty_cache()
            row = {"epoch":epoch,"scored_assistant_tokens":total_tokens,"updated":False,"reason":failure,
                   "loss":sums["loss"],"policy_loss":sums["policy_loss"],"max_abs_logratio":max_delta,
                   "mean_abs_logratio":sums["abs_delta"]/total_tokens if total_tokens else None,
                   "ratio_mean":sums["ratio"]/total_tokens if total_tokens else None,
                   "clip_fraction":sums["ratio_outside"]/total_tokens if total_tokens else None,
                   "objective_clip_fraction":sums["objective_clipped"]/total_tokens if total_tokens else None,
                   "approx_old_kl":sums["approx_old_kl"]/total_tokens if total_tokens else None,
                   "sampled_reference_kl":sums["reference_kl"]/total_tokens if total_tokens and beta>0 else None,
                   "grad_norm":None}
            if not failure and total_tokens != sum(counts): failure="incomplete_scoring"
            if not failure and epoch == 1 and row["mean_abs_logratio"] > old_mean_tolerance: failure="behavior_logprob_mean_mismatch"
            if not failure and _expired(deadline_monotonic,cancelled): failure="deadline_before_optimizer_step"
            if not failure:
                norm = torch.nn.utils.clip_grad_norm_(trainable,max_grad_norm,foreach=False)
                norm_value = float(norm.detach().cpu())
                row["grad_norm"] = norm_value if math.isfinite(norm_value) else None
                if not math.isfinite(norm_value): failure="nonfinite_gradient"
                elif row["grad_norm"] == 0.: failure="zero_gradient"
                elif _expired(deadline_monotonic,cancelled): failure="deadline_before_optimizer_step"
            if failure:
                row["reason"] = failure
                info["epochs"].append(row)
                info["reason"] = failure
                optimizer.zero_grad(set_to_none=True)
                break
            optimizer_in_progress=True
            optimizer.step()
            optimizer_in_progress=False
            optimizer.zero_grad(set_to_none=True)
            row["updated"] = True
            info["epochs"].append(row)
            info["optimizer_steps"] += 1
            if after_update is not None: after_update(row)
        return info
    except torch.cuda.OutOfMemoryError:
        # Scoring/backward OOM before optimizer.step leaves prior confirmed
        # policy weights intact (partial gradients are discarded). An OOM
        # *inside* the optimizer may have partially modified weights/state;
        # report uncertainty and never publish those weights as a checkpoint.
        info["reason"]="optimizer_step_oom_unconfirmed" if optimizer_in_progress else "scoring_oom_before_step"
        return info
    finally:
        optimizer.zero_grad(set_to_none=True)
        model.eval()
        if torch.cuda.is_available(): torch.cuda.empty_cache()
