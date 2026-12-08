"""CPU-safe unit tests for the experimental grouped on-policy RL pilot.

PyTorch-dependent numerical tests run on CPU when torch is installed. The
standard-library-only dataset environment skips them explicitly; no GPU or
actual model checkpoint download is involved in tests.
"""
from copy import deepcopy
import importlib.util
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from agentic_factory.environment import generate_tasks
from agentic_factory.grpo import (
    Episode,
    SampledTurn,
    assistant_prediction_slice,
    group_advantages,
    logits_keep_keyword,
    sampled_logprob_sum,
    update_group,
    verify_scoring_mode,
    guard_zero_stochastic_training,
)
from scripts.qwen_grpo_pilot import _episode_from_responder, _infrastructure_failure, validate_train_tasks


class GroupMathTests(unittest.TestCase):
    def test_centered_population_standardization(self):
        rewards = [0.0, 0.2, 0.7, 1.0]
        a = group_advantages(rewards)
        self.assertAlmostEqual(sum(a), 0.0)
        self.assertAlmostEqual(sum(x*x for x in a)/len(a), 1.0)
        self.assertEqual(a, sorted(a))
        self.assertLess(a[0], 0)
        self.assertGreater(a[-1], 0)

    def test_two_rollout_direction(self):
        self.assertEqual(group_advantages([0.25, 0.75]), [-1.0, 1.0])

    def test_identical_or_numerically_negligible_reward_spread(self):
        self.assertEqual(group_advantages([0.0]*4), [0.0]*4)
        self.assertEqual(group_advantages([1.0]*4), [0.0]*4)
        self.assertEqual(group_advantages([0.5, 0.5+1e-10]), [0.0, 0.0])

    def test_invalid_rewards_rejected(self):
        for rewards in ([0.2], [0.5, float("nan")], [0.5, float("inf")], [0.5, 2], [0.5, -0.1], [True, 0.2]):
            with self.subTest(rewards=rewards):
                with self.assertRaises(ValueError):
                    group_advantages(rewards)

    def test_assistant_causal_indices_exclude_prompt_targets(self):
        prompt = [10, 11, 12, 13]
        generated = [21, 22, 23]
        combined = prompt+generated
        index = assistant_prediction_slice(len(prompt), len(generated))
        self.assertEqual(list(range(len(combined)))[index], [3,4,5])
        self.assertEqual([combined[i+1] for i in range(len(combined))[index]], generated)
        self.assertEqual(assistant_prediction_slice(1, 1), slice(0, 1))
        with self.assertRaises(ValueError):
            assistant_prediction_slice(0, 5)

    def test_tail_logits_keyword_detects_base_not_generic_kwargs(self):
        class Generic:
            def forward(self, **kwargs): pass
        class Explicit:
            def forward(self, input_ids, logits_to_keep=0): pass
        class Legacy:
            def forward(self, input_ids, num_logits_to_keep=0): pass
        class Wrapper(Generic):
            def get_base_model(self): return Explicit()
        self.assertIsNone(logits_keep_keyword(Generic()))
        self.assertEqual(logits_keep_keyword(Explicit()), "logits_to_keep")
        self.assertEqual(logits_keep_keyword(Legacy()), "num_logits_to_keep")
        self.assertEqual(logits_keep_keyword(Wrapper()), "logits_to_keep")

    def test_episode_exact_token_count(self):
        episode = Episode({"task_id":"test", "reward":0.25}, (
            SampledTurn((1,2,3,4),(5,6)),
            SampledTurn((1,2,3,4,5,6,7,8),(11,12,13)),
        ))
        self.assertEqual(episode.assistant_tokens, 5)
        self.assertEqual(episode.reward, 0.25)
        for prefix, generated in (((),(3,)),((1,),()),((True,), (2,)),((1,),(-4,))):
            with self.subTest(prefix=prefix, generated=generated):
                with self.assertRaises(ValueError):
                    SampledTurn(prefix, generated)

    def test_zero_reward_spread_skips_without_torch_or_optimizer(self):
        # Sentinel objects have no model/optimizer methods; a no-signal group
        # must not touch them even when PyTorch isn't installed.
        episodes = [Episode({"task_id":"a","reward":0.5}, (SampledTurn((1,),(2,)),)) for _ in range(4)]
        result = update_group(object(), object(), episodes, device="cpu")
        self.assertFalse(result["updated"])
        self.assertEqual(result["reason"], "identical_rewards")
        self.assertEqual(result["advantages"], [0.0]*4)

    def test_zero_actions_or_cancelled_group_skips_without_optimizer(self):
        ep = Episode({"task_id":"a","reward":1.0}, (SampledTurn((1,), (2,)),))
        empty = Episode({"task_id":"a","reward":0.0}, ())
        result = update_group(object(), object(), [ep, empty], device="cpu")
        self.assertEqual(result["reason"], "rollout_without_sampled_tokens")
        self.assertFalse(result["updated"])
        low = Episode({"task_id":"a","reward":0.0}, (SampledTurn((1,), (3,)),))
        result = update_group(object(), object(), [ep, low], device="cpu", cancelled=lambda: True)
        self.assertEqual(result["reason"], "deadline_before_update")
        self.assertFalse(result["updated"])

    def test_mixed_task_group_rejected(self):
        e1 = Episode({"task_id":"a","reward":1.0}, (SampledTurn((1,), (2,)),))
        e2 = Episode({"task_id":"b","reward":0.0}, (SampledTurn((1,), (3,)),))
        with self.assertRaisesRegex(ValueError, "same task"):
            update_group(object(), object(), [e1,e2], device="cpu")


class PilotBoundaryTests(unittest.TestCase):
    def test_train_tasks_only_no_duplicate_ids(self):
        train = generate_tasks(12, 41, "train")
        validate_train_tasks(train)
        for split in ("dev", "test"):
            with self.subTest(split=split):
                with self.assertRaisesRegex(ValueError, "train-split"):
                    validate_train_tasks(generate_tasks(1,41,split))
        with self.assertRaises(ValueError):
            validate_train_tasks([train[0], deepcopy(train[0])])
        bad = deepcopy(train[0])
        bad["provenance"]["synthetic"] = False
        with self.assertRaises(ValueError):
            validate_train_tasks([bad])

    def test_token_capture_count_must_match_actual_generation(self):
        fake = SimpleNamespace(token_turns=[{"input_ids":[1,2], "generated_ids":[3,4]},
                                            {"input_ids":[1,2,3,4,5], "generated_ids":[6]}], generated_tokens=3)
        result = {"task_id":"a", "reward":0.25}
        episode = _episode_from_responder(result, fake)
        self.assertEqual(episode.assistant_tokens, 3)
        self.assertEqual(episode.sampled_turns[1].prompt_ids, (1,2,3,4,5))
        fake.generated_tokens = 4
        with self.assertRaisesRegex(RuntimeError, "differs"):
            _episode_from_responder(result, fake)

    def test_policy_format_error_distinct_from_infrastructure(self):
        outcome = {"task_id":"a","reward":0.0,"errors":["responder failed: TrajectoryError"]}
        episode = Episode(outcome, (SampledTurn((1,),(2,)),))
        self.assertFalse(_infrastructure_failure(outcome,episode))
        for error in ("responder failed: RuntimeError", "synthetic tool execution failed: ValueError", "replay verifier failed: ValueError"):
            self.assertTrue(_infrastructure_failure({"errors":[error]},episode))
        self.assertTrue(_infrastructure_failure(outcome,Episode(outcome,())))


@unittest.skipUnless(importlib.util.find_spec("torch") is not None, "PyTorch not installed in offline data environment")
class TorchNumericsTests(unittest.TestCase):
    @staticmethod
    def _policy(vocab=6, tail=False, ignore_tail=False, mode_delta=0.):
        import torch
        class TinyTokenPolicy(torch.nn.Module):
            """Each input token selects a trainable causal next-token logit row."""
            def __init__(self):
                super().__init__()
                self.table = torch.nn.Parameter(torch.zeros(vocab, vocab, dtype=torch.float32))
                self.checkpoint_enabled = False
                self.hook_enabled = False
            def forward(self, input_ids, attention_mask, use_cache):
                logits = self.table[input_ids]
                if self.training and mode_delta:
                    logits = logits + torch.nn.functional.one_hot(torch.tensor(0), vocab) * mode_delta
                return SimpleNamespace(logits=logits)
            def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs):
                assert gradient_checkpointing_kwargs == {"use_reentrant": False}
                self.checkpoint_enabled = True
            def gradient_checkpointing_disable(self): self.checkpoint_enabled = False
            def enable_input_require_grads(self): self.hook_enabled = True
            def disable_input_require_grads(self): self.hook_enabled = False
        class TailPolicy(TinyTokenPolicy):
            def forward(self, input_ids, attention_mask, use_cache, logits_to_keep=0):
                output = super().forward(input_ids, attention_mask, use_cache)
                self.last_keep = logits_to_keep
                if logits_to_keep and not ignore_tail:
                    output.logits = output.logits[:, -logits_to_keep:, :]
                return output
        return TailPolicy() if tail else TinyTokenPolicy()

    def test_sampled_logprob_mask_numerically(self):
        import torch
        model = self._policy()
        with torch.no_grad():
            model.table.copy_(torch.arange(36, dtype=torch.float32).reshape(6,6)/10)
        turn = SampledTurn((0,1,2),(3,4))
        score = sampled_logprob_sum(model, turn, device="cpu")
        expected = torch.log_softmax(model.table[2], dim=-1)[3] + torch.log_softmax(model.table[3],dim=-1)[4]
        self.assertAlmostEqual(float(score.detach()), float(expected.detach()), places=6)
        score.backward()
        self.assertEqual(float(model.table.grad[0].abs().sum()),0.0)
        self.assertEqual(float(model.table.grad[1].abs().sum()),0.0)
        self.assertGreater(float(model.table.grad[2].abs().sum()),0.0)
        self.assertGreater(float(model.table.grad[3].abs().sum()),0.0)
        self.assertEqual(float(model.table.grad[4].abs().sum()),0.0)

    def test_tail_logits_matches_full_forward_gradient(self):
        import torch
        turn = SampledTurn((0,1,2), (3,4))
        models = [self._policy(), self._policy(tail=True), self._policy(tail=True,ignore_tail=True)]
        scores = []
        gradients = []
        for model in models:
            with torch.no_grad(): model.table.copy_(torch.arange(36, dtype=torch.float32).reshape(6,6)/10)
            score = sampled_logprob_sum(model,turn,device="cpu")
            scores.append(score.detach())
            score.backward()
            gradients.append(model.table.grad.detach().clone())
        self.assertEqual(models[1].last_keep,3)
        self.assertEqual(models[2].last_keep,3)
        for score, grad in zip(scores[1:], gradients[1:]):
            self.assertTrue(torch.allclose(score,scores[0]))
            self.assertTrue(torch.allclose(grad,gradients[0]))

    def test_checkpointed_mode_equivalence_and_update(self):
        import torch
        model = self._policy(vocab=3,tail=True)
        turn = SampledTurn((0,),(1,))
        probe = verify_scoring_mode(model, turn, device="cpu")
        self.assertEqual(probe["max_eval_train_logprob_delta"],0.0)
        self.assertEqual(probe["max_train_repeat_logprob_delta"],0.0)
        self.assertFalse(model.training)
        self.assertFalse(model.checkpoint_enabled)
        self.assertFalse(model.hook_enabled)
        optimizer = torch.optim.SGD(model.parameters(),lr=0.5)
        episodes = [Episode({"task_id":"a","reward":1.0},(turn,)),
                    Episode({"task_id":"a","reward":0.0},(SampledTurn((0,),(2,)),))]
        info = update_group(model,optimizer,episodes,device="cpu",checkpoint_scoring=True)
        self.assertTrue(info["updated"],info)
        self.assertTrue(info["scoring_checkpointing"])
        self.assertIsNotNone(info.get("mode_probe"))
        self.assertFalse(model.training)
        self.assertFalse(model.checkpoint_enabled)
        self.assertFalse(model.hook_enabled)

    def test_train_eval_policy_mismatch_refused(self):
        model = self._policy(mode_delta=1.)
        with self.assertRaisesRegex(ValueError,"policy mismatch"):
            verify_scoring_mode(model,SampledTurn((0,),(1,)),device="cpu")
        self.assertFalse(model.training)
        self.assertFalse(model.checkpoint_enabled)

    def test_nonzero_dropout_and_batchnorm_refused(self):
        import torch
        model = self._policy()
        model.dropout = torch.nn.Dropout(p=0.1)
        with self.assertRaisesRegex(ValueError,"zero stochastic"):
            guard_zero_stochastic_training(model)
        model.dropout = torch.nn.Dropout(p=0.0)
        guard_zero_stochastic_training(model)
        model.norm = torch.nn.BatchNorm1d(6)
        with self.assertRaisesRegex(ValueError,"stateful module"):
            guard_zero_stochastic_training(model)

    def test_one_real_cpu_group_gradient_step_favors_high_reward_token(self):
        import torch
        model = self._policy(vocab=3)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
        high = Episode({"task_id":"a","reward":1.0}, (SampledTurn((0,),(1,)),))
        low = Episode({"task_id":"a","reward":0.0}, (SampledTurn((0,),(2,)),))
        update = update_group(model, optimizer, [high,low], device="cpu")
        self.assertTrue(update["updated"], update)
        self.assertGreater(update["grad_norm"],0)
        self.assertGreater(float(model.table[0,1].detach()),0)
        self.assertLess(float(model.table[0,2].detach()),0)
        self.assertIsNone(model.table.grad)
        self.assertEqual(float(model.table[1:].detach().abs().sum()),0.0)

    def test_deadline_during_scoring_discards_partial_gradient(self):
        import torch
        model = self._policy(vocab=3)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
        high = Episode({"task_id":"a","reward":1.0}, (SampledTurn((0,),(1,)),))
        low = Episode({"task_id":"a","reward":0.0}, (SampledTurn((0,),(2,)),))
        # First call before update succeeds, second before first scoring
        # succeeds, third before second scoring reports cancellation.
        with patch("agentic_factory.grpo._expired", side_effect=[False,False,True]):
            outcome = update_group(model,optimizer,[high,low],device="cpu")
        self.assertFalse(outcome["updated"])
        self.assertEqual(outcome["reason"],"deadline_during_scoring")
        self.assertEqual(float(model.table.detach().abs().sum()),0.0)
        self.assertIsNone(model.table.grad)


if __name__ == "__main__":
    unittest.main()
