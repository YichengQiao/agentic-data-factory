from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from agentic_factory.challenge import (
    CHALLENGE_COUNT, CHALLENGE_SEED, VARIANTS, challenge_tasks, transform_task, write_challenge,
)
from agentic_factory.environment import FAMILIES, generate_tasks
from agentic_factory.profile import rl_prompt_row
from agentic_factory.trajectory import reference_trajectory, verify


def write_tasks(path, tasks):
    path.write_text("".join(json.dumps(task, ensure_ascii=False) + "\n" for task in tasks), encoding="utf-8")


class TestChallenge(unittest.TestCase):
    def test_balanced_deterministic_and_passed(self):
        tasks = challenge_tasks()
        self.assertEqual(tasks, challenge_tasks())
        self.assertEqual(len(tasks), CHALLENGE_COUNT)
        self.assertEqual(len({task["id"] for task in tasks}), CHALLENGE_COUNT)
        self.assertEqual(len({task["group_id"] for task in tasks}), CHALLENGE_COUNT)
        self.assertEqual(set(task["split"] for task in tasks), {"test"})
        self.assertEqual(Counter(task["family"] for task in tasks), {family: 8 for family in FAMILIES})
        self.assertEqual(Counter(task["provenance"]["perturbation"] for task in tasks), {variant: 12 for variant in VARIANTS})
        self.assertEqual(len({(task["family"], task["provenance"]["perturbation"]) for task in tasks}), 96)
        for task in tasks:
            self.assertTrue(verify(task, reference_trajectory(task))["passed"], task["id"])

    def test_only_public_presentation_changes(self):
        base = generate_tasks(24, CHALLENGE_SEED, "test")
        for original in base:
            before = deepcopy(original)
            for variant in VARIANTS:
                changed = transform_task(original, variant)
                self.assertEqual(original, before, "must not mutate base task")
                self.assertNotEqual(changed["prompt"], original["prompt"])
                self.assertNotEqual(changed["id"], original["id"])
                self.assertNotEqual(changed["group_id"], original["group_id"])
                self.assertEqual(set(changed["provenance"]["required_keys"]), set(original["expected"]))
                for field in original:
                    if field not in ("id", "group_id", "prompt", "tools", "provenance"):
                        self.assertEqual(changed[field], original[field])
                self.assertEqual(sorted(changed["tools"], key=lambda t: t["function"]["name"]),
                                 sorted(original["tools"], key=lambda t: t["function"]["name"]))
                if len(original["tools"]) > 1:
                    self.assertNotEqual(changed["tools"], original["tools"])
                self.assertTrue(verify(changed, reference_trajectory(changed))["passed"])
                public = rl_prompt_row(changed)
                self.assertEqual(set(public), {"task_id", "prompt", "tools"})

    def test_reject_changed_contract_and_non_test(self):
        train = generate_tasks(1, 2, "train")[0]
        with self.assertRaises(ValueError):
            transform_task(train, "ticket_envelope")
        base = generate_tasks(1, 2, "test")[0]
        bad = deepcopy(base)
        bad["prompt"] = "missing output format"
        with self.assertRaises(ValueError):
            transform_task(bad, VARIANTS[0])

    def test_exclusion_and_seed_collision(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            excluded = root/"existing.jsonl"
            write_tasks(excluded, generate_tasks(1, CHALLENGE_SEED, "train"))
            with self.assertRaisesRegex(ValueError, "seed overlaps"):
                write_challenge(root/"bad", [excluded], count=12)
            # Remove provenance seed to test overlap detection independently.
            base = generate_tasks(12, CHALLENGE_SEED, "test")
            for row in base:
                row["provenance"].pop("seed")
                row["id"] += "-other-id"
                row["group_id"] += "-other-group"
            write_tasks(excluded, base)
            with self.assertRaisesRegex(ValueError, "prompt overlaps"):
                write_challenge(root/"bad", [excluded], count=12)

    def test_reproducibility_and_safe_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exclude = root/"existing.jsonl"
            write_tasks(exclude, generate_tasks(12, CHALLENGE_SEED - 1, "dev"))
            manifest = write_challenge(root/"challenge", [exclude], count=12)
            p = root/"challenge"/"rl_private_test.jsonl"
            original = p.read_bytes()
            self.assertEqual(hashlib.sha256(original).hexdigest(), manifest["file"]["sha256"])
            self.assertEqual(manifest, write_challenge(root/"challenge", [exclude], count=12))
            self.assertEqual(p.read_bytes(), original)
            self.assertEqual(manifest["reference_verification_passed"], 12)
            self.assertEqual(set(file.name for file in (root/"challenge").iterdir()), {"rl_private_test.jsonl", "manifest.json"})
            self.assertTrue(manifest["evaluation_only"])
            with self.assertRaises(FileExistsError):
                write_challenge(root/"challenge", [exclude], count=13)
            self.assertEqual(p.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
