from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from cqj.trainmodify.multitask_data import multitask_enabled, resolve_tasks
from cqj.trainmodify.multitask_sampler import (
    TaskBalancedDistributedSampler,
    infer_epoch_samples,
)


class TaskBalancedSamplerTests(unittest.TestCase):
    def assert_distribution_close(
        self, weights: list[float], samples: int, tolerance: float = 0.04
    ) -> None:
        sampler = TaskBalancedDistributedSampler(
            dataset_sizes=[7] * len(weights),
            weights=weights,
            epoch_samples=samples,
            seed=42,
        )
        counts = sampler.task_distribution()
        for count, weight in zip(counts, weights):
            self.assertAlmostEqual(count / samples, weight, delta=tolerance)

    def test_two_task_70_30_distribution(self) -> None:
        self.assert_distribution_close([0.7, 0.3], 10_000)

    def test_three_task_60_30_10_distribution(self) -> None:
        self.assert_distribution_close([0.6, 0.3, 0.1], 10_000)

    def test_batch_unit_keeps_each_batch_on_one_task(self) -> None:
        sampler = TaskBalancedDistributedSampler(
            dataset_sizes=[10, 10, 10],
            weights=[0.6, 0.3, 0.1],
            epoch_samples=120,
            sample_unit="batch",
            batch_size=4,
            seed=7,
        )
        task_sequence = [task_index for task_index, _ in sampler]
        for start in range(0, len(task_sequence), 4):
            self.assertEqual(len(set(task_sequence[start : start + 4])), 1)

    def test_rank_and_epoch_sequences_are_different_and_reproducible(self) -> None:
        kwargs = {
            "dataset_sizes": [20, 20],
            "weights": [0.5, 0.5],
            "epoch_samples": 200,
            "num_replicas": 2,
            "batch_size": 1,
            "seed": 99,
        }
        rank0 = TaskBalancedDistributedSampler(rank=0, **kwargs)
        rank1 = TaskBalancedDistributedSampler(rank=1, **kwargs)
        rank0_again = TaskBalancedDistributedSampler(rank=0, **kwargs)

        sequence0 = list(rank0)
        self.assertEqual(sequence0, list(rank0_again))
        self.assertNotEqual(sequence0, list(rank1))

        rank0.set_epoch(1)
        self.assertNotEqual(sequence0, list(rank0))

    def test_upsampling_repeats_only_after_a_task_pool_is_exhausted(self) -> None:
        sampler = TaskBalancedDistributedSampler(
            dataset_sizes=[3],
            weights=[1.0],
            epoch_samples=6,
            seed=1,
        )
        sample_indices = [sample_index for _, sample_index in sampler]
        self.assertEqual(len(set(sample_indices[:3])), 3)
        self.assertEqual(len(set(sample_indices[3:6])), 3)

    def test_auto_epoch_samples_uses_largest_size_to_weight_ratio(self) -> None:
        self.assertEqual(infer_epoch_samples([60, 20, 5], [0.6, 0.3, 0.1]), 100)

    def test_disabled_config_preserves_single_task_switch(self) -> None:
        self.assertFalse(multitask_enabled(None))
        self.assertFalse(multitask_enabled({"enabled": False}))
        self.assertTrue(multitask_enabled({"enabled": True}))

    def test_jsonl_validation_and_weight_normalization(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            paths = []
            for task_index, count in enumerate((3, 2)):
                path = root / f"task{task_index}.jsonl"
                with path.open("w", encoding="utf-8") as handle:
                    for row in range(count):
                        json.dump(
                            {
                                "text": [
                                    {"role": "system", "content": "任务"},
                                    {
                                        "role": f"input_{task_index}",
                                        "content": f"中文-{row}",
                                    },
                                ]
                            },
                            handle,
                            ensure_ascii=False,
                        )
                        handle.write("\n")
                paths.append(path)

            config = {
                "enabled": True,
                "datasets": [
                    {"name": "a", "path": str(paths[0]), "weight": 7},
                    {"name": "b", "path": str(paths[1]), "weight": 3},
                ],
            }
            with self.assertWarns(UserWarning):
                tasks, weights, epoch_samples, sample_unit, seed = resolve_tasks(
                    config
                )

            self.assertEqual([task.original_count for task in tasks], [3, 2])
            self.assertEqual(weights, [0.7, 0.3])
            self.assertEqual(epoch_samples, 7)
            self.assertEqual(sample_unit, "sample")
            self.assertEqual(seed, 42)


if __name__ == "__main__":
    unittest.main()
