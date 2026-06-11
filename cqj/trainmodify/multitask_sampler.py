from __future__ import annotations

import bisect
import math
import random
import warnings
from dataclasses import dataclass
from typing import Any, Iterator, Sequence

from torch.utils.data import Dataset, Sampler


@dataclass(frozen=True)
class TaskInfo:
    name: str
    path: str
    cache_path: str
    original_count: int
    weight: float


def normalize_weights(weights: Sequence[float]) -> list[float]:
    if not weights:
        raise ValueError("multitask.datasets must contain at least one dataset")
    if any(weight <= 0 for weight in weights):
        raise ValueError("Every multitask dataset weight must be greater than zero")

    total = float(sum(weights))
    if not math.isclose(total, 1.0, rel_tol=1e-9, abs_tol=1e-9):
        warnings.warn(
            f"Multitask weights sum to {total:.12g}, not 1.0; normalizing them.",
            UserWarning,
            stacklevel=2,
        )
    return [float(weight) / total for weight in weights]


def infer_epoch_samples(
    dataset_sizes: Sequence[int], normalized_weights: Sequence[float]
) -> int:
    if len(dataset_sizes) != len(normalized_weights):
        raise ValueError("dataset_sizes and normalized_weights must have equal length")
    if any(size <= 0 for size in dataset_sizes):
        raise ValueError("Every multitask dataset must contain at least one sample")

    return math.ceil(
        max(
            size / weight
            for size, weight in zip(dataset_sizes, normalized_weights)
        )
    )


def allocate_expected_counts(
    epoch_samples: int, normalized_weights: Sequence[float]
) -> list[int]:
    if epoch_samples <= 0:
        raise ValueError("epoch_samples must be greater than zero")

    exact = [epoch_samples * weight for weight in normalized_weights]
    counts = [math.floor(value) for value in exact]
    remainder = epoch_samples - sum(counts)
    order = sorted(
        range(len(exact)),
        key=lambda index: (exact[index] - counts[index], -index),
        reverse=True,
    )
    for index in order[:remainder]:
        counts[index] += 1
    return counts


class MultitaskDataset(Dataset):
    """Routes (task_index, sample_index) keys to unchanged child datasets."""

    def __init__(self, datasets: Sequence[Dataset], task_names: Sequence[str]):
        if not datasets:
            raise ValueError("At least one child dataset is required")
        if len(datasets) != len(task_names):
            raise ValueError("datasets and task_names must have equal length")
        if any(len(dataset) <= 0 for dataset in datasets):
            raise ValueError("Every child dataset must contain at least one sample")

        self.datasets = list(datasets)
        self.task_names = list(task_names)
        self.dataset_sizes = [len(dataset) for dataset in self.datasets]
        self._offsets: list[int] = []
        running_total = 0
        for size in self.dataset_sizes:
            running_total += size
            self._offsets.append(running_total)

    def __len__(self) -> int:
        return self._offsets[-1]

    def __getitem__(self, index: Any) -> Any:
        if isinstance(index, (tuple, list)) and len(index) == 2:
            task_index, sample_index = int(index[0]), int(index[1])
            return self.datasets[task_index][sample_index]

        flat_index = int(index)
        if flat_index < 0:
            flat_index += len(self)
        if flat_index < 0 or flat_index >= len(self):
            raise IndexError(flat_index)

        task_index = bisect.bisect_right(self._offsets, flat_index)
        start = 0 if task_index == 0 else self._offsets[task_index - 1]
        return self.datasets[task_index][flat_index - start]


class TaskBalancedDistributedSampler(Sampler[tuple[int, int]]):
    """Weighted task sampler with deterministic per-rank epoch sequences."""

    def __init__(
        self,
        dataset_sizes: Sequence[int],
        weights: Sequence[float],
        epoch_samples: int | None = None,
        sample_unit: str = "sample",
        seed: int = 42,
        num_replicas: int = 1,
        rank: int = 0,
        batch_size: int = 1,
    ):
        if not dataset_sizes or any(size <= 0 for size in dataset_sizes):
            raise ValueError("Every dataset size must be greater than zero")
        if len(dataset_sizes) != len(weights):
            raise ValueError("dataset_sizes and weights must have equal length")
        if sample_unit not in {"sample", "batch"}:
            raise ValueError("sample_unit must be either 'sample' or 'batch'")
        if num_replicas <= 0:
            raise ValueError("num_replicas must be greater than zero")
        if rank < 0 or rank >= num_replicas:
            raise ValueError("rank must be in [0, num_replicas)")
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero")

        self.dataset_sizes = [int(size) for size in dataset_sizes]
        self.weights = normalize_weights(weights)
        self.requested_epoch_samples = (
            int(epoch_samples)
            if epoch_samples is not None
            else infer_epoch_samples(self.dataset_sizes, self.weights)
        )
        if self.requested_epoch_samples <= 0:
            raise ValueError("epoch_samples must be greater than zero")

        self.sample_unit = sample_unit
        self.seed = int(seed)
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.batch_size = int(batch_size)
        self.epoch = 0

        alignment = self.num_replicas * self.batch_size
        self.effective_epoch_samples = (
            self.requested_epoch_samples // alignment
        ) * alignment
        if self.effective_epoch_samples <= 0:
            raise ValueError(
                "epoch_samples must be at least num_replicas * batch_size"
            )
        if self.effective_epoch_samples != self.requested_epoch_samples:
            warnings.warn(
                "epoch_samples is not divisible by num_replicas * batch_size; "
                f"using {self.effective_epoch_samples} instead of "
                f"{self.requested_epoch_samples}.",
                UserWarning,
                stacklevel=2,
            )

        self.num_samples = self.effective_epoch_samples // self.num_replicas

    def __len__(self) -> int:
        return self.num_samples

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _rng(self) -> random.Random:
        return random.Random(self.seed + self.epoch * 1_000_003 + self.rank)

    def _task_sequence(self, rng: random.Random) -> list[int]:
        task_indices = list(range(len(self.dataset_sizes)))
        if self.sample_unit == "sample":
            return rng.choices(task_indices, weights=self.weights, k=self.num_samples)

        sequence: list[int] = []
        while len(sequence) < self.num_samples:
            task_index = rng.choices(task_indices, weights=self.weights, k=1)[0]
            remaining = self.num_samples - len(sequence)
            sequence.extend([task_index] * min(self.batch_size, remaining))
        return sequence

    def __iter__(self) -> Iterator[tuple[int, int]]:
        rng = self._rng()
        task_sequence = self._task_sequence(rng)
        pools = [list(range(size)) for size in self.dataset_sizes]
        positions = [0] * len(pools)
        for pool in pools:
            rng.shuffle(pool)

        for task_index in task_sequence:
            pool = pools[task_index]
            position = positions[task_index]
            if position >= len(pool):
                rng.shuffle(pool)
                position = 0
            sample_index = pool[position]
            positions[task_index] = position + 1
            yield task_index, sample_index

    def task_distribution(self, limit: int | None = None) -> list[int]:
        counts = [0] * len(self.dataset_sizes)
        for position, (task_index, _) in enumerate(iter(self)):
            if limit is not None and position >= limit:
                break
            counts[task_index] += 1
        return counts
