from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from torch.utils.data import ConcatDataset

from .multitask_sampler import (
    MultitaskDataset,
    TaskBalancedDistributedSampler,
    allocate_expected_counts,
    infer_epoch_samples,
    normalize_weights,
)


@dataclass(frozen=True)
class ResolvedTask:
    name: str
    path: Path
    cache_path: Path
    weight: float
    original_count: int


def multitask_enabled(config: Mapping[str, Any] | None) -> bool:
    return bool(config and config.get("enabled", False))


def count_jsonl_records(path: Path) -> int:
    if not path.exists():
        raise FileNotFoundError(f"Multitask dataset path does not exist: {path}")
    if not path.is_file():
        raise ValueError(f"Multitask dataset path is not a file: {path}")

    count = 0
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            if not raw_line.strip():
                continue
            try:
                json.loads(raw_line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {path} at line {line_number}: {exc}"
                ) from exc
            count += 1

    if count == 0:
        raise ValueError(f"Multitask dataset is empty: {path}")
    return count


def _safe_name(name: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("._")
    return value or "task"


def _default_cache_path(
    source_path: Path, task_name: str, common_data_path: str | None
) -> Path:
    digest = hashlib.sha1(
        str(source_path.resolve()).encode("utf-8")
    ).hexdigest()[:10]
    folder_name = f"{_safe_name(task_name)}-{digest}"
    if common_data_path:
        return Path(f"{common_data_path}_multitask") / folder_name
    return source_path.parent / ".rwkv_multitask_cache" / folder_name


def resolve_tasks(
    config: Mapping[str, Any], common_data_path: str | None = None
) -> tuple[list[ResolvedTask], list[float], int, str, int]:
    if config.get("sampling_strategy", "task_balanced") != "task_balanced":
        raise ValueError("Only sampling_strategy: task_balanced is supported")

    sample_unit = str(config.get("sample_unit", "sample"))
    if sample_unit not in {"sample", "batch"}:
        raise ValueError("multitask.sample_unit must be 'sample' or 'batch'")

    raw_datasets = config.get("datasets")
    if not isinstance(raw_datasets, list) or not raw_datasets:
        raise ValueError("multitask.datasets must be a non-empty list")

    raw_weights = []
    task_rows = []
    names = set()
    for index, item in enumerate(raw_datasets):
        if not isinstance(item, Mapping):
            raise ValueError(f"multitask.datasets[{index}] must be a mapping")
        name = str(item.get("name", "")).strip()
        if not name:
            raise ValueError(f"multitask.datasets[{index}].name is required")
        if name in names:
            raise ValueError(f"Duplicate multitask dataset name: {name}")
        names.add(name)

        if "path" not in item:
            raise ValueError(f"multitask dataset '{name}' is missing path")
        path = Path(str(item["path"])).expanduser()
        original_count = count_jsonl_records(path)
        weight = float(item.get("weight", 1.0))
        raw_weights.append(weight)
        cache_path = Path(
            str(
                item.get(
                    "cache_path",
                    _default_cache_path(path, name, common_data_path),
                )
            )
        ).expanduser()
        task_rows.append((name, path, cache_path, original_count))

    weights = normalize_weights(raw_weights)
    tasks = [
        ResolvedTask(
            name=name,
            path=path,
            cache_path=cache_path,
            weight=weight,
            original_count=original_count,
        )
        for (name, path, cache_path, original_count), weight in zip(
            task_rows, weights
        )
    ]

    weights, epoch_samples, sample_unit, seed = sampling_options(config, tasks)
    return tasks, weights, epoch_samples, sample_unit, seed


def sampling_options(
    config: Mapping[str, Any], tasks: Sequence[ResolvedTask]
) -> tuple[list[float], int, str, int]:
    weights = [task.weight for task in tasks]
    sample_unit = str(config.get("sample_unit", "sample"))
    if sample_unit not in {"sample", "batch"}:
        raise ValueError("multitask.sample_unit must be 'sample' or 'batch'")

    epoch_samples_value = config.get("epoch_samples")
    epoch_samples = (
        int(epoch_samples_value)
        if epoch_samples_value is not None
        else infer_epoch_samples(
            [task.original_count for task in tasks], weights
        )
    )
    if epoch_samples <= 0:
        raise ValueError("multitask.epoch_samples must be greater than zero")
    return weights, epoch_samples, sample_unit, int(config.get("seed", 42))


def prepare_multitask_datasets(
    config: Mapping[str, Any],
    base_prepare_args: Mapping[str, Any],
    prepare_data_static: Callable[..., Any],
) -> list[ResolvedTask]:
    tasks, _, _, _, _ = resolve_tasks(
        config, common_data_path=base_prepare_args.get("data_path")
    )
    for task_index, task in enumerate(tasks):
        if task.cache_path.exists():
            print(
                f">> Multitask cache exists, skipping prepare: {task.cache_path}"
            )
            continue

        task.cache_path.parent.mkdir(parents=True, exist_ok=True)
        task_args = dict(base_prepare_args)
        source_dataset_params = dict(
            task_args.get("source_dataset_params") or {}
        )
        source_dataset_params["data_files"] = str(task.path)
        task_args.update(
            {
                "data_path": str(task.cache_path),
                "data_path_storage_options": None,
                "source": "json",
                "source_data_dir": None,
                "source_dataset_params": source_dataset_params,
                "skip_datapath_setup": False,
                "dataset_name": task.name,
                "dataset_index": task_index,
            }
        )
        task_args.pop("multitask", None)
        print(
            f">> Preparing multitask dataset '{task.name}' from {task.path}"
        )
        prepare_data_static(**task_args)
    return tasks


def load_multitask_datasets(
    config: Mapping[str, Any],
    common_data_path: str | None,
    load_from_disk: Callable[..., Any],
) -> tuple[dict[str, Any], list[ResolvedTask]]:
    tasks, _, _, _, _ = resolve_tasks(config, common_data_path)
    train_datasets = []
    validation_datasets = []
    for task in tasks:
        if not task.cache_path.exists():
            raise FileNotFoundError(
                f"Prepared multitask cache does not exist: {task.cache_path}. "
                "Run the trainer normally so prepare_data can build it first."
            )
        loaded = load_from_disk(str(task.cache_path)).with_format("torch")
        if len(loaded["train"]) <= 0:
            raise ValueError(
                f"Prepared train split is empty for task '{task.name}'"
            )
        train_datasets.append(loaded["train"])
        if "test" in loaded and len(loaded["test"]) > 0:
            validation_datasets.append(loaded["test"])

    train_dataset = MultitaskDataset(
        train_datasets, [task.name for task in tasks]
    )
    if validation_datasets:
        validation_dataset = ConcatDataset(validation_datasets)
    else:
        validation_dataset = train_datasets[0]
    return {"train": train_dataset, "test": validation_dataset}, tasks


def build_train_sampler(
    dataset: MultitaskDataset,
    config: Mapping[str, Any],
    tasks: Sequence[ResolvedTask],
    world_size: int,
    rank: int,
    batch_size: int,
    epoch: int,
) -> TaskBalancedDistributedSampler:
    weights, epoch_samples, sample_unit, seed = sampling_options(config, tasks)
    sampler = TaskBalancedDistributedSampler(
        dataset_sizes=dataset.dataset_sizes,
        weights=weights,
        epoch_samples=epoch_samples,
        sample_unit=sample_unit,
        seed=seed,
        num_replicas=world_size,
        rank=rank,
        batch_size=batch_size,
    )
    sampler.set_epoch(epoch)
    return sampler


def print_task_summary(
    tasks: Sequence[ResolvedTask], epoch_samples: int
) -> None:
    expected_counts = allocate_expected_counts(
        epoch_samples, [task.weight for task in tasks]
    )
    print(">> Multitask training datasets")
    for task, expected_count in zip(tasks, expected_counts):
        if expected_count > task.original_count:
            mode = "upsample"
        elif expected_count < task.original_count:
            mode = "downsample"
        else:
            mode = "unchanged"
        print(
            ">> "
            f"task name={task.name} | "
            f"dataset path={task.path} | "
            f"original_count={task.original_count} | "
            f"sampling_weight={task.weight:.6f} | "
            f"estimated_samples_per_epoch={expected_count} | "
            f"upsample_or_downsample={mode}"
        )
