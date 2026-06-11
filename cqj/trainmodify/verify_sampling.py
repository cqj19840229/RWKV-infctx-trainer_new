from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cqj.trainmodify.multitask_data import resolve_tasks
from cqj.trainmodify.multitask_sampler import TaskBalancedDistributedSampler


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verify multitask sampling ratios without starting training."
    )
    parser.add_argument("config", help="RWKV training YAML path")
    parser.add_argument(
        "--samples",
        type=int,
        default=1000,
        help="Number of local-rank samples to inspect. Default: 1000.",
    )
    parser.add_argument("--epoch", type=int, default=0)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.samples <= 0:
        raise ValueError("--samples must be greater than zero")

    config_path = Path(args.config)
    with config_path.open("r", encoding="utf-8") as handle:
        full_config = yaml.safe_load(handle)

    multitask = (full_config or {}).get("data", {}).get("multitask")
    if not multitask or not multitask.get("enabled", False):
        raise ValueError("data.multitask.enabled is not true in the YAML")

    tasks, weights, epoch_samples, sample_unit, seed = resolve_tasks(multitask)
    sampler = TaskBalancedDistributedSampler(
        dataset_sizes=[task.original_count for task in tasks],
        weights=weights,
        epoch_samples=max(
            epoch_samples,
            args.samples * args.world_size,
            args.world_size * args.batch_size,
        ),
        sample_unit=sample_unit,
        seed=seed,
        num_replicas=args.world_size,
        rank=args.rank,
        batch_size=args.batch_size,
    )
    sampler.set_epoch(args.epoch)
    counts = sampler.task_distribution(limit=args.samples)
    inspected = sum(counts)

    print(
        f"epoch={args.epoch} rank={args.rank}/{args.world_size} "
        f"sample_unit={sample_unit} inspected={inspected}"
    )
    print("task\tcount\tactual_ratio\ttarget_weight")
    for task, count in zip(tasks, counts):
        actual_ratio = count / inspected if inspected else 0.0
        print(
            f"{task.name}\t{count}\t{actual_ratio:.6f}\t{task.weight:.6f}"
        )


if __name__ == "__main__":
    main()
