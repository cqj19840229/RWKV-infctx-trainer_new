from __future__ import annotations

import argparse
import json
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence


EXAMPLE_TEXT = """Examples:
  Two datasets with a 70/30 mix:
    C:\\Users\\56884\\anaconda3\\envs\\rwkv\\python.exe make_mixed_multitask_jsonl.py ^
      --input C:\\data\\sm2prop.jsonl:0.7 ^
      --input C:\\data\\fragment2indication.jsonl:0.3 ^
      --output C:\\data\\mixed_70_30.jsonl ^
      --seed 42 ^
      --print-stats

  Three datasets with a 60/30/10 mix:
    C:\\Users\\56884\\anaconda3\\envs\\rwkv\\python.exe make_mixed_multitask_jsonl.py ^
      --input C:\\data\\sm2prop.jsonl:0.6 ^
      --input C:\\data\\fragment2indication.jsonl:0.3 ^
      --input C:\\data\\task3.jsonl:0.1 ^
      --output C:\\data\\mixed_60_30_10.jsonl ^
      --seed 42 ^
      --print-stats

  Specify the final total size:
    C:\\Users\\56884\\anaconda3\\envs\\rwkv\\python.exe make_mixed_multitask_jsonl.py ^
      --input C:\\data\\sm2prop.jsonl:0.6 ^
      --input C:\\data\\fragment2indication.jsonl:0.3 ^
      --input C:\\data\\task3.jsonl:0.1 ^
      --output C:\\data\\mixed_total_100000.jsonl ^
      --total-size 100000 ^
      --seed 42 ^
      --print-stats

  Preview the first 5 output lines:
    Get-Content C:\\data\\mixed_60_30_10.jsonl -TotalCount 5

Reminder:
  Keep every role in the JSONL unchanged. Your RWKV YAML still needs to declare
  every role that may appear in the mixed dataset, for example in
  conversation_sender_value_map and conversation_sender_mask.
"""


@dataclass
class InputSpec:
    path: Path
    raw_ratio: float
    ratio: float = 0.0


@dataclass
class DatasetBuffer:
    spec: InputSpec
    lines: List[str]
    original_count: int
    sampled_count: int = 0

    @property
    def actual_ratio(self) -> float:
        return 0.0


def parse_input_spec(raw_value: str) -> InputSpec:
    path_text, sep, ratio_text = raw_value.rpartition(":")
    if not sep:
        raise argparse.ArgumentTypeError(
            f"Invalid --input value '{raw_value}'. Expected format: path:ratio"
        )
    if not path_text:
        raise argparse.ArgumentTypeError(f"Missing path in --input '{raw_value}'")

    try:
        ratio = float(ratio_text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"Invalid ratio '{ratio_text}' in --input '{raw_value}'"
        ) from exc

    if ratio <= 0:
        raise argparse.ArgumentTypeError(
            f"Ratio must be > 0 in --input '{raw_value}', got {ratio}"
        )

    return InputSpec(path=Path(path_text), raw_ratio=ratio)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Mix multiple multitask JSONL datasets by ratio without changing any line "
            "content or role names."
        ),
        epilog=EXAMPLE_TEXT,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--input",
        action="append",
        required=True,
        type=parse_input_spec,
        help="Input JSONL in the format path:ratio. Repeat this argument for each dataset.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output JSONL path. Parent directories are created automatically.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used for sampling and optional shuffle. Default: 42.",
    )
    parser.add_argument(
        "--total-size",
        type=int,
        default=None,
        help=(
            "Final number of output lines. If omitted, infer the total size from the "
            "largest dataset and its target ratio."
        ),
    )
    parser.add_argument(
        "--shuffle",
        dest="shuffle",
        action="store_true",
        default=True,
        help="Shuffle the final mixed output. Enabled by default.",
    )
    parser.add_argument(
        "--no-shuffle",
        dest="shuffle",
        action="store_false",
        help="Disable final output shuffle.",
    )
    parser.add_argument(
        "--validate-json",
        dest="validate_json",
        action="store_true",
        default=True,
        help="Validate that every non-empty input line is valid JSON. Enabled by default.",
    )
    parser.add_argument(
        "--no-validate-json",
        dest="validate_json",
        action="store_false",
        help="Disable per-line JSON validation.",
    )
    parser.add_argument(
        "--print-stats",
        action="store_true",
        help="Print per-dataset statistics after mixing.",
    )
    return parser


def normalize_ratios(specs: Sequence[InputSpec]) -> None:
    total_ratio = sum(spec.raw_ratio for spec in specs)
    if total_ratio <= 0:
        raise ValueError("The sum of ratios must be > 0")

    if not math.isclose(total_ratio, 1.0, rel_tol=1e-9, abs_tol=1e-9):
        print(
            f"Warning: input ratios sum to {total_ratio:.12g}, not 1.0. "
            "They will be normalized automatically."
        )

    for spec in specs:
        spec.ratio = spec.raw_ratio / total_ratio


def load_dataset(path: Path, validate_json: bool) -> List[str]:
    if not path.exists():
        raise FileNotFoundError(f"Input file does not exist: {path}")
    if not path.is_file():
        raise ValueError(f"Input path is not a file: {path}")

    records: List[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.rstrip("\n\r")
            if not line.strip():
                continue
            if validate_json:
                try:
                    json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSON in {path} at line {line_number}: {exc}"
                    ) from exc
            records.append(line)

    if not records:
        raise ValueError(f"Input file is empty or has no non-empty lines: {path}")

    return records


def infer_total_size(buffers: Sequence[DatasetBuffer]) -> int:
    inferred = max(buffer.original_count / buffer.spec.ratio for buffer in buffers)
    total_size = math.ceil(inferred)
    if total_size <= 0:
        raise ValueError("Failed to infer a valid total size")
    return total_size


def allocate_sample_counts(total_size: int, specs: Sequence[InputSpec]) -> List[int]:
    exact_counts = [total_size * spec.ratio for spec in specs]
    base_counts = [math.floor(value) for value in exact_counts]
    remainder = total_size - sum(base_counts)

    order = sorted(
        range(len(specs)),
        key=lambda idx: (exact_counts[idx] - base_counts[idx], specs[idx].path.as_posix()),
        reverse=True,
    )
    for idx in order[:remainder]:
        base_counts[idx] += 1

    if sum(base_counts) != total_size:
        raise RuntimeError("Internal error: allocated counts do not match total size")

    return base_counts


def sample_lines(lines: Sequence[str], target_count: int, rng: random.Random) -> List[str]:
    if target_count < 0:
        raise ValueError(f"target_count must be >= 0, got {target_count}")
    if target_count == 0:
        return []
    if target_count == len(lines):
        return list(lines)
    if target_count < len(lines):
        return rng.sample(list(lines), target_count)
    return [rng.choice(lines) for _ in range(target_count)]


def sampling_mode(original_count: int, sampled_count: int) -> str:
    if sampled_count > original_count:
        return "upsample"
    if sampled_count < original_count:
        return "downsample"
    return "unchanged"


def ensure_output_parent(output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)


def write_output(output_path: Path, lines: Iterable[str]) -> int:
    temp_path = output_path.with_name(output_path.name + ".tmp")
    written = 0
    with temp_path.open("w", encoding="utf-8", newline="\n") as handle:
        for line in lines:
            handle.write(line)
            handle.write("\n")
            written += 1
    os.replace(temp_path, output_path)
    return written


def print_stats(buffers: Sequence[DatasetBuffer], total_size: int) -> None:
    print("\nMixing statistics")
    print(
        "dataset_path\toriginal_count\tsampled_count\ttarget_ratio\tactual_ratio\tupsample_or_downsample"
    )
    for buffer in buffers:
        actual_ratio = buffer.sampled_count / total_size if total_size else 0.0
        print(
            f"{buffer.spec.path}\t"
            f"{buffer.original_count}\t"
            f"{buffer.sampled_count}\t"
            f"{buffer.spec.ratio:.6f}\t"
            f"{actual_ratio:.6f}\t"
            f"{sampling_mode(buffer.original_count, buffer.sampled_count)}"
        )


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.total_size is not None and args.total_size <= 0:
        raise ValueError("--total-size must be > 0 when provided")

    specs: List[InputSpec] = list(args.input)
    normalize_ratios(specs)

    buffers: List[DatasetBuffer] = []
    for spec in specs:
        lines = load_dataset(spec.path, validate_json=args.validate_json)
        buffers.append(
            DatasetBuffer(spec=spec, lines=lines, original_count=len(lines))
        )

    total_size = args.total_size if args.total_size is not None else infer_total_size(buffers)
    sampled_counts = allocate_sample_counts(total_size, specs)

    rng = random.Random(args.seed)
    mixed_lines: List[str] = []
    for buffer, sampled_count in zip(buffers, sampled_counts):
        buffer.sampled_count = sampled_count
        mixed_lines.extend(sample_lines(buffer.lines, sampled_count, rng))

    if args.shuffle:
        rng.shuffle(mixed_lines)

    ensure_output_parent(Path(args.output))
    written = write_output(Path(args.output), mixed_lines)

    print(f"Output file: {args.output}")
    print(f"Total requested size: {total_size}")
    print(f"Total written lines: {written}")
    print(
        "Reminder: keep all roles declared in your training YAML, especially "
        "conversation_sender_value_map and conversation_sender_mask."
    )

    if args.print_stats:
        print_stats(buffers, total_size)


if __name__ == "__main__":
    main()
