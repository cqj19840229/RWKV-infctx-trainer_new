"""
Convert all Excel files in a directory into one JSONL training file.
"""

import argparse
import json
from collections import OrderedDict
from pathlib import Path
from typing import Iterable, Optional, Union

import pandas as pd


EXCEL_SUFFIXES = {".xlsx", ".xls", ".xlsm"}


def normalize_cell(value: object) -> str:
    """Convert an Excel cell to a trimmed string without turning NaN into text."""
    if pd.isna(value):
        return ""
    return str(value).strip()


def resolve_column(
    df: pd.DataFrame,
    requested: Optional[str],
    fallback_index: int,
) -> Union[str, int]:
    if requested is not None:
        if requested in df.columns:
            return requested
        try:
            index = int(requested)
        except ValueError as exc:
            raise ValueError(
                f"Column '{requested}' was not found. Available columns: "
                f"{df.columns.tolist()}"
            ) from exc
        if index < 0 or index >= len(df.columns):
            raise ValueError(
                f"Column index {index} is out of range. "
                f"The file has {len(df.columns)} columns."
            )
        return df.columns[index]

    preferred_name = "A" if fallback_index == 0 else "B"
    if preferred_name in df.columns:
        return preferred_name
    if len(df.columns) <= fallback_index:
        raise ValueError("The Excel file must contain at least two columns.")
    return df.columns[fallback_index]


def read_grouped_rows(
    excel_path: Path,
    a_column: Optional[str],
    b_column: Optional[str],
    no_header: bool,
) -> OrderedDict[str, list[str]]:
    df = pd.read_excel(excel_path, header=None if no_header else 0, dtype=object)
    a_key = resolve_column(df, a_column, 0)
    b_key = resolve_column(df, b_column, 1)

    grouped: OrderedDict[str, list[str]] = OrderedDict()
    seen_by_a: dict[str, set[str]] = {}

    for a_value, b_value in zip(df[a_key], df[b_key]):
        a_text = normalize_cell(a_value)
        b_text = normalize_cell(b_value)
        if not a_text:
            continue

        if a_text not in grouped:
            grouped[a_text] = []
            seen_by_a[a_text] = set()

        if b_text and b_text not in seen_by_a[a_text]:
            grouped[a_text].append(b_text)
            seen_by_a[a_text].add(b_text)

    return grouped


def find_excel_files(input_dir: Path, recursive: bool) -> list[Path]:
    iterator = input_dir.rglob("*") if recursive else input_dir.iterdir()
    return sorted(
        (
            path
            for path in iterator
            if path.is_file()
            and path.suffix.lower() in EXCEL_SUFFIXES
            and not path.name.startswith("~$")
        ),
        key=lambda path: str(path).lower(),
    )


def directory_excel_to_jsonl(
    input_dir: Path,
    output_path: Path,
    a_column: Optional[str] = None,
    b_column: Optional[str] = None,
    no_header: bool = False,
    recursive: bool = False,
) -> int:
    if not input_dir.is_dir():
        raise NotADirectoryError(f"Input directory does not exist: {input_dir}")

    excel_files = find_excel_files(input_dir, recursive)
    if not excel_files:
        raise FileNotFoundError(f"No Excel files found in: {input_dir}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    record_count = 0

    with output_path.open("w", encoding="utf-8") as output_file:
        for excel_path in excel_files:
            file_name = excel_path.stem
            grouped = read_grouped_rows(
                excel_path=excel_path,
                a_column=a_column,
                b_column=b_column,
                no_header=no_header,
            )

            for a_text, b_values in grouped.items():
                joined_b = ";".join(b_values)
                b_content = f"['{joined_b}']"
                record = {
                    "text": [
                        {
                            "role": "system",
                            "content": f"smiles2{file_name}",
                        },
                        {"role": "smiles", "content": a_text},
                        {"role": file_name, "content": b_content},
                    ]
                }
                output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                record_count += 1

            print(
                f"Processed {excel_path.name}: "
                f"{len(grouped)} unique A values"
            )

    print(f"Wrote {record_count} records to {output_path}")
    return record_count

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert Excel files in a directory into one JSONL file."
    )
    parser.add_argument("input_dir", help="Directory containing Excel files")
    parser.add_argument("output_path", help="Output JSONL path")
    parser.add_argument(
        "--a-column",
        default=None,
        help="A column header or zero-based column index; default: A or first column",
    )
    parser.add_argument(
        "--b-column",
        default=None,
        help="B column header or zero-based column index; default: B or second column",
    )
    parser.add_argument(
        "--no-header",
        action="store_true",
        help="Treat the first Excel row as data instead of column headers",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Also read Excel files in subdirectories",
    )
    return parser


def main(argv: Optional[Iterable[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    script_dir = Path(__file__).resolve().parent
    input_dir = Path(args.input_dir).expanduser()
    output_path = Path(args.output_path).expanduser()

    if not input_dir.is_absolute():
        input_dir = script_dir / input_dir
    if not output_path.is_absolute():
        output_path = script_dir / output_path

    directory_excel_to_jsonl(
        input_dir=input_dir.resolve(),
        output_path=output_path.resolve(),
        a_column=args.a_column,
        b_column=args.b_column,
        no_header=args.no_header,
        recursive=args.recursive,
    )


if __name__ == "__main__":
    main()
