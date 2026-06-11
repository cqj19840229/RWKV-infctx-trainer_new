"""
Convert an Excel file into JSONL records for the RWKV training format.
"""

import argparse
import json
import os
import sys
from typing import Iterable, Optional

import pandas as pd

INPUT_FILE = "test.xlsx"
OUTPUT_FILE = "output.jsonl"


def excel_to_jsonl(
    input_path: str,
    output_path: str,
    smiles_col: str = "SMILES",
    indication_col: str = "indication_raw",
) -> None:
    df = pd.read_excel(input_path)

    print(f"Read {len(df)} rows")
    print(f"Columns: {df.columns.tolist()}")

    if smiles_col not in df.columns:
        raise ValueError(f"Missing column '{smiles_col}', available columns: {df.columns.tolist()}")
    if indication_col not in df.columns:
        raise ValueError(f"Missing column '{indication_col}', available columns: {df.columns.tolist()}")

    grouped = (
        df.groupby(smiles_col, dropna=False)[indication_col]
        .apply(lambda values: list(dict.fromkeys(str(v) for v in values if pd.notna(v))))
        .reset_index()
    )
    grouped.columns = [smiles_col, indication_col]

    print(f"Deduplicated into {len(grouped)} unique SMILES records")

    with open(output_path, "w", encoding="utf-8") as handle:
        for _, row in grouped.iterrows():
            smiles = str(row[smiles_col]) if pd.notna(row[smiles_col]) else ""
            indications = row[indication_col]
            record = {
                "text": [
                    {"role": "system", "content": "SM2PROP"},
                    {"role": "user", "content": smiles},
                    {"role": "assistant", "content": ",".join(indications)},
                ]
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Wrote {len(grouped)} records to {output_path}")


def parse_key_value_args(raw_args: Iterable[str]) -> dict:
    parsed = {}
    for arg in raw_args:
        if "=" not in arg:
            raise ValueError(
                f"Unsupported argument '{arg}'. Use --input_path ... or input_path=..."
            )
        key, value = arg.split("=", 1)
        parsed[key.lstrip("-")] = value
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Convert an Excel file into JSONL.")
    parser.add_argument("--input_path", default=None, help="Path to the input Excel file")
    parser.add_argument("--output_path", default=None, help="Path to the output JSONL file")
    parser.add_argument("--smiles_col", default="SMILES", help="Column name for SMILES")
    parser.add_argument(
        "--indication_col",
        default="indication_raw",
        help="Column name for indication text",
    )
    return parser


def parse_args(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
    parser = build_parser()
    argv = list(argv) if argv is not None else sys.argv[1:]

    if argv and all("=" in arg and not arg.startswith("--") for arg in argv):
        defaults = {
            "input_path": None,
            "output_path": None,
            "smiles_col": "SMILES",
            "indication_col": "indication_raw",
        }
        defaults.update(parse_key_value_args(argv))
        return argparse.Namespace(**defaults)

    return parser.parse_args(argv)


def main(argv: Optional[Iterable[str]] = None) -> None:
    args = parse_args(argv)
    script_dir = os.path.dirname(os.path.abspath(__file__))

    input_path = args.input_path or os.path.join(script_dir, INPUT_FILE)
    output_path = args.output_path or os.path.join(script_dir, OUTPUT_FILE)

    excel_to_jsonl(
        input_path=input_path,
        output_path=output_path,
        smiles_col=args.smiles_col,
        indication_col=args.indication_col,
    )
    print("Conversion completed")


if __name__ == "__main__":
    main()
