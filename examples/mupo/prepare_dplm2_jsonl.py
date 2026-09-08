#!/usr/bin/env python3
"""Convert the existing DPLM2 JSONL into a verl-compatible dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input_jsonl")
    parser.add_argument("output_path", help="Destination ending in .jsonl or .parquet")
    parser.add_argument("--limit", type=int, default=-1)
    args = parser.parse_args()
    rows = []
    with Path(args.input_jsonl).open() as handle:
        for line_number, line in enumerate(handle):
            if 0 <= args.limit <= line_number:
                break
            item = json.loads(line)
            messages = item.get("messages")
            if not messages:
                raise ValueError(f"missing messages at line {line_number + 1}")
            rows.append(
                {
                    "prompt": messages,
                    "data_source": "dplm2_solution_exact",
                    "reward_model": {"ground_truth": item.get("solution", "")},
                    "extra_info": {"seq": item.get("seq", ""), "sample_id": item.get("sample_id", str(line_number))},
                }
            )
    if not rows:
        raise ValueError("input JSONL produced no rows")
    output = Path(args.output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.suffix == ".jsonl":
        with output.open("w") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    elif output.suffix == ".parquet":
        import pandas as pd

        pd.DataFrame(rows).to_parquet(output, index=False)
    else:
        raise ValueError("output path must end in .jsonl or .parquet")
    print(f"wrote {len(rows)} rows to {output}")


if __name__ == "__main__":
    main()
