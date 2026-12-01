#!/usr/bin/env python3
"""Recreate Tianyou's 9,684-row training order from frozen eligible indices.

The four excluded source rows were recorded in LFM3_DUAL_LLM_FULL_RESULTS.md.
No Qwen model or tokenizer is loaded on PACE.
"""
import argparse
import hashlib
import json
import random
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "Code-A1/code/rl/train_data/kodcode_hard_dual_model_training_data_mix.parquet"
SOURCE_SHA256 = "063b8c5bcbf546478346bc0ee1ee5fb18bee1093deb00d3eae6ccadf30c970c3"
EXCLUDED = (5370, 7641, 8633, 8853)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/study/train_full.parquet")
    args = parser.parse_args()
    actual_sha = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    if actual_sha != SOURCE_SHA256:
        raise ValueError(f"KodCode source changed: {actual_sha}")
    source = pq.read_table(SOURCE)
    if source.num_rows != 9688:
        raise ValueError(f"Expected 9,688 source rows, got {source.num_rows}")
    indices = [i for i in range(source.num_rows) if i not in EXCLUDED]
    random.Random(42).shuffle(indices)
    full = source.take(pa.array(indices, type=pa.int64()))
    if full.num_rows != 9684:
        raise AssertionError(full.num_rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    pq.write_table(full, args.output)
    print(json.dumps({"output": str(args.output), "rows": full.num_rows,
                      "source_sha256": actual_sha, "excluded_source_indices": EXCLUDED,
                      "seed": 42, "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest()}))


if __name__ == "__main__":
    main()
