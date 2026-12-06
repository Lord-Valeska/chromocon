"""Fail closed if the active R6H registry does not match the tree.

This script checks paths only. It does not open held-out coordinates and it
does not deserialize npz object arrays.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path("/data/projects/VirtualGenome/chromocon")
REG = ROOT / "states/r6h"


def main() -> None:
    missing = []
    with (REG / "valid_assets.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 138:
        raise SystemExit(f"expected 138 registry rows, found {len(rows)}")
    keys = [(row["cell_key"], row["chromosome"], row["copy"]) for row in rows]
    if len(set(keys)) != 138:
        raise SystemExit("registry keys are not unique")
    for row in rows:
        for field, value in row.items():
            if field.endswith("_path") and value and not (ROOT / value).is_file():
                missing.append(value)
    present_invalid = []
    with (REG / "invalid_assets.csv").open() as handle:
        invalid_rows = list(csv.DictReader(handle))
    for row in invalid_rows:
        if (ROOT / row["path"]).exists():
            present_invalid.append(row["path"])
    if missing or present_invalid:
        print("MISSING", missing)
        print("INVALID_STILL_PRESENT", present_invalid)
        raise SystemExit(1)
    print(f"REGISTRY_OK rows={len(rows)} invalid={len(invalid_rows)}")


if __name__ == "__main__":
    main()
