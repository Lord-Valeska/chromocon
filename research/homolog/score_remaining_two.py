#!/usr/bin/env python3
"""Score the two new step0 arms after their mapping files are on disk.

FIT + method2 drops held-out loci that method2_all28_valid.csv marks as outliers.
All-valid + original scores the contract held-out table, including loci used as anchors.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pandas as pd

ROOT = Path("/data/projects/VirtualGenome/chromocon")
HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("score_method2", HERE / "score_method2_step0.py")
score = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(score)

OUT = HERE / "remaining_two_eval"
FIT_ARM = HERE / "fit_method2_step0"
ALL_ARM = HERE / "allvalid_original_step0"
CACHE = HERE / "method2_all28_valid.csv"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fit = pd.read_parquet(score.FIT, columns=["cell_key", "amp_ind", "chr_name", "hg38_pos", "x_um", "y_um", "z_um"])
    meta = pd.read_parquet(ROOT / "prepared/pgp1/anchors_all.parquet", columns=["cell_key", "amp_ind", "chr_name", "hg38_pos", "mle_cluster"])
    fit = fit.merge(meta, on=["cell_key", "amp_ind", "chr_name", "hg38_pos"], how="left", validate="one_to_one")
    genome = score.build_genome()
    arms = {"fit_method2_step0": score.load_cells(FIT_ARM), "allvalid_original_step0": score.load_cells(ALL_ARM)}
    maps = {}
    for name, blobs in arms.items():
        table = score.mapping_table(blobs, fit, genome)
        path = OUT / f"mapping_{name}.csv"
        table.to_csv(path, index=False)
        digest = score.sha256(path)
        (OUT / f"mapping_{name}.sha256").write_text(digest + "\n")
        maps[name] = {(row.cell_key, row.chr_name): row.map for row in table.itertuples()}
        print("MAP", name, digest, flush=True)
    held = pd.read_parquet(score.HELDOUT, columns=["row_id", "cell_key", "amp_ind", "chr_name", "hg38_pos", "x_um", "y_um", "z_um"])
    labels = pd.read_parquet(ROOT / "prepared/pgp1/anchors_all.parquet", columns=["cell_key", "amp_ind", "chr_name", "hg38_pos", "mle_cluster"])
    held = held.merge(labels, on=["cell_key", "amp_ind", "chr_name", "hg38_pos"], how="left", validate="one_to_one")
    cache = pd.read_csv(CACHE, keep_default_na=False)
    cache["amp_ind"] = cache.amp_ind.astype(int)
    cache["hg38_pos"] = cache.hg38_pos.astype(float).round().astype("int64")
    outliers = cache.loc[cache.method2_outlier.astype(str) == "1", ["cell_key", "chr_name", "amp_ind", "hg38_pos"]]
    held["hg38_pos"] = held.hg38_pos.astype(float).round().astype("int64")
    held["amp_ind"] = held.amp_ind.astype(int)
    tagged = held.merge(outliers.assign(is_outlier=1), on=["cell_key", "chr_name", "amp_ind", "hg38_pos"], how="left")
    held_fit_method2 = tagged[tagged.is_outlier.fillna(0).astype(int) == 0].drop(columns=["is_outlier"])
    sigma = json.loads(score.SIGMA.read_text())
    summary = {
        "fit_method2_heldout_rows": int(len(held)),
        "fit_method2_heldout_after_outlier_removal": int(len(held_fit_method2)),
        "heldout_outliers_removed": int(len(held) - len(held_fit_method2)),
        "arms": {},
    }
    tables = {"fit_method2_step0": held_fit_method2, "allvalid_original_step0": held}
    for name, blobs in arms.items():
        scored = score.score_arm(name, blobs, tables[name], maps[name], genome, sigma)
        scored["rows"].to_csv(OUT / f"per_locus_{name}.csv", index=False)
        summary["arms"][name] = {key: value for key, value in scored.items() if key != "rows"}
        print("SCORE", name, json.dumps(summary["arms"][name]["labeled_direct"]), flush=True)
    (OUT / "comparison.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
