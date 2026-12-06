"""Reassign all valid anchors, split FIT/held-out with the Task1 rule, build step0.

Reference chromosomes are numbered so their rows match method2_assignments.csv.
Held-out coordinates are not used while building curves.
"""

from __future__ import annotations

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path("/data/projects/VirtualGenome/chromocon")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "reports/round4/task1_local_interpolation_split_v1/scripts"))
from homolog_method import best_scale, chr_num, js_num
from task1_rules import assign_all

WORKERS = 16
REFERENCE = HERE / "method2_assignments.csv"
OUT_ASSIGN = HERE / "method2_all28_valid.csv"
HEADER = (
    "cell_key,chr_name,amp_ind,hg38_pos,x_um,y_um,z_um,homolog_copy_method2,method2_outlier,"
    "method2_P_A,method2_confidence,method2_detour_score,chain_scale_um,method2_search"
)


def valid_anchors() -> pd.DataFrame:
    summary_cells = json.loads((HERE / "summary.json").read_text())["cells"]
    columns = ["cell_key", "cell_id", "amp_ind", "chr_name", "hg38_pos", "valid_primary", "x_um", "y_um", "z_um", "mle_cluster"]
    frame = pd.read_parquet(ROOT / "prepared/pgp1/anchors_all.parquet", columns=columns)
    frame = frame[frame.cell_key.isin(summary_cells) & frame.valid_primary.astype(bool)].copy()
    if len(frame) != 8464 or frame.cell_key.nunique() != 28:
        raise SystemExit(f"valid anchors {len(frame)} cells {frame.cell_key.nunique()}")
    frame["amp_ind"] = frame.amp_ind.astype(int)
    frame["hg38_pos"] = frame.hg38_pos.astype(np.int64)
    frame["row_id"] = frame.cell_key + "|" + frame.chr_name + "|" + frame.amp_ind.astype(str) + "|" + frame.hg38_pos.astype(str)
    return frame


def reference_labels() -> dict:
    labels = {}
    for row in pd.read_csv(REFERENCE, keep_default_na=False).itertuples(index=False):
        labels[(row.cell_key, row.chr_name, int(row.amp_ind), int(float(row.hg38_pos)))] = row.homolog_copy_method2
    return labels


def groups_from(frame: pd.DataFrame, known: dict) -> list[list[dict]]:
    groups = []
    for (cell, chrom), part in frame.groupby(["cell_key", "chr_name"], sort=False):
        points = []
        for row in part.itertuples(index=False):
            key = (cell, chrom, int(row.amp_ind), int(row.hg38_pos))
            text = known.get(key, "")
            points.append({
                "cell": cell, "chr": chrom, "amp": int(row.amp_ind), "pos": float(row.hg38_pos),
                "x": float(row.x_um), "y": float(row.y_um), "z": float(row.z_um),
                "h": int(float(text)) if text != "" else None,
                "row_id": row.row_id,
            })
        points.sort(key=lambda item: (item["pos"], item["amp"]))
        groups.append(points)
    groups.sort(key=lambda pts: (chr_num(pts[0]["chr"]), pts[0]["cell"]))
    return groups


def run_group(points):
    scale, result = best_scale(points, False)
    return points, scale, result


def format_group(points, scale, result) -> list[str]:
    labels = result["lab"]
    labeled = [index for index, label in enumerate(labels) if label < 2 and points[index]["h"] is not None]
    agree = sum(points[index]["h"] == labels[index] for index in labeled)
    flip = agree < len(labeled) - agree
    lines = []
    for index, point in enumerate(points):
        label = labels[index]
        outlier = label == 2
        score = result["removed"][index] if outlier else result["scores"][index]
        lines.append(",".join([
            point["cell"], point["chr"], str(point["amp"]), js_num(point["pos"]), js_num(point["x"]),
            js_num(point["y"]), js_num(point["z"]),
            "" if outlier else str(1 - label if flip else label),
            "1" if outlier else "0",
            "" if outlier else f"{result['pA'][index]:.4f}",
            "" if outlier else f"{result['conf'][index]:.4f}",
            f"{score:.4f}", f"{scale:.2f}", result["search"],
        ]))
    return lines


def verify(lines: list[str], frame: pd.DataFrame) -> dict:
    produced = {tuple(line.split(",")[:4]): line for line in lines}
    missing, same_set_bad, changed_because_extra = [], [], []
    grouped = {}
    for line in REFERENCE.read_text().splitlines()[1:]:
        cell, chrom, amp, pos = line.split(",")[:4]
        grouped.setdefault((cell, chrom), []).append((amp, pos, line))
    for (cell, chrom), rows in grouped.items():
        valid_n = int(((frame.cell_key == cell) & (frame.chr_name == chrom)).sum())
        extra = valid_n - len(rows)
        for amp, pos, line in rows:
            got = produced.get((cell, chrom, amp, pos))
            if got is None:
                missing.append((cell, chrom, amp, pos))
            elif got != line and extra == 0:
                same_set_bad.append((cell, chrom, amp, pos))
            elif got != line:
                changed_because_extra.append((cell, chrom, amp, pos))
    if missing or same_set_bad:
        raise SystemExit(f"reference mismatch missing={len(missing)} same_set={len(same_set_bad)} first={(missing or same_set_bad)[0]}")
    return {"changed_rows_with_extra_valid_anchors": len(changed_because_extra)}


def split_roles(frame: pd.DataFrame, lines: list[str]) -> pd.DataFrame:
    assigned = pd.read_csv(pd.io.common.StringIO("\n".join([HEADER, *lines])), keep_default_na=False)
    assigned["amp_ind"] = assigned.amp_ind.astype(int)
    assigned["hg38_pos"] = assigned.hg38_pos.astype(float).round().astype(np.int64)
    merged = frame.merge(
        assigned[["cell_key", "chr_name", "amp_ind", "hg38_pos", "homolog_copy_method2", "method2_outlier"]],
        on=["cell_key", "chr_name", "amp_ind", "hg38_pos"],
        how="left",
        validate="one_to_one",
    )
    if merged.method2_outlier.isna().any() or (merged.method2_outlier == "").any():
        raise SystemExit("assignment join missed rows")
    kept = merged[merged.method2_outlier.astype(str) == "0"].copy()
    payload = [
        {"row_id": row.row_id, "cell": row.cell_key, "chrom": row.chr_name, "pos": int(row.hg38_pos)}
        for row in kept.itertuples(index=False)
    ]
    roles = assign_all(payload)["roles"]
    kept["task1_role"] = kept.row_id.map(roles)
    if kept.task1_role.isna().any():
        raise SystemExit("Task1 role missing")
    return kept


def main() -> None:
    frame = valid_anchors()
    groups = groups_from(frame, reference_labels())
    print(f"groups {len(groups)}", flush=True)
    lines = []
    with Pool(WORKERS) as pool:
        for index, (points, scale, result) in enumerate(pool.imap_unordered(run_group, groups, chunksize=1), start=1):
            lines.extend(format_group(points, scale, result))
            if index % 25 == 0 or index == len(groups):
                print(f"finished {index}/{len(groups)}", flush=True)
    lines.sort(key=lambda line: (chr_num(line.split(",")[1]), line.split(",")[0], float(line.split(",")[3]), int(line.split(",")[2])))
    report = verify(lines, frame)
    print("REFERENCE", json.dumps(report), flush=True)
    OUT_ASSIGN.write_text("\n".join([HEADER, *lines]) + "\n")
    print("REFERENCE_EXACT_MATCH", flush=True)
    kept = split_roles(frame, lines)
    fit = kept[kept.task1_role == "FIT"]
    held = kept[kept.task1_role == "HELDOUT"]
    kept.to_parquet(HERE / "refreshed_clean_anchors.parquet", index=False)
    fit.to_parquet(HERE / "refreshed_fit_xyz.parquet", index=False)
    held.drop(columns=["x_um", "y_um", "z_um"]).to_parquet(HERE / "refreshed_heldout_roles.parquet", index=False)
    summary = {
        "valid": int(len(frame)),
        "outliers": int(len(frame) - len(kept)),
        "clean": int(len(kept)),
        "fit": int(len(fit)),
        "heldout": int(len(held)),
    }
    print(json.dumps(summary), flush=True)
    (HERE / "refreshed_split_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    build_step0(fit)


def build_step0(fit: pd.DataFrame) -> None:
    import tifffile
    from build_method2_step0 import OUT, build_cell, save_cell
    from model.hierarchical_spline import build_genome

    manifest = json.loads((ROOT / "prepared/pgp1/manifest.json").read_text())
    meta = {row["cell_key"]: row for row in manifest["cells"]}
    genome = build_genome()
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("*_step0.pt"):
        old.unlink()
    usable = fit.copy()
    usable["homolog_copy"] = usable.homolog_copy_method2.astype(int)
    for key in sorted(usable.cell_key.unique()):
        mask = np.asarray(tifffile.imread(ROOT / meta[key]["nucleus_mask"]["path"])) > 0
        curves, notes = build_cell(key, usable[usable.cell_key == key], mask, genome)
        save_cell(OUT / f"{key.replace('/', '__')}_step0.pt", key, genome, curves, notes)
        print("CELL_DONE", key, flush=True)


def resume_from_assignment() -> None:
    frame = valid_anchors()
    lines = OUT_ASSIGN.read_text().splitlines()[1:]
    report = verify(lines, frame)
    print("REFERENCE", json.dumps(report), flush=True)
    kept = split_roles(frame, lines)
    fit = kept[kept.task1_role == "FIT"]
    held = kept[kept.task1_role == "HELDOUT"]
    kept.to_parquet(HERE / "refreshed_clean_anchors.parquet", index=False)
    fit.to_parquet(HERE / "refreshed_fit_xyz.parquet", index=False)
    held.drop(columns=["x_um", "y_um", "z_um"]).to_parquet(HERE / "refreshed_heldout_roles.parquet", index=False)
    summary = {"valid": int(len(frame)), "outliers": int(len(frame) - len(kept)), "clean": int(len(kept)), "fit": int(len(fit)), "heldout": int(len(held))}
    print(json.dumps(summary), flush=True)
    (HERE / "refreshed_split_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    build_step0(fit)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "from-csv":
        resume_from_assignment()
    else:
        main()
