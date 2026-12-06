"""Short-interval consistency, studied inside the iterative homolog QC.

Does not write the official clean files and does not use held-out accuracy
to choose a threshold.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/data/projects/VirtualGenome/chromocon")
sys.path[:0] = [str(ROOT / "research/homolog"), str(ROOT)]

from homolog_method import A_DETOUR, DETOUR_T, SIGMA_DETOUR, detour_scores  # noqa: E402
from model.iterative_homolog import assign_inliers, filter_chromosome  # noqa: E402

QC = ROOT / "reports/task1/r5i_new_homolog_filter_step0/data/qc_rows.parquet"
OUT = ROOT / "research/homolog/short_interval_qc/evidence"
XY = 221.87 / 2048
Z = 0.3


def link_z(p, q):
    g = abs(float(q["pos"]) - float(p["pos"])) / 1e6
    d = math.hypot(float(p["x"]) - float(q["x"]), float(p["y"]) - float(q["y"]), float(p["z"]) - float(q["z"]))
    z = d / math.sqrt(A_DETOUR * A_DETOUR * g + SIGMA_DETOUR * SIGMA_DETOUR)
    return g, d, z


def edges_from_labels(points, labels):
    found = []
    for copy in (0, 1):
        chain = [i for i, label in enumerate(labels) if label == copy]
        for a, b in zip(chain, chain[1:]):
            g, d, z = link_z(points[a], points[b])
            found.append({
                "i": a, "j": b,
                "g_mb": g, "dg_bp": int(round(g * 1e6)), "d_um": d, "z2": z * z,
                "rho": d / g if g > 0 else float("inf"),
                "row_a": points[a].get("row_id"), "row_b": points[b].get("row_id"),
            })
    return found


def decide(points, labels, delete_edge=False):
    """One pass of both evidences. Deletes at most one point.

    Detour deletion is unchanged: S > 10. A short edge with a large
    micrometre-per-megabase ratio is recorded and not deleted. An edge
    whose own z^2 exceeds 10 is deletable only when one endpoint carries
    at least 1.0 more detour score than the other; otherwise it is ambiguous.
    """
    scores = detour_scores(points, labels)
    edges = edges_from_labels(points, labels)
    notes = []
    best = -1
    best_key = None
    for index, label in enumerate(labels):
        if label < 2 and scores[index] > DETOUR_T and (best < 0 or scores[index] > scores[best]):
            best = index
            best_key = ("detour", float(scores[index]))
    for edge in edges:
        if edge["g_mb"] < 0.25 and edge["rho"] > 10.0:
            notes.append({**edge, "action": "AMBIGUOUS_REPRESENTATION", "reason": "SHORT_INTERVAL_RATE_NOT_AN_OBSERVATION_DELETION"})
        if edge["z2"] <= DETOUR_T:
            continue
        sa, sb = scores[edge["i"]], scores[edge["j"]]
        if abs(sa - sb) < 1.0 or not delete_edge:
            notes.append({**edge, "action": "AMBIGUOUS_PAIR", "reason": "EDGE_Z2_ABOVE_T_NOT_USED_FOR_DELETION", "S_a": sa, "S_b": sb})
            continue
        chosen = edge["i"] if sa > sb else edge["j"]
        key = ("edge", max(sa, sb))
        if best < 0 or key[1] > best_key[1]:
            best = chosen
            best_key = key
    return best, notes, scores


def joint_filter(points, chrom):
    """Iterate assignment and both evidences, then assign the kept points once more."""
    ordered = sorted(points, key=lambda item: (float(item["pos"]), int(item.get("amp", 0)), str(item.get("row_id", ""))))
    for item in ordered:
        item["chr"] = str(chrom)
    base = filter_chromosome(ordered, chrom)
    ordered = base["points"]
    labels = list(base["result"]["lab"])
    scale = float(base["scale"])
    extra = []
    rounds = 0
    while rounds < len(ordered):
        chosen, notes, _scores = decide(ordered, labels, delete_edge=False)
        extra.extend(notes)
        if chosen < 0:
            break
        labels[chosen] = 2
        kept = [ordered[i] for i, label in enumerate(labels) if label < 2]
        if not kept:
            break
        again = filter_chromosome(kept, chrom)
        # map the reassignment back onto the original indices
        new_labels = [2] * len(ordered)
        cursor = 0
        for index, label in enumerate(labels):
            if label == 2 and index != chosen and ordered[index].get("row_id") not in {p.get("row_id") for p in kept}:
                continue
        rebuilt = {point["row_id"]: label for point, label in zip(again["points"], again["result"]["lab"])}
        for index, point in enumerate(ordered):
            new_labels[index] = 2 if point["row_id"] not in rebuilt else int(rebuilt[point["row_id"]])
        labels = new_labels
        scale = float(again["scale"])
        rounds += 1
    kept_points = [ordered[i] for i, label in enumerate(labels) if label < 2]
    final = assign_inliers(kept_points, chrom) if kept_points else None
    return {"base": base, "labels": labels, "scale": scale, "notes": extra, "final": final, "rounds": rounds, "points": ordered}


def distribution(qc: pd.DataFrame) -> pd.DataFrame:
    inn = qc[qc.method2_outlier == 0]
    rows = []
    for (cell, chrom, copy), part in inn.groupby(["cell_key", "chr_name", "homolog_copy_qc"]):
        part = part.sort_values(["hg38_pos", "amp_ind"])
        rec = list(part.itertuples(index=False))
        for a, b in zip(rec, rec[1:]):
            g = (b.hg38_pos - a.hg38_pos) / 1e6
            d = math.hypot(a.x_um - b.x_um, a.y_um - b.y_um, a.z_um - b.z_um)
            z2 = (d / math.sqrt(A_DETOUR ** 2 * g + SIGMA_DETOUR ** 2)) ** 2
            rows.append({
                "cell": cell, "chrom": chrom, "copy": int(copy),
                "dg_bp": int(b.hg38_pos - a.hg38_pos), "d_um": d, "z2": z2,
                "rho": d / g if g else float("inf"),
                "row_a": a.row_id, "row_b": b.row_id,
                "role_a": a.task1_role, "role_b": b.task1_role,
                "chain": "clean_qc",
            })
    fit = inn[inn.task1_role == "FIT"]
    for (cell, chrom, copy), part in fit.groupby(["cell_key", "chr_name", "homolog_copy_qc"]):
        part = part.sort_values(["hg38_pos", "amp_ind"])
        rec = list(part.itertuples(index=False))
        for a, b in zip(rec, rec[1:]):
            g = (b.hg38_pos - a.hg38_pos) / 1e6
            d = math.hypot(a.x_um - b.x_um, a.y_um - b.y_um, a.z_um - b.z_um)
            z2 = (d / math.sqrt(A_DETOUR ** 2 * g + SIGMA_DETOUR ** 2)) ** 2
            rows.append({
                "cell": cell, "chrom": chrom, "copy": int(copy),
                "dg_bp": int(b.hg38_pos - a.hg38_pos), "d_um": d, "z2": z2,
                "rho": d / g if g else float("inf"),
                "row_a": a.row_id, "row_b": b.row_id,
                "role_a": "FIT", "role_b": "FIT",
                "chain": "fit_only",
            })
    return pd.DataFrame(rows)


def bin_table(edges: pd.DataFrame) -> list[dict]:
    bins = [0, 10_000, 50_000, 100_000, 250_000, 500_000, 1_000_000, 2_000_000, 10_000_000, 10**12]
    names = ["<10kb", "10-50kb", "50-100kb", "100-250kb", "250-500kb", "0.5-1Mb", "1-2Mb", "2-10Mb", ">10Mb"]
    edges = edges.copy()
    edges["bin"] = pd.cut(edges.dg_bp, bins, right=False, labels=names)
    out = []
    for name, part in edges.groupby("bin", observed=True):
        out.append({
            "bin": str(name), "n": int(len(part)),
            "d_median": float(part.d_um.median()),
            "d_q95": float(part.d_um.quantile(0.95)),
            "d_max": float(part.d_um.max()),
            "z2_gt_10": int((part.z2 > 10).sum()),
            "rho_gt_10": int((part.rho > 10).sum()),
            "rho_gt_20": int((part.rho > 20).sum()),
        })
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    qc = pd.read_parquet(QC)
    edges = distribution(qc)
    edges.to_parquet(OUT / "edges.parquet", index=False)
    clean = edges[edges.chain == "clean_qc"]
    fit_edges = edges[edges.chain == "fit_only"]
    summary = {
        "xy_um": XY,
        "z_um": Z,
        "sigma_floor_um": SIGMA_DETOUR,
        "a_detour": A_DETOUR,
        "detour_t": DETOUR_T,
        "clean_edges": bin_table(clean),
        "fit_edges": bin_table(fit_edges),
        "clean_rho_gt_10_short": int(((clean.dg_bp < 250_000) & (clean.rho > 10)).sum()),
        "clean_short_d_max": float(clean.loc[clean.dg_bp < 250_000, "d_um"].max()),
        "clean_z2_gt_10": int((clean.z2 > 10).sum()),
        "clean_z2_gt_10_short": int(((clean.z2 > 10) & (clean.dg_bp < 250_000)).sum()),
        "fit_rho_gt_5": int((fit_edges.rho > 5).sum()),
        "fit_rho_gt_20": int((fit_edges.rho > 20).sum()),
    }
    # Joint loop on every chromosome that carries a short representation flag or a z^2>10 edge.
    flagged_keys = set(zip(
        clean.loc[(clean.dg_bp < 250_000) & (clean.rho > 10), "cell"],
        clean.loc[(clean.dg_bp < 250_000) & (clean.rho > 10), "chrom"],
    )) | set(zip(clean.loc[clean.z2 > 10, "cell"], clean.loc[clean.z2 > 10, "chrom"]))
    results = []
    for cell, chrom in sorted(flagged_keys):
        part = qc[(qc.cell_key == cell) & (qc.chr_name == chrom)]
        points = [{
            "cell": row.cell_key, "chr": chrom, "amp": int(row.amp_ind),
            "pos": float(row.hg38_pos), "x": float(row.x_um), "y": float(row.y_um), "z": float(row.z_um),
            "row_id": row.row_id,
        } for row in part.itertuples(index=False)]
        out = joint_filter(points, chrom)
        official = part.set_index("row_id")
        base_lab = {point["row_id"]: int(label) for point, label in zip(out["base"]["points"], out["base"]["result"]["lab"])}
        match = all(int(official.loc[rid, "homolog_copy_qc"]) == lab for rid, lab in base_lab.items() if lab < 2 and int(official.loc[rid, "method2_outlier"]) == 0)
        removed_match = all((lab == 2) == (int(official.loc[point["row_id"], "method2_outlier"]) == 1) for point, lab in zip(out["base"]["points"], out["base"]["result"]["lab"]))
        final_ok = True
        if out["final"] is not None:
            final_map = {point["row_id"]: int(label) for point, label in zip(out["final"]["points"], out["final"]["lab"])}
            kept = [rid for rid, lab in base_lab.items() if lab < 2]
            missing = [rid for rid in kept if rid not in final_map]
            a = [base_lab[rid] for rid in kept if rid in final_map]
            b = [final_map[rid] for rid in kept if rid in final_map]
            same = a == b and not missing
            flipped = bool(a) and not missing and set(a) <= {0, 1} and all(x != y for x, y in zip(a, b))
            final_ok = same or flipped
        results.append({
            "cell": cell, "chrom": chrom, "n": len(points),
            "official_outlier_match": bool(removed_match),
            "official_label_match_without_flip_check": bool(match),
            "extra_rounds": int(out["rounds"]),
            "representation_flags": int(sum(note["action"] == "AMBIGUOUS_REPRESENTATION" for note in out["notes"])),
            "ambiguous_edges": int(sum(note["action"] == "AMBIGUOUS_PAIR" for note in out["notes"])),
            "final_assignment_consistent": bool(final_ok),
        })
        print(cell, chrom, "match", removed_match, "rounds", out["rounds"], "flags", results[-1]["representation_flags"], flush=True)
    summary["joint_groups"] = results
    summary["joint_groups_n"] = len(results)
    summary["joint_outlier_mismatches"] = int(sum(not row["official_outlier_match"] for row in results))
    summary["joint_extra_rounds"] = int(sum(row["extra_rounds"] for row in results))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in summary if k != "joint_groups"}, indent=2))


if __name__ == "__main__":
    main()
