"""Final 500 kb compartment candidate.

The only change from the previous research candidate is the expected:
every valid bin pair at a genomic separation is included, including zeros.
Mask, GC/gene-density orientation, chrY partial calls, isolated-bin
exclusion and the distance-shuffle null test are applied in this process.
No kappa is written. The frozen R6D profile is read and never overwritten.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cooler
import cooltools
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path("/data/projects/VirtualGenome/chromocon")
MCOOL = ROOT / "data/PGP1_Fibroblast/PGP1_Fibroblast_mega/PGP1_Fibroblast_mega_hg38.mcool"
FROZEN = ROOT / "reports/round6/r6d_hic500_ab_compaction_200step/evidence/hic500_compartment_profile.parquet"
OUT = ROOT / "research/compartment"
EVID = OUT / "evidence"
FIG = OUT / "figures"
CANON = [f"chr{i}" for i in range(1, 23)] + ["chrX", "chrY"]
FROZEN_SHA = "3ef1b6ef3f791d3109046203d50ff193cedb7bfc63f54a1769efe8418591d00b"
NULL_SEED = 20261124
JACKKNIFE_SEED = 20261125
N_PERM = 100
N_JACK = 30


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    mask = np.isfinite(a) & np.isfinite(b)
    if int(mask.sum()) < 5:
        return 0.0
    left, right = a[mask], b[mask]
    if np.std(left) == 0 or np.std(right) == 0:
        return 0.0
    return float(np.corrcoef(left, right)[0, 1])


def genomic_expected(sub: np.ndarray, genomic: np.ndarray, positive_only: bool) -> dict[int, float]:
    """Mean balanced contact at each genomic bin offset.

    `positive_only` drops zero contacts. The standard definition keeps them.
    """
    n = len(genomic)
    dist = np.abs(genomic[:, None] - genomic[None, :]).astype(np.int64)
    values = np.array(sub, dtype=np.float64)
    values[~np.isfinite(values)] = np.nan
    expected: dict[int, float] = {}
    for distance in range(1, int(dist.max()) + 1):
        vals = values[dist == distance]
        vals = vals[np.isfinite(vals)]
        if positive_only:
            vals = vals[vals > 0]
        if vals.size == 0:
            continue
        expected[distance] = float(vals.mean())
    return expected


def oe_from_expected(sub: np.ndarray, genomic: np.ndarray, expected: dict[int, float]) -> np.ndarray:
    n = len(genomic)
    dist = np.abs(genomic[:, None] - genomic[None, :]).astype(np.int64)
    values = np.array(sub, dtype=np.float64)
    values[~np.isfinite(values)] = np.nan
    oe = np.full((n, n), np.nan)
    for distance, mean in expected.items():
        if mean <= 0 or not np.isfinite(mean):
            continue
        sel = dist == distance
        oe[sel] = values[sel] / mean
    np.fill_diagonal(oe, 1.0)
    return oe


def pearson_oe(oe: np.ndarray) -> np.ndarray:
    filled = np.array(oe, dtype=np.float64)
    for i in range(len(filled)):
        finite = filled[i, np.isfinite(filled[i])]
        fill = float(np.median(finite)) if finite.size else 1.0
        filled[i, ~np.isfinite(filled[i])] = fill
    corr = np.corrcoef(filled)
    corr = np.nan_to_num(corr, nan=0.0)
    np.fill_diagonal(corr, 1.0)
    return corr


def decompose(corr: np.ndarray):
    values, vectors = np.linalg.eigh(corr)
    order = np.argsort(values)[::-1]
    return values[order], vectors[:, order]


def orient_gc(vector: np.ndarray, gc: np.ndarray, genes: np.ndarray):
    sign = -1.0 if safe_corr(vector, gc) < 0 else 1.0
    oriented = sign * vector
    return oriented, sign, safe_corr(oriented, gc), safe_corr(oriented, genes)


def saddle_strength(oe: np.ndarray, sign: np.ndarray, pos: np.ndarray) -> float:
    logged = np.log(np.where(oe > 0, oe, np.nan))
    sep = np.abs(pos[:, None] - pos[None, :])
    iu = np.triu_indices(len(sign), 1)
    keep = sep[iu] >= 2_000_000
    vals = logged[iu][keep]
    same = sign[iu[0]][keep] == sign[iu[1]][keep]
    finite = np.isfinite(vals)
    same = same & finite
    opposite = (~(sign[iu[0]][keep] == sign[iu[1]][keep])) & finite
    if int(same.sum()) < 10 or int(opposite.sum()) < 10:
        return float("nan")
    return float(np.mean(vals[same]) - np.mean(vals[opposite]))


def choose_pc(oe: np.ndarray, gc: np.ndarray, genes: np.ndarray, pos: np.ndarray):
    corr = pearson_oe(oe)
    values, vectors = decompose(corr)
    records = []
    for rank in range(min(3, vectors.shape[1])):
        oriented, _, gc_corr, gene_corr = orient_gc(vectors[:, rank], gc, genes)
        sign = np.where(oriented >= 0, 1, -1)
        records.append({
            "rank": rank + 1,
            "eigenvalue": float(values[rank]),
            "variance_fraction": float(values[rank] / len(gc)),
            "arm": abs(safe_corr(vectors[:, rank], pos)),
            "saddle": saddle_strength(oe, sign, pos),
            "gc_corr": gc_corr,
            "gene_corr": gene_corr,
            "vector": oriented,
        })
    pool = [row for row in records if row["arm"] < 0.75 and np.isfinite(row["saddle"]) and row["saddle"] > 0]
    chosen = max(pool, key=lambda row: row["saddle"]) if pool else None
    return chosen, records


def isolated_flags(starts: np.ndarray) -> np.ndarray:
    if len(starts) == 0:
        return np.zeros(0, dtype=bool)
    gaps = np.diff(starts.astype(np.float64))
    left = np.concatenate([[np.inf], gaps])
    right = np.concatenate([gaps, [np.inf]])
    return np.minimum(left, right) > 5_000_000


def jackknife(oe: np.ndarray, reference: np.ndarray, gc: np.ndarray, genes: np.ndarray, rng: np.random.Generator) -> float:
    n = len(reference)
    drop = max(1, n // 10)
    agree = []
    for _ in range(N_JACK):
        keep = np.ones(n, dtype=bool)
        keep[rng.choice(n, size=drop, replace=False)] = False
        if int(keep.sum()) < 15:
            continue
        _, vectors = decompose(pearson_oe(oe[np.ix_(keep, keep)]))
        oriented, _, _, _ = orient_gc(vectors[:, 0], gc[keep], genes[keep])
        ref = reference[keep]
        if safe_corr(oriented, ref) < 0:
            oriented = -oriented
        agree.append(float(np.mean(np.sign(oriented) == np.sign(ref))))
    return float(np.median(agree)) if agree else float("nan")


def permute_oe(oe: np.ndarray, dist: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = np.array(oe, dtype=np.float64, copy=True)
    iu = np.triu_indices(len(oe), 1)
    distances = dist[iu]
    values = out[iu].copy()
    for distance in np.unique(distances):
        sel = np.flatnonzero(distances == distance)
        piece = values[sel]
        finite = np.isfinite(piece)
        if int(finite.sum()) < 2:
            continue
        piece = piece.copy()
        piece[finite] = rng.permutation(piece[finite])
        values[sel] = piece
    out[iu] = values
    out[(iu[1], iu[0])] = values
    return out


def null_test(oe: np.ndarray, genomic: np.ndarray, gc: np.ndarray, genes: np.ndarray, pos: np.ndarray, rng: np.random.Generator):
    chosen, _ = choose_pc(oe, gc, genes, pos)
    if chosen is None:
        return {"observed_saddle": float("nan"), "observed_variance": float("nan"), "null_saddle_95": float("nan"), "null_variance_95": float("nan"), "n_null_saddle_ge_observed": -1, "n_null_variance_ge_observed": -1, "passed": False}
    observed_saddle = float(chosen["saddle"])
    observed_variance = float(chosen["variance_fraction"])
    dist = np.abs(genomic[:, None] - genomic[None, :]).astype(np.int64)
    saddles = []
    variances = []
    for _ in range(N_PERM):
        perm = permute_oe(oe, dist, rng)
        null_chosen, null_records = choose_pc(perm, gc, genes, pos)
        record = null_chosen if null_chosen is not None else null_records[0]
        saddles.append(record["saddle"])
        variances.append(record["variance_fraction"])
    saddles_a = np.array(saddles, dtype=float)
    variances_a = np.array(variances, dtype=float)
    finite_s = saddles_a[np.isfinite(saddles_a)]
    finite_v = variances_a[np.isfinite(variances_a)]
    return {
        "observed_saddle": observed_saddle,
        "observed_variance": observed_variance,
        "null_saddle_95": float(np.quantile(finite_s, 0.95)) if finite_s.size else float("nan"),
        "null_variance_95": float(np.quantile(finite_v, 0.95)) if finite_v.size else float("nan"),
        "n_null_saddle_ge_observed": int(np.sum(finite_s >= observed_saddle)) if finite_s.size else -1,
        "n_null_variance_ge_observed": int(np.sum(finite_v >= observed_variance)) if finite_v.size else -1,
        "passed": bool(finite_s.size and finite_v.size and observed_saddle > np.quantile(finite_s, 0.95) and observed_variance > np.quantile(finite_v, 0.95)),
    }


def cooltools_reference(clr, profile: pd.DataFrame) -> pd.DataFrame:
    view = cooltools.lib.common.make_cooler_view(clr)
    view = view[view["chrom"].isin(CANON)].reset_index(drop=True)
    expected = cooltools.expected_cis(clr, view_df=view, smooth=False, aggregate_smoothed=False, ignore_diags=0, nproc=1)
    bins = clr.bins()[:]
    track = bins[["chrom", "start", "end"]].merge(
        profile.rename(columns={"chr": "chrom", "start_bp": "start", "end_bp": "end"})[["chrom", "start", "end", "gc", "gene_count"]],
        on=["chrom", "start", "end"],
        how="left",
    )
    _, eigvec = cooltools.eigs_cis(clr, phasing_track=track[["chrom", "start", "end", "gc"]], view_df=view, n_eigs=1, ignore_diags=0, clip_percentile=0)
    rows = []
    for chrom in CANON:
        part = track[track.chrom == chrom].reset_index(drop=True)
        matrix = clr.matrix(balance=True, sparse=False).fetch(chrom)
        weight = bins[bins.chrom == chrom]["weight"].to_numpy()
        valid = np.isfinite(weight)
        idx = np.flatnonzero(valid)
        sub = np.nan_to_num(matrix[np.ix_(idx, idx)].astype(np.float64), nan=0.0)
        ours = genomic_expected(sub, idx.astype(np.int64), positive_only=False)
        ref = expected[(expected.region1 == chrom) & (expected.dist > 0)]
        rel = []
        for _, row in ref.iterrows():
            distance = int(row["dist"])
            cool = row["balanced.avg"]
            if distance not in ours or not np.isfinite(cool) or int(row["n_valid"]) < 20 or cool == 0:
                continue
            rel.append(abs(ours[distance] - float(cool)) / abs(float(cool)))
        our_oe = oe_from_expected(sub, idx.astype(np.int64), ours)
        chosen, _ = choose_pc(our_oe, part["gc"].to_numpy(dtype=float)[idx], part["gene_count"].to_numpy(dtype=float)[idx], part["start"].to_numpy()[idx].astype(float))
        our_full = np.full(len(part), np.nan)
        if chosen is not None:
            our_full[idx] = chosen["vector"]
        cool_e1 = eigvec.loc[eigvec.chrom == chrom, "E1"].to_numpy(dtype=float)
        both = np.isfinite(our_full) & np.isfinite(cool_e1)
        rows.append({
            "chrom": chrom,
            "n_distances_compared": len(rel),
            "median_rel_expected": float(np.median(rel)) if rel else float("nan"),
            "max_rel_expected": float(np.max(rel)) if rel else float("nan"),
            "pc_corr_vs_cooltools_e1": safe_corr(our_full[both], cool_e1[both]) if both.any() else float("nan"),
            "n_bins_compared": int(both.sum()),
        })
        print(chrom, "cooltools rel", rows[-1]["median_rel_expected"], "max", rows[-1]["max_rel_expected"], "pc", rows[-1]["pc_corr_vs_cooltools_e1"], flush=True)
    return pd.DataFrame(rows)


def call_definition(name: str, sub: np.ndarray, idx: np.ndarray, part: pd.DataFrame, rng_null: np.random.Generator, rng_jack: np.random.Generator):
    genomic = idx.astype(np.int64)
    gc_all = part["gc"].to_numpy(dtype=float)
    genes_all = part["gene_count"].to_numpy(dtype=float)
    starts_all = part["start_bp"].to_numpy()
    expected = genomic_expected(sub, genomic, positive_only=(name == "positive_only"))
    oe = oe_from_expected(sub, genomic, expected)
    gc = gc_all[idx]
    genes = genes_all[idx]
    pos = starts_all[idx].astype(float)
    chosen, records = choose_pc(oe, gc, genes, pos)
    isolated = isolated_flags(pos)
    label_index = np.flatnonzero(~isolated) if isolated.any() and int((~isolated).sum()) >= 15 else np.arange(len(idx))
    if isolated.any() and int((~isolated).sum()) < 15:
        label_index = np.arange(len(idx))
        isolated = np.zeros(len(idx), dtype=bool)
    oe_lab = oe[np.ix_(label_index, label_index)]
    chosen_lab, _ = choose_pc(oe_lab, gc[label_index], genes[label_index], pos[label_index])
    vector = None if chosen_lab is None else chosen_lab["vector"]
    agreement = float("nan")
    null = {"passed": False, "observed_saddle": float("nan"), "observed_variance": float("nan"), "null_saddle_95": float("nan"), "null_variance_95": float("nan"), "n_null_saddle_ge_observed": -1, "n_null_variance_ge_observed": -1}
    if vector is not None:
        agreement = jackknife(oe_lab, vector, gc[label_index], genes[label_index], rng_jack)
        null = null_test(oe_lab, genomic[label_index], gc[label_index], genes[label_index], pos[label_index], rng_null)
    valid_fraction = float(part["valid"].mean())
    if chosen_lab is None:
        status, reason = "UNRESOLVED_STRUCTURE", "NO_POSITIVE_SADDLE_BELOW_ARM_CUT"
    elif chosen_lab["gc_corr"] < 0.15 or chosen_lab["gene_corr"] < 0.15:
        status, reason = "UNRESOLVED_ORIENTATION", "GC_AND_GENE_DENSITY_DO_NOT_BOTH_SUPPORT_A"
    elif not np.isfinite(agreement) or agreement < 0.9:
        status, reason = "UNRESOLVED_UNSTABLE", "JACKKNIFE_SIGN_AGREEMENT_BELOW_0.9"
    elif not null["passed"]:
        status, reason = "UNRESOLVED_NULL", "DISTANCE_SHUFFLE_NULL_NOT_EXCEEDED"
    elif valid_fraction < 0.5:
        status, reason = "RESOLVED_MAPPABLE_BINS", "MAPPABLE_BINS_PASS_NULL_GC_GENE_JACKKNIFE"
    else:
        status, reason = "RESOLVED", "GC_AND_GENE_DENSITY_AGREE_NULL_PASSED"
    full = np.full(len(part), np.nan)
    labels = np.array(["UNRESOLVED"] * len(part), dtype=object)
    reasons = np.array(["BIN_INVALID"] * len(part), dtype=object)
    if vector is not None and status.startswith("RESOLVED"):
        full[idx[label_index]] = vector
        for local, global_i in enumerate(label_index):
            score = float(vector[local])
            target = int(idx[global_i])
            if score > 0:
                labels[target] = "A"
            elif score < 0:
                labels[target] = "B"
            else:
                labels[target] = "UNRESOLVED"
            reasons[target] = reason
        for global_i in np.flatnonzero(isolated):
            target = int(idx[global_i])
            labels[target] = "UNRESOLVED"
            reasons[target] = "ISOLATED_BIN_EXCLUDED"
            full[target] = np.nan
    elif vector is not None:
        full[idx[label_index]] = vector
    chromosome = "PARTIAL_MAPPABLE_RESOLVED" if status == "RESOLVED_MAPPABLE_BINS" else status
    return {
        "name": name,
        "status": status,
        "chromosome_verdict": chromosome,
        "reason": reason,
        "score": full,
        "label": labels,
        "bin_reason": reasons,
        "chosen": chosen_lab,
        "records": records,
        "agreement": agreement,
        "null": null,
        "n_isolated": int(isolated.sum()),
        "n_labeled": int(np.isin(labels, ["A", "B"]).sum()),
    }


def main():
    EVID.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    if sha256(FROZEN) != FROZEN_SHA:
        raise SystemExit("frozen profile hash changed; refusing to continue")
    profile = pd.read_parquet(FROZEN)
    clr = cooler.Cooler(str(MCOOL) + "::resolutions/500000")
    parity = cooltools_reference(clr, profile)
    parity.to_csv(EVID / "cooltools_expected_parity.csv", index=False)
    if float(parity["max_rel_expected"].max()) > 1e-6:
        raise SystemExit("all-pairs expected does not match cooltools; candidate not written")
    null_rng = np.random.default_rng(NULL_SEED)
    jack_rng = np.random.default_rng(JACKKNIFE_SEED)
    calls = {name: [] for name in ("positive_only", "all_pairs")}
    comparison = []
    bin_rows = []
    for chrom in CANON:
        part = profile[profile.chr == chrom].reset_index(drop=True)
        matrix = clr.matrix(balance=True, sparse=False).fetch(chrom)
        valid = part["valid"].to_numpy().astype(bool)
        idx = np.flatnonzero(valid)
        sub = matrix[np.ix_(idx, idx)].astype(np.float64)
        sub[~np.isfinite(sub)] = 0.0
        local = {}
        for name in ("positive_only", "all_pairs"):
            local[name] = call_definition(name, sub, idx, part, null_rng, jack_rng)
            calls[name].append(local[name] | {"chrom": chrom})
        pos = local["positive_only"]
        new = local["all_pairs"]
        both = np.isfinite(pos["score"]) & np.isfinite(new["score"])
        corr = safe_corr(pos["score"][both], new["score"][both]) if both.any() else float("nan")
        sign_flip = float(np.mean(np.sign(pos["score"][both]) != np.sign(new["score"][both]))) if both.any() else float("nan")
        magnitude = np.abs(pos["score"][both]) if both.any() else np.array([])
        median_abs = float(np.median(magnitude)) if magnitude.size else float("nan")
        strong = magnitude >= 0.25 * median_abs if magnitude.size else np.array([], dtype=bool)
        weak = ~strong if magnitude.size else np.array([], dtype=bool)
        strong_flip = float(np.mean(np.sign(pos["score"][both][strong]) != np.sign(new["score"][both][strong]))) if strong.size and strong.any() else float("nan")
        weak_flip = float(np.mean(np.sign(pos["score"][both][weak]) != np.sign(new["score"][both][weak]))) if weak.size and weak.any() else float("nan")
        comparison.append({
            "chrom": chrom,
            "positive_status": pos["chromosome_verdict"],
            "allpairs_status": new["chromosome_verdict"],
            "pc_corr": corr,
            "sign_flip_fraction": sign_flip,
            "strong_sign_flip_fraction": strong_flip,
            "near_zero_sign_flip_fraction": weak_flip,
            "n_both": int(both.sum()),
            "n_strong": int(strong.sum()) if strong.size else 0,
            "n_near_zero": int(weak.sum()) if weak.size else 0,
            "positive_saddle": None if pos["chosen"] is None else pos["chosen"]["saddle"],
            "allpairs_saddle": None if new["chosen"] is None else new["chosen"]["saddle"],
            "positive_gc": None if pos["chosen"] is None else pos["chosen"]["gc_corr"],
            "allpairs_gc": None if new["chosen"] is None else new["chosen"]["gc_corr"],
            "positive_gene": None if pos["chosen"] is None else pos["chosen"]["gene_corr"],
            "allpairs_gene": None if new["chosen"] is None else new["chosen"]["gene_corr"],
            "positive_jackknife": pos["agreement"],
            "allpairs_jackknife": new["agreement"],
            "positive_null_passed": pos["null"]["passed"],
            "allpairs_null_passed": new["null"]["passed"],
            "allpairs_null_saddle_95": new["null"]["null_saddle_95"],
            "allpairs_observed_saddle": new["null"]["observed_saddle"],
            "allpairs_n_null_saddle_ge": new["null"]["n_null_saddle_ge_observed"],
            "positive_pc1_variance": None if not pos["records"] else pos["records"][0]["variance_fraction"],
            "allpairs_pc1_variance": None if not new["records"] else new["records"][0]["variance_fraction"],
            "allpairs_pc1_arm": None if not new["records"] else new["records"][0]["arm"],
            "allpairs_pc2_saddle": None if len(new["records"]) < 2 else new["records"][1]["saddle"],
            "allpairs_rank": None if new["chosen"] is None else new["chosen"]["rank"],
            "n_isolated": new["n_isolated"],
            "n_labeled_allpairs": new["n_labeled"],
        })
        median_new = float(np.nanmedian(np.abs(new["score"][np.isfinite(new["score"])]))) if np.isfinite(new["score"]).any() else float("nan")
        for i, row in part.iterrows():
            score = float(new["score"][i]) if np.isfinite(new["score"][i]) else float("nan")
            bin_rows.append({
                "chr": chrom,
                "start_bp": int(row.start_bp),
                "end_bp": int(row.end_bp),
                "valid": bool(row.valid),
                "gc": float(row.gc) if np.isfinite(row.gc) else float("nan"),
                "gene_count": int(row.gene_count),
                "frozen_raw_eig": float(row.raw_eig) if np.isfinite(row.raw_eig) else float("nan"),
                "frozen_oriented_pc": float(row.oriented_pc) if np.isfinite(row.oriented_pc) else float("nan"),
                "frozen_ab": row.ab_sign,
                "frozen_status": row.orientation_status,
                "positive_only_pc": float(pos["score"][i]) if np.isfinite(pos["score"][i]) else float("nan"),
                "positive_only_ab": pos["label"][i],
                "candidate_pc": score,
                "candidate_ab": new["label"][i],
                "candidate_status": new["bin_reason"][i] if not row.valid or new["label"][i] == "UNRESOLVED" else new["status"],
                "candidate_reason": new["bin_reason"][i] if not row.valid or new["label"][i] == "UNRESOLVED" else new["reason"],
                "chromosome_verdict": new["chromosome_verdict"],
                "eigen_rank_used": None if new["chosen"] is None else int(new["chosen"]["rank"]),
                "near_zero": bool(np.isfinite(score) and np.isfinite(median_new) and abs(score) < 0.25 * median_new),
            })
        fig, ax = plt.subplots(figsize=(10, 2.6))
        mb = part.start_bp.to_numpy() / 1e6
        ax.plot(mb, pos["score"], color="tab:orange", lw=0.7, label="positive-only expected")
        ax.plot(mb, new["score"], color="black", lw=0.8, label="all pairs, including zeros")
        ax.axhline(0, color="grey", lw=0.4)
        ax.set_title(f"{chrom} GC-oriented PC")
        ax.set_xlabel("Mb")
        ax.set_ylabel("PC")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(FIG / f"pc1_{chrom}.png", dpi=120)
        plt.close(fig)
        if chrom in ("chr9", "chr12", "chrY") and new["chosen"] is not None:
            heat_oe = oe_from_expected(sub, idx.astype(np.int64), genomic_expected(sub, idx.astype(np.int64), positive_only=False))
            order = np.argsort(new["chosen"]["vector"])
            ordered = heat_oe[np.ix_(order, order)]
            edges = np.linspace(0, len(order), 11).astype(int)
            heat = np.full((10, 10), np.nan)
            for a in range(10):
                for b in range(10):
                    block = ordered[edges[a]:edges[a + 1], edges[b]:edges[b + 1]]
                    finite = block[np.isfinite(block) & (block > 0)]
                    if finite.size:
                        heat[a, b] = float(np.mean(np.log(finite)))
            fig, ax = plt.subplots(figsize=(4.2, 3.6))
            image = ax.imshow(heat, origin="lower", cmap="coolwarm", vmin=-1.5, vmax=1.5)
            ax.set_title(f"{chrom} all-pairs saddle")
            fig.colorbar(image, ax=ax, fraction=0.046)
            fig.tight_layout()
            fig.savefig(FIG / f"saddle_{chrom}.png", dpi=140)
            plt.close(fig)
        print(chrom, new["chromosome_verdict"], "corr", round(corr, 5) if np.isfinite(corr) else None, "strong_flip", strong_flip, flush=True)
    comp = pd.DataFrame(comparison)
    comp.to_csv(EVID / "oe_definition_comparison.csv", index=False)
    bins = pd.DataFrame(bin_rows)
    out = EVID / "candidate_compartment_profile.parquet"
    bins.to_parquet(out, index=False)
    null_payload = {
        "n_perm": N_PERM,
        "seed": NULL_SEED,
        "null": "Shuffle finite O/E values within each genomic offset, then recompute the selected PC.",
        "chromosomes": [
            {
                "chrom": row["chrom"],
                "definition": "all_pairs",
                "observed_saddle": row["allpairs_observed_saddle"],
                "null_saddle_95": row["allpairs_null_saddle_95"],
                "n_null_saddle_ge_observed": row["allpairs_n_null_saddle_ge"],
                "passed": bool(row["allpairs_null_passed"]),
            }
            for row in comparison
        ],
    }
    (EVID / "saddle_null.json").write_text(json.dumps(null_payload, indent=2))
    manifest = {
        "frozen_sha256": sha256(FROZEN),
        "mcool_sha256": sha256(MCOOL),
        "candidate_sha256": sha256(out),
        "cooltools": cooltools.__version__,
        "expected": "mean of balanced contacts over all valid-valid pairs at the same genomic bin offset, including zeros",
        "cooltools_max_rel_expected": float(parity["max_rel_expected"].max()),
        "orientation": "GC correlation positive and gene-density correlation > 0.15",
        "chrY_rule": "valid fraction < 0.5 is resolved only on non-isolated bins when the null, GC, gene density and jackknife pass",
        "isolated_bin": "nearest other valid bin > 5 Mb is excluded from the call",
        "kappa": "not computed",
        "recommendation": "all_pairs",
    }
    (EVID / "run_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(comp[["chrom", "pc_corr", "sign_flip_fraction", "strong_sign_flip_fraction", "near_zero_sign_flip_fraction", "allpairs_status", "allpairs_saddle", "allpairs_jackknife"]].to_string(index=False))
    print("candidate", manifest["candidate_sha256"])


if __name__ == "__main__":
    main()
