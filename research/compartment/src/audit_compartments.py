"""Independent audit of the frozen 500 kb A/B profile.

Does not write kappa, does not modify the frozen parquet, and does not read
reconstructed or held-out XYZ.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cooler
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
MARKERS = {
    "chr4": ("PDGFRA", 54_229_279),
    "chr7": ("COL1A2", 94_394_560),
    "chr12": ("LUM/DCN", 91_111_493),
    "chr17": ("COL1A1", 50_201_631),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def saddle_strength(oe: np.ndarray, sign: np.ndarray, pos: np.ndarray) -> float:
    same = []
    opposite = []
    for i in range(len(sign)):
        for j in range(i + 1, len(sign)):
            if abs(pos[j] - pos[i]) < 2_000_000:
                continue
            value = oe[i, j]
            if not np.isfinite(value) or value <= 0:
                continue
            logged = np.log(value)
            if sign[i] == sign[j]:
                same.append(logged)
            else:
                opposite.append(logged)
    if len(same) < 10 or len(opposite) < 10:
        return float("nan")
    return float(np.mean(same) - np.mean(opposite))


def saddle_matrix(oe: np.ndarray, score: np.ndarray, n_bins: int = 10) -> np.ndarray:
    order = np.argsort(score)
    oe = oe[np.ix_(order, order)]
    edges = np.linspace(0, len(score), n_bins + 1).astype(int)
    out = np.full((n_bins, n_bins), np.nan)
    for a in range(n_bins):
        for b in range(n_bins):
            block = oe[edges[a]:edges[a + 1], edges[b]:edges[b + 1]]
            finite = block[np.isfinite(block) & (block > 0)]
            if finite.size:
                out[a, b] = float(np.mean(np.log(finite)))
    return out


def pearson_oe(oe: np.ndarray) -> np.ndarray:
    filled = np.array(oe, dtype=float)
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
    gc_corr = float(np.corrcoef(vector, gc)[0, 1]) if np.std(gc) > 0 else 0.0
    sign = -1.0 if gc_corr < 0 else 1.0
    oriented = sign * vector
    gc_corr = float(np.corrcoef(oriented, gc)[0, 1]) if np.std(gc) > 0 else 0.0
    gene_corr = float(np.corrcoef(oriented, genes)[0, 1]) if np.std(genes) > 0 else 0.0
    return oriented, sign, gc_corr, gene_corr


def compressed_oe(sub: np.ndarray) -> np.ndarray:
    n = len(sub)
    expected = {}
    for distance in range(1, n):
        diagonal = np.array([sub[i, i + distance] for i in range(n - distance)], dtype=float)
        finite = diagonal[np.isfinite(diagonal) & (diagonal > 0)]
        if finite.size:
            expected[distance] = float(finite.mean())
    oe = np.full((n, n), np.nan)
    for i in range(n):
        for j in range(n):
            if i == j:
                oe[i, j] = 1.0
                continue
            distance = abs(i - j)
            value = sub[i, j]
            if distance in expected and np.isfinite(value):
                oe[i, j] = value / expected[distance]
    return oe


def genomic_oe(matrix: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    idx = np.flatnonzero(valid)
    n = len(idx)
    sub = matrix[np.ix_(idx, idx)].astype(float)
    sub[~np.isfinite(sub)] = np.nan
    genomic = idx.astype(int)
    expected = {}
    for distance in range(1, int(genomic[-1] - genomic[0]) + 1):
        hits = []
        for a in range(n):
            b = a + 1
            while b < n and genomic[b] - genomic[a] < distance:
                b += 1
            if b < n and genomic[b] - genomic[a] == distance:
                value = sub[a, b]
                if np.isfinite(value) and value > 0:
                    hits.append(value)
        if len(hits) >= 3:
            expected[distance] = float(np.mean(hits))
    oe = np.full((n, n), np.nan)
    for a in range(n):
        oe[a, a] = 1.0
        for b in range(a + 1, n):
            distance = int(genomic[b] - genomic[a])
            value = sub[a, b]
            if distance in expected and np.isfinite(value):
                oe[a, b] = oe[b, a] = value / expected[distance]
    return oe, sub


def jackknife_agreement(oe: np.ndarray, reference: np.ndarray, gc: np.ndarray, genes: np.ndarray, rounds: int = 30):
    rng = np.random.default_rng(20261124)
    n = len(reference)
    drop = max(1, n // 10)
    agree = []
    for _ in range(rounds):
        keep = np.ones(n, dtype=bool)
        keep[rng.choice(n, size=drop, replace=False)] = False
        if keep.sum() < 15:
            continue
        corr = pearson_oe(oe[np.ix_(keep, keep)])
        values, vectors = decompose(corr)
        vector = vectors[:, 0]
        oriented, _, _, _ = orient_gc(vector, gc[keep], genes[keep])
        ref = reference[keep]
        if np.corrcoef(oriented, ref)[0, 1] < 0:
            oriented = -oriented
        agree.append(float(np.mean(np.sign(oriented) == np.sign(ref))))
    return float(np.median(agree)) if agree else float("nan")


def main():
    EVID.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    frozen_hash = sha256(FROZEN)
    if frozen_hash != "3ef1b6ef3f791d3109046203d50ff193cedb7bfc63f54a1769efe8418591d00b":
        raise SystemExit(f"frozen profile hash changed: {frozen_hash}")
    profile = pd.read_parquet(FROZEN)
    clr = cooler.Cooler(str(MCOOL) + "::resolutions/500000")
    qc_rows = []
    bin_rows = []
    for chrom in CANON:
        part = profile[profile.chr == chrom].reset_index(drop=True)
        matrix = clr.matrix(balance=True, sparse=False).fetch(chrom)
        valid = part["valid"].to_numpy().astype(bool)
        gc = part["gc"].to_numpy(dtype=float)
        genes = part["gene_count"].to_numpy(dtype=float)
        starts = part["start_bp"].to_numpy()
        idx = np.flatnonzero(valid)
        stored = part.loc[valid, "raw_eig"].to_numpy(dtype=float)
        sub = matrix[np.ix_(idx, idx)].astype(float)
        sub[~np.isfinite(sub)] = np.nan
        oe_old = compressed_oe(sub)
        corr_old = pearson_oe(oe_old)
        values_old, vectors_old = decompose(corr_old)
        repro, repro_sign, repro_gc, repro_gene = orient_gc(vectors_old[:, 0], gc[idx], genes[idx])
        if np.corrcoef(repro, stored)[0, 1] < 0:
            repro_match = float(np.corrcoef(-repro, stored)[0, 1])
        else:
            repro_match = float(np.corrcoef(repro, stored)[0, 1])
        oe_new, _ = genomic_oe(matrix, valid)
        corr_new = pearson_oe(oe_new)
        values, vectors = decompose(corr_new)
        records = []
        positions = starts[idx].astype(float)
        for rank in range(3):
            vector = vectors[:, rank]
            arm = abs(float(np.corrcoef(vector, positions)[0, 1]))
            oriented, sign, gc_corr, gene_corr = orient_gc(vector, gc[idx], genes[idx])
            sign_bin = np.where(oriented >= 0, 1, -1)
            records.append({
                "rank": rank + 1,
                "eigenvalue": float(values[rank]),
                "variance_fraction": float(values[rank] / len(idx)),
                "arm": arm,
                "saddle": saddle_strength(oe_new, sign_bin, positions),
                "gc_corr": gc_corr,
                "gene_corr": gene_corr,
                "vector": oriented,
            })
        pool = [row for row in records if row["arm"] < 0.75 and np.isfinite(row["saddle"]) and row["saddle"] > 0]
        chosen = max(pool, key=lambda row: row["saddle"]) if pool else None
        old_status = str(part["orientation_status"].iloc[0])
        if chosen is None:
            status = "UNRESOLVED_STRUCTURE"
            oriented = np.full(len(idx), np.nan)
            reason = "NO_POSITIVE_SADDLE_BELOW_ARM_CUT"
        else:
            oriented = chosen["vector"]
            gc_corr = chosen["gc_corr"]
            gene_corr = chosen["gene_corr"]
            if float(valid.mean()) < 0.5:
                status = "UNRESOLVED_COVERAGE"
                reason = "VALID_FRACTION_BELOW_0.5"
            elif gc_corr < 0.15 or gene_corr < 0.15:
                status = "UNRESOLVED_ORIENTATION"
                reason = "GC_AND_GENE_DENSITY_DO_NOT_BOTH_SUPPORT_A"
            else:
                status = "RESOLVED"
                reason = "GC_AND_GENE_DENSITY_AGREE_PC_SADDLE_POSITIVE"
            agreement = jackknife_agreement(oe_new, oriented, gc[idx], genes[idx])
            if status == "RESOLVED" and (not np.isfinite(agreement) or agreement < 0.9):
                status = "UNRESOLVED_UNSTABLE"
                reason = "JACKKNIFE_SIGN_AGREEMENT_BELOW_0.9"
        else_agreement = jackknife_agreement(oe_new, records[0]["vector"], gc[idx], genes[idx])
        # Isolated-bin sensitivity: drop bins whose nearest other valid bin is > 5 Mb.
        gaps = np.diff(starts[idx])
        isolated = np.zeros(len(idx), dtype=bool)
        if len(idx):
            left = np.concatenate([[np.inf], gaps])
            right = np.concatenate([gaps, [np.inf]])
            isolated = np.minimum(left, right) > 5_000_000
        if isolated.any() and (~isolated).sum() >= 15:
            keep = ~isolated
            corr_iso = pearson_oe(oe_new[np.ix_(keep, keep)])
            _, vec_iso = decompose(corr_iso)
            iso_vec, _, iso_gc, iso_gene = orient_gc(vec_iso[:, 0], gc[idx][keep], genes[idx][keep])
            base = records[0]["vector"][keep]
            if np.corrcoef(iso_vec, base)[0, 1] < 0:
                iso_vec = -iso_vec
            isolated_agreement = float(np.mean(np.sign(iso_vec) == np.sign(base)))
        else:
            iso_gc = iso_gene = isolated_agreement = float("nan")
        full = np.full(len(part), np.nan)
        if chosen is not None:
            full[idx] = oriented
        old_sign = np.sign(part["oriented_pc"].to_numpy(dtype=float))
        new_sign = np.sign(full)
        both = valid & np.isfinite(full) & np.isfinite(part["oriented_pc"].to_numpy(dtype=float))
        if both.any() and status == "RESOLVED":
            flip = float(np.mean(new_sign[both] != old_sign[both]))
            cosine = float(np.corrcoef(full[both], part.loc[both, "oriented_pc"])[0, 1])
        elif both.any():
            flip = float("nan")
            cosine = float(np.corrcoef(np.nan_to_num(full[both]), part.loc[both, "oriented_pc"])[0, 1])
        else:
            flip = cosine = float("nan")
        qc_rows.append({
            "chrom": chrom,
            "old_status": old_status,
            "candidate_status": status,
            "reason": reason if chosen is not None else "NO_POSITIVE_SADDLE_BELOW_ARM_CUT",
            "n_bins": int(len(part)),
            "n_valid": int(valid.sum()),
            "valid_fraction": float(valid.mean()),
            "repro_cosine_vs_stored_raw": repro_match,
            "compressed_pc1_gc": repro_gc,
            "compressed_pc1_gene": repro_gene,
            "pc1_eigenvalue": records[0]["eigenvalue"],
            "pc2_eigenvalue": records[1]["eigenvalue"],
            "pc3_eigenvalue": records[2]["eigenvalue"],
            "pc1_variance_fraction": records[0]["variance_fraction"],
            "pc1_arm": records[0]["arm"],
            "pc1_saddle": records[0]["saddle"],
            "pc1_gc": records[0]["gc_corr"],
            "pc1_gene": records[0]["gene_corr"],
            "pc2_arm": records[1]["arm"],
            "pc2_saddle": records[1]["saddle"],
            "pc2_gc": records[1]["gc_corr"],
            "pc3_saddle": records[2]["saddle"],
            "chosen_rank": None if chosen is None else chosen["rank"],
            "chosen_saddle": None if chosen is None else chosen["saddle"],
            "chosen_arm": None if chosen is None else chosen["arm"],
            "chosen_gc": None if chosen is None else chosen["gc_corr"],
            "chosen_gene": None if chosen is None else chosen["gene_corr"],
            "jackknife_pc1_sign_agreement": else_agreement,
            "n_isolated_valid_bins": int(isolated.sum()),
            "isolated_sign_agreement": isolated_agreement,
            "sign_flip_fraction_vs_frozen_oriented": flip,
            "score_corr_vs_frozen_oriented": cosine,
            "pc_rms": float(np.sqrt(np.mean(records[0]["vector"] ** 2))),
        })
        for i, row in part.iterrows():
            score = float(full[i]) if np.isfinite(full[i]) else float("nan")
            if status != "RESOLVED" or not np.isfinite(score):
                label = "UNRESOLVED"
            elif score > 0:
                label = "A"
            elif score < 0:
                label = "B"
            else:
                label = "BOUNDARY"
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
                "candidate_pc": score,
                "candidate_ab": label,
                "candidate_status": status,
                "candidate_reason": reason if chosen is not None else "NO_POSITIVE_SADDLE_BELOW_ARM_CUT",
                "eigen_rank_used": None if chosen is None else int(chosen["rank"]),
            })
        # Figures for every chromosome: PC track. Detailed saddle for chr12 and chrY.
        fig, ax = plt.subplots(figsize=(10, 2.4))
        ax.plot(starts[idx] / 1e6, records[0]["vector"], color="black", lw=0.8)
        ax.axhline(0, color="grey", lw=0.4)
        ax.set_title(f"{chrom} genomic-distance PC1, GC-oriented")
        ax.set_xlabel("Mb")
        ax.set_ylabel("PC1")
        fig.tight_layout()
        fig.savefig(FIG / f"pc1_{chrom}.png", dpi=120)
        plt.close(fig)
        if chrom in ("chr12", "chrY"):
            heat = saddle_matrix(oe_new, records[0]["vector"])
            fig, ax = plt.subplots(figsize=(4.2, 3.6))
            image = ax.imshow(heat, origin="lower", cmap="coolwarm", vmin=-1.5, vmax=1.5)
            ax.set_title(f"{chrom} saddle, GC-oriented PC1")
            ax.set_xlabel("PC1 quantile, B to A")
            ax.set_ylabel("PC1 quantile, B to A")
            fig.colorbar(image, ax=ax, fraction=0.046)
            fig.tight_layout()
            fig.savefig(FIG / f"saddle_{chrom}.png", dpi=140)
            plt.close(fig)
        print(chrom, status, "repro", round(repro_match, 6), "pc1gc", round(records[0]["gc_corr"], 3), flush=True)
    qc = pd.DataFrame(qc_rows)
    bins = pd.DataFrame(bin_rows)
    qc.to_csv(EVID / "chromosome_qc.csv", index=False)
    bins.to_parquet(EVID / "legacy_positive_only_audit.parquet", index=False)
    summary = {
        "frozen_sha256": frozen_hash,
        "mcool_sha256": sha256(MCOOL),
        "candidate_sha256": sha256(EVID / "candidate_compartment_profile.parquet"),
        "markers": MARKERS,
        "rule": {
            "oe": "mean balanced contact at the same genomic bin offset, using valid-valid pairs",
            "orientation": "sign of the selected PC set so that corr(PC, GC) > 0; require corr(PC, gene density) > 0.15",
            "markers": "recorded, never used to flip",
            "coverage": "valid fraction < 0.5 leaves the chromosome unresolved",
            "stability": "30 jackknives dropping 10% of valid bins; sign agreement below 0.9 is unresolved",
            "kappa": "not computed",
        },
    }
    (EVID / "legacy_audit_manifest.json").write_text(json.dumps(summary, indent=2))
    print(qc[["chrom", "old_status", "candidate_status", "sign_flip_fraction_vs_frozen_oriented", "pc1_gc", "pc1_gene", "jackknife_pc1_sign_agreement"]].to_string(index=False))


if __name__ == "__main__":
    main()
