"""Official iterative homolog filter.

The numeric steps are the functions in ``research/homolog/homolog_method.py``.
This module records the deletion trace and forces chr2 onto the DP-only argument.
It does not choose ``DETOUR_T`` or the 0.6/0.3 constants.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path("/data/projects/VirtualGenome/chromocon")
sys.path[:0] = [str(ROOT / "research/homolog"), str(ROOT)]

from homolog_method import (
    DETOUR_T,
    NO_OUTLIER,
    SCALES,
    best_scale,
    detour_scores,
    js_round,
    method2,
    method2_single,
    single_copy_chromosome,
    split_core,
)

VERSION = "iterative_detour_v1"


def dp_only_for(chrom: str) -> bool:
    return str(chrom) == "chr2"


def sort_loci(points: list[dict]) -> list[dict]:
    return sorted(points, key=lambda item: (float(item["pos"]), int(item.get("amp", 0)), str(item.get("row_id", ""))))


def _neighbors(lab: list[int], index: int):
    copy = lab[index]
    chain = [i for i, label in enumerate(lab) if label == copy]
    place = chain.index(index)
    previous = chain[place - 1] if place > 0 else None
    following = chain[place + 1] if place + 1 < len(chain) else None
    return previous, following


def replay_diploid(points: list[dict], scale: float, dp_only: bool):
    """Same control flow as ``method2``, plus one row per deletion."""
    count = len(points)
    removed = {}
    trace = []
    labels = None
    result = None
    kept = None
    for outer in range(count):
        kept = [index for index in range(count) if index not in removed]
        subset = [points[index] for index in kept]
        result = split_core(subset, scale, NO_OUTLIER, dp_only) if subset else None
        if result is not None and result.get("fallback") and len(subset) >= 2:
            raise RuntimeError("FAILED_ASSIGNMENT")
        if result is not None and any(label == 2 for label in result["lab"]):
            raise RuntimeError("STAGE_A_EMITTED_OUTLIER")
        labels = [2] * count
        if result:
            for place, index in enumerate(kept):
                labels[index] = result["lab"][place]
        changed = False
        removal_index = 0
        while True:
            scores = detour_scores(points, labels)
            chosen = -1
            for index, label in enumerate(labels):
                if label < 2 and scores[index] > DETOUR_T and (chosen < 0 or scores[index] > scores[chosen]):
                    chosen = index
            if chosen < 0:
                break
            previous, following = _neighbors(labels, chosen)
            trace.append({
                "outer_round": outer,
                "removal_index": removal_index,
                "locus_index": chosen,
                "row_id": points[chosen].get("row_id"),
                "score": float(scores[chosen]),
                "threshold": float(DETOUR_T),
                "prev_index": previous,
                "next_index": following,
                "prev_row_id": None if previous is None else points[previous].get("row_id"),
                "next_row_id": None if following is None else points[following].get("row_id"),
                "label_before": int(labels[chosen]),
                "scale": float(scale),
                "reason": "MAX_DETOUR_ABOVE_T",
            })
            removed[chosen] = scores[chosen]
            labels[chosen] = 2
            changed = True
            removal_index += 1
        if not changed:
            break
    reference = method2(points, scale, dp_only)
    if reference["lab"] != labels or reference["removed"] != removed or reference["search"] != (result["search"] if result else "dp"):
        raise RuntimeError("TRACE_DIVERGED_FROM_METHOD2")
    return reference, trace


def replay_single(points: list[dict]):
    count = len(points)
    removed = {}
    labels = [0] * count
    trace = []
    removal_index = 0
    while True:
        scores = detour_scores(points, labels)
        chosen = -1
        for index, label in enumerate(labels):
            if label < 2 and scores[index] > DETOUR_T and (chosen < 0 or scores[index] > scores[chosen]):
                chosen = index
        if chosen < 0:
            break
        previous, following = _neighbors(labels, chosen)
        trace.append({
            "outer_round": 0,
            "removal_index": removal_index,
            "locus_index": chosen,
            "row_id": points[chosen].get("row_id"),
            "score": float(scores[chosen]),
            "threshold": float(DETOUR_T),
            "prev_index": previous,
            "next_index": following,
            "prev_row_id": None if previous is None else points[previous].get("row_id"),
            "next_row_id": None if following is None else points[following].get("row_id"),
            "label_before": 0,
            "scale": 0.5,
            "reason": "SINGLE_COPY_MAX_DETOUR_ABOVE_T",
        })
        removed[chosen] = scores[chosen]
        labels[chosen] = 2
        removal_index += 1
    reference = method2_single(points)
    if reference["lab"] != labels or reference["removed"] != removed:
        raise RuntimeError("SINGLE_COPY_TRACE_DIVERGED")
    return reference, trace


def filter_chromosome(points: list[dict], chrom: str):
    ordered = sort_loci(points)
    for item in ordered:
        item["chr"] = str(chrom)
    if single_copy_chromosome(chrom):
        scale, result = best_scale(ordered, False)
        replay, trace = replay_single(ordered)
        if result["lab"] != replay["lab"] or result["removed"] != replay["removed"] or result["search"] != "single_copy":
            raise RuntimeError(f"{chrom} single-copy filter diverged")
    else:
        scale, result = best_scale(ordered, dp_only_for(chrom))
        replay, trace = replay_diploid(ordered, scale, dp_only_for(chrom))
        if result["lab"] != replay["lab"] or result["removed"] != replay["removed"] or result["search"] != replay["search"]:
            raise RuntimeError(f"{chrom} diploid filter diverged")
        if dp_only_for(chrom) and result["search"] != "dp":
            raise RuntimeError("chr2 left the DP path")
    if any(label == 1 for label in result["lab"]) and single_copy_chromosome(chrom):
        raise RuntimeError("single-copy assignment created a second homolog")
    return {"scale": float(scale), "result": result, "trace": trace, "points": ordered}


def assign_inliers(points: list[dict], chrom: str):
    """Copy assignment with the detour deletion turned off."""
    ordered = sort_loci(points)
    chrom = str(chrom)
    for item in ordered:
        item["chr"] = chrom
    if single_copy_chromosome(chrom):
        return {
            "scale": 0.5,
            "lab": [0] * len(ordered),
            "search": "single_copy",
            "points": ordered,
        }
    if not ordered:
        raise RuntimeError("empty inlier assignment")
    dp_only = dp_only_for(chrom)
    best = None
    for scale in SCALES:
        result = split_core(ordered, scale, NO_OUTLIER, dp_only)
        if result.get("fallback") and len(ordered) >= 2:
            raise RuntimeError("FAILED_ASSIGNMENT")
        if any(label == 2 for label in result["lab"]):
            raise RuntimeError("FAILED_ASSIGNMENT")
        confidence = [result["post"][index][result["lab"][index]] for index in range(len(ordered))]
        mean_confidence = sum(confidence) / len(confidence)
        key = (
            js_round(mean_confidence * 1e4),
            0 if result["p_map"] is None else js_round(result["p_map"] * 1e4),
            -abs(scale - 0.5),
        )
        if best is None or key > best[0]:
            best = (key, scale, result)
    if dp_only and best[2]["search"] != "dp":
        raise RuntimeError("chr2 inlier assignment left DP")
    if (not dp_only) and 2 <= len(ordered) <= 22 and best[2]["search"] != "exhaustive":
        raise RuntimeError("small autosome did not use exhaustive assignment")
    return {"scale": float(best[1]), "lab": [int(label) for label in best[2]["lab"]], "search": best[2]["search"], "points": ordered}
