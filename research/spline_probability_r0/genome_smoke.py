"""Read-only forward census of the production 46-curve hierarchy. No fitting."""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from model.bspline import eval_bspline, insert_knots
from model.genome import HG38_CHROMOSOME_LENGTHS, copy_count
from model.hierarchical_spline import apply_levels, build_genome, zero_xi


def main() -> None:
    started = time.perf_counter()
    hierarchies = build_genome()
    rows = []
    worst = 0.0
    for name, length in HG38_CHROMOSOME_LENGTHS.items():
        law = hierarchies[name]
        theta0 = torch.zeros(law.n_coarse, 3, dtype=torch.float64)
        theta0[0, 0] = 1.0
        fine = apply_levels(law, theta0, zero_xi(law, theta0))
        sites = torch.linspace(float(law.coarse_knots[3]), float(law.coarse_knots[-4]), 32, dtype=torch.float64)
        coarse = eval_bspline(law.coarse_knots, theta0, sites, 3)
        refined = eval_bspline(law.fine_knots, fine, sites, 3)
        gap = float(torch.linalg.norm(coarse - refined) / torch.linalg.norm(coarse))
        worst = max(worst, gap)
        _inserted, controls = insert_knots(law.coarse_knots, theta0, [float(law.coarse_knots[3]) + 1000.0], 3)
        rows.append({
            "chromosome": name,
            "copies": copy_count(name),
            "coarse": law.n_coarse,
            "fine": law.n_fine,
            "xi": [int(level.complement.shape[1]) for level in law.levels],
            "roundtrip": gap,
            "supports": [level.support for level in law.levels],
        })
    payload = {
        "chromosomes": len(rows),
        "curves": sum(row["copies"] for row in rows),
        "fine_controls": sum(row["fine"] * row["copies"] for row in rows),
        "worst_roundtrip": worst,
        "seconds": time.perf_counter() - started,
        "rows": rows,
    }
    path = Path("/data/projects/VirtualGenome/chromocon/reports/spline_spatial_probability_r0/evidence/genome_smoke.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({key: payload[key] for key in ("chromosomes", "curves", "fine_controls", "worst_roundtrip", "seconds")}))


if __name__ == "__main__":
    main()
