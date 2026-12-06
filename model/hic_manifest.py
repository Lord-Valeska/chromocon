"""Read-only inventory of local PGP1 Hi-C files.

This module records assembly, count type, and resolution. It does not
load contact pixels, lift coordinates, or download anything.
"""

from __future__ import annotations

from pathlib import Path

import h5py

REPO = Path(__file__).resolve().parents[1]
MCOOL = REPO / "data/PGP1_Fibroblast/PGP1_Fibroblast_mega/PGP1_Fibroblast_mega_hg38.mcool"
HIC = Path("/data/data/VirtualGenome/chromocon/PGP1_Fibroblast/GSE123552/source_hg19/GSE123552_PGP1F_mega_090118.hic")
LOOPS = Path("/data/data/VirtualGenome/chromocon/PGP1_Fibroblast/GSE123552/annotations")


def pgp1_hic_manifest() -> dict:
    manifest = {"mcool": _mcool_record(MCOOL), "hic": _hic_record(HIC), "annotations": _annotation_record(LOOPS)}
    manifest["limitations"] = [
        "The .hic header records hg19. Its genomic positions must not be paired with hg38 curves or the hg38 mcool.",
        "The mcool is a lifted hg38 matrix of raw observed counts in symmetric-upper storage, plus a cooler balance weight. Balanced values are not raw counts.",
        "Enriched-pixel and loop files store observed counts together with background expectations and FDR. They are calls, not the contact matrix.",
        "Nothing here establishes that the hg19 .hic file is the direct input of the hg38 mcool. Their published total-contact figures use different filters.",
        "No restriction-fragment map is in the repository. Fragment ends in the forward operator are a synthetic hypothesis.",
    ]
    return manifest


def _mcool_record(path: Path) -> dict:
    record = {"path": str(path), "exists": path.exists(), "assembly_usable_with_curves": "hg38"}
    if not path.exists():
        return record
    with h5py.File(path, "r") as handle:
        resolutions = sorted(int(name) for name in handle["resolutions"].keys())
        finest = handle["resolutions"][str(min(resolutions))]
        names = [value.decode() if isinstance(value, bytes) else str(value) for value in finest["chroms"]["name"][:]]
        lengths = [int(value) for value in finest["chroms"]["length"][:]]
        primary = [name for name in names if _primary(name)]
        record.update(
            {
                "bytes": path.stat().st_size,
                "resolutions_bp": resolutions,
                "format": str(finest.attrs.get("format", "")),
                "cooler_version": str(finest.attrs.get("generated-by", "")),
                "genome_assembly_attr_finest": str(finest.attrs.get("genome-assembly", "")),
                "storage_mode": str(finest.attrs.get("storage-mode", "")),
                "nbins": int(finest.attrs.get("nbins", 0)),
                "nnz": int(finest.attrs.get("nnz", 0)),
                "sum_raw_counts": int(finest.attrs.get("sum", 0)),
                "nchroms": int(finest.attrs.get("nchroms", 0)),
                "primary_chromosomes": primary,
                "chr1_bp": lengths[names.index("chr1")] if "chr1" in names else None,
                "chrX_bp": lengths[names.index("chrX")] if "chrX" in names else None,
                "has_balance_weight": "weight" in finest["bins"],
                "count_type": "raw observed counts in pixels/count; bins/weight is a balance vector, not a count",
            }
        )
    return record


def _hic_record(path: Path) -> dict:
    record = {"path": str(path), "exists": path.exists(), "assembly_usable_with_curves": None}
    if not path.exists():
        return record
    with path.open("rb") as handle:
        blob = handle.read(2_000_000)
    record.update(
        {
            "bytes": path.stat().st_size,
            "magic_hic": blob[:3] == b"HIC",
            "hg19_in_header": b"hg19" in blob[:256],
            "hg38_in_header": b"hg38" in blob[:2_000_000],
            "count_type_note": "Header identifies the assembly. This read does not export observed/NONE matrices.",
        }
    )
    return record


def _annotation_record(directory: Path) -> dict:
    files = []
    if directory.exists():
        for path in sorted(directory.glob("*.bedpe.gz")):
            files.append({"path": str(path), "bytes": path.stat().st_size, "kind": _kind(path.name)})
    return {
        "directory": str(directory),
        "files": files,
        "fields": "Juicer bedpe: observed, expectedBL/Donut/H/V, fdr*. These are enrichment calls, not raw-count matrices.",
        "chromosome_token_example": "10, not chr10",
        "assembly_declared_in_file": False,
    }


def _primary(name: str) -> bool:
    if name == "chrX" or name == "chrY":
        return True
    if not name.startswith("chr"):
        return False
    tail = name[3:]
    return tail.isdigit() and 1 <= int(tail) <= 22


def _kind(name: str) -> str:
    if "loop" in name:
        return "loop_call"
    if "enriched" in name:
        return "enriched_pixels"
    if "postprocessed" in name:
        return "postprocessed_pixels"
    return "annotation"
