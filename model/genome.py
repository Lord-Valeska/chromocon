"""hg38 chromosome lengths and the 46-curve diploid layout.

Lengths are the UCSC hg38 / GRCh38 primary-assembly chromosome sizes
(no alternate contigs, no chrM). Anchor `hg38_chr` codes 23 and 24 are
chrX and chrY, matching the frozen anchor table.

PGP1 is treated as a male karyotype: autosomes have two exchangeable
copies, and chrX and chrY have one copy each. That is 46 curves.
"""

from __future__ import annotations

HG38_CHROMOSOME_LENGTHS = {
    "chr1": 248_956_422,
    "chr2": 242_193_529,
    "chr3": 198_295_559,
    "chr4": 190_214_555,
    "chr5": 181_538_259,
    "chr6": 170_805_979,
    "chr7": 159_345_973,
    "chr8": 145_138_636,
    "chr9": 138_394_717,
    "chr10": 133_797_422,
    "chr11": 135_086_622,
    "chr12": 133_275_309,
    "chr13": 114_364_328,
    "chr14": 107_043_718,
    "chr15": 101_991_189,
    "chr16": 90_338_345,
    "chr17": 83_257_441,
    "chr18": 80_373_285,
    "chr19": 58_617_616,
    "chr20": 64_444_167,
    "chr21": 46_709_983,
    "chr22": 50_818_468,
    "chrX": 156_040_895,
    "chrY": 57_227_415,
}

AUTOSOMES = tuple(f"chr{index}" for index in range(1, 23))
SEX_CHROMOSOMES = ("chrX", "chrY")


def canonical_chromosome(value) -> str:
    """Map a chromosome token to `chr1` ... `chr22`, `chrX`, or `chrY`."""
    if isinstance(value, str):
        text = value.strip()
        if text.startswith("chr"):
            text = text[3:]
        key = text.upper()
    else:
        key = str(int(value))
    if key == "X" or key == "23":
        return "chrX"
    if key == "Y" or key == "24":
        return "chrY"
    if key.isdigit():
        number = int(key)
        if 1 <= number <= 22:
            return f"chr{number}"
    raise ValueError(f"unsupported chromosome identifier: {value!r}")


def chromosome_length_bp(chromosome) -> int:
    name = canonical_chromosome(chromosome)
    return int(HG38_CHROMOSOME_LENGTHS[name])


def copy_count(chromosome) -> int:
    name = canonical_chromosome(chromosome)
    if name in SEX_CHROMOSOMES:
        return 1
    return 2


def iter_diploid_copies():
    """Yield `(chromosome, copy_id, length_bp)` for all 46 curves."""
    for name in AUTOSOMES:
        length = HG38_CHROMOSOME_LENGTHS[name]
        for copy_id in (1, 2):
            yield name, copy_id, length
    for name in SEX_CHROMOSOMES:
        yield name, 1, HG38_CHROMOSOME_LENGTHS[name]
