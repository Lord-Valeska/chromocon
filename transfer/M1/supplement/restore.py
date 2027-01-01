#!/usr/bin/env python3
"""Restore M1 supplement files to original relative paths. Public archival bytes only."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import zlib
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def need(ok: bool, label: str) -> None:
    if not ok:
        raise SystemExit(label)


def load_index(supp: Path) -> dict:
    index_path = supp / "SUPPLEMENT.json"
    need(index_path.is_file() and not index_path.is_symlink(), "MISSING_INDEX")
    return json.loads(index_path.read_text(encoding="utf-8"))


def verify_sums(supp: Path) -> None:
    sums = supp / "SHA256SUMS"
    need(sums.is_file() and not sums.is_symlink(), "MISSING_SUMS")
    for line in sums.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, name = line.split("  ", 1)
        target = supp / name
        need(target.is_file() and not target.is_symlink(), "SUM_MISSING " + name)
        need(sha256_file(target) == digest, "SUM_MISMATCH " + name)


def iter_payload(supp: Path, index: dict):
    parts = index["parts"]
    names = [f"S1_{i:06d}.z" for i in range(len(parts))]
    need(set(parts) == set(names), "PART_NAMES")
    for name in names:
        digest, compressed, raw = parts[name]
        path = supp / name
        need(path.is_file() and not path.is_symlink(), "PART_MISSING " + name)
        data = path.read_bytes()
        need(len(data) == compressed and hashlib.sha256(data).hexdigest() == digest, "PART_HASH " + name)
        decoder = zlib.decompressobj()
        plain = decoder.decompress(data, raw + 1)
        need(len(plain) == raw and decoder.eof and not decoder.unused_data and not decoder.unconsumed_tail, "PART_DECODE " + name)
        yield plain


def restore(supp: Path, dest: Path) -> tuple[int, int]:
    verify_sums(supp)
    index = load_index(supp)
    need(index["version"] == "M1-SUPPLEMENT-1", "VERSION")
    blobs = index["blobs"]
    files = index["files"]
    order = index["blob_order"]
    need(set(order) == set(blobs), "BLOB_ORDER")
    dest.mkdir(parents=True, exist_ok=True)
    need(dest.is_dir() and not dest.is_symlink(), "DEST")

    stream = bytearray()
    parts_iter = iter_payload(supp, index)
    blob_bytes = {}
    for digest in order:
        size = blobs[digest]["bytes"]
        buf = bytearray()
        while len(buf) < size:
            if not stream:
                stream.extend(next(parts_iter))
            take = min(size - len(buf), len(stream))
            buf.extend(stream[:take])
            del stream[:take]
        need(hashlib.sha256(buf).hexdigest() == digest, "BLOB_HASH " + digest)
        blob_bytes[digest] = bytes(buf)
    leftover = next(parts_iter, None)
    need(not stream and leftover is None, "TRAILING")

    written = 0
    total = 0
    for rel, meta in sorted(files.items()):
        need(rel == Path(rel).as_posix() and not rel.startswith("/") and ".." not in Path(rel).parts, "PATH " + rel)
        digest = meta["sha256"]
        size = meta["bytes"]
        need(digest in blob_bytes and len(blob_bytes[digest]) == size, "FILE_BLOB " + rel)
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() or target.is_symlink():
            need(target.is_file() and not target.is_symlink() and sha256_file(target) == digest, "DEST_CONFLICT " + rel)
        else:
            tmp = target.with_name(target.name + ".m1supp.tmp")
            tmp.write_bytes(blob_bytes[digest])
            os.replace(tmp, target)
        need(sha256_file(target) == digest and target.stat().st_size == size, "RESTORE_HASH " + rel)
        written += 1
        total += size
    need(written == index["path_count"] and total == index["path_bytes"], "COUNT")
    return written, total


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("usage: restore.py SUPPLEMENT_DIR DEST_ROOT")
    supp = Path(sys.argv[1]).resolve()
    dest = Path(sys.argv[2]).resolve()
    count, nbytes = restore(supp, dest)
    print("M1_SUPPLEMENT_RESTORED", count, nbytes, flush=True)


if __name__ == "__main__":
    main()
