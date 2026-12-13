"""Read-only production DAPI integrity verification; no research or GPU dependency."""
import hashlib
import json
from pathlib import Path
import re

CONTRACT = "docs/contracts/Chromocon_Official_DAPI_Contract_v1.0.md"

def _need(ok, msg):
    if not ok:
        raise RuntimeError(msg)

def _digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def _file(base, name):
    p = Path(name)
    _need(not p.is_absolute() and ".." not in p.parts and bool(p.parts), "INVALID_PATH " + name)
    q = base / p
    _need(q.resolve(strict=True) == q and q.is_file(), "INVALID_FILE " + name)
    return q

def _check(base, rows):
    _need(isinstance(rows, dict) and bool(rows), "EMPTY_PINS")
    for name, h in rows.items():
        _need(isinstance(h, str) and re.fullmatch(r"[0-9a-f]{64}", h) is not None, "INVALID_HASH " + name)
        _need(_digest(_file(base, name)) == h, "HASH_MISMATCH " + name)
    return len(rows)

def _manifest(path):
    rows = {}
    for line in path.read_text().splitlines():
        h, name = line.split(maxsplit=1)
        _need(name not in rows, "DUPLICATE " + name)
        rows[name] = h
    return rows

def verify():
    base = Path(__file__).resolve().parent
    root = base.parent.parent
    _need(base == root / "model/dapi", "MODULE_SCOPE")
    rows = _manifest(_file(base, "SHA256SUMS.txt"))
    _need("verify.py" in rows, "VERIFIER_UNPINNED")
    actual = {p.relative_to(base).as_posix() for p in base.rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.name != "SHA256SUMS.txt"}
    _need(actual == set(rows), "MODULE_FILE_SET_MISMATCH")
    n = _check(base, rows)
    c = _check(root, {CONTRACT: _file(base, "contract_sha256.txt").read_text().strip()})
    u = _check(root, json.loads(_file(base, "upstream_pins.json").read_text()))
    t = _check(root, json.loads(_file(base, "test_pins.json").read_text()))
    return dict(status="DAPI_PRODUCTION_VERIFY_PASS", module_files=n, contract=c, upstream=u, tests=t)

if __name__ == "__main__":
    print(json.dumps(verify(), sort_keys=True))
