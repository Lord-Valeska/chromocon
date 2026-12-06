"""ESS diagnostic gates. Sampling and checkpoint orchestration live only in production.generation."""

from __future__ import annotations

import numpy as np

from model.ccmp.features import scalar_names


def _summarize(stat, name, how) -> dict:
    values = np.asarray(stat[name].values, dtype=float).ravel()
    finite = values[np.isfinite(values)]
    return {
        "n": int(values.size),
        "n_nonfinite": int(np.sum(~np.isfinite(values))),
        "value": None if finite.size == 0 else float(how(finite)),
    }


def diagnose(chains: np.ndarray, extras: dict) -> dict:
    import arviz as az
    data = {"z_global": np.asarray(chains[:, :, -1], dtype=float)}
    mismatched = {}
    for name, value in extras.items():
        value = np.asarray(value, dtype=float)
        if value.shape[:2] != chains.shape[:2]:
            mismatched[name] = list(value.shape)
            continue
        data[name] = value
    idata = az.from_dict(posterior=data)
    rhat = az.rhat(idata, method="rank")
    bulk = az.ess(idata, method="bulk")
    tail = az.ess(idata, method="tail")
    out = {"n_chain": int(chains.shape[0]), "n_draw": int(chains.shape[1]), "mismatched": mismatched}
    for name in data:
        label = "global" if name == "z_global" else name
        out[f"rhat_{label}"] = _summarize(rhat, name, np.max)
        out[f"bulk_{label}"] = _summarize(bulk, name, np.min)
        out[f"tail_{label}"] = _summarize(tail, name, np.min)
    return out


def _ok(item: dict | None, kind: str) -> bool:
    if item is None or item["n_nonfinite"] or item["value"] is None:
        return False
    if kind == "rhat":
        return item["value"] <= 1.01
    return item["value"] >= 400


def latent_passed(diag: dict) -> bool:
    names = ["global", "eta"]
    for name in names:
        if not (_ok(diag.get(f"rhat_{name}"), "rhat") and _ok(diag.get(f"bulk_{name}"), "ess") and _ok(diag.get(f"tail_{name}"), "ess")):
            return False
    return not diag.get("mismatched")


def feature_passed(diag: dict) -> bool:
    for name in scalar_names():
        if not (_ok(diag.get(f"rhat_{name}"), "rhat") and _ok(diag.get(f"bulk_{name}"), "ess") and _ok(diag.get(f"tail_{name}"), "ess")):
            return False
    return True
