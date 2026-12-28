"""How much does RESTART's released Acc (bench/pipelines.py) differ from the metric it describes?

Its argwhere/argsort shapes make it test only the first test point. This scores our own
runs both ways: tau=0.1 on >=95% of points (as described) vs first point only (as released).
"""
import json
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "scripts")]
from lsr_synth import load_problem  # noqa: E402
from lsrsynth_audit_rescore import evaluate  # noqa: E402


def one(f):
    r = json.loads(Path(f).read_text())
    pre = "aff_" if r["method"] == "evolve" else ""
    rows = [x for x in r["frontier"] if "train" in x and np.isfinite(x[pre + "train"]["nmse"])]
    if not rows:
        return r, None
    eq = min(rows, key=lambda x: x[pre + "train"]["nmse"])["equation"]
    d = load_problem(r["domain"], r["name"])
    a, b = 0.0, 1.0
    if pre:
        p, y = evaluate(eq, d["train"][0]), d["train"][1]
        dp = p - p.mean()
        b = dp @ (y - y.mean()) / (dp @ dp) if dp @ dp > 0 else 0.0
        a = y.mean() - b * p.mean()
    out = {}
    for s in ("id_test", "ood_test"):
        X, y = d[s]
        rel = np.abs(a + b * evaluate(eq, X) - y) / (np.abs(y) + 1e-10)
        rel = np.where(np.isfinite(rel), rel, np.inf)
        out[s] = (np.mean(rel <= 0.1) >= 0.95, rel[0] <= 0.1)
    return r, out


if __name__ == "__main__":
    files = [f for d in sys.argv[1:] for f in sorted(Path(d, "results").glob("*.json"))]
    acc = defaultdict(list)
    with Pool(8) as pool:
        for r, o in pool.imap_unordered(one, files, chunksize=8):
            for s in ("id_test", "ood_test"):
                acc[r["method"], s, r["domain"]].append(o[s] if o else (False, False))
    for k, v in sorted(acc.items()):
        d, f = 100 * np.mean(v, 0)
        print(f"{k[0]:9} {k[1]:9} {k[2]:15} as described {d:6.2f}   first point only {f:6.2f}   n={len(v)}")
