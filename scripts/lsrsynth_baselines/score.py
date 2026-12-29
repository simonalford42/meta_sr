"""Score baseline runs with the shared LSR-Synth metrics (lsr_synth.metrics).

Per problem: the logged candidate with the lowest train MSE, with the constants the
method itself fitted on train, evaluated on ID and OOD test. Run in the meta_sr env.

    python score.py RUN_DIR [RUN_DIR ...] [--json out.json]
"""
import argparse
import json
import multiprocessing as mp
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from lsr_synth import load_problem, metrics  # noqa: E402

DOMAIN = {"CRK": "chem_react", "BPG": "bio_pop_growth", "PO": "phys_osc", "MATSCI": "matsci"}


def _predict(program, params, Xs, q):
    ns = {}
    exec(program, ns)  # noqa: S102 (LLM-written numpy code the method itself already ran)
    with np.errstate(all="ignore"):
        q.put({k: np.broadcast_to(np.asarray(ns["equation"](*X.T, np.array(params)), float), len(X)).copy()
               for k, X in Xs.items()})


def predict(program, params, Xs, timeout=60):
    q = mp.Queue()
    p = mp.Process(target=_predict, args=(program, params, Xs, q), daemon=True)
    p.start()
    try:
        return q.get(timeout=timeout)
    except Exception:  # noqa: BLE001
        return None
    finally:
        p.terminate()


def score_file(f):
    name = f.stem
    dom = DOMAIN[re.match(r"[A-Z]+", name)[0]]
    data = load_problem(dom, name)
    cands = [json.loads(l) for l in f.read_text().splitlines()]
    good = sorted((c for c in cands if c["score"] is not None and c["params"] and np.isfinite(c["score"])),
                  key=lambda c: -c["score"])
    base = {"domain": dom, "name": name, "n_candidates": len(cands), "n_valid": len(good),
            "hours": (cands[-1]["t"] - cands[0]["t"]) / 3600 if cands else 0}
    for c in good[:20]:  # skip programs that do not re-execute
        yp = predict(c["program"], c["params"], {k: X for k, (X, _) in data.items()})
        if yp is None:
            continue
        m = {k: metrics(yp[k], data[k][1]) for k in data}
        mse = float(np.mean((yp["train"] - data["train"][1]) ** 2))
        if not np.isclose(mse, -c["score"], rtol=1e-3, atol=1e-12):
            print(f"warning: {name} train MSE {mse:.4g} != logged {-c['score']:.4g}")
        return base | {"train_mse": mse, "params": c["params"], "program": c["program"], **m}
    return base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--json")
    a = ap.parse_args()
    files = sorted(f for r in a.runs for f in Path(r).glob("**/candidates/*.jsonl")
                   if not any(p.startswith("smoke") for p in f.relative_to(r).parts))
    rows = [score_file(f) for f in files]
    print(f"{'problem':10} {'cands':>6} {'valid':>6} {'hours':>6} {'ID nmse':>9} {'id.01':>6} {'id.1':>5} "
          f"{'strict.1':>8} {'OOD nmse':>9} {'ood.01':>6}")
    for r in rows:
        i, o = r.get("id_test"), r.get("ood_test")
        s = f"{r['name']:10} {r['n_candidates']:6d} {r['n_valid']:6d} {r['hours']:6.2f} "
        print(s + (f"{i['nmse']:9.2e} {i['acc95_0.01']!s:>6} {i['acc95_0.1']!s:>5} {i['acc_0.1']!s:>8} "
                   f"{o['nmse']:9.2e} {o['acc95_0.01']!s:>6}" if i else "no scorable candidate"))
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
