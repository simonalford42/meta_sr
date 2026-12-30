"""ID scores of PySR / PySR++ on exactly the problems a baseline has finished.
usage: compare_subset.py SCORES.json [...]   (from score.py --json); same run dirs as build_lsrsynth_tables.py"""
import glob, json, sys
from multiprocessing import Pool
import numpy as np
RUNS = {"1c30m": ["lsrsynth_fullops_11-13_3seed_30m"] + sorted(d.split("/")[-1] for d in glob.glob("runs/lsrsynth_fullops_noearlystop_11-16*")),
        "8c1h": ["lsrsynth_fullops_8core_11-17_3seed_1h"]}
KEYS = ("acc95_0.1", "acc95_0.01", "acc95_0.001", "acc_0.1")
def one(f):
    r = json.load(open(f)); pre = "aff_" if r["method"] == "evolve" else ""
    rows = [x for x in r["frontier"] if "train" in x and np.isfinite(x[pre + "train"]["nmse"])]
    m = min(rows, key=lambda x: x[pre + "train"]["nmse"])[pre + "id_test"] if rows else {}
    return (r["method"], r["name"], r["run_index"]), [bool(m.get(k)) for k in KEYS]
if __name__ == "__main__":
    with Pool(8) as p:
        res = {t: {k: v for d in ds for k, v in p.map(one, sorted(glob.glob(f"runs/{d}/results/*.json")), 8)} for t, ds in RUNS.items()}
    print("columns:", *KEYS)
    for f in sys.argv[1:]:
        rows = json.load(open(f)); names = {r["name"] for r in rows}
        print(f.split("/")[-1], len(rows), "problems:", *["%.1f" % (100 * np.mean([bool(r.get("id_test", {}).get(k)) for r in rows])) for k in KEYS])
        for t in RUNS:
            for m in ("baseline", "evolve"):
                v = [x for (mm, n, _), x in res[t].items() if mm == m and n in names]
                print("   ", t, m, f"n={len(v)}", *["%.1f" % x for x in 100 * np.mean(v, 0)])
