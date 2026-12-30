"""Reproduce RESTART's E2E calls on CPU for one problem; after N s print where it is stuck.
usage: python e2e_hang_repro.py DOMAIN PROBLEM THREADS SECONDS   (restart env, PYTHONNOUSERSITE=1)"""
import faulthandler, sys, time
from pathlib import Path
faulthandler.dump_traceback_later(int(sys.argv[4]), exit=True)
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "baselines/symbolicregression-src"))
import numpy as np, scipy, torch
import symbolicregression.model.sklearn_wrapper as w
torch.set_num_threads(int(sys.argv[3]))
d = np.load(REPO / f"data/llm-srbench/lsr_synth/{sys.argv[1]}/{sys.argv[2]}.npz")["train"].astype(float)
d = d[np.random.default_rng(0).choice(len(d), 200, replace=False)]
X, y = d[:, 1:], d[:, 0]
A = np.c_[X, np.ones(len(X))]
X = np.c_[X, A @ np.linalg.lstsq(A, y, rcond=None)[0]]  # upstream appends the candidate's prediction
print("scipy", scipy.__version__, "numpy", np.__version__, flush=True)
m = torch.load(REPO / "data/baseline_weights/e2e/model1.pt", map_location="cpu")
R = w.SymbolicTransformerRegressor
refine, go = R.refine, w.utils_wrapper.BFGSRefinement.go
T = time.time()
def refine_(self, *a, **k):
    print("decoded at %.1f s" % (time.time() - T), flush=True); return refine(self, *a, **k)
def go_(self, *a, **k):
    t = time.time()
    try: return go(self, *a, **k)
    finally: print("  refined one tree in %.1f s" % (time.time() - t), flush=True)
R.refine, w.utils_wrapper.BFGSRefinement.go = refine_, go_
R(model=m, max_input_points=200, n_trees_to_refine=10, rescale=True).fit(X, y)
print("fit done at %.1f s" % (time.time() - T))
