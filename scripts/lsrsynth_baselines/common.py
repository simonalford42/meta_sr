"""Shared helpers for running published baselines on our LSR-Synth copy."""
import json
import os
import re
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("LSRSYNTH_DATA_DIR", REPO / "data/llm-srbench/lsr_synth"))
SPLITS = {"train_data": "train", "id_test_data": "id_test", "ood_test_data": "ood_test"}
_lock = threading.Lock()


def problems(domain):
    """[{name, symbols, descs, expression}] with names/descriptions as in LLM-SRBench."""
    out = []
    for p in json.loads((DATA / "manifest.json").read_text()):
        if p["domain"] != domain:
            continue
        m = [re.match(r"(?:Output|Input \d+): (.+?) - (.*)$", l) for l in p["description"].split("\n")[1:]]
        assert [x[1] for x in m] == p["symbols"], p["name"]
        out.append({"name": p["name"], "symbols": p["symbols"], "descs": [x[2] for x in m],
                    "expression": p["expression"]})
    return out


def append_jsonl(path, rec):
    rec["t"] = time.time()
    with _lock, open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def log_candidate(path, program, result, seconds, score_key):
    """One line per evaluated candidate: program, train score (= -MSE), fitted constants."""
    out, ok = result
    score = params = None
    if ok and isinstance(out, dict):
        score, params = out.get(score_key), out.get("optimized_params")
    append_jsonl(path, {"program": program, "ok": bool(ok), "seconds": seconds,
                        "score": None if score is None else float(score),
                        "params": None if params is None else [float(x) for x in params]})
