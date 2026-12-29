"""Run RESTART (baselines/restart-src, unmodified) on our LSR-Synth data.

    cwd must contain e2e.pt. Usage:
    python restart_run.py OUT_DIR --dataset bio_pop_growth --problems BPG10,BPG18 \
        --port 10005 --workers 2 [--max-samples 1000] [--e2e-slots 10]

Wraps upstream eval.py: (1) reads our npz files instead of the gated HF dataset,
(2) logs every candidate and every E2E call, (3) caps concurrent E2E processes on
the GPU with file locks taken before upstream starts its 60 s E2E timeout.
"""
import argparse
import fcntl
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "baselines/restart-src"),
                str(HERE.parents[1] / "baselines/symbolicregression-src")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--problems", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--max-samples", type=int, default=1000)
    ap.add_argument("--e2e-slots", type=int, default=10)
    a = ap.parse_args()
    os.environ["PYTHONFAULTHANDLER"] = "1"  # E2E children print their stack on SIGABRT (catch_e2e_hang.sh)
    assert os.environ.get("WANDB_MODE") == "disabled", "upstream would upload runs to wandb"

    import numpy as np
    import yaml
    from common import DATA, SPLITS, append_jsonl, log_candidate, problems
    import bench.datamodules as dm
    import eval as upstream_eval
    from methods.RESTART import evaluator
    from methods.RESTART.searcher import RESTARTSearcher

    out = Path(a.out).resolve()
    (out / "candidates").mkdir(parents=True, exist_ok=True)
    slots = out / "e2e_slots"
    slots.mkdir(exist_ok=True)
    current = {}

    def setup(self):
        self.problems = []
        for p in problems(self._dataset_identifier):
            d = np.load(DATA / self._dataset_identifier / f"{p['name']}.npz")
            self.problems.append(dm.SynProblem(
                dataset_identifier=self._dataset_identifier, equation_idx=p["name"],
                gt_equation=dm.Equation(symbols=p["symbols"], symbol_descs=p["descs"],
                                        symbol_properties=["O"] + ["V"] * (len(p["symbols"]) - 1),
                                        expression=p["expression"]),
                samples={k: d[v].astype(np.float64) for k, v in SPLITS.items()}))
        self.name2id = {p.equation_idx: i for i, p in enumerate(self.problems)}

    dm.BaseSynthDataModule.setup = setup

    discover = RESTARTSearcher.discover

    def logged_discover(self, task):
        current["name"] = task.name
        f = out / "candidates" / f"{task.name}.jsonl"
        if f.exists():  # interrupted earlier attempt: upstream restarts the problem from scratch
            f.rename(f.with_suffix(f".interrupted_{int(time.time())}"))
        return discover(self, task)

    RESTARTSearcher.discover = logged_discover

    run = evaluator.LocalSandbox.run

    def logged_run(self, program, function_to_run, *args, **kw):
        t = time.time()
        res = run(self, program, function_to_run, *args, **kw)
        if function_to_run == "evaluate":
            log_candidate(out / "candidates" / f"{current['name']}.jsonl", program, res, time.time() - t, "loss")
        return res

    evaluator.LocalSandbox.run = logged_run

    e2e = evaluator._run_e2e_once

    def logged_e2e(*args, **kw):
        t0 = time.time()
        while True:
            for i in range(a.e2e_slots):
                fh = open(slots / str(i), "w")
                try:
                    fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError:
                    fh.close()
                    continue
                t1 = time.time()
                try:
                    r = e2e(*args, **kw)
                finally:
                    fh.close()
                append_jsonl(out / f"e2e_{current['name']}.jsonl", {
                    "wait": t1 - t0, "seconds": time.time() - t1, "ok": bool(r and r.get("ok")),
                    "error": "timeout" if r is None else r.get("error")})
                return r
            time.sleep(0.2)

    evaluator._run_e2e_once = logged_e2e

    cfg = yaml.safe_load((HERE.parents[1] / "baselines/restart-src/configs/RESTART_qwen3_8b.yaml").read_text())
    cfg["global_max_sample_num"] = a.max_samples
    cfg_path = out / f"config_{a.dataset}.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    sys.argv = ["eval.py", "--searcher_config", str(cfg_path), "--dataset", a.dataset,
                "--problem_name", a.problems, "--local_llm_port", str(a.port),
                "--num_workers", str(a.workers), "--resume_from", str(out)]
    upstream_eval.main()


if __name__ == "__main__":
    main()
