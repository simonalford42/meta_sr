"""Run PiT-PO (single-GPU edition, unmodified) on one LSR-Synth problem.

    python pitpo_run.py OUT_DIR --domain chem_react --problem CRK6 --model PATH \
        --gpu $CUDA_VISIBLE_DEVICES [--max-samples 2500]

Builds the prompt file and train.csv that upstream's launcher expects, then runs
it with the hyperparameters of upstream's run_experiment.sh. Every candidate is
logged with its fitted constants.
"""
import argparse
import os
import runpy
import signal
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / "baselines/pitpo-src/PiT-PO_for_1_GPU"


def write_spec(path, p):
    """Upstream's specification_oscillator1_numpy.txt with this problem's variables."""
    names, descs = p["symbols"][1:], p["descs"][1:]
    listed = descs[0] if len(descs) == 1 else ", ".join(descs[:-1]) + ", and " + descs[-1]
    t = (SRC / "specs/specification_oscillator1_numpy.txt").read_text()
    head, rest = t.split("\nimport numpy as np", 1)
    body, _ = rest.split("@equation.evolve", 1)
    body = body.replace("x, v = inputs[:,0], inputs[:,1]",
                        ", ".join(names) + " = " + ", ".join(f"inputs[:,{i}]" for i in range(len(names))))
    body = body.replace("equation(x, v, params)", f"equation({', '.join(names)}, params)")
    assert "x, v" not in body or names == ["x", "v"]
    args = "\n".join(f"        {n}: A numpy array representing observations of {d}." for n, d in zip(names, descs))
    init = "  +  ".join(f"params[{i}] * {n}" for i, n in enumerate(names)) + f"  + params[{len(names)}]"
    y, yd = p["symbols"][0], p["descs"][0]
    path.write_text(f'''"""
Find the mathematical function skeleton that represents {yd}, given data on {listed}. Please generate the code directly. Do not include any explanation or thought process. Provide only the function code itself.
"""


import numpy as np{body}@equation.evolve
def equation({", ".join(n + ": np.ndarray" for n in names)}, params: np.ndarray) -> np.ndarray:
    """ Mathematical function for {yd}

    Args:
{args}
        params: Array of numeric constants or parameters to be optimized

    Return:
        A numpy array representing {yd} as the result of applying the mathematical function to the inputs.
    """
    {y} = {init}
    return {y}
''')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--domain", required=True)
    ap.add_argument("--problem", required=True)
    ap.add_argument("--model")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--max-samples", type=int, default=2500)
    ap.add_argument("--hours", type=float, help="stop this long after the first LLM call (model loading excluded)")
    ap.add_argument("--prepare-only", action="store_true")
    a = ap.parse_args()

    sys.path.insert(0, str(HERE))
    import numpy as np
    import pandas as pd
    from common import DATA, log_candidate, problems

    out = Path(a.out).resolve()
    (out / "specs").mkdir(parents=True, exist_ok=True)
    (out / "data" / a.problem).mkdir(parents=True, exist_ok=True)
    (out / "candidates").mkdir(exist_ok=True)
    # upstream resolves specs/, data/ and logs/ next to its launcher, so give each run its own copy
    for f in ("launch_grpo.py", "grpo_config.py", "pitpo"):
        if not (out / f).exists():
            (out / f).symlink_to(SRC / f)
    p = next(q for q in problems(a.domain) if q["name"] == a.problem)
    write_spec(out / "specs" / f"specification_{a.problem}_numpy.txt", p)
    tr = np.load(DATA / a.domain / f"{a.problem}.npz")["train"]
    pd.DataFrame(np.column_stack([tr[:, 1:], tr[:, 0]]), columns=p["symbols"][1:] + p["symbols"][:1]).to_csv(
        out / "data" / a.problem / "train.csv", index=False)
    if a.prepare_only:
        return

    os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu
    os.chdir(out)
    sys.path.insert(0, str(out))
    from pitpo import evaluator, sampler
    log = out / "candidates" / f"{a.problem}.jsonl"
    if log.exists():
        log.rename(log.with_suffix(f".interrupted_{int(time.time())}"))
    draw, started = sampler.LocalLLM.draw_samples, []

    def timed_draw(self, *args, **kw):
        if not started:
            started.append(time.time())
        return draw(self, *args, **kw)

    sampler.LocalLLM.draw_samples = timed_draw
    # Candidates inherit the launcher's SIGTERM handler, which never fires while a fitting thread holds the
    # GIL (e.g. 3**4**5**...), so upstream's 30 s limit blocks forever. Let SIGTERM kill them directly.
    child = evaluator.LocalSandbox._compile_and_run_function_with_params

    def killable_child(self, *args, **kw):
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        return child(self, *args, **kw)

    evaluator.LocalSandbox._compile_and_run_function_with_params = killable_child
    run = evaluator.LocalSandbox.run

    def logged_run(self, program, *args, **kw):
        t = time.time()
        res = run(self, program, *args, **kw)
        if a.hours and started and time.time() - started[0] > a.hours * 3600:
            print(f"TIME CAP reached after {a.hours} h", flush=True)
            (out / "DONE").touch()
            os._exit(0)  # this candidate finished after the cap, so it is not logged
        log_candidate(log, program, res, time.time() - t, "score")
        return res

    evaluator.LocalSandbox.run = logged_run
    sys.argv = ["launch_grpo.py", "--problem", a.problem, "--gpu", a.gpu, "--model_path", a.model,
                "--max_samples", str(a.max_samples), "--samples_per_prompt", "4", "--max_new_tokens", "1024",
                "--grpo_lr", "1e-6", "--grpo_batch_size", "4", "--buffer_size", "100", "--reward_scaling", "10.0",
                "--grpo_train_every", "32", "--training_strategy", "continuous",
                "--vllm_gpu_memory_utilization", "0.6", "--load_in_4bit", "--fast_inference", "--log_level", "INFO"]
    runpy.run_path(str(out / "launch_grpo.py"), run_name="__main__")
    (out / "DONE").touch()


if __name__ == "__main__":
    main()
