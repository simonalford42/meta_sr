#!/usr/bin/env python3
"""LSR-Synth comparison tables (LaTeX -> PDF).

Published rows are parsed from reports/lsr_synth_literature.md; our rows are
computed from run result JSONs. One table per published scoring protocol.

    python figures/lsrsynth_tables/build_lsrsynth_tables.py
"""
import json
import re
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
LIT = (REPO / "reports/lsr_synth_literature.md").read_text()
OURS = "PySR++"
DOMS = ["matsci", "chem_react", "bio_pop_growth", "phys_osc"]
RUN30, NOES, RUN8 = (REPO / "runs" / r / "results" for r in (
    "lsrsynth_fullops_11-13_3seed_30m", "lsrsynth_fullops_noearlystop_11-16_3seed_30m",
    "lsrsynth_fullops_8core_11-17_3seed_1h"))


def section(start, end):
    i = LIT.index(start)
    return [[c.strip().strip("*") for c in l.strip().strip("|").split("|")]
            for l in LIT[i:LIT.index(end, i)].splitlines() if l.startswith("|")]


def load(*dirs):
    """Later dirs override earlier ones for the same (method, problem, run)."""
    runs = {}
    for d in dirs:
        for f in d.glob("*.json"):
            r = json.loads(f.read_text())
            assert r["completed"], f
            runs[r["method"], r["domain"], r["name"], r["run_index"]] = r
    return runs


def rates(runs, method, split, key):
    """{domain: % solved}, seed-averaged per problem; 'overall' pools problems."""
    pre = "aff_" if method == "evolve" else ""
    per = defaultdict(list)
    for (m, dom, name, _), r in runs.items():
        if m != method:
            continue
        rows = [x for x in r["frontier"] if "train" in x and np.isfinite(x[pre + "train"]["nmse"])]
        best = min(rows, key=lambda x: x[pre + "train"]["nmse"]) if rows else None
        per[dom, name].append(bool(best and best[pre + split] and best[pre + split][key]))
    assert len(per) == 129 and all(len(v) == 3 for v in per.values())
    out = {d: 100 * np.mean([np.mean(v) for (q, _), v in per.items() if q == d]) for d in DOMS}
    return out | {"overall": 100 * np.mean([np.mean(v) for v in per.values()])}


LOW, MID, HIGH = (np.array(c, float) for c in ((244, 165, 110), (250, 250, 250), (110, 170, 220)))


def shade(x, lo, hi):
    """Orange (column min) -> white (midpoint) -> blue (column max)."""
    t = 2 * (x - lo) / (hi - lo) - 1 if hi > lo else 0
    rgb = MID + abs(t) * ((HIGH if t > 0 else LOW) - MID)
    return r"\cellcolor[HTML]{" + "".join(f"{int(round(c)):02X}" for c in rgb) + "}"


def body(groups):
    """Shade each score column from its min to its max; bold its best value."""
    vals = np.array([r[-1] for g in groups for r in g], float).round(1)
    best, worst = vals.max(0), vals.min(0)
    out = []
    for g in groups:
        for *lab, v in g:
            cells = [shade(round(x, 1), w, b) + (rf"\textbf{{{x:.1f}}}" if round(x, 1) == b else f"{x:.1f}")
                     for x, w, b in zip(v, worst, best)]
            out.append(" & ".join(lab + cells) + r" \\")
        out.append(r"\midrule")
    return "\n".join(out[:-1])


r30, r8 = load(RUN30, NOES), load(RUN8)
variants = [("PySR", "baseline", r30, r"1 core, 30 min"), (OURS, "evolve", r30, r"1 core, 30 min"),
            ("PySR", "baseline", r8, r"8 cores, 1 h"), (OURS, "evolve", r8, r"8 cores, 1 h")]


def ours(cols):
    """cols: [(split, key, domain)]"""
    cache = {}
    g = []
    for n, m, runs, bud in variants:
        v = []
        for split, key, dom in cols:
            k = (m, id(runs), split, key)
            cache.setdefault(k, rates(runs, m, split, key))
            v.append(cache[k][dom])
        g.append((n + " (our run)", "--", bud, v))
    return [g[:2], g[2:]]


# Table 1: SR-Scientist protocol
sec, backbone, pub = section("### Table 1: Acc_0.01", "### App. Table 5"), None, {}
for r in sec:
    if r[0] in ("Method",) or set(r[0]) == {"-"}:
        continue
    if not r[1]:
        backbone = r[0]
        continue
    pub[backbone, r[0]] = [float(x) for x in r[1:]]
nl = [k for k in pub if "Without" in k[0]][0][0]
CALLS = r"$\leq$1k LLM calls"
g1 = [[(m, "--", r"$\leq$100k candidates", pub[nl, m]) for m in ("PySR", "uDSR")]]
for b in ("Qwen3-Coder-480B-A35B", "GPT-OSS-120B"):
    g1.append([(m, b.replace("-A35B", ""), CALLS if m != "SR-Scientist" else r"$\sim$1k LLM calls",
                pub[b, m]) for m in ("LaSR", "LLM-SR", "SR-Scientist")])
t1 = body(g1 + ours([("id_test", f"acc95_{t}", d) for d in ["overall"] + DOMS for t in (0.01, 0.001)]))

# Table 2: RESTART protocol (no chemistry), ID then OOD
D3 = [("Biology", "bio_pop_growth"), ("Material Science", "matsci"), ("Physics", "phys_osc")]
rows = {r[0].split(" (OOD")[0] + (" (OOD)" if "(OOD" in r[0] else ""): r
        for r in section("| Dataset | LLMSR NMSE / ACC", "\n---")}
acc = lambda col: [float(rows[f"{n} ({s})"][col].split("/")[1]) for s in ("ID", "OOD") for n, _ in D3]
line = next(l for l in LIT.splitlines() if "Their PySR baseline" in l)
pysr = [float(x) for x in re.findall(r"(?:Bio|MatSci|Phys) (\d+\.\d+)", line)]
assert len(pysr) == 6
g2 = [[("PySR", "--", "40 iterations", pysr), ("LLM-SR", "Qwen3-8B", "1k LLM samples", acc(1)),
       ("RESTART", "Qwen3-8B", "1k LLM samples", acc(2))]]
t2 = body(g2 + ours([(s, "acc95_0.1", d) for s in ("id_test", "ood_test") for _, d in D3]))

# Table 3: LLM-SRBench / PiT-PO protocol. Source columns: Chem, Bio, Phys, MatSci.
order = lambda c, b, p, m: [float(x) for x in (m, c, b, p)]
s1 = {(r[0], r[1]): order(r[3], r[6], r[9], r[12]) for r in
      section("### Table 1: LSR-Synth columns", "For reference") if r[2].replace(".", "").isdigit()}
pit = next(r for r in section("### Table 2: LLM-SRBench with", "The PiT-PO values") if "PiT-PO" in r[0])
appf = [r[4].strip("*").split("/")[1] for r in section("### App. F Table 3", "The PySR values")
        if "Synth" in r[0]]
g3 = [[("PySR", "--", "matched evaluations", order(*appf))]]
g3 += [[(m, b, "1k LLM calls", s1[m, b]) for m, b in
        (("SGA", "GPT-4o-mini"), ("LaSR", "GPT-4o-mini"), ("LLM-SR", "GPT-4o-mini"), ("LLM-SR", "Llama-3.1-8B"))]
       + [("PiT-PO", "Llama-3.1-8B", "2.5k iterations", order(pit[5], pit[8], pit[11], pit[14]))]]
t3 = body(g3 + ours([("id_test", "acc_0.1", d) for d in DOMS]))

H1 = r" & $.01$ & $.001$" * 5
H2 = r" & Biology & Mat.\ sci. & Physics" * 2
HEAD = "Method & LLM & Search budget"
tex = rf"""\documentclass[10pt]{{article}}
\usepackage[margin=0.7in,landscape]{{geometry}}
\usepackage{{booktabs,fontspec,caption}}
\usepackage[table]{{xcolor}}
\setmainfont{{texgyretermes}}[Extension=.otf,UprightFont=*-regular,BoldFont=*-bold,ItalicFont=*-italic,BoldItalicFont=*-bolditalic]
\captionsetup{{font=small,labelfont=bf,width=8.2in}}
\setlength{{\tabcolsep}}{{5pt}}
\pagestyle{{empty}}
\begin{{document}}
\begin{{table}}[p]\centering\small
\caption{{\textbf{{LSR-Synth, all 129 problems.}} Percent of problems solved on the in-distribution test set.
A problem is solved at tolerance $\tau$ if more than 95\% of test points have relative error below $\tau$
(the SR-Scientist protocol). All rows are means of 3 runs. Rows other than ``our run'' are copied from the SR-Scientist paper.
Search budgets differ across methods. {OURS} equations are affinely rescaled on the training set. Cells are shaded within each column from lowest (orange) to highest (blue); best in bold.}}
\begin{{tabular}}{{lll rr rr rr rr rr}}
\toprule
 & & & \multicolumn{{2}}{{c}}{{Overall}} & \multicolumn{{2}}{{c}}{{Mat.\ science}} & \multicolumn{{2}}{{c}}{{Chemistry}} & \multicolumn{{2}}{{c}}{{Biology}} & \multicolumn{{2}}{{c}}{{Physics}} \\
\cmidrule(lr){{4-5}}\cmidrule(lr){{6-7}}\cmidrule(lr){{8-9}}\cmidrule(lr){{10-11}}\cmidrule(lr){{12-13}}
{HEAD}{H1} \\
\midrule
{t1}
\bottomrule
\end{{tabular}}
\end{{table}}
\clearpage
\begin{{table}}[p]\centering\small
\caption{{\textbf{{Comparison under the RESTART protocol.}} Percent of problems solved at $\tau=0.1$ after dropping the
worst 5\% of test points. RESTART does not report chemistry, leaving 93 problems. Rows other than ``our run'' are copied from the RESTART
paper, which does not state its number of runs; our rows are means of 3 runs. Cells are shaded within each column from lowest (orange) to highest (blue); best in bold.}}
\begin{{tabular}}{{lll rrr rrr}}
\toprule
 & & & \multicolumn{{3}}{{c}}{{In-distribution}} & \multicolumn{{3}}{{c}}{{Out-of-distribution}} \\
\cmidrule(lr){{4-6}}\cmidrule(lr){{7-9}}
{HEAD}{H2} \\
\midrule
{t2}
\bottomrule
\end{{tabular}}

\vspace{{2.5em}}
\caption{{\textbf{{Comparison under the LLM-SRBench protocol.}} Percent of problems where \emph{{every}} in-distribution test point has
relative error at most $0.1$. PiT-PO is copied from its paper and the other rows, except ``our run'', from the LLM-SRBench paper. Neither
states its number of runs; our rows are means of 3 runs. Cells are shaded within each column from lowest (orange) to highest (blue); best in bold.}}
\begin{{tabular}}{{lll rrrr}}
\toprule
{HEAD} & Mat.\ science & Chemistry & Biology & Physics \\
\midrule
{t3}
\bottomrule
\end{{tabular}}
\end{{table}}
\end{{document}}
"""
out = HERE / "lsrsynth_comparison_tables.tex"
out.write_text(tex)
subprocess.run(["tectonic", str(out)], check=True)
print(t1, t2, t3, sep="\n\n")
