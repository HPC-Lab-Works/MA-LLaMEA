"""Builds the paper's tables (LaTeX), figures (PDF) and a JSON summary from the results folder.

    python -m malamea.analysis --config config.json --out analysis_out
"""
import argparse
import itertools
import json
import os
from collections import Counter

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

from .codeutils import ast_profile, profile_distance
from .evaluate import GROUPS

PROPOSED = "MA-LLaMEA"
LABEL = {"MA-LLaMEA": "MA-LLaMEA", "LLaMEA": "LLaMEA (1+1)", "EoH": "EoH-style", "RS": "LLM random search",
         "MA-G": "Generator only", "MA-GR": "+ Reviewer", "MA-GRD": "+ Reviewer + Debug",
         "CMA-ES": "CMA-ES (IPOP)", "DE": "DE", "PSO": "PSO"}
ABLATION = ["MA-G", "MA-GR", "MA-GRD", "MA-LLaMEA"]


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def holm(pvals):
    order = np.argsort(pvals)
    adj = np.empty(len(pvals))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(pvals) - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj


def fmt(m, s=None, d=3):
    return f"{m:.{d}f}" if s is None else f"{m:.{d}f} $\\pm$ {s:.{d}f}"


def write_table(path, caption, label, header, rows, align=None, wide=False):
    align = align or "l" + "c" * (len(header) - 1)
    env = "table*" if wide else "table"
    width = "\\textwidth" if wide else "\\columnwidth"
    lines = [f"\\begin{{{env}}}[!t]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             (f"\\resizebox{{{width}}}{{!}}{{%" if not wide else "{%"), f"\\begin{{tabular}}{{{align}}}", "\\hline",
             " & ".join(header) + " \\\\", "\\hline"]
    lines += [" & ".join(str(c) for c in r) + " \\\\" for r in rows]
    lines += ["\\hline", "\\end{tabular}}", f"\\end{{{env}}}"]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


# ======================================================================== discovery
def discovery_stats(cfg):
    d = cfg["discovery"]
    out = {}
    for m in d["methods"]:
        runs = []
        for r in range(1, d["runs"] + 1):
            cands = read_jsonl(os.path.join(cfg["results_dir"], "discovery", m, f"run{r}", "candidates.jsonl"))
            if not cands:
                continue
            scores = np.array([c["score"] for c in cands])
            profiles = [ast_profile(c["code"]) for c in cands if c["valid"]]
            pairs = list(itertools.combinations(range(len(profiles)), 2))
            div = float(np.mean([profile_distance(profiles[i], profiles[j]) for i, j in pairs])) if pairs else float("nan")
            runs.append({
                "run": r, "n": len(cands), "best": float(scores.max()),
                "trajectory": np.maximum.accumulate(scores).tolist(),
                "validity": float(np.mean([c["valid"] for c in cands])),
                "timeouts": int(sum(bool(c.get("timeout")) for c in cands)),
                "llm_calls": int(sum(c["llm_calls"] for c in cands)),
                "prompt_tokens": int(sum(c["prompt_tokens"] for c in cands)),
                "completion_tokens": int(sum(c["completion_tokens"] for c in cands)),
                "llm_hours": sum(c["llm_seconds"] for c in cands) / 3600,
                "eval_hours": sum(c.get("eval_time", 0) for c in cands) / 3600,
                "diversity": div,
                "actions": Counter(c.get("action", "") for c in cands),
                "action_success": _action_success(cands),
                "review_revise_rate": _rate(cands, lambda c: c.get("review_verdict") == "REVISE", "review_verdict"),
                "debug_fix_rate": _rate(cands, lambda c: c.get("debug_fixes", 0) > 0, "debug_fixes"),
            })
        out[m] = runs
    return out


def _rate(cands, pred, key):
    sub = [c for c in cands if key in c]
    return float(np.mean([pred(c) for c in sub])) if sub else float("nan")


def _action_success(cands):
    res, best = {}, -1.0
    for c in cands:
        a = c.get("action", "")
        n, s = res.get(a, (0, 0))
        res[a] = (n + 1, s + int(c["valid"] and c["score"] > best))
        if c["valid"]:
            best = max(best, c["score"])
    return res


# ======================================================================== final evaluation
def final_stats(cfg):
    root = os.path.join(cfg["results_dir"], "final")
    out = {}
    if not os.path.isdir(root):
        return out
    for dim_dir in sorted(os.listdir(root)):
        dim = int(dim_dir.rstrip("D"))
        for fn in os.listdir(os.path.join(root, dim_dir)):
            with open(os.path.join(root, dim_dir, fn), encoding="utf-8") as fh:
                r = json.load(fh)
            out.setdefault(r["method"], {}).setdefault(dim, []).append(r)
    return out


def method_function_means(results):
    valid = [r for r in results if r.get("valid")]
    if not valid:
        return None
    fids = sorted(valid[0]["per_function"], key=int)
    return np.array([np.mean([r["per_function"][f] for r in valid]) for f in fids])


# ======================================================================== main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--out", default="analysis_out")
    args = ap.parse_args()
    with open(args.config, encoding="utf-8") as fh:
        cfg = json.load(fh)
    tdir, fdir = os.path.join(args.out, "tables"), os.path.join(args.out, "figures")
    os.makedirs(tdir, exist_ok=True)
    os.makedirs(fdir, exist_ok=True)
    disc = discovery_stats(cfg)
    fin = final_stats(cfg)
    summary = {"discovery": {}, "final": {}, "tests": {}}
    methods = [m for m in cfg["discovery"]["methods"] if disc.get(m)]
    dims = sorted({d for v in fin.values() for d in v})

    # ---- Table: discovery performance and cost
    rows = []
    for m in methods:
        R = disc[m]
        g = lambda k: np.array([r[k] for r in R], dtype=float)
        s = {k: (float(np.nanmean(g(k))), float(np.nanstd(g(k), ddof=1)) if len(R) > 1 else 0.0)
             for k in ("best", "validity", "diversity", "llm_calls", "prompt_tokens", "completion_tokens",
                       "llm_hours", "eval_hours")}
        s["runs"] = len(R)
        summary["discovery"][m] = s
        rows.append([LABEL[m], len(R), fmt(*s["best"]), f"{100 * s['validity'][0]:.1f}",
                     fmt(*s["diversity"], d=3), f"{s['llm_calls'][0]:.0f}",
                     f"{(s['prompt_tokens'][0] + s['completion_tokens'][0]) / 1e6:.2f}",
                     f"{s['llm_hours'][0] + s['eval_hours'][0]:.1f}"])
    write_table(os.path.join(tdir, "discovery.tex"),
                "Algorithm discovery on BBOB (5-D): best AOCC found per run (mean $\\pm$ standard deviation over runs), "
                "validity rate $V$, structural diversity $D$, and cost per run.",
                "tab:discovery",
                ["Method", "Runs", "Best AOCC $\\uparrow$", "$V$ (\\%) $\\uparrow$", "$D$", "LLM calls",
                 "Tokens (M)", "Hours"], rows, wide=True)

    # ---- Table: final evaluation on unseen instances, 5/10/20-D
    all_final = [m for m in methods + cfg["final_eval"]["baselines"] if m in fin]
    rows = []
    for m in all_final:
        row = [LABEL.get(m, m)]
        for d in dims:
            vals = [r["aocc_mean"] for r in fin[m].get(d, []) if r.get("valid")]
            if not vals:
                row.append("--")
                continue
            summary["final"].setdefault(m, {})[d] = (float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
            row.append(fmt(*summary["final"][m][d]) if len(vals) > 1 else fmt(vals[0]))
        rows.append(row)
    if rows:
        write_table(os.path.join(tdir, "final.tex"),
                    "AOCC of the best discovered algorithms on unseen BBOB instances "
                    f"({len(cfg['final_eval']['instances'])} instances, {len(cfg['final_eval']['seeds'])} seeds, "
                    f"budget {cfg['final_eval']['budget']}). LLM-based methods: mean $\\pm$ standard deviation over the "
                    "best algorithm of each discovery run.",
                    "tab:final", ["Method"] + [f"{d}-D" for d in dims], rows)

    # ---- Table: per function group (5-D)
    if 5 in dims:
        rows = []
        for m in all_final:
            res = [r for r in fin[m].get(5, []) if r.get("valid")]
            if res:
                rows.append([LABEL.get(m, m)] + [fmt(np.mean([r["per_group"][g] for r in res]))
                                                 if g in res[0]["per_group"] else "--" for g in GROUPS])
        write_table(os.path.join(tdir, "groups.tex"),
                    "AOCC by BBOB function group (5-D, unseen instances).", "tab:groups",
                    ["Method", "Separable", "Low/mod. cond.", "High cond.", "Multimodal (adequate)",
                     "Multimodal (weak)"], rows)

    # ---- Table: ablation
    abl = [m for m in ABLATION if m in summary["discovery"]]
    if abl:
        rows = []
        for m in abl:
            s = summary["discovery"][m]
            f5 = summary["final"].get(m, {}).get(5)
            rows.append([LABEL[m], fmt(*s["best"]), fmt(*f5) if f5 else "--", f"{100 * s['validity'][0]:.1f}",
                         f"{s['llm_calls'][0]:.0f}", f"{s['llm_hours'][0] + s['eval_hours'][0]:.1f}"])
        write_table(os.path.join(tdir, "ablation.tex"),
                    "Ablation of the MA-LLaMEA agents (Performance Agent and Coordinator present in all configurations).",
                    "tab:ablation", ["Configuration", "Discovery AOCC", "Unseen 5-D AOCC", "$V$ (\\%)", "LLM calls",
                                     "Hours"], rows)

    # ---- Statistical tests
    tests = []
    if PROPOSED in disc:
        prop_runs = [r["best"] for r in disc[PROPOSED]]
        for m in methods:
            if m == PROPOSED:
                continue
            other = [r["best"] for r in disc[m]]
            if len(prop_runs) > 1 and len(other) > 1:
                p = stats.mannwhitneyu(prop_runs, other, alternative="two-sided").pvalue
                tests.append(("Discovery, runs (MWU)", m, float(p),
                              PROPOSED if np.median(prop_runs) > np.median(other) else m))
        if PROPOSED in fin:
            for d in dims:
                a = method_function_means(fin[PROPOSED].get(d, []))
                for m in all_final:
                    if m == PROPOSED or a is None:
                        continue
                    b = method_function_means(fin[m].get(d, []))
                    if b is not None and np.any(a != b):
                        p = stats.wilcoxon(a, b, alternative="two-sided").pvalue
                        tests.append((f"Unseen {d}-D, functions (W)", m, float(p),
                                      PROPOSED if np.median(a - b) > 0 else m))
    if tests:
        adj = holm(np.array([t[2] for t in tests]))
        summary["tests"] = [{"test": t[0], "versus": t[1], "p": t[2], "p_holm": float(a), "favours": t[3]}
                            for t, a in zip(tests, adj)]
        cols = list(dict.fromkeys(t[0] for t in tests))
        versus = list(dict.fromkeys(t[1] for t in tests))
        cell = {}
        for t, a in zip(tests, adj):
            sign = "+" if t[3] == PROPOSED else "$-$"
            txt = (f"{a:.3f}" if a >= 0.001 else "$<$0.001") + f" ({sign})"
            cell[(t[1], t[0])] = f"\\textbf{{{txt}}}" if a < 0.05 else txt
        rows = [[LABEL.get(v, v)] + [cell.get((v, c), "--") for c in cols] for v in versus]
        heads = ["Versus"] + [c.replace(", runs (MWU)", " (MWU)").replace(", functions (W)", " (W)") for c in cols]
        write_table(os.path.join(tdir, "stats.tex"),
                    "Holm-corrected $p$-values of two-sided tests comparing MA-LLaMEA with each method. "
                    "(+): higher median for MA-LLaMEA, ($-$): higher median for the other method, bold: significant at "
                    "$\\alpha = 0.05$. MWU: Mann-Whitney U test on the best AOCC of the five discovery runs. W: Wilcoxon "
                    "signed-rank test on the 24 per-function AOCC values on unseen instances.", "tab:stats", heads, rows)

    # ---- Evolution Agent decisions
    if PROPOSED in disc:
        agg = {}
        for r in disc[PROPOSED]:
            for a, (n, s) in r["action_success"].items():
                N, S = agg.get(a, (0, 0))
                agg[a] = (N + n, S + s)
        summary["evolution_actions"] = {a: {"count": n, "improvement_rate": s / n if n else 0} for a, (n, s) in agg.items()}

    # ---- Generalisation degradation G
    for m, per in summary["final"].items():
        if 5 in per:
            summary.setdefault("generalisation", {})[m] = {
                f"5->{d}": 100 * (per[5][0] - per[d][0]) / per[5][0] for d in per if d != 5 and per[5][0] > 0}

    # ---- Figure: discovery trajectories
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for m in methods:
        T = np.array([r["trajectory"] for r in disc[m] if len(r["trajectory"]) == disc[m][0]["n"]])
        if len(T) == 0:
            continue
        x = np.arange(1, T.shape[1] + 1)
        mu = T.mean(0)
        ax.plot(x, mu, label=LABEL[m], lw=1.6 if m == PROPOSED else 1.1)
        if len(T) > 1:
            ax.fill_between(x, mu - T.std(0), mu + T.std(0), alpha=0.12)
    ax.set_xlabel("Generated algorithms")
    ax.set_ylabel("Best-so-far AOCC")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(fdir, "discovery_convergence.pdf"))
    plt.close(fig)

    # ---- Figure: BBOB convergence on unseen instances
    for d in dims:
        fig, ax = plt.subplots(figsize=(6, 3.6))
        for m in all_final:
            res = [r for r in fin[m].get(d, []) if r.get("valid")]
            if not res:
                continue
            curves = np.array([np.mean(list(r["curves"].values()), axis=0) for r in res])
            ax.plot(res[0]["curve_idx"], curves.mean(0), label=LABEL.get(m, m), lw=1.6 if m == PROPOSED else 1.1)
        ax.set_xscale("log")
        ax.set_xlabel("Function evaluations")
        ax.set_ylabel("Mean best-so-far log$_{10}$ precision")
        ax.set_title(f"BBOB, {d}-D, unseen instances")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, ncol=2)
        fig.tight_layout()
        fig.savefig(os.path.join(fdir, f"bbob_convergence_{d}D.pdf"))
        plt.close(fig)

    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1, default=str)
    print(json.dumps({k: v for k, v in summary.items() if k != "tests"}, indent=1, default=str))
    print(f"Tables in {tdir}, figures in {fdir}")


if __name__ == "__main__":
    main()
