"""Experiment driver: discovery runs (resumable) and final evaluation of the best algorithms."""
import argparse
import json
import os
import time

from .context import RunContext, atomic_write_json
from .llm import make_client
from .methods import make_method
from .sandbox import run_evaluation
from .baselines import BASELINES
from . import codeutils


def load_cfg(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def run_dir(cfg, method, run):
    return os.path.join(cfg["results_dir"], "discovery", method, f"run{run}")


def discovery(cfg, method, run, llm):
    ctx = RunContext(cfg, method, run, llm, run_dir(cfg, method, run))
    if ctx.state.get("done"):
        return
    algo = make_method(method)
    T = cfg["discovery"]["candidates_per_run"]
    while ctx.state["t"] < T:
        t = ctx.state["t"]
        ctx.begin_candidate(t)
        t0 = time.time()
        algo.step(ctx, t)
        ctx.state["t"] = t + 1
        ctx.checkpoint()
        last, best = ctx.state["last"], ctx.state["best"]
        print(f"[{method} run{run}] t={t + 1}/{T} {last['name']}: {last['score']:.4f}"
              f"{'' if last['valid'] else ' (failed)'} | best {best['score'] if best else 0:.4f} "
              f"| {time.time() - t0:.0f} s", flush=True)
    ctx.state["done"] = True
    ctx.state["finished"] = time.time()
    ctx.checkpoint()


def final_evaluation(cfg):
    fe, d = cfg["final_eval"], cfg["discovery"]
    out_root = os.path.join(cfg["results_dir"], "final")
    jobs = []
    for method in d["methods"]:
        for run in range(1, d["runs"] + 1):
            path = os.path.join(run_dir(cfg, method, run), "state.json")
            if not os.path.exists(path):
                continue
            with open(path, encoding="utf-8") as fh:
                best = json.load(fh).get("best")
            if best:
                jobs.append((method, run, best["code"], codeutils.class_name(best["code"])))
    for name in fe["baselines"]:
        code, cls = BASELINES[name]
        jobs.append((name, 0, code, cls))
    for dim in fe["dims"]:
        for method, run, code, cls in jobs:
            out = os.path.join(out_root, f"{dim}D", f"{method}_run{run}.json")
            if os.path.exists(out):
                continue
            os.makedirs(os.path.dirname(out), exist_ok=True)
            spec = {"code": code, "class_name": cls, "dim": dim, "budget": fe["budget"],
                    "functions": d["functions"], "instances": fe["instances"], "seeds": fe["seeds"],
                    "workers": d["workers"], "curve_points": 50}
            t0 = time.time()
            res = run_evaluation(spec, fe["eval_timeout_s"])
            res.update({"method": method, "run": run, "dim": dim})
            atomic_write_json(out, res)
            print(f"[final {dim}D] {method} run{run}: "
                  f"{res.get('aocc_mean', 0):.4f}{'' if res.get('valid') else ' (failed)'} "
                  f"| {time.time() - t0:.0f} s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--stage", choices=["discovery", "final", "all"], default="all")
    ap.add_argument("--methods", nargs="*", help="subset of methods (default: all in config)")
    ap.add_argument("--runs", nargs="*", type=int, help="subset of run indices (default: 1..runs)")
    args = ap.parse_args()
    cfg = load_cfg(args.config)
    methods = args.methods or cfg["discovery"]["methods"]
    runs = args.runs or list(range(1, cfg["discovery"]["runs"] + 1))
    if args.stage in ("discovery", "all"):
        llm = make_client(cfg["llm"])
        for run in runs:  # interleaved: run 1 of every method first, then run 2, ...
            for method in methods:
                discovery(cfg, method, run, llm)
    if args.stage in ("final", "all"):
        final_evaluation(cfg)


if __name__ == "__main__":
    main()
