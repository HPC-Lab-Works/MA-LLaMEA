"""BBOB evaluation of one candidate algorithm. Run as a subprocess:

    python -m malamea.evaluate spec.json out.json

AOCC follows van Stein and Baeck (IEEE TEVC 2025), Eq. (2): best-so-far log10 precision,
clipped to [1e-8, 1e2], normalised and averaged over the evaluation budget.
"""
import json
import math
import random
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor

import numpy as np

LB, UB = -8.0, 2.0  # log10 precision bounds (1e-8, 1e2)
GROUPS = {
    "separable": range(1, 6),
    "low_moderate_conditioning": range(6, 10),
    "high_conditioning_unimodal": range(10, 15),
    "multimodal_adequate_structure": range(15, 20),
    "multimodal_weak_structure": range(20, 25),
}


class BudgetExceeded(Exception):
    pass


class _Bounds:
    def __init__(self, dim):
        self.lb = np.full(dim, -5.0)
        self.ub = np.full(dim, 5.0)


class TrackedFunction:
    """Wraps an IOH BBOB problem; enforces the budget and records the convergence trace."""

    def __init__(self, problem, budget, dim):
        self.problem = problem
        self.budget = budget
        self.dim = dim
        self.bounds = _Bounds(dim)
        self.fopt = problem.optimum.y
        self.n = 0
        self.best = math.inf
        self.trace = np.empty(budget)

    def __call__(self, x):
        if self.n >= self.budget:
            raise BudgetExceeded()
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.shape[0] != self.dim:
            raise ValueError(f"Expected a vector of length {self.dim}, got {x.shape[0]}.")
        y = float(self.problem(x))
        prec = max(y - self.fopt, 1e-300)
        if prec < self.best:
            self.best = prec
        self.trace[self.n] = math.log10(self.best)
        self.n += 1
        return y

    def result(self, curve_points):
        if self.n == 0:
            logp = np.full(self.budget, UB)
        else:
            logp = self.trace.copy()
            logp[self.n:] = logp[self.n - 1]
        clipped = np.clip(logp, LB, UB)
        aocc = float(np.mean(1.0 - (clipped - LB) / (UB - LB)))
        idx = np.unique(np.geomspace(1, self.budget, curve_points).astype(int)) - 1
        return {"aocc": aocc, "final_log_precision": float(clipped[-1]), "used": self.n,
                "curve_idx": (idx + 1).tolist(), "curve": clipped[idx].round(4).tolist()}


_CLS = None


def _init_worker(code, cls_name):
    global _CLS
    ns = {"__name__": "candidate"}
    exec(compile(code, "<candidate>", "exec"), ns)
    _CLS = ns[cls_name]


def _run_one(job):
    import ioh
    fid, inst, seed, dim, budget, curve_points = job
    np.random.seed(seed)
    random.seed(seed)
    problem = ioh.get_problem(fid, instance=inst, dimension=dim)
    f = TrackedFunction(problem, budget, dim)
    t0 = time.time()
    try:
        algo = _CLS(budget=budget, dim=dim)
        algo(f)
    except BudgetExceeded:
        pass
    except Exception:
        return {"fid": fid, "inst": inst, "seed": seed,
                "error": traceback.format_exc(limit=6)[-2500:]}
    res = f.result(curve_points)
    res.update({"fid": fid, "inst": inst, "seed": seed, "time": time.time() - t0})
    return res


def evaluate(spec):
    jobs = [(fid, inst, seed, spec["dim"], spec["budget"], spec.get("curve_points", 50))
            for fid in spec["functions"] for inst in spec["instances"] for seed in spec["seeds"]]
    t0 = time.time()
    results = []
    with ProcessPoolExecutor(max_workers=spec["workers"], initializer=_init_worker,
                             initargs=(spec["code"], spec["class_name"])) as ex:
        for r in ex.map(_run_one, jobs):
            if "error" in r:
                ex.shutdown(wait=False, cancel_futures=True)
                return {"valid": False, "error": f"Runtime error on f{r['fid']} (instance {r['inst']}):\n{r['error']}",
                        "eval_time": time.time() - t0}
            results.append(r)
    return summarise(results, spec, time.time() - t0)


def summarise(results, spec, eval_time):
    aocc = np.array([r["aocc"] for r in results])
    per_function = {}
    for fid in spec["functions"]:
        per_function[str(fid)] = float(np.mean([r["aocc"] for r in results if r["fid"] == fid]))
    per_group = {}
    for g, fids in GROUPS.items():
        vals = [per_function[str(f)] for f in fids if str(f) in per_function]
        if vals:
            per_group[g] = float(np.mean(vals))
    seed_means = [float(np.mean([r["aocc"] for r in results if r["seed"] == s])) for s in spec["seeds"]]
    curves = {}
    for fid in spec["functions"]:
        rows = [r["curve"] for r in results if r["fid"] == fid]
        curves[str(fid)] = np.mean(rows, axis=0).round(4).tolist()
    return {
        "valid": True, "error": "",
        "aocc_mean": float(aocc.mean()),
        "aocc_std": float(np.std(seed_means, ddof=1)) if len(seed_means) > 1 else 0.0,
        "per_function": per_function, "per_group": per_group,
        "budget_used_fraction": float(np.mean([r["used"] for r in results]) / spec["budget"]),
        "curve_idx": results[0]["curve_idx"], "curves": curves,
        "eval_time": eval_time, "max_job_time": float(max(r["time"] for r in results)),
    }


def main():
    spec_path, out_path = sys.argv[1], sys.argv[2]
    with open(spec_path, encoding="utf-8") as fh:
        spec = json.load(fh)
    try:
        out = evaluate(spec)
    except Exception:
        out = {"valid": False, "error": "Evaluation failed:\n" + traceback.format_exc(limit=6)[-2500:]}
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(out, fh)


if __name__ == "__main__":
    main()
