"""Per-run context: state, checkpointing, logging, LLM accounting and evaluation calls."""
import json
import math
import os
import time

from . import codeutils
from .sandbox import run_evaluation
from .llm import LLMNoResponse


def atomic_write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh)
    os.replace(tmp, path)


class RunContext:
    AGENT_IDS = {"generator": 1, "reviewer": 2, "debug": 3, "evolution": 4}

    def __init__(self, cfg, method, run_idx, llm, out_dir):
        self.cfg = cfg
        self.method = method
        self.run = run_idx
        self.llm = llm
        self.dir = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.state_path = os.path.join(out_dir, "state.json")
        self.cand_path = os.path.join(out_dir, "candidates.jsonl")
        self.calls_path = os.path.join(out_dir, "llm_calls.jsonl")
        self.state = self._load()
        self.usage = None
        self.t = self.state["t"]

    # ------------------------------------------------------------------ state
    def _load(self):
        if os.path.exists(self.state_path):
            with open(self.state_path, encoding="utf-8") as fh:
                state = json.load(fh)
            self._truncate(self.cand_path, state["t"])
            self._truncate(self.calls_path, state["t"])
            return state
        return {"method": self.method, "run": self.run, "t": 0, "best": None, "last": None,
                "history": [], "started": time.time(), "done": False}

    @staticmethod
    def _truncate(path, t):
        """Drop log lines written for iterations that were not checkpointed (crash recovery)."""
        if not os.path.exists(path):
            return
        with open(path, encoding="utf-8") as fh:
            lines = [ln for ln in fh if ln.strip()]
        keep = [ln for ln in lines if json.loads(ln).get("t", -1) < t]
        if len(keep) != len(lines):
            with open(path, "w", encoding="utf-8") as fh:
                fh.writelines(keep)

    def checkpoint(self):
        atomic_write_json(self.state_path, self.state)

    # ------------------------------------------------------------------ LLM
    def begin_candidate(self, t):
        self.t = t
        self.usage = {"llm_calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "llm_seconds": 0.0,
                      "llm_no_response": 0, "llm_truncated": 0}

    def ask(self, agent, prompt):
        seed = self.run * 1_000_000 + self.t * 100 + self.AGENT_IDS.get(agent, 9) * 10 + self.usage["llm_calls"]
        try:
            text, u = self.llm.chat([{"role": "user", "content": prompt}], seed=seed)
        except LLMNoResponse as e:
            # The call is skipped: an empty answer makes the Generator candidate invalid, the
            # Reviewer approve, the Debug Agent keep the code, and the Evolution directive empty.
            self.usage["llm_calls"] += 1
            self.usage["llm_no_response"] += 1
            with open(self.calls_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"t": self.t, "agent": agent, "prompt_tokens": 0, "completion_tokens": 0,
                                     "seconds": 0.0, "no_response": str(e), "prompt_chars": len(prompt),
                                     "response": ""}) + "\n")
            return ""
        self.usage["llm_calls"] += 1
        self.usage["llm_truncated"] += int(bool(u.get("truncated")))
        self.usage["prompt_tokens"] += u["prompt_tokens"]
        self.usage["completion_tokens"] += u["completion_tokens"]
        self.usage["llm_seconds"] += u["seconds"]
        with open(self.calls_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"t": self.t, "agent": agent, **u, "prompt_chars": len(prompt),
                                 "response": text}) + "\n")
        return text

    # ------------------------------------------------------------------ evaluation
    def _spec(self, code, cls, **over):
        d = self.cfg["discovery"]
        spec = {"code": code, "class_name": cls, "dim": d["dim"], "budget": d["budget"],
                "functions": d["functions"], "instances": d["instances"], "seeds": d["seeds"],
                "workers": d["workers"], "curve_points": 50}
        spec.update(over)
        return spec

    def full_evaluation(self, code):
        try:
            cls = codeutils.check_code(code)
        except codeutils.CodeError as e:
            return {"valid": False, "error": str(e), "static_error": True}
        return run_evaluation(self._spec(code, cls), self.cfg["discovery"]["eval_timeout_s"])

    def smoke_test(self, code):
        """Short validation run used by the Debug Agent. Returns an error string or ''."""
        try:
            cls = codeutils.check_code(code)
        except codeutils.CodeError as e:
            return str(e)
        a, d = self.cfg["agents"], self.cfg["discovery"]
        res = run_evaluation(self._spec(code, cls, functions=a["smoke_functions"], instances=[1], seeds=[0],
                                        budget=a["smoke_budget"], workers=min(len(a["smoke_functions"]), d["workers"]), curve_points=10),
                             a["smoke_timeout_s"])
        if not res.get("valid"):
            return res.get("error", "Unknown error")
        if res.get("budget_used_fraction", 1.0) < 0.5:
            return (f"The algorithm used only {100 * res['budget_used_fraction']:.0f}% of the evaluation budget "
                    f"before returning. It must keep searching until the budget is used.")
        n_jobs = len(d["functions"]) * len(d["instances"]) * len(d["seeds"])
        est = res["max_job_time"] * d["budget"] / a["smoke_budget"] * math.ceil(n_jobs / d["workers"])
        if est > 0.8 * d["eval_timeout_s"]:
            return (f"The algorithm is too slow: the full benchmark would take about {est:.0f} s, above the limit of "
                    f"{0.8 * d['eval_timeout_s']:.0f} s. Reduce the computation per function evaluation.")
        return ""

    # ------------------------------------------------------------------ logging
    def record(self, cand):
        cand.update({"t": self.t, "method": self.method, "run": self.run, "time": time.time(), **self.usage})
        cand.pop("curves", None)
        cand.pop("curve_idx", None)
        with open(self.cand_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(cand) + "\n")
        summary = {k: cand.get(k) for k in ("name", "description", "code", "score", "std", "valid", "error",
                                            "per_group", "per_function")}
        self.state["history"].append({"name": cand["name"], "score": cand["score"], "valid": cand["valid"]})
        self.state["last"] = summary
        return summary
