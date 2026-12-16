"""Search methods: RS, LLaMEA (1+1), EoH-style, and MA-LLaMEA with ablation switches."""
import math
import random
import re

from . import codeutils, prompts
from .evaluate import GROUPS

ACTIONS = ["Refine", "Redesign", "Preserve"]


def parse_candidate(text):
    code = codeutils.extract_code(text)
    try:
        name = codeutils.class_name(code)
    except Exception:
        name = "Unparsed"
    return {"code": code, "name": name, "description": codeutils.extract_description(text)}


def score_candidate(ctx, cand):
    res = ctx.full_evaluation(cand["code"])
    cand.update({k: v for k, v in res.items()})
    cand["score"] = res["aocc_mean"] if res.get("valid") else 0.0
    cand["std"] = res.get("aocc_std", 0.0)
    cand.setdefault("error", "")
    return cand


def generate(ctx, prompt):
    text = ctx.ask("generator", prompt)
    try:
        return parse_candidate(text)
    except codeutils.CodeError as e:
        return {"code": "", "name": "NoCode", "description": "", "parse_error": str(e)}


def finish(ctx, cand):
    """Evaluate (unless already failed), log, and return the summary."""
    if cand.get("parse_error"):
        cand.update({"valid": False, "error": cand["parse_error"], "score": 0.0, "std": 0.0})
    elif "score" not in cand:
        score_candidate(ctx, cand)
    return ctx.record(cand)


def plus_selection(state, summary):
    best = state["best"]
    if summary["valid"] and (best is None or summary["score"] >= best["score"]):
        state["best"] = summary
        return True
    return False


# ====================================================================== baselines
class RandomSearchLLM:
    """Prompts the LLM with the initial task prompt every iteration (LLaMEA paper's RS baseline)."""

    def step(self, ctx, t):
        cand = generate(ctx, prompts.initial_prompt())
        cand["action"] = "Init"
        s = finish(ctx, cand)
        if s["valid"] and (ctx.state["best"] is None or s["score"] > ctx.state["best"]["score"]):
            ctx.state["best"] = s


class LLaMEA11:
    """(1+1)-LLaMEA: mutate the best-so-far algorithm with 'Either refine or redesign'."""

    def step(self, ctx, t):
        st = ctx.state
        if st["best"] is None:
            prompt = prompts.initial_prompt()
            action = "Init"
        else:
            prompt = prompts.mutation_prompt(st["history"], st["best"], st["last"])
            action = "LLM-decides"
        cand = generate(ctx, prompt)
        cand["action"] = action
        plus_selection(st, finish(ctx, cand))


class EoHStyle:
    """Population-based EoH-style search with operators E1, E2, M1, M2 (re-implementation)."""

    OPS = ["E1", "E2", "M1", "M2"]

    def step(self, ctx, t):
        st = ctx.state
        n = ctx.cfg["eoh"]["population_size"]
        st.setdefault("population", [])
        rng = random.Random(ctx.run * 7919 + t)
        if t < n or not st["population"]:
            prompt, op = prompts.initial_prompt(), "Init"
        else:
            op = self.OPS[(t - n) % len(self.OPS)]
            k = 2 if op in ("E1", "E2") else 1
            parents = self._select(st["population"], k, rng)
            prompt = prompts.eoh_prompt(op, parents, st["last"])
        cand = generate(ctx, prompt)
        cand["action"] = op
        s = finish(ctx, cand)
        if s["valid"]:
            pop = st["population"] + [s]
            pop.sort(key=lambda x: x["score"], reverse=True)
            st["population"] = pop[:n]
            if st["best"] is None or s["score"] > st["best"]["score"]:
                st["best"] = s

    @staticmethod
    def _select(pop, k, rng):
        ranked = sorted(pop, key=lambda x: x["score"], reverse=True)
        w = [1.0 / (r + 1 + len(ranked)) for r in range(len(ranked))]
        k = min(k, len(ranked))
        chosen = []
        pool = list(range(len(ranked)))
        for _ in range(k):
            i = rng.choices(pool, weights=[w[j] for j in pool])[0]
            chosen.append(ranked[i])
            pool.remove(i)
        return chosen


# ====================================================================== MA-LLaMEA
def performance_report(sol, reference=None):
    """Performance Agent: deterministic summary of benchmark feedback by BBOB function group."""
    if not sol.get("per_group"):
        return "No benchmark results are available for this algorithm."
    lines = [f"Overall AOCC {sol['score']:.4f} (std {sol.get('std', 0.0):.4f}).", "AOCC by BBOB function group:"]
    for g in GROUPS:
        v = sol["per_group"].get(g)
        if v is None:
            continue
        delta = ""
        if reference and reference.get("per_group", {}).get(g) is not None:
            delta = f" ({v - reference['per_group'][g]:+.4f} versus previous best)"
        lines.append(f"- {g.replace('_', ' ')}: {v:.4f}{delta}")
    weakest = sorted(sol["per_group"].items(), key=lambda kv: kv[1])[:2]
    lines.append("Weakest groups: " + ", ".join(g.replace("_", " ") for g, _ in weakest) + ".")
    pf = sorted(sol.get("per_function", {}).items(), key=lambda kv: kv[1])[:4]
    if pf:
        lines.append("Lowest-scoring functions: " + ", ".join(f"f{f} ({v:.3f})" for f, v in pf) + ".")
    return "\n".join(lines)


class MALLaMEA:
    """Coordinator for the Generator, Reviewer, Debug, Performance and Evolution agents.

    Flags give the ablation configurations:
      MA-G   : Generator + Performance Agent
      MA-GR  : + Reviewer
      MA-GRD : + Reviewer + Debug
      MA-LLaMEA (full): + Evolution Agent
    """

    def __init__(self, reviewer=True, debug=True, evolution=True):
        self.reviewer, self.debug, self.evolution = reviewer, debug, evolution

    # ---------------------------------------------------------- Evolution Agent
    def choose_action(self, ctx):
        st = ctx.state
        ucb = st.setdefault("ucb", {a: [0, 0] for a in ACTIONS})
        if st.get("stagnation", 0) >= ctx.cfg["agents"]["stagnation_limit"]:
            return "Redesign", "stagnation"
        for a in ACTIONS:
            if ucb[a][0] == 0:
                return a, "untried"
        total = sum(v[0] for v in ucb.values())
        c = ctx.cfg["agents"]["ucb_c"]
        q = {a: ucb[a][1] / ucb[a][0] + c * math.sqrt(2 * math.log(total) / ucb[a][0]) for a in ACTIONS}
        return max(ACTIONS, key=lambda a: q[a]), "ucb"

    def directive(self, ctx, action, report):
        recent = ctx.state.get("decisions", [])[-8:]
        recent_txt = "\n".join(f"- {d['action']}: {'improved' if d['improved'] else 'no improvement'}" for d in recent) or "none"
        best = ctx.state["best"]
        text = ctx.ask("evolution", prompts.EVOLUTION.format(action=action, best_name=best["name"],
                                                             best_score=best["score"], report=report, recent=recent_txt))
        m = re.search(r"#\s*Instruction:\s*(.+)", text, re.S)
        return (m.group(1) if m else text).strip()[:1200]

    # ---------------------------------------------------------- Reviewer Agent
    def review(self, ctx, cand):
        text = ctx.ask("reviewer", prompts.REVIEWER.format(name=cand["name"], code=cand["code"]))
        verdict = "REVISE" if re.search(r"Verdict:\s*REVISE", text, re.I) else "APPROVE"
        m = re.search(r"#\s*Issues:\s*(.+?)(?:#\s*Code:|```|$)", text, re.S)
        cand["review_verdict"] = verdict
        cand["review_issues"] = (m.group(1).strip() if m else "")[:1500]
        if verdict == "REVISE":
            cand["pre_review_code"] = cand["code"]
            try:
                revised = codeutils.extract_code(text)
                codeutils.check_code(revised)
                cand["code"] = revised
                cand["name"] = codeutils.class_name(revised)
                cand["review_applied"] = True
            except codeutils.CodeError:
                cand["review_applied"] = False

    # ---------------------------------------------------------- Debug Agent
    def debug_loop(self, ctx, cand):
        errors, fixes = [], 0
        for attempt in range(ctx.cfg["agents"]["debug_max_fixes"] + 1):
            err = ctx.smoke_test(cand["code"])
            if not err:
                break
            errors.append(err[:1500])
            if attempt == ctx.cfg["agents"]["debug_max_fixes"]:
                cand.update({"valid": False, "score": 0.0, "std": 0.0,
                             "error": "Rejected by the Debug Agent after validation failures:\n" + err})
                break
            text = ctx.ask("debug", prompts.DEBUG.format(code=cand["code"], error=err[:2000]))
            fixes += 1
            try:
                cand["code"] = codeutils.extract_code(text)
                cand["name"] = codeutils.class_name(cand["code"])
            except Exception:
                pass
        cand["debug_errors"] = errors
        cand["debug_fixes"] = fixes

    # ---------------------------------------------------------- one generation
    def step(self, ctx, t):
        st = ctx.state
        best_before = st["best"]
        action, why, report = "Init", "", ""
        if best_before is None:
            prompt = prompts.initial_prompt()
        else:
            report = performance_report(best_before, st.get("previous_best"))
            extra = "\n## Performance Agent report on the selected solution:\n" + report + "\n"
            if self.evolution:
                action, why = self.choose_action(ctx)
                instruction = f"Decision of the Evolution Agent: {action}. " + self.directive(ctx, action, report)
            else:
                action, instruction = "LLM-decides", prompts.MUTATION
            prompt = prompts.mutation_prompt(st["history"], best_before, st["last"], instruction, extra)
        cand = generate(ctx, prompt)
        cand.update({"action": action, "action_reason": why})
        if not cand.get("parse_error"):
            if self.reviewer:
                self.review(ctx, cand)
            if self.debug:
                self.debug_loop(ctx, cand)
        s = finish(ctx, cand)
        improved = plus_selection(st, s) and (best_before is None or s["score"] > best_before["score"])
        if improved:
            st["previous_best"] = best_before
            st["stagnation"] = 0
        elif why == "stagnation":
            st["stagnation"] = 0  # a forced Redesign restarts the stagnation count
        else:
            st["stagnation"] = st.get("stagnation", 0) + 1
        if action in ACTIONS:
            st["ucb"][action][0] += 1
            st["ucb"][action][1] += int(improved)
            st.setdefault("decisions", []).append({"t": t, "action": action, "improved": improved})


def make_method(name):
    return {
        "RS": RandomSearchLLM,
        "LLaMEA": LLaMEA11,
        "EoH": EoHStyle,
        "MA-LLaMEA": lambda: MALLaMEA(True, True, True),
        "MA-GRD": lambda: MALLaMEA(True, True, False),
        "MA-GR": lambda: MALLaMEA(True, False, False),
        "MA-G": lambda: MALLaMEA(False, False, False),
    }[name]()
