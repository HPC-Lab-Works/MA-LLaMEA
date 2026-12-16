"""Prompt templates.

ROLE, TASK, EXAMPLE, OUTPUT_FORMAT and MUTATION follow the default prompts of the official LLaMEA
package (https://github.com/XAI-liacs/LLaMEA, v1.6.1, MIT licence). One sentence on allowed
imports was added and is used identically by every method.
"""

ROLE = "You are a highly skilled computer scientist and Python expert."

TASK = """
The optimization algorithm should handle a wide range of tasks, which is evaluated on the BBOB test suite of 24 noiseless functions. Your task is to write the optimization algorithm in Python code to minimize the function value. The code should contain an `__init__(self, budget, dim)` function and the function `def __call__(self, func)`, which should optimize the black box function `func` using `self.budget` function evaluations.
The func() can only be called as many times as the budget allows, not more. Each of the optimization functions has a search space between -5.0 (lower bound) and 5.0 (upper bound). The dimensionality can be varied.
Only numpy, scipy and the Python standard modules math, random, itertools, functools, collections, heapq, copy, typing, dataclasses and statistics may be imported.

Give an excellent and novel heuristic algorithm to solve this task.
"""

EXAMPLE = """
An example of such code (a simple random search), is as follows:
```
import numpy as np

class RandomSearch:
    def __init__(self, budget=10000, dim=10):
        self.budget = budget
        self.dim = dim
        self.f_opt = np.inf
        self.x_opt = None

    def __call__(self, func):
        for i in range(self.budget):
            x = np.random.uniform(func.bounds.lb, func.bounds.ub)

            f = func(x)
            if f < self.f_opt:
                self.f_opt = f
                self.x_opt = x

        return self.f_opt, self.x_opt
```
"""

OUTPUT_FORMAT = """
Provide the Python code and a one-line description with the main idea (without enters). Give the response in the format:
# Description: <short-description>
# Code:
```python
<code>
```
"""

MUTATION = "Either refine or redesign to improve the algorithm."


def initial_prompt():
    return ROLE + "\n" + TASK + EXAMPLE + OUTPUT_FORMAT


def history_summary(history, limit=60):
    rows = history[-limit:]
    return "\n".join(f"- {h['name']}: {h['score']:.4f}" + ("" if h["valid"] else " (failed)") for h in rows)


def solution_block(sol, title="The selected solution to update is"):
    s = f"{title}:\n## Description:\n\t{sol.get('description', '')}\n## With Code\n```python\n{sol['code']}\n```\n"
    s += f"## Feedback:\n\tThe algorithm {sol['name']} got an average AOCC score of {sol['score']:.4f} " \
         f"with standard deviation {sol.get('std', 0.0):.4f}.\n"
    if sol.get("error"):
        s += f"## Error:\n\t{sol['error']}\n"
    return s


def last_error_block(last):
    if last and not last.get("valid", True) and last.get("error"):
        return f"\nYour most recent attempt ({last['name']}) failed with the following error; avoid it:\n{last['error'][:1500]}\n"
    return ""


def mutation_prompt(history, sol, last, instruction=MUTATION, extra=""):
    return (ROLE + "\n" + TASK +
            "\nThe current population of algorithms already evaluated (name, score) is:\n" +
            history_summary(history) + "\n\n" + solution_block(sol) + extra + last_error_block(last) +
            "\n" + instruction + "\n" + OUTPUT_FORMAT)


# ---------------------------------------------------------------- EoH-style operators
EOH_OPERATORS = {
    "E1": ("Please help me create a new algorithm that has a totally different form from the given ones. "
           "First, describe your new algorithm and main steps in one sentence. Then implement it."),
    "E2": ("Please help me create a new algorithm that has a totally different form from the given ones but can be "
           "motivated from them. First, identify the common backbone idea in the provided algorithms. Second, based on "
           "the backbone idea, describe your new algorithm in one sentence. Then implement it."),
    "M1": ("Please assist me in creating a new algorithm that has a different form but can be a modified version of "
           "the algorithm provided. First, describe your new algorithm and main steps in one sentence. Then implement it."),
    "M2": ("Please identify the main algorithm parameters and assist me in creating a new algorithm that has a "
           "different parameter setting of the algorithm provided. First, describe your new algorithm and main steps in "
           "one sentence. Then implement it."),
}


def eoh_prompt(op, parents, last):
    s = ROLE + "\n" + TASK + f"\nI have {len(parents)} existing algorithm(s) with their codes as follows:\n"
    for i, p in enumerate(parents, 1):
        s += f"No.{i} algorithm and the corresponding code are:\n{p.get('description', '')}\n```python\n{p['code']}\n```\n" \
             f"Its average AOCC score is {p['score']:.4f}.\n"
    return s + last_error_block(last) + "\n" + EOH_OPERATORS[op] + "\n" + OUTPUT_FORMAT


# ---------------------------------------------------------------- MA-LLaMEA agents
REVIEWER = ROLE + """
You are the Reviewer Agent in a team that designs black-box optimization algorithms.
Review the candidate algorithm below BEFORE it is run on the benchmark. Look only for these DEFECTS:
1. a missing or wrong interface: `__init__(self, budget, dim)` and `__call__(self, func)` are required;
2. code that can raise an exception (undefined names, shape mismatches, indexing errors, division by zero);
3. code that keeps calling func after `self.budget` evaluations, or a loop that can run forever without calling func;
4. candidate points that can leave [-5, 5]^dim (use func.bounds.lb and func.bounds.ub, or clip);
5. imports of modules that are not allowed.
Do NOT revise for style, parameter choices, efficiency or possible performance gains: the benchmark judges performance.
Calls to func beyond the budget are stopped by the benchmark, so a missing budget check is only a defect if the
algorithm would then raise an exception or loop forever.
Task context:
""" + TASK + """
Candidate algorithm "{name}":
```python
{code}
```
Answer in this exact format:
# Verdict: APPROVE or REVISE
# Issues: <one line per DEFECT, or "none">
Use REVISE only if you found at least one DEFECT. If the verdict is REVISE, also give the corrected full code with
the minimal changes that remove the defects, keeping the class name, the algorithm and its parameters unchanged:
# Code:
```python
<code>
```
"""

DEBUG = ROLE + """
You are the Debug Agent. The algorithm below failed a short validation run on BBOB functions.
Fix the error while keeping the algorithm's main idea and class name. Make sure func is called at most
`self.budget` times and that the code terminates quickly.
```python
{code}
```
Error message:
{error}
Return only the corrected full code in the format:
# Code:
```python
<code>
```
"""

EVOLUTION = ROLE + """
You are the Evolution Agent. Your decision for this generation is: {action}.
Meaning of the decision:
- Refine: make a targeted structural change to the current best algorithm.
- Redesign: propose an algorithm whose main search mechanism differs from that of the current best algorithm
  (for example a different algorithm family), not a variant of the current best.
- Preserve: keep the structure of the current best algorithm and change only its parameters.
Current best algorithm: {best_name} (AOCC {best_score:.4f}). Performance report from the Performance Agent:
{report}
Recent decisions and outcomes:
{recent}
Write a concrete instruction of at most five sentences for the Generator Agent that carries out the decision and
targets the weakest function groups. Do not write code.
# Instruction: <text>
"""
