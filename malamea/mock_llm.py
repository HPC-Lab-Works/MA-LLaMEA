"""Offline stand-in for the LLM, used only to test the pipeline end to end."""
import random

GOOD = '''
import numpy as np

class {name}:
    def __init__(self, budget, dim):
        self.budget, self.dim = budget, dim

    def __call__(self, func):
        n = {pop}
        lb, ub = func.bounds.lb, func.bounds.ub
        P = np.random.uniform(lb, ub, (n, self.dim))
        F = np.array([func(x) for x in P])
        while True:
            for i in range(n):
                a, b, c = P[np.random.choice(n, 3, replace=False)]
                t = np.clip(a + {f} * (b - c), lb, ub)
                t = np.where(np.random.rand(self.dim) < {cr}, t, P[i])
                ft = func(t)
                if ft < F[i]:
                    P[i], F[i] = t, ft
'''

BROKEN = '''
import numpy as np

class {name}:
    def __init__(self, budget, dim):
        self.budget, self.dim = budget, dim

    def __call__(self, func):
        x = np.random.uniform(func.bounds.lb, func.bounds.ub)
        return func(undefined_variable + x)
'''


class MockClient:
    def __init__(self, **_):
        self.k = 0

    def chat(self, messages, seed=None):
        rng = random.Random(seed)
        self.k += 1
        p = messages[0]["content"]
        name = f"MockDE{self.k}"
        good = GOOD.format(name=name, pop=rng.choice([10, 20, 30]), f=round(rng.uniform(0.3, 0.9), 2),
                           cr=round(rng.uniform(0.5, 0.95), 2))
        if "You are the Reviewer Agent" in p:
            text = "# Verdict: APPROVE\n# Issues: none" if rng.random() < 0.7 else \
                f"# Verdict: REVISE\n# Issues: step size too large\n# Code:\n```python\n{good}\n```"
        elif "You are the Debug Agent" in p:
            text = f"# Code:\n```python\n{good}\n```"
        elif "You are the Evolution Agent" in p:
            text = "# Instruction: Increase exploration on multimodal functions with a restart mechanism."
        else:
            code = BROKEN.format(name=name) if rng.random() < 0.2 else good
            if rng.random() < 0.05:
                code = "import os\n" + code
            text = f"# Description: mock differential evolution\n# Code:\n```python\n{code}\n```"
        return text, {"prompt_tokens": len(p) // 4, "completion_tokens": len(text) // 4, "seconds": 0.0}
