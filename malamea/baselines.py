"""Hand-designed reference optimizers, evaluated with the same harness as generated algorithms.

CMA-ES: pycma with default strategy parameters, sigma0 = 2 (0.2 of the range) and IPOP restarts
        (population doubled at each restart) until the budget is used.
DE:     SciPy differential_evolution (default 'best1bin', popsize 15, no polishing), restarted until the
        budget is used.
PSO:    global-best PSO with constriction coefficients (w = 0.7298, c1 = c2 = 1.49618), 40 particles.
"""

CMAES = '''
import numpy as np
import cma

class CMAES:
    def __init__(self, budget, dim):
        self.budget, self.dim = budget, dim

    def __call__(self, func):
        popsize = 4 + int(3 * np.log(self.dim))
        while True:
            x0 = np.random.uniform(-4, 4, self.dim)
            es = cma.CMAEvolutionStrategy(x0, 2.0, {"bounds": [-5, 5], "popsize": popsize, "verbose": -9,
                                                   "seed": int(np.random.randint(1, 2**31 - 1))})
            while not es.stop():
                X = es.ask()
                es.tell(X, [func(x) for x in X])
            popsize *= 2
'''

DE = '''
import numpy as np
from scipy.optimize import differential_evolution

class DE:
    def __init__(self, budget, dim):
        self.budget, self.dim = budget, dim

    def __call__(self, func):
        while True:
            differential_evolution(func, [(-5, 5)] * self.dim, maxiter=10**9, polish=False,
                                   seed=int(np.random.randint(1, 2**31 - 1)))
'''

PSO = '''
import numpy as np

class PSO:
    def __init__(self, budget, dim, n=40):
        self.budget, self.dim, self.n = budget, dim, n

    def __call__(self, func):
        lb, ub = -5.0, 5.0
        vmax = 0.2 * (ub - lb)
        x = np.random.uniform(lb, ub, (self.n, self.dim))
        v = np.random.uniform(-vmax, vmax, (self.n, self.dim))
        f = np.array([func(xi) for xi in x])
        p, pf = x.copy(), f.copy()
        g = p[np.argmin(pf)].copy()
        w, c1, c2 = 0.7298, 1.49618, 1.49618
        while True:
            r1, r2 = np.random.rand(self.n, self.dim), np.random.rand(self.n, self.dim)
            v = np.clip(w * v + c1 * r1 * (p - x) + c2 * r2 * (g - x), -vmax, vmax)
            x = np.clip(x + v, lb, ub)
            for i in range(self.n):
                fi = func(x[i])
                if fi < pf[i]:
                    pf[i], p[i] = fi, x[i].copy()
            g = p[np.argmin(pf)].copy()
'''

BASELINES = {"CMA-ES": (CMAES, "CMAES"), "DE": (DE, "DE"), "PSO": (PSO, "PSO")}
