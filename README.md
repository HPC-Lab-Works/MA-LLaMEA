# MA-LLaMEA

Code, experiment logs and analysis for the paper

> **MA-LLaMEA: A Collaborative Multi-Agent Large Language Model Evolutionary Algorithm for Automated Metaheuristic Design**
> Bhupendera Kumar, Vivek Kumar and Balamurugan Balusamy (manuscript submitted for review).

MA-LLaMEA generates complete metaheuristics for continuous black-box optimization with a large language model (LLM).
A Coordinator Agent runs five specialized agents in a (1+1) evolutionary loop:

| Agent | Role |
|---|---|
| Generator | writes a new candidate algorithm |
| Reviewer | inspects the code before execution and corrects concrete defects |
| Debug | validates the code on a short BBOB run and repairs failures (at most two repairs) |
| Performance | reports AOCC per BBOB function group (deterministic) |
| Evolution | chooses Refine, Redesign or Preserve with UCB1 and a stagnation rule, then writes a directive |

## Main results

BBOB, 24 functions. Discovery in 5-D. Five independent runs per LLM-based method. Model: Qwen2.5-Coder-32B-Instruct (Q4_K_M) served locally with Ollama.

| Method | Discovery AOCC | Unseen 5-D | Unseen 10-D | Unseen 20-D | Valid (%) |
|---|---|---|---|---|---|
| MA-LLaMEA | 0.482 ± 0.073 | 0.472 | 0.209 | 0.087 | 93.2 |
| LLaMEA (1+1) | 0.426 ± 0.136 | 0.414 | 0.177 | 0.079 | 93.4 |
| LLM random search | 0.438 ± 0.059 | 0.433 | 0.251 | 0.153 | 85.8 |
| EoH-style | 0.410 ± 0.082 | 0.406 | 0.193 | 0.094 | 89.6 |
| CMA-ES (IPOP) | – | 0.595 | 0.420 | 0.208 | – |
| PSO | – | 0.315 | 0.196 | 0.102 | – |
| DE | – | 0.211 | 0.094 | 0.037 | – |

Ablation, statistical tests and figures: `analysis_out/`.

## Repository layout

```
malamea/            framework, baselines, evaluation and analysis code
  runner.py         experiment driver (discovery and final evaluation, resumable)
  methods.py        MA-LLaMEA and its ablations, LLaMEA (1+1), EoH-style, LLM random search
  prompts.py        prompt templates
  evaluate.py       BBOB evaluation and AOCC (subprocess)
  sandbox.py        evaluation with a wall-clock time limit
  baselines.py      CMA-ES (IPOP), DE (SciPy), PSO
  analysis.py       tables, figures and statistical tests
config.json         configuration used for the paper
results/discovery/  per method and run: state.json, candidates.jsonl (every generated algorithm with
                    its code and scores), llm_calls.jsonl (every LLM prompt size and response)
results/final/      final evaluation of the best algorithms on unseen instances (5-D, 10-D, 20-D)
analysis_out/       LaTeX tables, PDF figures and summary.json as used in the paper
```

## Reproducing the analysis

Python 3.11 or later.

```bash
python -m pip install -r requirements.txt
python -m malamea.analysis --config config.json --out analysis_out
```

This regenerates every table and figure of the paper from `results/` in about one minute.

## Re-running the experiments

1. Install [Ollama](https://ollama.com) and pull the model: `ollama pull qwen2.5-coder:32b`.
2. Offline test with a mock LLM: `python -m malamea.runner --config config_mock.json`
3. Pilot: `python -m malamea.runner --config config_pilot.json --stage discovery`
4. Full experiment: `python -m malamea.runner --config config.json`
   (Windows: `run_experiments.bat`). Every run is checkpointed after each generated algorithm and resumes
   after an interruption.

The discovery runs required about 66 hours of LLM inference and benchmark evaluation on one NVIDIA RTX A6000
(48 GB), an Intel Xeon W-2245 and 64 GB of memory, plus a few hours for the final evaluation. Generated code is executed on the local machine with an import restriction and a time limit; these
are basic safeguards, not a sandbox.

## Protocol

| Setting | Value |
|---|---|
| Discovery benchmark | BBOB f1 to f24, 5-D, instances 1 to 3, 3 seeds, budget 10,000 evaluations |
| Score | AOCC, best-so-far log10 precision clipped to [1e-8, 1e2] |
| Candidates per run | 100 |
| Runs per method | 5 |
| Final evaluation | best algorithm per run, instances 4 to 8, 5 seeds, 5-D, 10-D and 20-D, budget 10,000 |
| LLM settings | temperature 0.8, context 32,768 tokens, at most 6,144 output tokens, fixed seed per call |

The EoH-style baseline is a re-implementation in this framework, not the original EoH code.

## Acknowledgement

The task, example, output-format and mutation prompts follow the default prompts of the official LLaMEA
implementation (https://github.com/XAI-liacs/LLaMEA, MIT licence), with one added sentence on allowed imports.

## Licence

MIT, see `LICENSE`.
