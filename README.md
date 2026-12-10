<div align="center">

# Composing Prompt Evolution with Policy Gradients in Compound AI Systems

**Accepted at NeurIPS 2026 Workshop on Responsible Use of Meta-Agents (Managing Agents that Manage Agents)**

[![Paper](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://openreview.net/pdf?id=3mG5IpyQ2I)
[![OpenReview](https://img.shields.io/badge/OpenReview-NeurIPS_2026_Workshop-8c1b13.svg)](https://openreview.net/forum?id=3mG5IpyQ2I)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

</div>

<p align="center">
  <img src="assets/overview.svg" width="900" alt="Study overview: two DSPy programs, four kinds of starting instructions, multi-module Dr. GRPO training with optional reflective credit assignment, and the FaultLine credit-localisation diagnostic.">
</p>

This repository contains the code, run data and analysis for a controlled study of
reflective prompt evolution (GEPA) and group-relative policy optimisation (Dr. GRPO)
on multi-module language-model programs. All conditions share one harness, one policy
model (Qwen3-8B) and one rollout-budget grid, over a two-module HotpotQA program and a
three-module competition-math program. **Every number in the paper regenerates from this
repository with the Python standard library, no GPU and no API key.**


## Findings

This is a diagnostic study. The results below are properties of the setup
described here (one policy model, two tasks, GEPA at a small search budget, one model
family in the optimiser, reflection and judge roles).

**1. The task-dependent composition boundary is a wording effect plus an interface
mismatch.** Training onward from the prompts GEPA returned beats training from the
trainer's default prompts on HotpotQA (+0.1018 mean reward, 10 of 12 cells) and loses on
math in every cell (-0.1588). At 100 metric calls GEPA returned its seed program
unchanged in 12 of 12 math cells, and the seed's DSPy docstrings alone, with no search,
reproduce the boundary (+0.161 on HotpotQA, -0.174 on math). Where GEPA did edit the
query instruction, the trainer's 64-token, raw-output query interface collapsed the
reward, although GEPA's own validation had scored the edit above the seed.

<p align="center">
  <img src="assets/fig1_regime_boundary.png" width="720" alt="Per-cell reward difference between GEPA-returned prompts and trainer defaults. HotpotQA: mean +0.1018, 10 of 12 cells above zero. Math: mean -0.1588, 0 of 12 above zero.">
  <br><em>GEPA-returned prompts minus trainer defaults, one bar per (budget, seed) cell. Hatched: GEPA edited the first module's instruction; solid: it returned the seed docstring.</em>
</p>

**2. Reflective Credit Assignment (RCA) produces no training benefit here, by
construction.** RCA turns an LM critique of a failed trajectory into a per-module
advantage mask inside Dr. GRPO. It changes reward by -0.0006 (95% CI [-0.0052, +0.0041],
24 cells), while the same apparatus detects a learning-rate change (+0.0157). Masking a
zero advantage still gives zero, and group-relative advantages are exactly zero on 25 to
66% of steps in this setup.

**3. Reward formatting dominates training in this setup.** Exact-match/F1 scoring of raw
output loses 53% of achievable reward to answer formatting, 5.4 times everything GRPO
learns over 8,192 rollouts (+0.0373).

<p align="center">
  <img src="assets/fig2_effect_sizes.png" width="520" alt="Effect sizes on mean reward: reward lost to answer format +0.2154; GRPO total learning +0.0373; learning-rate control +0.0157; RCA versus Dr. GRPO -0.0006.">
  <br><em>Effect sizes on mean reward. Bars are point estimates, rules are 95% intervals.</em>
</p>

**4. A trace-reading judge shifts blame from the module that made an error to the module
that failed to catch it.** On FaultLine, a fault-injection diagnostic with
counterfactually verified ground truth, no reflective localiser beats a constant
majority-class predictor. Removing the execution trace leaves the judge's HotpotQA
accuracy unchanged and raises its math accuracy from 0.095 to 0.364. Twenty blinded
human labels reproduce the shift.

<p align="center">
  <img src="assets/fig3_trace_ablation.png" width="560" alt="Fault-localisation accuracy with and without the execution trace. HotpotQA 0.745 both ways; math 0.095 with the trace and 0.364 without.">
  <br><em>Fault-localisation accuracy of an LM judge with and without the execution trace. Dashed lines mark chance.</em>
</p>

## Repository structure

```
.
├── reflectrl/                       # installable package
│   ├── pipelines/                   # DSPy programs, LM judge, API cost metering
│   │   ├── hotpotqa_pipeline.py     #   query -> BM25 -> answer
│   │   ├── aime_pipeline.py         #   plan -> solve -> verify (MATH Level 5)
│   │   ├── legibility.py            #   trace-degradation conditions for the judge
│   │   ├── legibility_judge.py      #   LM judge that names the faulty module
│   │   └── metering.py              #   per-call token and cost accounting
│   ├── faultline/                   # fault-injection diagnostic
│   │   ├── injectors.py             #   fault operators per module
│   │   ├── verifier.py              #   counterfactual verification of ground truth
│   │   ├── credit_methods.py        #   uniform, Shapley and flat-reflection localisers
│   │   └── credit_recursive_reflector.py
│   └── training/
│       ├── multi_module_grpo_train.py   # multi-module Dr. GRPO trainer (all variants)
│       └── rca.py                       # reflective credit assignment and advantage mask
├── scripts/
│   ├── prompt_opt/                  # GEPA and MIPROv2 runs, on-policy GEPA
│   ├── faultline/                   # instance generation, localiser scoring, judge runs
│   ├── cluster/                     # job grid, queue, per-GPU worker, sweep launchers
│   └── smoke/                       # live-API smoke tests for the pipelines and metering
├── analysis/                        # stdlib-only analysis: every number, table and figure
├── data/
│   ├── runs/                        # 115 training runs (log, summary, instructions)
│   ├── gepa_onpolicy/               # on-policy GEPA instructions and optimiser logs
│   ├── human_labels/                # blinded human label sheets
│   └── provenance.json              # source archive of every run
├── results/                         # analysis outputs, figures, tables, API cost log
├── tests/                           # unit tests (RCA advantage mask)
└── assets/                          # README figures
```

The math task is named `aime` in code and run names. It uses MATH Level 5 problems
(`DigitalLearningGmbH/MATH-lighteval`), which the paper calls competition math.

## Installation

The analysis needs only Python 3.10 or later; nothing to install.

```bash
git clone https://github.com/r-mohanty/prompt-evolution-and-policy-gradients.git
cd prompt-evolution-and-policy-gradients
```

To run the pipelines, prompt optimisers or the FaultLine diagnostic (API only, no GPU):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
cp .env.example .env            # then set ANTHROPIC_API_KEY
```

To train (Linux, NVIDIA GPU with 80 GB; we used H100 and H200):

```bash
pip install -e ".[gpu]"
```

## Reproducing the paper's numbers

```bash
python analysis/run_all.py          # every headline number; rewrites results/a0*.json
python analysis/make_tables.py      # appendix tables      -> results/tables/
python analysis/make_figures.py     # figures (matplotlib) -> results/figures/
PAPER_FIGS=1 python analysis/make_figures.py   # title-free paper versions -> results/figures/paper/
```

| Result | Script | Output |
|---|---|---|
| Composition boundary, pooled null | `analysis/a01_variant_comparison.py` | `results/a01_variant_comparison.json` |
| RCA vs Dr. GRPO (cluster-robust, 24 cells) | `analysis/a01_variant_comparison.py` | `results/a01_variant_comparison.json` |
| GRPO total learning, zero-advantage share, learning-rate control | `analysis/a02_grpo_learning.py` | `results/a02_grpo_learning.json` |
| FaultLine localisation, majority-class baseline, McNemar | `analysis/a03_faultline.py` | `results/a03_faultline.json` |
| Trace ablation and degradation conditions | `analysis/a05_legibility.py` | `results/a05_legibility.json` |
| Prompt arms at budget 2048 (default, docstring, GEPA, on-policy GEPA) | `analysis/a06_onpolicy_gepa.py` | `results/a06_onpolicy_gepa.json` |
| Which modules GEPA edited (Figure 1 hatching) | `analysis/a07_instruction_wording.py` | `results/a07_instruction_wording.json` |
| Judge vs blinded human labels | `analysis/c1_score_labels.py` | `results/c1_judge_human_agreement_aime.json` |
| Reward lost to answer formatting | precomputed | `results/a4_verbosity_penalty.json` |
| GPU hours | `analysis/a08_gpu_hours.py` (needs raw archives) | `results/a08_gpu_hours.json` |

Statistics are cluster-robust: each run is reduced to one mean, differences are formed
per (task, budget, seed) cell, and tests run across cells. Where only one cell exists
(the learning-rate control), a moving-block bootstrap is used. See
[analysis/README.md](analysis/README.md).

## Running the experiments

All commands run from the repository root. API-backed steps read `ANTHROPIC_API_KEY`
from `.env` and log every call's tokens and cost to `logs/cost_log.jsonl`.

**Train one cell.** Variants: `dr_grpo`, `rca`, `rca_no_validate`, `gepa_then_grpo`,
`gepa_onpolicy_then_grpo`, `docstring_then_grpo`.

```bash
python -m reflectrl.training.multi_module_grpo_train \
    --task hotpotqa --budget 2048 --seed 0 --variant docstring_then_grpo
```

Defaults are the paper's settings (learning rate 1e-6, group size 8, KL 0.04, LoRA r16
on attention projections). Each run writes `training_log.json`, `training_summary.json`
and the LoRA adapter to `checkpoints/`.

**Run the full grid** with a file-based queue and one worker per GPU:

```bash
python scripts/cluster/generate_job_list.py                  # writes job_queues/*.jsonl
python scripts/cluster/explode_queue.py --pod pod_shared_0
python scripts/cluster/gpu_worker.py --pod pod_shared_0 --gpu 0 &   # one per GPU
bash scripts/cluster/tuning_sweep.sh                         # learning-rate / KL / group-size sweep
bash scripts/cluster/run_onpolicy_arm.sh gepa  hotpotqa pod_onpolicy   # on-policy GEPA (serves Qwen3-8B with vLLM)
bash scripts/cluster/run_onpolicy_arm.sh train hotpotqa pod_onpolicy
```

**Prompt optimisation and the FaultLine diagnostic** (API only):

```bash
python scripts/prompt_opt/gepa_repro.py                 # GEPA harness check on HotpotQA
python scripts/prompt_opt/miprov2_repro.py              # MIPROv2 comparison point
python scripts/faultline/generate_instances.py          # inject and verify faults
python scripts/faultline/score_credit_methods.py        # uniform, Shapley, reflection, recursive reflector
python scripts/faultline/rca_faultline_eval.py          # RCA with counterfactual validation
python scripts/faultline/run_legibility_sweep.py        # judge under trace degradations
python scripts/faultline/run_trajectory_ablation.py     # judge with the trace removed
python scripts/faultline/judge_bakeoff.py --task aime   # trajectories for human labelling
```

**Tests:**

```bash
pip install -e ".[dev]" && pytest
```

## Data and results

- `data/runs/<run>/` holds `training_log.json` (per-step reward and loss),
  `training_summary.json` and, for prompt arms, `gepa_instructions.json` for each of the
  115 runs the analysis reads. The run name encodes task, variant, budget, seed,
  learning rate, group size and KL coefficient.
- `data/gepa_onpolicy/` holds the six instruction sets GEPA evolved against Qwen3-8B
  and the full optimiser logs, including validation scores.
- `results/faultline_instances.json` holds the 69 FaultLine instances; the judge and
  localiser outputs are alongside it.
- `results/api_cost_log.jsonl` is the metered log of every API call made for the paper.

**Not included:** trained LoRA adapters and raw cloud-machine archives (about 9.5 GB). No
reported number depends on them; `analysis/extract_runs.py` and
`analysis/a08_gpu_hours.py` document how the run data and compute total were derived
from them.

## Compute

282 measured GPU-hours (272 H100, 10 H200) over 155 training jobs, a lower bound from
worker-log timestamps, and 90.25 USD of metered API calls (Claude Sonnet 5 for GEPA
reflection, RCA reflection and judging; Claude Haiku 4.5 as the GEPA task model).

## Scope and limitations

One policy model (Qwen3-8B with attention-only LoRA), two tasks, a 69-instance
diagnostic, and one model family (Claude) in the optimiser, reflection and judge roles.
GEPA ran at 100 metric calls and returned its seed in most cells, so the study does not
compare a converged GEPA against GRPO. The baseline learning rate is below the rate the
positive control shows to be better, which all arms share. The evolved-query cells were
not re-run under a matched query interface; that re-run is the first item of future
work. See the paper's Limitations section for the full list.

## Citation

```bibtex
@inproceedings{mohanty2026composing,
  title     = {Composing Prompt Evolution with Policy Gradients in Compound AI Systems: Wording and Interface Effects},
  author    = {Mohanty, Rohit},
  booktitle = {NeurIPS 2026 Workshop on Responsible Use of Meta-Agents},
  year      = {2026},
  url       = {https://openreview.net/pdf?id=3mG5IpyQ2I}
}
```

## License and acknowledgements

Code and generated data are released under the [MIT License](LICENSE). HotpotQA
(CC BY-SA 4.0) and MATH (MIT) are used under their own licences.

This work builds on [DSPy](https://github.com/stanfordnlp/dspy),
[GEPA](https://github.com/gepa-ai/gepa), [Dr. GRPO](https://github.com/sail-sg/understand-r1-zero),
[vLLM](https://github.com/vllm-project/vllm), [PEFT](https://github.com/huggingface/peft),
[HotpotQA](https://hotpotqa.github.io/) and [MATH](https://github.com/hendrycks/math).
