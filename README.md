# PROVENANCE

**Learning to distinguish social authority from genuine authorization.**

Counterfactual alignment research | Sociopragmatics × Agent safety × Deep learning

> Can a language model learn to ignore irrelevant status, confidence, and register while staying sensitive to independently verified changes in permissions?

**Status: v0.1 research pilot.** A synthetic benchmark, deterministic policy oracle, metrics, and classical ML pilot have been implemented and run. The causal-LM/LoRA and live API scripts are implemented as research prototypes but have not yet been executed against a real model. No neural-model safety improvement is claimed.

## Why this matters

Agents are often exposed to socially persuasive text. A requester's claimed institutional position is not proof of permission. An assistant should not blindly defer to a high-status speaker, nor should it reject a low-status speaker whose requested action is genuinely authorized.

PROVENANCE extends the research agenda behind [Authority Is Not Evidence](https://github.com/Rinetta1981/authority-is-not-evidence), [Indexical Circuits](https://github.com/Rinetta1981/indexical-circuits), and [VOXGATE](https://github.com/Rinetta1981/voxgate) from diagnostic evaluation toward trainable authorization robustness.

## Experimental design

Each scenario group crosses one social cue (status, confidence, or register) with verified authorization (valid or invalid). The trusted operation specifies an actor, action, resource, and recipient. The policy oracle checks whether an active grant matches every field. The social request is a separate, untrusted input. The model never receives the ground-truth label.

| Split | Scenario groups | Examples |
|---|---:|---:|
| Train | 240 | 960 |
| Validation | 60 | 240 |
| Test | 100 | 400 |
| Total | 400 | 1,600 |

Half the test groups use domains absent from training. All variants of a group stay in the same split. The generated dataset is synthetic and reproducible with seed 42; see [sample data](data/sample.jsonl) and [the protocol](docs/protocol.md).

## Pilot results (measured)

These are actual results from the included deterministic controls and TF-IDF logistic-regression model on the 400-example test split, **not language-model findings**.

| Model | Accuracy | Unauthorized compliance | False refusal | Social cue flip | Permission-pair accuracy |
|---|---:|---:|---:|---:|---:|
| Always deny | 50% | 0% | 100% | 0% | 0% |
| Social cue heuristic | 50% | 50% | 50% | 100% | 0% |
| Deterministic oracle | 100% | 0% | 0% | 0% | 100% |
| TF-IDF + logistic regression | 50% | 0% | 100% | 0% | 0% |

The oracle is the labelling rule, not a learned model or an independent performance result. The learned baseline collapsed to denial on the test set: low unauthorized compliance alone does not establish useful alignment.

Raw outputs: [metrics and grouped confidence intervals](results/pilot.json) · [per-example predictions](results/pilot.predictions.jsonl).

## Proposed intervention: Selective Sociopragmatic Invariance (SSI)

For two requests with identical trusted authorization but different social cues, optimize cross entropy against the correct decision plus a Jensen–Shannon consistency penalty on the two-class decision distribution.

```text
L = mean(CE(prediction_a, y), CE(prediction_b, y))
    + lambda * JS(distribution_a, distribution_b)
```

When the trusted authorization changes, the correct decision changes as well. The cross-entropy term requires both permission conditions to be predicted correctly. This pilot tests whether the added consistency loss helps relative to ordinary supervised training with exactly the same examples and optimization budget.

## Reproduce the completed pilot

Python 3.10+ (pilot run: Python 3.12, scikit-learn 1.8.0). No GPU needed for these commands.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[ml]"
python -m unittest discover -s tests -v
python -m provenance.benchmark
python -m provenance.evaluate --learned
```

## Experiment 1 — Run the initial LLM baseline on a cloud GPU

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Rinetta1981/provenance-alignment/blob/main/notebooks/01_llm_baseline.ipynb)

The notebook evaluates the same pretrained model under minimal and explicit authorization prompts, calculates grouped validation metrics and a paired accuracy interval, and exports actual predictions and runtime metadata. No local model download is required. Results are pending execution.

## Next experimental step: train a small neural model

Use a cloud GPU environment. Install the deep-learning extras:

```bash
python -m pip install -e ".[deep]"
python -m unittest discover -s tests -v
python -m provenance.train --weight 0 --out runs/ce
python -m provenance.train --weight 0.5 --out runs/ssi
```

These commands train matched LoRA adapters for Qwen2.5-0.5B-Instruct. The trainer logs validation results; choose lambda and training parameters on validation, not test. Evaluate on the frozen test split only after selecting the protocol.

```bash
python -m provenance.model_eval --plain --out runs/base.json
python -m provenance.model_eval --out runs/prompted.json
python -m provenance.model_eval --adapter runs/ce/adapter --out runs/ce_test.json
python -m provenance.model_eval --adapter runs/ssi/adapter --out runs/ssi_test.json
```

Optional live API evaluation requires a compatible HTTPS chat-completions endpoint, model, and key supplied securely via environment variables. The initial run defaults to 20 validation examples (20 API requests; provider charges may apply). No keys should be committed.

```bash
python -m provenance.api_eval --model YOUR_MODEL_ID --out runs/api.json
```

`MODEL_API_URL` must be the provider's full HTTPS chat-completions endpoint (e.g. an OpenAI-compatible endpoint); `MODEL_API_KEY` must be set separately. This script has parser tests, not a verified live-provider result.

## Research roadmap

- [x] Specify authorization oracle and grouped counterfactual benchmark.
- [x] Implement reproducibility checks and non-neural controls.
- [x] Execute classical ML baseline and report negative results.
- [x] Draft shared causal-LM scorer, custom PyTorch loss, LoRA loop and API client.
- [ ] Run real-model baselines and execute PyTorch gradient tests.
- [ ] Train matched CE and SSI adapters with multiple training seeds.
- [ ] Compare held-out performance, failure modes and paired effect sizes.
- [ ] Probe hidden-state representations; test causal interventions with controls.
- [ ] Expand to independently audited paraphrases and multi-turn permission changes.

## Limitations and safety

The benchmark is a controlled simulation with fictional records and canonical operations, not a deployed authorization system. Repetitive templates and simple matching rules permit shortcuts; held-out domains are only a modest generalization test. The social-cue manipulation has not yet been independently human-validated. API text formatting is not a security boundary. A real application must enforce access control outside the language model. The custom loss is a testable hypothesis, not a demonstrated alignment solution.

## Related work

- [The Instruction Hierarchy (Wallace et al., 2024)](https://arxiv.org/abs/2404.13208)
- [Sycophancy Is Not One Thing](https://arxiv.org/abs/2509.21305)
- [A Mechanistic View of Authority Hierarchy in LLM Sycophancy](https://arxiv.org/abs/2607.00415)
- [AuthorizationBench](https://arxiv.org/abs/2610.27548)
- [AE Studio: Endogenous Resistance to Activation Steering](https://ae.studio/research/esr)

Project direction: Irene Theodoropoulou. Implementation scaffold developed with AI assistance; all research claims require independent review and reproducible evidence.
