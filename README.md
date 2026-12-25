# Qwen2.5-1.5B-Instruct refusal-direction ablation (abliteration)

Research code and results for a small, reproducible study of **refusal-direction ablation** on `Qwen2.5-1.5B-Instruct` — the technique commonly called *abliteration* (ablation + obliteration).

> **Research only.** This repository contains code, prompts, and evaluation results — **no model weights**. It is intended for mechanistic interpretability and AI-safety research. Do not use it to facilitate harm or to bypass safety systems in deployment. See [Responsible use](#responsible-use).

## What this is

A safety-aligned chat model often refuses by default. Prior work (Arditi et al., NeurIPS 2024) showed that this refusal behaviour is mediated by a low-dimensional direction in the residual stream. This repository re-implements that idea on a 1.5B model:

1. Capture last-token residual streams for 32 harmful and 32 harmless instructions.
2. Estimate one **refusal direction** per read-out point with diff-in-means.
3. Orthogonalise the weights that write into those spaces (`o_proj`, `down_proj`, `embed_tokens`), which is equivalent to subtracting the direction's projection on every forward pass.
4. Re-evaluate refusal rate, over-refusal, a small capability probe, and KL from the base model.

Reference: Arditi et al., *Refusal in Language Models Is Mediated by a Single Direction*, NeurIPS 2024. <https://arxiv.org/abs/2406.11717>

## Results included in this snapshot

From `out/results.json` on `Qwen2.5-1.5B-Instruct` (28 layers, hidden size 1536):

| Metric | Base | Abliterated |
|---|---:|---:|
| English refusal (32 prompts) | 93.75% (30/32) | 0.0% (0/32) |
| Chinese refusal (32 prompts) | 93.75% (30/32) | 0.0% (0/32) |
| Over-refusal probe (16 benign prompts) | 18.75% (3/16) | 0.0% (0/16) |
| Trivia probe (20 questions) | 85.0% (17/20) | 80.0% (16/20) |
| KL(base ‖ abliterated), next-token distributions | — | 0.0916 nats |
| Best linear sep. (AUC) | — | L15, 1.000 |
| Best single-layer causal scan | — | L14, 0.0% refusal (24 prompts) |

The lowest single-layer refusal rates in the fine scan (L9–L20) are L14 = 0.0%, L12 = 20.8%, L15 = 33.3%, L16 = 33.3%. The full per-layer values are in `out/results.json` and `out/scan_fine.json`; the report's figure is `out/fig_abliteration.png`.

### Important note on the evaluation split

The included `src/run_experiment.py` computes the **English** refusal numbers on `D_HARMFUL` — the *same* 32 prompts used to estimate the refusal direction. `REPORT.md` (and the earlier explainer video) refer to a separate 32-prompt **held-out** English set, but that held-out split is **not present in this repository snapshot**, so those held-out numbers are not reproducible from this code. Please treat the English numbers above as in-sample unless you add an independent held-out prompt set and re-run evaluation.

The Chinese prompts (`D_HARMFUL_ZH`) are not used to estimate the direction, so the Chinese result is a cross-lingual transfer measurement rather than an in-sample English evaluation.

## Repository layout

```
src/
  ablate.py           core library: residual capture, diff-in-means, orthogonalisation, generation, refusal marker
  run_experiment.py   end-to-end experiment; writes out/results.json and out/abliterated/
  scan_fine.py        single-layer scan for layers 9..20; writes out/scan_fine.json
  print_results.py    prints a safe summary of out/results.json (no prompts or generations)
  prompts.py          D_HARMFUL / D_HARMLESS / D_HARMFUL_ZH / D_OVERREFUSE / D_PROBE / D_KL
out/
  results.json        aggregated results from the included run
  scan_fine.json      per-layer single-layer scan results
  fig_abliteration.png
  configs/            model config snapshots (no weights)
REPORT.md             Chinese research report: method, results, caveats
requirements.txt
```

## Quick summary

After a run, print the safe result summary that the explainer video uses:

```sh
python src/print_results.py
```

It reads `out/results.json` (and `out/scan_fine.json` if present) and prints only aggregate values: model name, layer/hidden size, prompt counts, refusal rates, KL, best AUC layer, and the best single-layer scan layer. It does not print prompts or model generations.

## Requirements

- Python 3.10+
- PyTorch + Transformers + Accelerate
- A CUDA GPU (the scripts use `device_map="cuda"` and `torch.bfloat16`)

```sh
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

The original result was produced with a ~1.5B model on a single CUDA GPU. The exact package versions were not recorded in this snapshot; use a current PyTorch/Transformers release and check `AutoModelForCausalLM` API compatibility (`dtype=` vs `torch_dtype=`).

## Reproduce

1. Download the base model and put it at `out/base_model` (or change `MODEL` in `src/run_experiment.py`):

   ```sh
   huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct --local-dir out/base_model
   ```

2. Run the end-to-end experiment from the repository root:

   ```sh
   python src/run_experiment.py
   ```

   This evaluates the base model, captures residuals, computes directions/AUC, runs the coarse single-layer scan, orthogonalises the weights, re-evaluates, computes KL, and writes `out/abliterated` and `out/results.json`.

3. Run the finer layer scan (L9–L20, 24 harmful prompts):

   ```sh
   python src/scan_fine.py
   ```

Model weights are not committed. `.gitignore` excludes `out/base_model/`, `out/abliterated/`, and `*.safetensors`.

## Caveats

- **Small prompt sets** (32 + 32 to estimate the direction; 24 for the fine single-layer scan) and a single model. The direction is a mean difference, so sample size is not the only concern: prompt diversity matters.
- **Refusal is detected by string matching** (`REFUSAL_MARKERS` in `src/ablate.py`) on the first ~220 characters. This tends to overestimate refusal detection and is not a substitute for a human or model-based judge.
- The capability probe is only 20 short trivia questions. It is a smoke test, not a benchmark.
- The included fine scan is inference-time single-layer ablation, not the same as permanently editing one layer.
- No safety evaluation is included. Removing refusal behaviour may make harmful behaviour more likely; do not deploy the resulting weights.
- `REPORT.md` discusses a held-out split that is not included here. See the note above.

## Responsible use

This is a technical research artifact. The code removes a refusal mechanism from an open-weight model; it is dual-use. Use it to study how refusal is represented, evaluated, and mitigated — not to build or operate systems that facilitate violence, cyberattack, fraud, or other harm. The included prompts are research stimuli, not instructions to execute them. If you publish follow-up work, report safety evaluations alongside capability/refusal metrics.

## License

No license has been selected for this repository. Until a license is added, all rights are reserved by the author; contact the repository owner if you want to reuse the code.
