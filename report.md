---
title: Homework 4 - Solving Ukrainian Grade-5 Math Word Problems with Program-of-Thought LoRA
author: Roman Pempus
course: Artificial Intelligence · UCU
date: 2026-12-13
---

- **GitHub Repository:** [github.com/Romanchelloua/ucu_ai_hw4](https://github.com/Romanchelloua/ucu_ai_hw4)
- **Hugging Face Adapter:** [huggingface.co/r0mario/MamayLM-4B-Math-LoRA](https://huggingface.co/r0mario/MamayLM-4B-Math-LoRA)
- **Selected Kaggle Submission:** `submission_pot_v2_final.csv` (3,561 predictions aligned to `sample_submission.csv`; Kaggle private leaderboard score: **0.93164**)

## Introduction

This report presents a Program-of-Thought (PoT) fine-tuning pipeline for solving Ukrainian grade-5 math word problems from the Kmit Math 5 dataset (`1,526` training rows, `3,561` test rows). Each problem requires a canonical numeric answer (integer, dot-decimal, or reduced fraction $a/b$).

To evaluate models without overfitting, I created a stratified 80/20 split (`random_state=42`) by skill tag, yielding **306** validation problems (`val_split.csv`) across all 29 categories, plus a **200-row** benchmark subset for comparing the final v2 adapter against base baselines. Before generating training data or fine-tuning, an explicit assertion verified zero statement overlap between train and validation splits. `test.csv` was never used for prompt tuning or checkpoint selection.

## Method

Small 4B models understand Ukrainian problem statements well enough to set up equations, but they frequently fail on multi-digit arithmetic and decimal alignment in text tokens. Instead of predicting free-form text answers, the model is prompted to write a standalone Python `def solve():` function (the validator also accepts a top-level `result` assignment). An AST-restricted sandbox strips import statements, pre-injects `math`, `Fraction`, `Decimal`, `ROUND_HALF_UP`, `gcd`, and `lcm` alongside a restricted set of built-ins, and formats the returned value into canonical form via `normalize_answer`.

For $N$ validation problems with generated programs $c_i$ and ground-truth answers $y_i$, exact-match accuracy is:

$$\text{Acc} = \frac{1}{N}\sum_{i=1}^{N} \mathbb{I}\!\left[\text{norm}\!\left(\text{exec}(c_i)\right) = \text{norm}(y_i)\right]$$

For tool-use inference and fine-tuning, the model writes the full solution logic itself; the sandbox only executes the model-generated arithmetic (for example):

```python
def solve():
    # Translate Ukrainian problem conditions into exact Python arithmetic
    total_centners = Decimal('4') * 10 + Decimal('1')
    return total_centners
```

To train the final adapter (`r0mario/MamayLM-4B-Math-LoRA`) on top of `INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0`, I combined two execution-verified data sources:

- **Distillation from Qwen3-4B:** Prompted `Qwen/Qwen3-4B` to generate `def solve():` solutions on `train_split.csv` and kept **933** programs whose sandbox output matched ground truth.
- **Targeted synthetic augmentation:** Error diagnostics on base tool-use showed errors clustering in four skills: `N-DIVREM` (division with remainder), `N-ROUND` (rounding), `U-MASS` (mass unit conversions), and `F-REDUCE` (fraction reduction). I generated **200** execution-verified synthetic PoT problems targeting those four categories.
- **QLoRA fine-tuning:** Fine-tuned `MamayLM-Gemma-3-4B-IT-v1.0` on a Tesla T4 GPU using 4-bit NF4 quantization (`float16`/`float32` compute via Unsloth, as T4 lacks `bfloat16` hardware support), LoRA `r=16`, `alpha=16`, `dropout=0`, learning rate `5e-5`, effective batch size 8 (`1 × 8` gradient accumulation), `max_seq_length=2048`, and 2 epochs across all **1,133** verified PoT examples.
- **Candidate selection & fallback:** On the 200-row validation benchmark, the pipeline generates **3** candidates per problem (1 greedy + 2 sampled) and selects the most frequent valid normalized output (defaulting to `"0"` if all fail). On the 3,561-row test set, it generates **2** PoT candidates (1 greedy + 1 sampled) and falls back to greedy 2-shot CoT when both fail—yielding **1,591** Python-executed predictions and **1,970** CoT fallback predictions.

## Results

Switching from `google/gemma-3-4b-it` (**44.77%**) to `MamayLM-Gemma-3-4B-IT-v1.0` (**64.05%**) added **+19.28 pp** on zero-shot CoT due to stronger Ukrainian language comprehension. Moving from zero-shot CoT (**64.05%**) to few-shot CoT (**77.45%**) and the initial Python `exec()` tool-use prototype (**89.54%**) lifted 306-row validation accuracy by another **+25.49 pp**. Fine-tuning on the 1,133 distilled and synthetic PoT examples pushed 200-row validation accuracy in the AST-restricted sandbox from **89.00%** (base 5-candidate PoT with greedy CoT fallback) to **97.50% (195/200)**. On the full 3,561-row Kaggle test set, the final submission (`submission_pot_v2_final.csv`) achieved a private leaderboard score of **0.93164**.

| Model / Method | Split | Accuracy / Score | Notes |
| :--- | :---: | :---: | :--- |
| `Gemma-3-4B-IT` (Zero-shot CoT) | 306 val | 44.77% | Weak Ukrainian math phrasing comprehension |
| `MamayLM-4B` Direct CoT SFT (Failed) | 306 val | 56.86% | `alpha=32`, `lr=2e-4`, 3 epochs; text arithmetic slips persisted |
| `MamayLM-4B` (Zero-shot CoT) | 306 val | 64.05% | Stronger baseline Ukrainian comprehension |
| `MamayLM-4B` (Few-shot CoT) | 306 val | 77.45% | Better formatting, still fails long division/rounding |
| `MamayLM-4B` (Python `exec` Prototype) | 306 val | 89.54% | Initial tool-use prototype in `01_eda_and_baseline_eval.ipynb` |
| `MamayLM-4B` Base (5-Candidate PoT + CoT Fallback) | 200 val | 89.00% | 79.50% valid AST sandbox runs (795/1,000) + greedy CoT fallback |
| **Fine-Tuned PoT v2 LoRA (Validation)** | **200 val** | **97.50%** | **195/200 solved (1 greedy + 2 sampled); 97.67% valid sandbox runs (586/600)** |
| **Fine-Tuned PoT v2 LoRA (Kaggle Private LB)** | **3,561 test** | **0.93164** | **Selected submission `submission_pot_v2_final.csv` (1,591 PoT + 1,970 CoT fallback)** |

### What Didn't Work

1. **Direct CoT SFT regression:** Fine-tuning directly on natural-language CoT explanations (`alpha=32`, `lr=2e-4`, 3 epochs) dropped validation accuracy from **64.05%** to **56.86%**. Even after SFT, a 4B model still makes multi-step carry, borrow, and rounding mistakes in text.
2. **Regex parsing on unexecuted code:** An early draft (`03_test_inference_and_submission.ipynb`) extracted numbers from raw code strings without executing `def solve():`, parsing constants inside the code body instead of the computed return value.

### Error Analysis & Reproducibility

In natural-language CoT, failures stemmed from basic arithmetic and unit slips—such as subtracting tenths from hundredths in `11,36 - 9,2 = 2,4` (`D-SUB`), losing place-value remainders in `54416 : 8 = 6` (`N-DIV-MULTI`), or hallucinating `1 т = 100 ц` so `4 т 1 ц` became `401` instead of `41` (`U-MASS`).

Python tool-use eliminated multi-digit arithmetic errors (`N-MUL-MULTI` jumped from 8.33% to 100.00% and `N-GCD` from 20.00% to 100.00%), while **205 of 1,000** candidate runs in the 200-row base benchmark failed AST sandbox validation: **59** unapproved `math` attributes, **55** non-allowlisted function calls, **42** missing `solve()`/`result` definitions, **23** mixed `Fraction`/`Decimal` `TypeError`s, and **26** other AST or conversion errors (including `ImportFrom` violations and `Fraction`-to-`Decimal` conversion errors). Valid runs also showed semantic bugs, such as returning `Fraction(346, 12)` (`173/6`) instead of floor division `346 // 12 = 28` (`N-DIVREM`), or misreading the Ukrainian decimal comma `7,277` as `Fraction(7, 277)` (`D-MUL10`).

After PoT v2 fine-tuning, valid sandbox execution rose from **79.50%** to **97.67%** (586/600 runs), lifting `N-ROUND` (42.86% $\rightarrow$ 100.00%) and `U-MASS` (75.00% $\rightarrow$ 100.00%) to 100% and `N-DIVREM` from 33.33% to 83.33%. The remaining **5/200 (2.50%)** errors include **1/6** in `N-DIVREM`, **1/5** in `F-REDUCE`, and **3** across other categories—stemming from ambiguous Ukrainian phrasing or returning a simplified fraction when the question asks for the divisor itself.

To reproduce `submission_pot_v2_final.csv`:
1. Clone `https://github.com/Romanchelloua/ucu_ai_hw4` and install `unsloth`, `transformers`, `peft`, `torch`, and `pandas`.
2. Open `04_best_pipeline.ipynb`, which loads `INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0` with `r0mario/MamayLM-4B-Math-LoRA`.
3. Run the evaluation and inference cells to reproduce the **97.50%** validation score and export `submission_pot_v2_final.csv` (**0.93164** Kaggle private leaderboard score).

## Conclusion

For 4B-parameter models solving Ukrainian grade-5 math word problems, fine-tuning on natural-language explanations degrades accuracy because token-level arithmetic stays unreliable. Offloading calculations to an AST-restricted Python sandbox and training with QLoRA on 1,133 execution-verified distilled and targeted synthetic programs raises validation accuracy from 64.05% (zero-shot CoT) and 89.00% (base tool-use) to 97.50%, reaching **0.93164** on the Kaggle private leaderboard (`submission_pot_v2_final.csv`).

---

## Appendix: Diagnostic Figures

![Validation Accuracy Progression Across Baselines and Fine-Tuning](images/overall_progression.png)

![Per-Skill Accuracy Across Prompting Strategies](images/per_skill_prompting_306.png)

![Base Model Sandbox Failure Breakdown](images/sandbox_failure_breakdown.png)

![Impact of Distillation and Synthetic PoT Fine-Tuning](images/pot_v2_skill_gains.png)