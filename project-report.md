# Project Report — Deep Generative Models Coursework Project

**Project:** Preserving Conversational Capability in Self-Distillation Fine-Tuning (course-project subset)
**Reference:** `problem-definition.md` in this repo
**How to use this file:** append a new `## Phase N` section for each phase, oldest at the top. Fill in the current phase's section as you go; leave the next phase's section with just the planned stage until you get there.

---

## Phase 1 — Updated on 25-09-2026

**Stage:** Planning

### Goals set in the previous phase
- N/A (first phase)

### What I did in this phase
- Finalized project scope and problem definition (`problem-definition.md`)
- Set up git repository and folder structure for logs/report
- Identified reference SDFT implementation and data (github.com/idanshen/Self-Distillation)

### Results / findings
-

### Blockers / open questions
-

### Decisions made
- Base model family: Qwen2.5 (0.5B → 3B), matching the original paper's Qwen2.5-7B-Instruct setup

### Plan for next phase
- Literature review: SDFT paper (arXiv:2601.19897), ICL-dependence claim, related on-policy self-distillation paper, QLoRA background


---

## Phase 2 — 02-10-2026 to 16-10-2026

**Stage:** Literature Review

### Goals set in the previous phase
- Literature review: SDFT paper, ICL-dependence claim, related on-policy self-distillation paper, QLoRA background

### What I did in this phase
- Read the base paper in full: Shenfeld, Damani, Hübotter, Agrawal, *Self-Distillation Enables Continual Learning*, arXiv:2601.19897 (v2, 7 Aug 2026)
- Summarised its method, setup, results and stated limitations, and mapped them onto this project's scale-down and QLoRA questions

### Results / findings - from the paper

**Method (SDFT)**
- One model plays two roles. The *teacher* sees the query plus an expert demonstration in context. The *student* sees only the query.
- The student generates its own responses (on-policy). Training minimises a per-token KL divergence between student and teacher on those samples. The paper derives this as an implicit inverse-RL objective, so no explicit reward function is needed.
- The teacher is an EMA of the student's weights. A frozen base-model teacher was stable but weaker, and using the live student as the teacher was unstable.
- Forward KL worked better in practice than the reverse KL the theory suggests. The paper uses an analytic per-token KL estimator with one rollout per prompt.

**Experimental setup**
-

**Key reported results (Qwen2.5-7B-Instruct)**
-

**Stated limitations**
- Depends on the base model's in-context learning: small models (3B) give a weak teacher signal
- Struggles with large behaviour shifts (e.g. teaching a non-reasoning model to produce chain-of-thought)
- The student can copy teacher-specific phrasing ("Based on the text…"). Masking the first few tokens reduces this, but the authors call it a heuristic.
- Some forgetting still occurs
- Cost: ~2.5× training FLOPs and ~4× wall-clock time vs SFT

**Relevance to this project**
- The paper already finds no SDFT-over-SFT margin at 3B, so the 0.5B run tests well below the scale where the effect disappears. A null or negative result at 0.5B is the expected outcome, not a failed replication.
- The paper does not study PEFT/QLoRA, so the QLoRA stage is still the novel part of this project.
- The paper's scaling result gives a reference point for the next scale-up: at 3B it reports a weak teacher signal, so the 3B run checks whether the same holds in this setup.

### Blockers / open questions
- The paper reports nothing below 3B or with PEFT, so there are no direct reference numbers for 0.5B or QLoRA
- The other Phase 1 reading items (on-policy self-distillation for thinking models, QLoRA background) were not covered in this phase and carry over

### Decisions made
- Use only the Tool Use and Science Q&A tasks (the splits already in `data/`); Medical and knowledge acquisition are out of scope
- Keep the reference implementation's paper-aligned defaults: EMA teacher (`ref_model_mixup_alpha`), forward KL (`alpha = 0`), one rollout per prompt (`num_generations = 1`)

### Plan for next phase
- Run SDFT on Qwen2.5-0.5B-Instruct for Science and Tool Use, sweep epochs, and measure forgetting on general benchmarks


---

## Phase 3 — 17-10-2026 to 29-10-2026

**Stage:** Environment setup + 0.5B run

### Goals set in the previous phase
- Run SDFT on Qwen2.5-0.5B-Instruct for Science and Tool Use, sweep epochs, and measure forgetting on general benchmarks

### What I did in this phase
- Trained Qwen2.5-0.5B-Instruct with SDFT on Science and Tool Use at LR 5e-5 for 2, 5 and 7 epochs
- Evaluated domain accuracy for each checkpoint (`eval_science.py`, `eval_tooluse.py`)
- Evaluated the base model and the best checkpoint per domain on HellaSwag, HumanEval, IFEval (prompt), MMLU, TruthfulQA MC2 and Winogrande

### Results / findings

**Domain accuracy**

| Dataset | LR | Epochs | Accuracy | Note |
|---|---|---:|---:|---|
| Science | 5e-5 | 2 | 23.27% | |
| Science | 5e-5 | 5 | 53.45% | Best |
| Science | 5e-5 | 7 | 36.69% | Overfitting |
| Tool Use | 5e-5 | 2 | 39.18% | Best |
| Tool Use | 5e-5 | 5 | 4.12% | Collapse |
| Tool Use | 5e-5 | 7 | 8.25% | Collapse |

**Forgetting on general benchmarks (base vs best checkpoints)**

| Benchmark | Base | Tool Use (2 ep) | Science (5 ep) | Tool Use Δ | Science Δ |
|---|---:|---:|---:|---:|---:|
| HellaSwag | 52.42% | 49.70% | 50.13% | −2.72 | −2.29 |
| HumanEval | 25.00% | 21.34% | 20.12% | −3.66 | −4.88 |
| IFEval (prompt) | 20.33% | 14.97% | 19.22% | −5.36 | −1.11 |
| MMLU | 45.73% | 43.47% | 40.75% | −2.26 | −4.98 |
| TruthfulQA MC2 | 41.80% | 43.19% | 42.66% | +1.39 | +0.86 |
| Winogrande | 56.27% | 56.04% | 55.96% | −0.24 | −0.32 |

(Δ in absolute percentage points)

**Findings**
- SDFT does produce a usable training signal at 0.5B. Science reaches 53.45% at 5 epochs and Tool Use 39.18% at 2 epochs.
- Forgetting is moderate: at most about 5 absolute points on every benchmark, and Winogrande is essentially unchanged (< 0.35 points)
- The drops are larger in relative terms. IFEval falls by ~26% relative for Tool Use, and HumanEval by ~15–20% relative for both.
- TruthfulQA MC2 improves slightly for both models (+1.39 / +0.86)
- The forgetting pattern differs by domain: the Tool Use model loses the most on instruction following (IFEval), and the Science model on MMLU and HumanEval
- Tool Use is very sensitive to training length: accuracy collapses from 39.18% to 4.12% between 2 and 5 epochs

### Blockers / open questions
- Base-model domain accuracy (0 epochs) on Science and Tool Use is not recorded, so the gain from training cannot be quantified
- Need to check whether the Tool Use collapse after 2 epochs is real overfitting or an output-format / eval-parsing failure (e.g. the teacher-phrase copying the paper reports)
- Single seed, single LR: the epoch trends may be noisy
- The 7B run on the KIAC cluster is not working yet, so all experiments so far are 0.5B on the local GPU

### Decisions made
- Best 0.5B configurations: Science 5 epochs, Tool Use 2 epochs, both at LR 5e-5
- Continue with 0.5B on the local GPU while the 7B run is blocked

### Plan for next phase
- Run SDFT on Qwen2.5-3B-Instruct for Science and Tool Use, and compare against the 0.5B results
- Debug the 7B run on KIAC later


---
