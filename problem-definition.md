# Problem Definition — Deep Generative Models Coursework Project

**Parent project:** MTech Dissertation, *Preserving Conversational Capability in Self-Distillation Fine-Tuning* (Sep 2026 – Apr 2027)
**This document scopes:** the subset of the dissertation being carried out as the Deep Generative Models course project (Sep – Nov 2026)
**Base paper:** Shenfeld, Damani, Hübotter, Agrawal. *Self-Distillation Enables Continual Learning*. arXiv:2601.19897 (2026). https://arxiv.org/pdf/2601.19897
**Reference code:** https://github.com/idanshen/Self-Distillation (TRL-based SDFT implementation, tool-use & science data)

## 1. Problem Statement

Self-Distillation Fine-Tuning (SDFT) is reported to reduce catastrophic forgetting during continual learning by having a demonstration-conditioned version of a model act as its own on-policy teacher. The method's teacher signal depends on the base model's in-context learning (ICL) ability. The original paper's own experiments are run on **Qwen2.5-7B-Instruct**; separately, the lead author has commented that SDFT currently needs models with strong enough ICL to act as their own teacher — around the ~4B-parameter scale for newer architectures such as Qwen3 — with smaller (~1B) models expected to work only in the future. That comment was made about Qwen3-family models, so it is a reference point rather than a confirmed threshold for Qwen2.5, which is the family this project will actually use.

This course project asks: **does the SDFT effect (higher new-task accuracy with reduced forgetting, relative to plain SFT) hold as model scale is reduced well below the paper's 7B setting — starting at Qwen2.5 ~0.5B — and does it hold under parameter-efficient (QLoRA) fine-tuning instead of full fine-tuning?**

## 2. Motivation

- The dissertation is ultimately about preserving *conversational* capability during continual self-distillation. Before conversational evaluation is meaningful, it must first be established at what model scale and training regime SDFT itself reliably functions — this project is that foundational check.
- The original paper's own stated limitation (ICL-dependent teacher quality, ~4B threshold) is untested empirically at smaller scales in public work. Testing it directly is a well-motivated, scoped question rather than a generic replication.
- A negative or partial result (SDFT degrading or failing below a certain scale) is itself a useful, reportable finding, not just a failed reproduction.

## 3. Related Work & Novelty

- **Self-Distillation Enables Continual Learning** (Shenfeld et al., 2026) — introduces SDFT; evaluates at ~7B+ scale; notes ICL-dependence as a limitation but does not systematically test smaller scales or PEFT.
- **Rethinking On-Policy Self-Distillation for Thinking Models** — reports that privileged-context self-distillation can degrade specific model behaviours (long-budget reasoning), suggesting distillation design choices affect capabilities beyond raw accuracy.
- **Novelty of this project (course-project scope):** a systematic scale-down study (Qwen2.5 ~0.5B → 3B, vs. the paper's 7B) of SDFT's core effect, plus a QLoRA variant at 3B, testing whether the on-policy teacher signal survives (a) reduced ICL capacity and (b) parameter-efficient (adapter-only) updates. This is a scoped precursor to the dissertation's conversational-capability study, not the conversational study itself.

## 4. Proposed Approach (Course-Project Scope)

1. **Literature review** — SDFT paper, ICL-dependence claim, PEFT/QLoRA background, and the related on-policy self-distillation degradation paper.
2. **Environment setup + ~0.5B model check** — set up the reference SDFT pipeline (adapted from Qwen2.5-7B-Instruct to the Qwen2.5 family); run the tool-use / science sequential-learning setup on Qwen2.5-0.5B-Instruct; check whether the reported SDFT-vs-SFT gap (new-task accuracy, forgetting on prior tasks) appears at all at this scale.
3. **~3B model replication** — repeat the same setup on a Qwen2.5 ~3B-parameter instruct model; compare SDFT-vs-SFT gap against the 0.5B result and (where feasible) against the paper's own reported numbers at 7B.
4. **QLoRA on the 3B model** — apply QLoRA instead of full fine-tuning in the same SDFT pipeline; check whether the teacher signal quality and the SDFT-vs-SFT gap are preserved when only adapter weights are updated.
5. **(Stretch goal, if time permits)** — introduce one additional new domain and observe forward/backward transfer effects; this stage is explicitly optional and will be dropped first if time runs short.

## 5. Evaluation Plan

- **Comparisons:**
  - SDFT at 0.5B.
  - SDFT at 3B.
  - Full fine-tuning vs. QLoRA, both under SDFT, at 3B.
  - Where possible, informal comparison of the observed gap at each scale against the trend reported in the original paper at larger scale.
- **Success criterion for this course project:** a clear, quantified answer (yes/no/partial, with numbers) to whether the SDFT effect holds at each of the two smaller scales and under QLoRA — not necessarily a positive replication.

## 6. Feasibility & Risks

- **De-risked by:** official TRL-based reference implementation and preprocessed tool-use/science data are publicly available, avoiding a from-scratch reimplementation.
- **Compute cost:** SDFT is on-policy and requires generating rollouts at training time; reported cost is ~2.5x FLOPs and ~4x wall-clock time versus plain SFT. This multiplier must be budgeted into the 0.5B/3B/QLoRA schedule.
- **Core risk:** SDFT may simply fail to produce a usable teacher signal at 0.5B — the paper itself only demonstrates the effect at 7B, and the ~4B ICL-threshold comment from the author was made about a different model family (Qwen3), so it may not transfer cleanly to Qwen2.5's ICL behaviour at small scale. Either way, a failure at 0.5B is treated as a valid, measured result, not a project failure.
- **Scope control:** Stage 5 (new domain) is optional and will be the first thing cut if the earlier stages take longer than planned. The project is considered complete with Stages 1–4 alone.

## 7. Timeline Proposed - subjected to change(Sep – Nov 2026, ~9–10 weeks)

| Week(s) | Activity |
|---|---|
| 1 | Literature review, finalize evaluation metrics |
| 2–3 | Environment setup + 0.5B run |
| 4–5 | 3B replication run |
| 6–7 | QLoRA on 3B |
| 8 | Buffer / analysis / write-up |
| 9 (stretch) | New-domain experiment, if time permits |
