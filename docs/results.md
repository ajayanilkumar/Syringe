---
description: Benchmark results for Syringe against eight memory baselines on CoSQL-Long, tau2-bench, CORAL and LoCoMo, including where it does not win.
---

# Results

These results are from our paper, *Syringe: A Budget-Bounded, Traceable Memory Layer for Long-Running Tool-Using Agents* (Ajay Anil Kumar and Mitul Garg, AAAI 2027 Deployable AI Workshop). It compares Syringe with eight baselines on four benchmarks.

## In short

- **Clear gain** on long, interleaved text-to-SQL sessions, with 2.4× fewer prompt tokens than full history.
- **Best F1 on LoCoMo** from about 1/130 of the full-history context, and within a point of the best judge score.
- **About level with the best baselines** on τ²-bench and CORAL. The differences are within noise.
- **Slower.** On τ²-bench, a task took 127 seconds on average, against 26 to 71 for the baselines.

| Metric | Syringe | Best baseline | Difference | 95% interval |
|---|---|---|---|---|
| CoSQL-Long accuracy | **55.2** | 46.9 (full history) | +8.3 | +3.7 to +12.9 |
| LoCoMo F1 | **47.1** | 43.6 (Mem0) | +3.5 | not reported |
| LoCoMo judge | 54.5 | **55.3** (Mem0, sliding window) | −0.8 | not reported |
| τ²-bench pass@1 | **23.7** | 22.8 (A-Mem, ReSum) | +0.9 | −8.8 to +10.5 |
| CORAL R@5 | **64.1** | 63.7 (LlamaIndex) | +0.3 | −2.3 to +3.0 |
| CORAL R@1 | 26.3 | **26.9** (ReSum) | −0.6 | −3.1 to +2.1 |
| CORAL MRR | 55.4 | **56.3** (ReSum) | −0.9 | −3.2 to +1.5 |

Scores are percentages. Differences are in points and were computed before rounding. An interval that includes zero means the difference could be chance. The τ²-bench interval is against A-Mem.

## All conditions

### Agents that use tools

| Condition | CoSQL-Long accuracy | Tokens per turn | τ² pass@1 | Seconds per task |
| --- | --- | --- | --- | --- |
| Full history | 46.9 | 1698 | 21.9 | 27 |
| Sliding window (k=3) | 41.4 | 753 | 19.3 | 35 |
| ReSum | 45.0 | 1401 | 22.8 | 37 |
| LangMem | 44.8 | 1599 | 10.5 | 28 |
| LlamaIndex | 43.0 | 1607 | 17.5 | 26 |
| Mem0 | 46.5 | 1222 | 21.1 | 45 |
| A-Mem | 43.2 | 924 | 22.8 | 71 |
| Zep | 42.4 | 1022 | 21.9 | 57 |
| **Syringe** | **55.2** | 693 | **23.7** | 127 |

### Search and conversation

| Condition | CORAL R@1 | CORAL R@5 | CORAL MRR | LoCoMo F1 | LoCoMo judge | Tokens per question |
| --- | --- | --- | --- | --- | --- | --- |
| Full history | 19.7 | 48.4 | 44.7 | 42.4 | 50.3 | 23071 |
| Sliding window (k=3) | – | – | – | 41.6 | **55.3** | 23071 |
| ReSum | **26.9** | 62.2 | **56.3** | 24.9 | 24.1 | 50 |
| LangMem | 24.9 | 63.1 | 54.0 | 21.6 | 27.6 | 4277 |
| LlamaIndex | 25.9 | 63.7 | 55.6 | 23.8 | 25.6 | 3395 |
| Mem0 | 24.6 | 61.2 | 54.4 | 43.6 | **55.3** | 422 |
| A-Mem | 26.0 | 62.9 | 55.2 | 34.6 | 47.2 | 751 |
| Zep | 20.7 | 48.7 | 43.1 | 26.9 | 33.7 | 671 |
| Raw question | 15.9 | 33.9 | 32.1 |  |  |  |
| Human rewrite | 24.9 | 57.6 | 52.4 |  |  |  |
| **Syringe** | 26.3 | **64.1** | 55.4 | **47.1** | 54.5 | 179 |

Token counts are what the answering model received. They leave out the tokens each memory system used internally. The sliding window gives the same CORAL results as full history, and on LoCoMo it received the same context as full history.

!!! note "A τ²-bench run that isn't in the paper"
    We also ran a simple recent-history baseline on τ²-bench. It passed 29 of 114 tasks, against 27 for Syringe. The sessions there are short, so the recent messages usually hold what the agent needs.

## Average accuracy

![Mean accuracy across four benchmarks: Syringe 47.4, full history 39.7, Mem0 39.7, A-Mem 39.2, sliding window 37.7, ReSum 37.3, LlamaIndex 36.4, Zep 35.0, LangMem 33.7](assets/mean-accuracy.png)

This is the plain average over the original CoSQL dialogues, CoSQL-Long, τ²-bench and LoCoMo. CORAL isn't included because it only measures search. Grey bars send raw history and orange bars are memory frameworks.

## The benchmarks

| Benchmark | Tests | Size |
|---|---|---|
| CoSQL-Long | Writing SQL while several conversations are mixed together | 26 sessions, 824 turns |
| τ²-bench (telecom) | Solving support tasks with live tools | 114 tasks |
| CORAL | Turning a follow-up question into a good search | 381 queries |
| LoCoMo | Answering questions about a long conversation | 199 questions on one 419-turn history |

## Limits

- **One run per condition**, so we can't show how much results vary between runs.
- **CoSQL-Long is our own benchmark**, built for the kind of session Syringe targets.
- **Syringe's stronger model is larger** than the one the baselines use internally (gpt-5.4-mini against gpt-5.4-nano), which may explain part of the gain.
- **No ablations**, so we can't say which part of Syringe causes the gain. Recalling a specific query from many turns back stayed hard for every system: Syringe got 8.7% of those turns right and full history 10.6%.
- **Different versions and dates.** The CORAL results come from an earlier version of Syringe, and Syringe and the baselines were run on different dates.
- **Total cost isn't measured.** We didn't record the tokens Syringe uses internally.

To run the benchmarks yourself, see [SETUP.md](https://github.com/ajayanilkumar/Syringe/blob/main/SETUP.md). The runners are in `syringe/eval/`, which also covers AppWorld and the original τ-bench. [ENGINEERING.md](https://github.com/ajayanilkumar/Syringe/blob/main/ENGINEERING.md#eval-harnesses) explains how they work.
