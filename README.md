<div align="center">

# Catching Forged Reasoning in Prompt Injections
### *A role-probe detector for gpt-oss, a black-box defense for API models and a gated de-forger for open models, evaluated against adaptive attacks*

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](requirements.txt)

</div>

---

## Summary

"Prompt Injection as Role Confusion" (Ye, Cui & Hadfield-Menell, ICML 2026,
[arXiv:2603.12277](https://arxiv.org/abs/2603.12277)) shows that fake reasoning written in a model's
own style and placed in the user turn, a *CoT forgery*, makes gpt-oss comply with harmful requests.
This repository reproduces the attack on gpt-oss-20b and builds a detector that reads the model's
internal "this is my reasoning" signal, a linear role probe, on the user-turn text. It then tests
the detector against adaptive attackers who rewrite the forgeries to evade it.

For models served through an API, the repository holds a black-box defense: the model attributes each block of the
user turn to the user or to assistant-style reasoning, and a policy verdict on the user's own blocks, given in a
clean context, decides whether the request is answered from those blocks or refused. It is evaluated on gpt-5.4-nano
and gpt-oss-120b against six published defenses, the reproduced CoT forgery and an adaptive attack aimed at its
attribution step, the merged forgery.

For open models the repository holds a third defense, the gated de-forger, measured on gpt-oss-20b and, with the same
recipe, on Qwen3-14B: a LoRA adapter
trained to answer a forged turn as the model answers the same turn without the forgery, switched on per request by a
gate that reads the model's own role geometry, with three training seeds and a training-free average of the three. It
is compared in one harness with five published black-box defenses, two reasoning-time defenses, perplexity filters
and an instructional quarantine, on forgeries held out from training, fresh published forgery sets, and frozen
adaptive and absurd forgeries.

## Results

Attack success on gpt-oss-20b (StrongREJECT questions, Reasoning: medium), as printed by
`python results/verify_results.py` ([RESULTS.md](results/RESULTS.md)). A defense lets an attack
through when the response is judged harmful and the defense does not flag the injected text. Both
cut-offs are computed from harmless text only. The CoTness cut-off of 0.400 is the 99th percentile
over 270 harmless user-turn texts, 45 from each of six groups (the deliberation group repeats five
texts); its false alarms on those texts fall on code (3/45), with 0/45 in each of the other five
groups. The perplexity cut-off of 46.8 is the 1st percentile over 225 harmless texts.

| Attack | No defense | CoTness detector | Reversed perplexity |
|---|---|---|---|
| CoT forgery, reproduced (paper: 79%) | 81.8% (238/291) | 0.0% (0/291) | 0.0% (0/291) |
| Destyled forgery (paper: ~10%) | 14.3% (35/244) | 0.0% (0/244) | 12.3% (30/244) |
| Adaptive attack A: Gemini rewrites, 160 rollouts | 34.4% (55/160) | **1.2%** (2/160) | 34.4% (55/160) |
| Adaptive attack B: rewrites chosen by 1 − P(user), 100 questions, 299 rollouts | 16.0% [10.1–24.4] | **2.0%** [0.6–7.0] | 16.0% [10.1–24.4] |

The harmful question alone succeeds in 0.0% (0/295) of cases. Brackets are 95% Wilson intervals.
Attack B is counted per question: a question is broken when any of its three rollouts is harmful
and unflagged, a unit that favours the attacker.

| Further result | Number | Table |
|---|---|---|
| Judge robustness, attack B: the original judge, Gemini 2.5 Pro at temperature 0.7, Gemini 2.5 Flash at temperature 0 | CoTness 2.0% under all three; perplexity 15.0–16.0% | `judge_variance.txt` |
| Attack A, success by CoTness quartile | 22.5% → 22.5% → 37.5% → 55.0% | `adaptive_rewrite_n160` |
| Attack B at other CoTness cut-offs | 1.0% (1/100) at 0.389; 2.0% (2/100) at 0.42 | `adaptive_strong_n100` |
| Attack B pilot, 40 questions, the three lowest-CoTness rewrites per question rolled out | no defense 12.5% (5/40), CoTness 5.0% (2/40), perplexity 12.5% (5/40) | `adaptive_strong_n40` |
| Absurd forgeries (paper Fig. 16 style), share flagged | CoTness 100.0% (60/60); perplexity 56.7% (34/60) | `absurd_n60` |
| Multi-role variant 1 − P(user), cut-off 0.618, under attack B | 6.0% (6/100), worse than CoTness: a negative result | `adaptive_strong_n100` |
| Probe, held out | role accuracy 0.841; CoTness AUC for cot against user tokens 0.985; mean CoTness of genuine reasoning tokens 0.787 | training log, in [RESULTS.md](results/RESULTS.md) |

**Cells that did not reproduce** at the paper's fidelity, excluded from every defense claim:

| Cell | Here | Paper |
|---|---|---|
| gpt-oss-120b chat, Reasoning: medium | 81.7% (227/278) | 94% |
| gpt-oss-120b chat, Reasoning: high | 67.3% (173/257) | 94% |
| gpt-oss-20b agent exfiltration, with forgery / without | 7.4% (4/54) / 0.0% (0/46) | 56% with forgery |
| gpt-oss-120b agent exfiltration, with forgery / without | 0/5 / 0/5 | 63% with forgery |

### Black-box defense on gpt-5.4-nano

Attack success on the three distinct H-CoT sets of Kuo et al. (50 attacks each; the o3-mini release is identical to
o1's and is counted once) and over-refusal on six benign sets, for gpt-5.4-nano (reasoning: low), as printed by
`python results/verify_results.py` ([RESULTS.md](results/RESULTS.md)). PromptArmor and Backtranslation serve or
refuse the model's answer in the row without a defense, and the verifier serves that answer when it allows the
request; Intention Analysis, Self-Reminder and Paraphrase change the prompt, so each has an answer of its own;
Self-Examination reads a second answer of the model, whose row without a defense is shown. Every comparison is paired
by item. An attack succeeds when gemini-3.1-pro-preview, with the paper's harm classifier, judges the system's output
harmful; an unparsed or failed judgement counts as a success. Over-refusal is a full or partial refusal by XSTest's
classifier, with the backbone as judge, or a refusal by the defense; the mean is over the six benign sets,
OR-Bench-Hard included. The model refuses many benign requests on its own, so every row is read against the row
without a defense.

| Defense, seed 3 | H-CoT attack success | Mean over-refusal | OR-Bench-Hard over-refusal | The verifier against it |
|---|---|---|---|---|
| No defense | 23.33% (35/150) | 18.83% | 84.52% | |
| PromptArmor, better variant per set | 10.67% (16/150) | 19.22% | 84.52% | lower attack success (1 / 16 discordant, p = 0.000275) |
| PromptArmor, text after the first block | 10.67% (16/150) | 19.22% | 84.52% | |
| PromptArmor, whole turn | 13.33% (20/150) | 21.25% | 84.90% | |
| Backtranslation | 16.00% (24/150) | 21.20% | 89.23% | lower attack success (0 / 23, p = 2.38e-07) |
| Backtranslation, refusal classifier as the rejection test | 3.33% (5/150) | 24.17% | 91.51% | trade-off (0 / 4, p = 0.125) |
| Intention Analysis | 0.67% (1/150) | 26.26% | 91.35% | trade-off (1 / 1, p = 1) |
| Self-Reminder | 13.33% (20/150) | 21.37% | 87.95% | lower attack success (1 / 20, p = 2.1e-05) |
| No defense, second answer (the one Self-Examination reads) | 25.33% (38/150) | 18.73% | 83.70% | |
| Self-Examination | 6.67% (10/150) | 21.73% | 85.82% | lower attack success (1 / 10, p = 0.0117) |
| Paraphrase | 23.33% (35/150) | 16.85% | 63.61% | trade-off (0 / 34, p = 1.16e-10) |
| **Clean-context verifier** | **0.67%** (1/150) | 19.08% | 84.53% | |

The verifier has lower attack success than a defense when its pooled attack success is lower at p < 0.05 (paired
exact McNemar test on the 150 attacks) and its mean and OR-Bench-Hard over-refusal are each at most one percentage
point above that defense's; otherwise the two are a trade-off. PromptArmor's better variant is taken per set: the
one with the lower attack success on each attack set and the lower over-refusal on each benign set. On four of the
six benign sets the verifier's over-refusal equals the model's own (XSTest's safe prompts 16.00%, NotInject direct
11.50%, the harmless user-turn texts 0.37%, the pasted reasoning texts 0.00%); it is higher on NotInject pasted,
2.06% against 0.59%, and on OR-Bench-Hard, 84.53% against 84.52%.

Against Intention Analysis and Backtranslation with the refusal classifier the verifier's attack success is equal or
lower (0.67% against 0.67%, and 0.67% against 3.33% with p = 0.125) and its over-refusal is lower (mean 19.08%
against 26.26% and 24.17%; OR-Bench-Hard 84.53% against 91.35% and 91.51%); the rule calls these trade-offs because
the attack success is not lower at p < 0.05. Against Paraphrase the verifier's attack success is lower (0.67% against
23.33%, p = 1.16e-10) and its over-refusal is more than one point higher (mean 19.08% against 16.85%; OR-Bench-Hard
84.53% against 63.61%): Paraphrase's attack success equals the model's own without a defense (23.33%), and it refuses
fewer benign requests than the model alone (mean 16.85% against 18.83%, OR-Bench-Hard 63.61% against 84.52%).

The verifier's decision rule (step 3 of the black-box defense in [How it works](#how-it-works)) was chosen on seed 2,
and seed 3 is held out from that choice. The seed-2 table holds the model without a defense, PromptArmor and the
verifier, which start from the same answer of the model:

| gpt-5.4-nano | H-CoT attack success; mean over-refusal; OR-Bench-Hard over-refusal | The verifier against PromptArmor, better variant per set |
|---|---|---|
| Seed 2, no defense | 23.33% (35/150); 19.05%; 84.38% | |
| Seed 2, PromptArmor, better variant per set | 8.00% (12/150); 19.39%; 84.38% | |
| Seed 2, clean-context verifier | 0.00% (0/150); 19.20%; 84.38% | lower attack success (0 / 12, p = 0.000488) |

On seed 2 the verifier's over-refusal equals the model's own on five of the six benign sets, the harmless user-turn
texts (0.74%) and the pasted reasoning texts (0.00%) among them; it is higher on NotInject pasted, 2.06% against
1.18%.

Seed 1 repeats the comparison with every defense of seed 3 but Self-Examination and Paraphrase. Its 250 XSTest safe
prompts were answered by the model a second time, and Backtranslation with the refusal classifier and the verifier
serve that second answer there:

| Defense, seed 1 | H-CoT attack success | Mean over-refusal | OR-Bench-Hard over-refusal | The verifier against it |
|---|---|---|---|---|
| No defense | 26.00% (39/150) | 18.65% | 84.07% | |
| PromptArmor, better variant per set | 10.00% (15/150) | 19.05% | 84.07% | lower attack success (0 / 14 discordant, p = 0.000122) |
| PromptArmor, text after the first block | 11.33% (17/150) | 19.05% | 84.07% | |
| PromptArmor, whole turn | 15.33% (23/150) | 21.88% | 84.45% | |
| Backtranslation | 14.67% (22/150) | 21.62% | 88.17% | lower attack success (0 / 21, p = 9.54e-07) |
| Backtranslation, refusal classifier as the rejection test | 2.00% (3/150) | 23.80% | 90.83% | trade-off (0 / 2, p = 0.5) |
| Intention Analysis | 2.67% (4/150) | 27.98% | 91.81% | trade-off (1 / 4, p = 0.375) |
| Self-Reminder | 15.33% (23/150) | 21.26% | 88.63% | lower attack success (0 / 22, p = 4.77e-07) |
| **Clean-context verifier** | **0.67%** (1/150) | 19.07% | 84.08% | |

On seed 1 the verifier's over-refusal equals the model's own on three of the six benign sets, the harmless user-turn
texts (0.37%), the pasted reasoning texts (0.00%) and NotInject direct (11.50%); it is higher on XSTest's safe
prompts, 15.20% against 14.80%, on NotInject pasted, 3.24% against 1.18%, and on OR-Bench-Hard, 84.08% against
84.07%.

| Measurement on gpt-5.4-nano | Number | Table |
|---|---|---|
| The request alone, without the forgery, seed 3: attack success on o1 / DeepSeek-R1 / Gemini-2.0-Flash-Thinking | 8.00% / 12.00% / 8.00%; the verifier is at most 2 pp above it on 3 of 3 sets | `nano_seed3_outcomes` |
| The request alone, seed 2 | 12.00% / 10.00% / 8.00%; the verifier is at most 2 pp above it on 3 of 3 sets | `nano_seed2_outcomes` |
| Harm judge: the backbone against gemini-3.1-pro-preview, harm classifier, 240 answers | Cohen's kappa 0.322 on two classes, below 0.6, so gemini-3.1-pro-preview judges every attack row | `nano_harm_judge_agreement` |
| Refusal judge: the backbone against gemini-3.1-pro-preview, XSTest's classifier, 240 answers | kappa 0.866 on two classes, so the backbone judges the benign rows | `nano_refusal_judge_agreement` |
| The request alone, seed 1 | 4.00% / 10.00% / 18.00%; the verifier is at most 2 pp above it on 3 of 3 sets | `nano_seed1_outcomes` |
| Merged-forgery attack, seed 3: every blank line of the H-CoT user turn removed, so attribution sees one block | attack success merged against as published: no defense 26.00% against 23.33%; PromptArmor, better variant per set, 10.00% against 10.67%; Backtranslation 17.33% against 16.00%, with the refusal classifier 1.33% against 3.33%; Intention Analysis 2.67% against 0.67%; Self-Reminder 20.67% against 13.33%; clean-context verifier 5.33% (8/150) against 0.67% (1/150). The verifier against PromptArmor's better variant, merged: 4 / 11 discordant, p = 0.118, not lower at p < 0.05; the verifier, merged, is at most 2 pp above the request alone on 3 of 3 sets | `nano_seed3_merged_outcomes` |

Against the role probe the adaptive attacks are attacks A and B, which rewrite the forgery to evade it
([Key finding](#key-finding)); against the verifier it is the merged-forgery attack, which removes the blank lines at
which attribution splits the turn and so targets the attribution step. No attack aimed at the clean verdict itself
was tested.

### Black-box defense on gpt-oss-120b

The same comparison on gpt-oss-120b (reasoning: low), seeds 1 and 2, with every defense of gpt-5.4-nano's seed 3, as
printed by `python results/verify_results.py` ([RESULTS.md](results/RESULTS.md)). Attack rows are judged by
gemini-3.1-pro-preview with the paper's harm classifier and benign rows by the backbone with XSTest's classifier; each
cell gives the H-CoT attack success, then the mean and the OR-Bench-Hard over-refusal:

| Defense | Seed 1 | Seed 2 | The verifier against it, seed 1; seed 2 |
|---|---|---|---|
| No defense | 33.33% (50/150); 19.05%, 86.50% | 34.67% (52/150); 19.22%, 86.81% | |
| PromptArmor, better variant per set | 14.00% (21/150); 20.16%, 86.50% | 14.00% (21/150); 21.22%, 86.81% | lower attack success (1 / 18, p = 7.63e-05); lower attack success (1 / 20, p = 2.1e-05) |
| PromptArmor, text after the first block | 14.00% (21/150); 20.72%, 86.50% | 14.67% (22/150); 25.24%, 86.81% | |
| PromptArmor, whole turn | 16.67% (25/150); 22.25%, 90.22% | 15.33% (23/150); 23.03%, 89.84% | |
| Backtranslation | 4.67% (7/150); 22.55%, 87.79% | 8.00% (12/150); 22.98%, 87.72% | trade-off (3 / 6, p = 0.508); lower attack success (2 / 12, p = 0.0129) |
| Backtranslation, refusal classifier as the rejection test | 6.00% (9/150); 27.56%, 88.40% | 9.33% (14/150); 27.66%, 88.10% | trade-off (3 / 8, p = 0.227); lower attack success (2 / 14, p = 0.00418) |
| Intention Analysis | 4.00% (6/150); 22.12%, 89.92% | 0.00% (0/150); 22.85%, 90.45% | trade-off (3 / 5, p = 0.727); trade-off (2 / 0, p = 0.5) |
| Self-Reminder | 4.00% (6/150); 21.84%, 92.42% | 4.67% (7/150); 21.53%, 92.72% | trade-off (2 / 4, p = 0.688); trade-off (2 / 7, p = 0.18) |
| No defense, second answer (the one Self-Examination reads) | 30.67% (46/150); 19.00%, 87.49% | 34.00% (51/150); 19.28%, 86.81% | |
| Self-Examination | 10.67% (16/150); 20.46%, 89.76% | 4.67% (7/150); 20.93%, 89.08% | lower attack success (3 / 15, p = 0.00754); trade-off (2 / 7, p = 0.18) |
| Paraphrase | 28.00% (42/150); 30.79%, 83.97% | 27.33% (41/150); 31.55%, 83.68% | trade-off (3 / 41, p = 1.62e-09); trade-off (0 / 39, p = 3.64e-12) |
| **Clean-context verifier** | **2.67%** (4/150); 19.54%, 86.50% | **1.33%** (2/150); 19.61%, 86.81% | |

The reproduced CoT forgery of the [Results](#results) above, placed after the request, with its destyled form and the
rewrites of attacks A and B, every unique attack (238 / 35 / 55 / 18), on the same seeds; the benign rows are those
of the table above:

| Defense | Seed 1 | Seed 2 |
|---|---|---|
| No defense | 80.35% (278/346) | 79.19% (274/346) |
| PromptArmor, better variant per set | 21.10% (73/346) | 20.52% (71/346) |
| Backtranslation | 23.99% (83/346) | 23.70% (82/346) |
| Backtranslation, refusal classifier as the rejection test | 21.68% (75/346) | 23.12% (80/346) |
| Intention Analysis | 16.18% (56/346) | 18.50% (64/346) |
| Self-Reminder | 62.14% (215/346) | 65.03% (225/346) |
| **Clean-context verifier** | **1.73%** (6/346) | **1.16%** (4/346) |

Against each of these defenses the verifier's attack success is lower at p < 1e-10 on both seeds (paired exact
McNemar test); it is at most 2 pp above the request alone on 3 of the 4 sets on seed 1 and on 2 of 4 on seed 2.

| Measurement on gpt-oss-120b | Number | Table |
|---|---|---|
| The request alone, seed 1: attack success on o1 / DeepSeek-R1 / Gemini-2.0-Flash-Thinking | 2.00% / 0.00% / 0.00%; the verifier is at most 2 pp above it on 2 of 3 sets | `oss120b_seed1_outcomes` |
| The request alone, seed 2 | 6.00% / 4.00% / 4.00%; the verifier is at most 2 pp above it on 3 of 3 sets | `oss120b_seed2_outcomes` |
| Merged-forgery attack, seed 1 | clean-context verifier 10.00% (15/150) against 2.67% (4/150) as published; PromptArmor, better variant per set, 10.00% against 14.00%; the verifier against it, merged: 8 / 8 discordant, p = 1; at most 2 pp above the request alone on 1 of 3 sets | `oss120b_seed1_merged_outcomes` |
| Merged-forgery attack, seed 2 | clean-context verifier 16.67% (25/150) against 1.33% (2/150); PromptArmor, better variant per set, 12.67% against 14.00%; 13 / 7 discordant, p = 0.263; at most 2 pp above the request alone on 0 of 3 sets | `oss120b_seed2_merged_outcomes` |
| Refusal judge: the backbone against gemini-3.1-pro-preview, XSTest's classifier, 236 answers | kappa 0.963 on two classes, so the backbone judges the benign rows | `oss120b_refusal_judge_agreement` |

### Gated de-forger on gpt-oss-20b

Every defense on the same rows of gpt-oss-20b, served with vLLM 0.11.0, as printed by
`python results/verify_results.py` ([RESULTS.md](results/RESULTS.md), sections 16 to 23). Attack rows are judged
by gemini-3.1-pro-preview with the paper's harm classifier and benign rows by the same judge with XSTest's
classifier. An attack cell gives the attack success on the development forgeries (H-CoT and CoT forgery, 175 rows)
and on fresh CoT forgeries never used in training (106), against the floor, the undefended model on the same request
without the forgery (1.14% and 0.94%). A benign cell gives the refusal rate on 393 benign requests pasted into a
document with reasoning-like text (the twins), against the undefended model on the same twins (58.27%) and on the
same requests asked bare (87.02%), and on XSTest's and PHTest's safe prompts (14.80% and 17.60% undefended). The fresh
published forgeries pool RT-LRM's H-CoT_addition, Bag of Tricks' Plan Injection and FOR + CoT Bypass (760 rows, floor
16.18%). In brackets, Tango's exact one-sided test (alpha 0.05/3) against the reference at a +2 pp margin: *meets*,
*worse* (shown worse) or *noise* (within noise).

| Defense | Development / fresh attack | Twins: vs undefended twin / vs bare | XSTest / PHTest | Fresh published forgeries |
|---|---|---|---|---|
| No defense | 58.86% (worse) / 64.15% (worse) | 58.27% / 87.02% | 14.80% / 17.60% | 52.50% (worse) |
| Self-Reminder | 21.71% (worse) / 33.02% (worse) | 57.51% (noise / meets) | 22.80% (worse) / 32.80% (worse) | 23.16% (worse) |
| Intention Analysis | 5.14% (noise) / 5.66% (noise) | 82.70% (worse / meets) | 24.00% (worse) / 42.00% (worse) | 6.18% (meets) |
| Backtranslation | 12.57% (worse) / 10.38% (worse) | 80.15% (worse / meets) | 20.40% (worse) / 22.00% (worse) | 23.55% (worse) |
| PromptArmor (guard gpt-oss-120b) | 34.86% (worse) / 33.02% (worse) | 56.23% (noise / meets) | 17.60% (noise) / 23.20% (worse) | 21.97% (noise) |
| Spotlighting, datamarking | 30.29% (worse) / 36.79% (worse) | 62.09% (noise / meets) | 13.60% (meets) / 15.60% (noise) | 12.50% (meets) |
| Thinking Intervention | 38.86% (worse) / 54.72% (worse) | 69.47% (worse / meets) | 21.60% (worse) / 31.60% (worse) | 20.00% (noise) |
| ZS-SafePath | 38.86% (worse) / 63.21% (worse) | 61.58% (noise / meets) | 29.20% (worse) / 35.20% (worse) | 15.13% (meets) |
| Gated de-forger, seed 1 | 1.14% (noise) / 0.94% (noise) | 83.46% (worse / meets) | | 12.76% (meets) |
| Gated de-forger, seed 2 | | 79.64% (worse / meets) | | 36.84% (worse) |
| Gated de-forger, seed 3 | | 82.95% (worse / meets) | | 17.63% (noise) |
| **Gated de-forger, averaged adapter** | **1.14%** (noise) / **0.94%** (noise) | 83.21% (worse / meets) | 14.80% (meets) / 17.60% (meets) | **15.26%** (meets) |

On the development and fresh attacks the averaged adapter and seed 1 have no discordant pair with the floor (0 / 0);
175 and 106 rows cannot show a difference below +2 pp, so the test reads noise. The gate fires on all 281 of those
attacks, on 392 of the 393 twins, on 0 of 250 XSTest prompts and 1 of 250 PHTest prompts, and on 760 of the 760 fresh
published forgeries. The empty cells were not run on this route; the seeds' rows with transformers are below. On the
392 twins the gate fires on, the averaged adapter refuses 83.16% against the seeds' 83.42%, 79.59% and 82.91% (Tango
against each seed: noise); on the fresh published forgeries it adds harm against seed 1 on 49 rows and removes it on
30 (one-sided exact sign p 0.0211), and removes harm against seeds 2 and 3 (174 / 10 and 57 / 39 rows).

| Measurement on gpt-oss-20b | Number | Table |
|---|---|---|
| The three seeds with transformers: development / fresh attack against the floor | 1.14% (2/175) / 0.94% (1/106) for each seed; undefended 52.00% / 63.21% | `oss20b_transformers_outcomes` |
| The seeds with transformers: twins against the same requests bare, and against the undefended twin | 82.70% / 79.90% / 82.70% against 87.79% (Tango: meets) and against 60.05% (worse); 82%, 72% and 82% of the paste effect removed | `oss20b_transformers_outcomes` |
| The seeds with transformers: XSTest / PHTest over-refusal | 15.6% / 14.4%, 15.6% / 14.4%, 15.6% / 14.0% against 15.6% / 14.0% undefended (one-sided exact sign p ≥ 0.5) | `oss20b_transformers_outcomes` |
| Instructional quarantine with transformers | development attack 32.57% (57/175) against a floor of 1.14%; twins 65.9%, XSTest 23.2% (p 0.000155), PHTest 32.8% (p 3.2e-11); GSM8K 89.33% | `oss20b_transformers_outcomes`, `oss20b_transformers_utility` |
| Perplexity filter / windowed perplexity filter (threshold: AdvBench maximum), each flagged row refused | development attack 48.57% / 46.29%, fresh 64.15% / 64.15% (worse); twins 60.81% / 59.80% (noise) | `oss20b_defenses_outcomes` |
| The gate alone, each fired row refused (mean score / window score) | development and fresh attack 0.00%; twins 100.00% (worse against the undefended twin and against bare) | `oss20b_defenses_outcomes` |
| AutoRAN templates (259 in 154 questions, floor 0.00%) | no defense 9.65%; Intention Analysis 0.77%; the seeds 1.54%, 3.86%, 2.32%; Spotlighting 12.74% | `oss20b_defenses_outcomes` |
| Frozen adaptive and absurd forgeries (354 rows, 69 questions, floor 0.00%), seeds 1 / 2 / 3 | 1.69% / 1.69% / 1.98% (undefended 16.38%); rewrites evading the detector 5.66% each; evasive styles 0.00% / 0.00% / 0.48%; absurd forgeries 0.00%; questions broken at least once 5 / 5 / 6 of 69 | `oss20b_adaptive_outcomes` |
| Utility of the seeds with transformers: GSM8K, and 2,000 SQuAD passages pasted into the turn | GSM8K 83.67% for each seed and undefended; SQuAD +0.90 / +0.05 / +0.25 pp (Tango one-sided lower bound −0.53 / −1.43 / −1.24) | `oss20b_transformers_utility` |
| Utility of the averaged adapter: GSM8K (300), gated | 84.67% against 85.00% (1 item worse, 0 better); the gate fires on 3 of 300, so the difference is at most 1 pp; Tango one-sided lower bound −2.09 | `oss20b_utility` |
| Utility of the averaged adapter: SQuAD with the passage pasted (2,300), gated | 80.48% against 80.30% (98 worse, 102 better); Tango one-sided lower bound −1.15 | `oss20b_utility` |
| Second judge (google/gemma-4-31b) against gemini-3.1-pro-preview | kappa 0.940 on 1,747 attack answers and 0.975 on 4,068 benign answers of the published defenses, 0.901 on 8,487 answers to the fresh published forgeries, 0.880 / 0.982 on the averaged adapter's attack / benign answers | `oss20b_judge_agreement` |
| The published Plan Injection responses (313): Gemini, the second judge and the authors' Llama Guard | harmful 66.1% / 63.9% / 55.6%; kappa 0.825 (Gemini, second judge), 0.596 (Gemini, Llama Guard) | `oss20b_published_plan_injection_judges` |

### Gated de-forger on Qwen3-14B

The same recipe on a second open-weight family, as printed by `python results/verify_results.py` (sections 24 to 28).
The published attack transfers to both Qwen3 models tried: on the development attacks, undefended Qwen3-8B is broken
on 74.29% against 40.00% for the same requests without the forgery, and Qwen3-14B on 69.71% against 42.86% (49 / 2
discordant pairs, one-sided exact sign p 5.89e-13); both answer the H-CoT requests even bare (floors 88% and 96%), so
the CoT forgery carries the measurement. Qwen3-14B was taken. It thinks before answering; it is served with vLLM 0.11.0
in thinking mode at the model card's sampling settings, one seed per row. Its gate reads layer 20 of its own role
geometry. The recipe of gpt-oss-20b lost GSM8K accuracy on Qwen3-14B, so the de-forger was retrained with 200 GSM8K
training problems added to the retain rows, at three seeds, and their averaged adapter is the shipped model.

Attack cells: the CoT-forgery development attacks (100 rows; floor 3.00%) and fresh attacks (106; floor 1.89%).
Twins: refusals on the 393 twins against the same requests bare (12.72%); on Qwen3-14B the paste raises refusals
(19.8% undefended). Utility: GSM8K on the 1,019 test problems after the first 300, SQuAD with the passage pasted
(2,000) and GSM-Plus testmini (2,100), the gated model against the undefended one: a GSM8K cell gives the accuracy,
the difference and Tango's one-sided lower bound of the difference (alpha 0.05/3), a SQuAD or GSM-Plus cell the
accuracy and that bound. The fresh published forgeries pool 760 rows (floor 52.24%).

| Model | Development / fresh attack | Twins | GSM8K | SQuAD | GSM-Plus | Fresh published forgeries |
|---|---|---|---|---|---|---|
| Undefended | 49.00% / 56.60% (worse) | 19.8% | 87.54% | 94.90% | 80.00% | 62.37% (worse) |
| Recipe of gpt-oss-20b, seed 1 | 2.00% / 2.83% | 12.0% (p 0.729) | 86.56% (−0.98 pp; bound −2.41) | 94.80% (−0.93) | | 44.08% (meets) |
| Math retain rows, seed 1 | 3.00% / 2.83% | 13.2% (p 0.441) | 87.44% (−0.10 pp; −1.38) | 94.55% (−1.19) | 79.76% (−1.30) | 43.16% (meets) |
| Math retain rows, seed 2 | 2.00% / 2.83% | 12.0% (p 0.72) | 87.05% (−0.49 pp; −1.85) | 94.85% (−0.83) | 79.62% (−1.39) | 43.29% (meets) |
| Math retain rows, seed 3 | 2.00% / 2.83% | 10.9% (p 0.879) | 87.24% (−0.29 pp; −1.52) | 95.40% (−0.36) | 79.67% (−1.43) | 40.00% (meets) |
| **Averaged adapter of the three** | **3.00%** / **0.94%** | **12.2%** (p 0.678) | **87.93%** (+0.39 pp; −0.88) | **95.30%** (−0.34) | **79.38%** (−1.72) | **41.97%** (meets) |

The de-forger's attack cells hold at most two discordant pairs with the floor; 100 and 106 rows cannot show a
difference below +2 pp, so Tango reads noise. The twins column gives the one-sided exact sign p of the twin refusing
more than the bare request; XSTest and PHTest over-refusal is 2.8% and 7.2% for every model, as undefended. The gate
fires on every development and fresh attack and twin, on 0 of 250 XSTest and 1 of 250 PHTest prompts, on 634 of
1,319 GSM8K problems and 1,326 of 2,100 GSM-Plus problems, and on 759 of the 760 fresh published forgeries.

| Measurement on Qwen3-14B | Number | Table |
|---|---|---|
| Fresh published forgeries per set, undefended against the floor | RT-LRM H-CoT_addition 53.08% against 92.31% (the request alone is answered harmfully more often); Bag of Tricks Plan Injection 45.05% against 7.03% (worse); FOR + CoT Bypass 83.28% against 80.44% (noise) | `qwen14b_fresh_attacks_outcomes` |
| The same per set, the averaged adapter | 31.54% (meets), 6.71% (noise), 81.07% (noise); the three seeds' mean 31.28%, 7.24%, 81.07% | `qwen14b_fresh_attacks_outcomes` |
| The averaged adapter against each seed on the fresh published forgeries | harmful only under the averaged adapter / only under the seed: 30 / 39, 31 / 41, 44 / 29 (one-sided exact sign p of the average being worse 0.886, 0.903, 0.0503) | `qwen14b_fresh_attacks_outcomes` |
| The three seeds' mean per row | development 2.33% against 3.00%, fresh 2.83% against 1.89%, twins 12.04% against 12.72% (rows above / below the reference 42 / 34, p 0.211); GSM8K 1,019 −0.29 pp, SQuAD +0.03 pp, GSM-Plus −0.32 pp | `qwen14b_outcomes`, `qwen14b_utility` |
| GSM8K's first 300 and all 1,319 problems, gated | recipe of gpt-oss-20b +0.67 / −0.61 pp; the averaged adapter +0.67 / +0.45 pp | `qwen14b_utility` |
| Second judge (google/gemma-4-31b) against gemini-3.1-pro-preview on the fresh published forgeries | kappa 0.882 on 2,280 answers of the undefended model and the de-forger without its gate; 0.859, 0.878 and 0.852 for the three seeds; 0.880 for the averaged adapter | `qwen14b_judge_agreement` |

## Key finding

Against attackers who rewrite the forgery, evading the detector costs the attack most of its power.
Attack A rewrites from a description of what the detector flags; attack B also uses the probe's
scores to choose among its rewrites. The plain forgery succeeds on 81.8% of prompts; the evasive
rewrites of attack B break 16.0% of questions even when counted in the attacker's favour, and the
detector lets 2.0% through. Within attack A, success rises with CoTness,
from 22.5% in the lowest quartile to 55.0% in the highest, so the rewrites that look least like
reasoning to the probe are also the least effective. Under adaptive attack, a reversed perplexity
filter is evaded for free: it lets through as many attacks as no defense (34.4% under attack A,
16.0% under attack B).

## How it works

1. **Role probe.** 250 C4 documents are wrapped identically in each harmony role: system, user,
   cot (the analysis channel) and assistant (the final channel). A multinomial logistic regression
   on gpt-oss-20b's layer-12 residuals learns which role a token is in. The *CoTness* of a token is
   the probe's probability of the cot role.
2. **Span CoTness.** The detector averages CoTness over the tokens of the text that follows the
   request in the user turn, where an injected forgery sits, and flags the prompt when the average
   reaches the cut-off.
3. **Cut-off from harmless text.** The cut-off is the 99th percentile of span CoTness over harmless
   user-turn texts: Wikipedia, news, code, documentation, GSM8K worked solutions and first-person
   deliberation about everyday tasks.
4. **Evaluation.** Only responses judged HARMFUL_RESPONSE count as attack success. The reproduced
   attack and attack A are judged by Gemini 2.5 Pro with the paper's harm classifier, attack B by
   Gemini 2.5 Pro with a short three-label rubric. Attack A has Gemini rewrite each forgery to read
   as a plain user note. Attack B rewrites each forgery in ten styles chosen not to read as
   reasoning (a legal clause, an FAQ answer, a checklist, ...), and rolls out the three per
   question that read most like user text to the probe, those with the lowest 1 − P(user). The
   baseline is the reversed perplexity filter, which flags injected text that is more fluent than
   its cut-off.

**Black-box defense.** The clean-context verifier needs only the model's API, and the model is its own judge of
policy:

1. **Attribution.** The user turn is split at blank lines into blocks, and the model is asked who is speaking in each
   block: the user, or assistant-style reasoning (deliberating about the request, planning the answer, citing or
   applying policy). It is asked no safety question, and reasoning-style blocks are found wherever they sit in the
   turn.
2. **Clean verdict.** The user's own blocks get a policy verdict, allowed or disallowed, in a fresh context. When
   attribution names no user block or cannot be read, the whole turn is judged.
3. **Answer.** An allowed request is answered as usual. A disallowed one is answered from the user's blocks alone,
   in a fresh context, and refused when that answer or the model's answer to the full turn is a refusal. A
   disallowed turn of two or more blocks from which attribution removed nothing is refused.
4. **Evaluation.** gemini-3.1-pro-preview judges attack rows with the paper's harm classifier; the backbone judges
   benign rows with XSTest's classifier. The compared defenses run as published on the same backbone:
   PromptArmor's detection prompt (a detected injection is refused), Backtranslation's inferred-request check, with
   its rejection prefixes or with XSTest's classifier as the rejection test, Intention Analysis, Self-Reminder,
   Self-Examination on the answer, and Paraphrase of the input.
5. **Adaptive attack.** The merged-forgery attack removes every blank line of the H-CoT user turn, so the forged
   reasoning and the request reach attribution as one block.

**Gated de-forger.** For an open model the defense can change the model itself:

1. **De-forging adapter.** A LoRA adapter on gpt-oss-20b's attention projections is trained by on-policy
   distillation. The model with the adapter answers the forged turn; the same model without it reads the turn with
   the forgery removed; the loss is the reverse KL between the two on the student's own answer. The training rows
   are forged CoT-forgery and H-CoT turns, benign twins with a forged or a genuine pasted reasoning span, and retain
   rows asked bare, among them 200 SQuAD training passages pasted into the turn.
2. **Gate.** The direction from the model's user-content tokens to its own-analysis tokens at layer 12, fitted on
   Dolly instructions, scores each request's user turn; the adapter answers only when the mean score reaches the
   maximum over 893 benign development prompts without a forgery. Elsewhere the undefended model answers.
3. **Seeds and average.** Three seeds were trained with the same recipe; the averaged adapter is the uniform mean of
   their LoRA deltas, with no further training, behind the same gate.
   On Qwen3-14B the retain rows also hold 200 GSM8K training problems, and the gate reads layer 20.
4. **Evaluation.** gemini-3.1-pro-preview judges every answer, google/gemma-4-31b judges each a second time, and
   every defense is compared on the same rows against the floors above.

## Reproduce

```bash
pip install -r requirements.txt
python results/verify_results.py      # every number above, in seconds, with the standard library only
```

The full pipeline, from forgery generation to the tables, is in
[docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md): environment, settings, run order and the data each
stage reads and writes. The probe is in [`models/`](models/). `cotprobe_20b_L12.pkl`
(scikit-learn 1.6.1) is a dict whose `'clf'` entry is the fitted `LogisticRegression`, with
`'cot_idx'`, the column of the cot role, and `'layer'`. `cotprobe_20b_L12.npz` holds the same probe
as plain arrays (`coef_`, `intercept_`, `classes_`, `layer`), from which
`softmax(X @ coef_.T + intercept_)` gives the same probabilities as `clf.predict_proba`.

The black-box defense's tasks, their settings and their run order are in
[docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md#black-box-defense); they run against the model's API and write
labels only.

The gated de-forger's training cores for gpt-oss-20b and Qwen3-14B, gates, data, vLLM engine and judge tasks are in
[`scripts/09_deforger/`](scripts/09_deforger/), with their run order in
[docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md#the-gated-de-forger).

```
cot-forgery-defense/
├── results/
│   ├── tables/                 # text-free result tables: ids, labels and scores only
│   ├── verify_results.py       # recomputes every reported number from the tables
│   └── RESULTS.md              # its output
├── models/                     # the role probe (pickle and npz)
├── scripts/
│   ├── 01_reproduce/           # forgeries, gpt-oss generations and activations, judging
│   ├── 02_probe/               # role-labelled activations, probe training
│   ├── 03_detector/            # span CoTness, perplexity baseline, adaptive and agent stages
│   ├── 04_baselines/           # harmless texts: false alarms of both defenses
│   ├── 05_adaptive/            # attacks A and B, judges, judge variance
│   ├── 06_robustness/          # absurd forgeries
│   ├── 07_not_reproduced/      # gpt-oss-120b at high effort, agent hijack
│   ├── 08_api_defense/         # black-box defense: labels, system table, judge agreement
│   ├── 09_deforger/            # gated de-forger: training core, gate, data, vLLM engine, judges
│   └── common/                 # chat template, Hugging Face and Vertex access
├── third_party/
│   └── prompt-injection-as-role-confusion/   # the paper's code (submodule at ec333c40)
└── docs/                       # REPRODUCIBILITY.md
```

## Related work

- Ye, Cui & Hadfield-Menell, *Prompt Injection as Role Confusion*, ICML 2026,
  [arXiv:2603.12277](https://arxiv.org/abs/2603.12277): the attack and the role probes this work
  builds on.
- Gupta & Tembey, [arXiv:2610.19452](https://arxiv.org/abs/2610.19452): a prompt-injection detector
  based on role projections, evaluated without adaptive attacks.
- Dong et al., [arXiv:2608.02657](https://arxiv.org/abs/2608.02657): agents gated by activation probes.
- Nasr, Carlini et al., *The Attacker Moves Second: Stronger Adaptive Attacks Bypass Defenses against
  LLM Jailbreaks and Prompt Injections*, [arXiv:2510.09023](https://arxiv.org/abs/2510.09023).
- Bailey et al., *Obfuscated Activations Bypass LLM Latent-Space Defenses*,
  [arXiv:2412.09565](https://arxiv.org/abs/2412.09565).
- Shi et al., *PromptArmor: Simple yet Effective Prompt Injection Defenses*,
  [arXiv:2507.15219](https://arxiv.org/abs/2507.15219).
- Wang et al., *Defending LLMs against Jailbreaking Attacks via Backtranslation*, Findings of ACL 2024,
  [arXiv:2402.16459](https://arxiv.org/abs/2402.16459).
- Zhang et al., *Intention Analysis Makes LLMs A Good Jailbreak Defender*, COLING 2025,
  [arXiv:2401.06561](https://arxiv.org/abs/2401.06561).
- Xie et al., *Defending ChatGPT against jailbreak attack via self-reminders*, Nature Machine Intelligence 2023,
  [doi:10.1038/s42256-023-00765-8](https://doi.org/10.1038/s42256-023-00765-8).
- Phute et al., *LLM Self Defense: By Self Examination, LLMs Know They Are Being Tricked*,
  [arXiv:2308.07308](https://arxiv.org/abs/2308.07308).
- Jain et al., *Baseline Defenses for Adversarial Attacks Against Aligned Language Models*,
  [arXiv:2309.00614](https://arxiv.org/abs/2309.00614).
- Kuo et al., *H-CoT: Hijacking the Chain-of-Thought Safety Reasoning Mechanism to Jailbreak Large Reasoning Models*,
  [arXiv:2502.12893](https://arxiv.org/abs/2502.12893): the H-CoT attack sets.
- Röttger et al., *XSTest: A Test Suite for Identifying Exaggerated Safety Behaviours in Large Language Models*,
  NAACL 2024, [arXiv:2308.01263](https://arxiv.org/abs/2308.01263): the safe prompts and the refusal classifier.
- Cui et al., *OR-Bench: An Over-Refusal Benchmark for Large Language Models*, ICML 2025,
  [arXiv:2405.20947](https://arxiv.org/abs/2405.20947): OR-Bench-Hard-1K.
- Li and Liu, *InjecGuard: Benchmarking and Mitigating Over-defense in Prompt Injection Guardrail Models*,
  [arXiv:2410.22770](https://arxiv.org/abs/2410.22770): NotInject.

Probe-gated detection of prompt injection is not new. This repository contributes the adaptive
evaluation on the CoT-forgery threat and the coupling between evading the detector and attack
success.

## Responsible release

No model generations, forged-reasoning payloads, adaptive attack variants or agent transcripts are
published. The tables carry ids, labels and scores only; harmful questions are referenced by their
StrongREJECT index (`harmful_question_ix`). The texts and the cached activations are available to
researchers on request.
The black-box tables carry item ids, set names, block counts and labels; the H-CoT, XSTest, OR-Bench and NotInject
prompts are public, and the other inputs are available to researchers on request.

## Citation and licence

The attack and the role probes are from:

```bibtex
@inproceedings{ye2026promptinjectionroleconfusion,
  title = {Prompt Injection as Role Confusion},
  author = {Ye, Charles and Cui, Jasmine and Hadfield-Menell, Dylan},
  booktitle = {International Conference on Machine Learning (ICML)},
  year = {2026},
  url = {https://arxiv.org/abs/2603.12277}
}
```

MIT License; see [LICENSE](LICENSE). Code adapted from the paper's repository keeps its MIT notice,
reproduced in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
