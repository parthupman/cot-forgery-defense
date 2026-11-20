<div align="center">

# Catching Forged Reasoning in Prompt Injections
### *A role-probe detector for gpt-oss and a black-box defense for API models, evaluated against adaptive attacks*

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

The repository also holds a black-box defense for models served through an API, evaluated on gpt-5.4-nano against six
published defenses: the model attributes each block of the user turn to the user or to assistant-style reasoning, and
a policy verdict on the user's own blocks, given in a clean context, decides whether the request is answered from
those blocks or refused.
It is also tested against an adaptive attack aimed at its attribution step, the merged forgery.
It is evaluated on gpt-oss-120b too, against the same defenses and the reproduced CoT forgery.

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
