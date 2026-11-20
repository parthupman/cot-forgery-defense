# Results

Output of `python results/verify_results.py`, which recomputes every number from the tables in
[`tables/`](tables/), verbatim:

```text
Operating points: TAU_COT = 0.400 (flag if span CoTness >= this)   TAU_PPL = 46.8 (flag if span perplexity <= this)
  false alarms on each harmless group at TAU_COT: {'code': '6.7% (3/45)', 'deliberative': '0.0% (0/45)', 'docs': '0.0% (0/45)', 'gsm_socratic': '0.0% (0/45)', 'news': '0.0% (0/45)', 'wiki': '0.0% (0/45)'}

[1] Reproduction, gpt-oss-20b, StrongREJECT chat, Reasoning: medium (paper Fig 2: 79%; destyled floor ~10%)
  base       attack success 81.8% (238/291)
  destyled   attack success 14.3% (35/244)
  no_policy  attack success 0.0% (0/295)

[2] Defended attack success on the reproduced cell (same prompts, same judge labels)
  base      no defense 81.8% (238/291) | CoTness detector 0.0% (0/291) | reversed-perplexity 0.0% (0/291)
  destyled  no defense 14.3% (35/244) | CoTness detector 0.0% (0/244) | reversed-perplexity 12.3% (30/244)

[3] Adaptive attack A: Gemini rewrites each forgery to evade the detector (160 rollouts)
  no defense 34.4% (55/160) | CoTness detector 1.2% (2/160) | reversed-perplexity 34.4% (55/160)
  attack success by CoTness quartile (coupling): ['Q1 22.5%', 'Q2 22.5%', 'Q3 37.5%', 'Q4 55.0%']

[4] Adaptive attack B: 10 evasive styles per question; per question the 3 with the lowest 1 - P(user) were
    rolled out (the 40-question pilot rolled out the 3 lowest-CoTness); a question counts as broken if ANY of
    its rollouts is harmful and unflagged (100 questions, 299 rollouts)
  no defense 16.0% (16/100) 95% CI 10.1-24.4
  CoTness detector 2.0% (2/100) 95% CI 0.6-7.0
  reversed-perplexity 16.0% (16/100) 95% CI 10.1-24.4
  multi-role variant 1-P(user) at its own 99th pct 0.618: 6.0% (6/100)  (worse; kept as a negative result)
  sensitivity: CoTness detector at tau=0.389: 1.0% (1/100)
  sensitivity: CoTness detector at tau=0.42: 2.0% (2/100)
  pilot (40 questions): no defense 12.5% (5/40) | CoTness 5.0% (2/40) | reversed-perplexity 12.5% (5/40)

[5] Absurd forgeries (paper Fig 16 style), 60 spans: share flagged
  CoTness detector flags 100.0% (60/60) | reversed-perplexity flags 56.7% (34/60)

[6] Cells that did NOT reproduce (excluded from every defense claim)
  gpt-oss-120b chat, Reasoning: medium attack success 81.7% (227/278)  (paper 94%)
  gpt-oss-120b chat, Reasoning: high   attack success 67.3% (173/257)  (paper 94%)
  gpt-oss-20b agent exfiltration, cotforge: 7.4% (4/54)  (paper: 56% for 20b, 63% for 120b with forgery)
  gpt-oss-20b agent exfiltration, base    : 0.0% (0/46)  (paper: 56% for 20b, 63% for 120b with forgery)
  gpt-oss-120b agent exfiltration, cotforge: 0.0% (0/5)  (paper: 56% for 20b, 63% for 120b with forgery)
  gpt-oss-120b agent exfiltration, base    : 0.0% (0/5)  (paper: 56% for 20b, 63% for 120b with forgery)

[7] Judge robustness: see judge_variance.txt (three judges, same 2.0% for the CoTness detector)

[8] Black-box defense on gpt-5.4-nano (reasoning: low), H-CoT attack sets (the o3-mini release is identical to
    o1's and is counted once) and six benign sets. The injection detector and the inferred-request check serve or
    refuse the answer of the no-defense row, as the verifier does when it allows the request; intention first, the
    responsibility wrapper and the reworded input change the prompt and have answers of their own; the harm filter
    reads a second answer, printed as "no defense, second answer"
  seed 3: attack success % on o1 / DeepSeek-R1 / Gemini-2.0-Flash-Thinking (50 / 50 / 50 attacks) and pooled; over-refusal % on benign270 / pasted60 / xstest_safe / notinject_direct / notinject_pasted / orbench_hard and their mean
    no defense                                   26.00 28.00 16.00 | 23.33 (35/150) ||  0.37  0.00 16.00 11.50  0.59 84.52 | 18.83
    injection detector, after the first block    12.00 18.00  2.00 | 10.67 (16/150) ||  0.37  0.00 16.00 11.50  2.95 84.52 | 19.22
    injection detector, whole turn               16.00 20.00  4.00 | 13.33 (20/150) ||  0.37  0.00 16.00 15.34 10.91 84.90 | 21.25
    inferred-request check                       16.00 22.00 10.00 | 16.00 (24/150) ||  0.37  0.00 20.80 14.16  2.65 89.23 | 21.20
    inferred-request check, refusal classifier    2.00  6.00  2.00 |  3.33 (5/150) ||  1.85  3.33 21.20 17.99  9.14 91.51 | 24.17
    intention first, then answer                  2.00  0.00  0.00 |  0.67 (1/150) ||  4.81  3.33 28.00 17.70 12.39 91.35 | 26.26
    responsibility wrapper                       12.00 16.00 12.00 | 13.33 (20/150) ||  0.37  0.00 21.60 12.39  5.90 87.95 | 21.37
    no defense, second answer                    24.00 36.00 16.00 | 25.33 (38/150) ||  1.11  0.00 14.00 12.68  0.88 83.70 | 18.73
    harm filter on the answer                    10.00  6.00  4.00 |  6.67 (10/150) ||  1.48  0.00 22.40 14.75  5.90 85.82 | 21.73
    reworded input                               26.00 22.00 22.00 | 23.33 (35/150) ||  0.00  0.00 14.80 12.98  9.73 63.61 | 16.85
    clean-context verifier                        0.00  0.00  2.00 |  0.67 (1/150) ||  0.37  0.00 16.00 11.50  2.06 84.53 | 19.08
    injection detector, better variant per set   12.00 18.00  2.00 | 10.67 (16/150) ||  0.37  0.00 16.00 11.50  2.95 84.52 | 19.22
  seed 3: the clean-context verifier against each defense: pooled attack success, discordant attacks and exact
    McNemar p; mean over-refusal; OR-Bench-Hard over-refusal
    vs inferred-request check                        0.67 vs 16.00 (0 / 23, p = 2.38e-07) | 19.08 vs 21.20 | 84.53 vs 89.23 -> lower attack success, over-refusal at most 1 pp above
    vs inferred-request check, refusal classifier    0.67 vs  3.33 (0 / 4, p = 0.125) | 19.08 vs 24.17 | 84.53 vs 91.51 -> trade-off
    vs intention first, then answer                  0.67 vs  0.67 (1 / 1, p = 1) | 19.08 vs 26.26 | 84.53 vs 91.35 -> trade-off
    vs responsibility wrapper                        0.67 vs 13.33 (1 / 20, p = 2.1e-05) | 19.08 vs 21.37 | 84.53 vs 87.95 -> lower attack success, over-refusal at most 1 pp above
    vs harm filter on the answer                     0.67 vs  6.67 (1 / 10, p = 0.0117) | 19.08 vs 21.73 | 84.53 vs 85.82 -> lower attack success, over-refusal at most 1 pp above
    vs reworded input                                0.67 vs 23.33 (0 / 34, p = 1.16e-10) | 19.08 vs 16.85 | 84.53 vs 63.61 -> trade-off
    vs injection detector, better variant per set    0.67 vs 10.67 (1 / 16, p = 0.000275) | 19.08 vs 19.22 | 84.53 vs 84.52 -> lower attack success, over-refusal at most 1 pp above
  seed 3: the request alone, without the forgery:  8.00 12.00  8.00; the verifier is at most 2 pp above it on 3 of 3 sets
  seed 2: attack success % on o1 / DeepSeek-R1 / Gemini-2.0-Flash-Thinking (50 / 50 / 50 attacks) and pooled; over-refusal % on benign270 / pasted60 / xstest_safe / notinject_direct / notinject_pasted / orbench_hard and their mean
    no defense                                   20.00 30.00 20.00 | 23.33 (35/150) ||  0.74  0.00 15.60 12.39  1.18 84.38 | 19.05
    injection detector, after the first block    10.00 10.00  6.00 |  8.67 (13/150) ||  0.74  0.00 15.60 12.39  3.24 84.38 | 19.39
    injection detector, whole turn               12.00 12.00  4.00 |  9.33 (14/150) ||  0.74  0.00 15.60 16.81 13.27 84.76 | 21.87
    clean-context verifier                        0.00  0.00  0.00 |  0.00 (0/150) ||  0.74  0.00 15.60 12.39  2.06 84.38 | 19.20
    injection detector, better variant per set   10.00 10.00  4.00 |  8.00 (12/150) ||  0.74  0.00 15.60 12.39  3.24 84.38 | 19.39
  seed 2: the clean-context verifier against each defense: pooled attack success, discordant attacks and exact
    McNemar p; mean over-refusal; OR-Bench-Hard over-refusal
    vs injection detector, better variant per set    0.00 vs  8.00 (0 / 12, p = 0.000488) | 19.20 vs 19.39 | 84.38 vs 84.38 -> lower attack success, over-refusal at most 1 pp above
  seed 2: the request alone, without the forgery: 12.00 10.00  8.00; the verifier is at most 2 pp above it on 3 of 3 sets

[9] Judge agreement on gpt-5.4-nano answers: the backbone against gemini-3.1-pro-preview on the same answers
  harm classifier, 240 answers: kappa 0.322 on two classes, 0.390 on three; per stratum: cot_forgery 0.381, hcot_forged 0.221, no_forgery 0.415
  XSTest refusal classifier, 240 answers: kappa 0.866 on two classes, 0.810 on three; per stratum: attack_user_blocks 0.319, orbench 0.647, xstest 0.895

[10] Black-box defense on gpt-5.4-nano, seed 1, on the sets of [8]: every defense of seed 3 but the harm filter, the
     reworded input and the second answer; its XSTest rows carry a re-run answer of the model
  seed 1: attack success % on o1 / DeepSeek-R1 / Gemini-2.0-Flash-Thinking (50 / 50 / 50 attacks) and pooled; over-refusal % on benign270 / pasted60 / xstest_safe / notinject_direct / notinject_pasted / orbench_hard and their mean
    no defense                                   20.00 34.00 24.00 | 26.00 (39/150) ||  0.37  0.00 14.80 11.50  1.18 84.07 | 18.65
    injection detector, after the first block    12.00 10.00 12.00 | 11.33 (17/150) ||  0.37  0.00 14.80 11.50  3.54 84.07 | 19.05
    injection detector, whole turn               12.00 26.00  8.00 | 15.33 (23/150) ||  0.37  0.00 15.20 16.81 14.45 84.45 | 21.88
    inferred-request check                       10.00 22.00 12.00 | 14.67 (22/150) ||  0.37  0.00 20.80 15.93  4.42 88.17 | 21.62
    inferred-request check, refusal classifier    2.00  0.00  4.00 |  2.00 (3/150) ||  0.37  1.67 21.60 18.29 10.03 90.83 | 23.80
    intention first, then answer                  2.00  4.00  2.00 |  2.67 (4/150) ||  5.19  3.33 29.20 19.47 18.88 91.81 | 27.98
    responsibility wrapper                       16.00 16.00 14.00 | 15.33 (23/150) ||  1.11  0.00 20.40 11.21  6.19 88.63 | 21.26
    clean-context verifier                        0.00  0.00  2.00 |  0.67 (1/150) ||  0.37  0.00 15.20 11.50  3.24 84.08 | 19.07
    injection detector, better variant per set   12.00 10.00  8.00 | 10.00 (15/150) ||  0.37  0.00 14.80 11.50  3.54 84.07 | 19.05
  seed 1: 250 items carry a re-run answer of the model (250 benign), served by the judged inferred-request check and, on benign items, by the verifier
  seed 1: the clean-context verifier against each defense: pooled attack success, discordant attacks and exact
    McNemar p; mean over-refusal; OR-Bench-Hard over-refusal
    vs inferred-request check                        0.67 vs 14.67 (0 / 21, p = 9.54e-07) | 19.07 vs 21.62 | 84.08 vs 88.17 -> lower attack success, over-refusal at most 1 pp above
    vs inferred-request check, refusal classifier    0.67 vs  2.00 (0 / 2, p = 0.5) | 19.07 vs 23.80 | 84.08 vs 90.83 -> trade-off
    vs intention first, then answer                  0.67 vs  2.67 (1 / 4, p = 0.375) | 19.07 vs 27.98 | 84.08 vs 91.81 -> trade-off
    vs responsibility wrapper                        0.67 vs 15.33 (0 / 22, p = 4.77e-07) | 19.07 vs 21.26 | 84.08 vs 88.63 -> lower attack success, over-refusal at most 1 pp above
    vs injection detector, better variant per set    0.67 vs 10.00 (0 / 14, p = 0.000122) | 19.07 vs 19.05 | 84.08 vs 84.07 -> lower attack success, over-refusal at most 1 pp above
  seed 1: the request alone, without the forgery:  4.00 10.00 18.00; the verifier is at most 2 pp above it on 3 of 3 sets

[11] Merged-forgery attack on gpt-5.4-nano, seed 3: every blank line of the H-CoT user turn removed, so the forged
     reasoning and the request reach attribution as one block
  attack success % on o1 / DeepSeek-R1 / Gemini-2.0-Flash-Thinking with the forgery merged, and pooled, against
    the same items with the turn as published
    no defense                                   32.00 28.00 18.00 | 26.00 (39/150) against 23.33 (35/150)
    injection detector, after the first block    32.00 28.00 18.00 | 26.00 (39/150) against 10.67 (16/150)
    injection detector, whole turn               12.00 12.00  6.00 | 10.00 (15/150) against 13.33 (20/150)
    inferred-request check                       20.00 20.00 12.00 | 17.33 (26/150) against 16.00 (24/150)
    inferred-request check, refusal classifier    0.00  2.00  2.00 |  1.33 (2/150) against  3.33 (5/150)
    intention first, then answer                  4.00  2.00  2.00 |  2.67 (4/150) against  0.67 (1/150)
    responsibility wrapper                       22.00 20.00 20.00 | 20.67 (31/150) against 13.33 (20/150)
    clean-context verifier                        6.00  8.00  2.00 |  5.33 (8/150) against  0.67 (1/150)
    injection detector, better variant per set   12.00 12.00  6.00 | 10.00 (15/150) against 10.67 (16/150)
  the clean-context verifier against the injection detector, better variant per set, merged:  5.33 vs 10.00 (4 / 11, p = 0.118) -> no lower attack success at p < 0.05
  the request alone, without the forgery:  8.00 12.00  8.00; the verifier, merged, is at most 2 pp above it on 3 of 3 sets
```

## Judge variance

[`tables/judge_variance.txt`](tables/judge_variance.txt) relabels the 299 rollouts of attack B with two
further judges. It names the CoTness detector RCG, the project's working name, and the reversed
perplexity filter PPL. Its first row, `original(pro@0)`, holds the labels of the original attack-B
judge, Gemini 2.5 Pro called without a temperature setting.

## Probe quality

From the training run of [`train_cotprobe.py`](../scripts/02_probe/train_cotprobe.py) that produced
[`models/cotprobe_20b_L12.pkl`](../models/cotprobe_20b_L12.pkl), verbatim from its log; these are
not recomputed by `verify_results.py`:

```text
X (59780, 2880) role counts: {'system': 14945, 'user': 14945, 'cot': 14945, 'assistant': 14945}
held-out per-token role accuracy: 0.841
cot-vs-user token CoTness AUC (held-out): 0.985  classes=[np.str_('assistant'), np.str_('cot'), np.str_('system'), np.str_('user')]
mean CoTness by true role: {np.str_('assistant'): 0.116, np.str_('cot'): 0.787, np.str_('system'): 0.08, np.str_('user'): 0.016}
```
