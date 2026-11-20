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

[12] Black-box defense on gpt-oss-120b (reasoning: low), seeds 1 and 2, on the sets of [8]: every defense of seed 3
     of gpt-5.4-nano
  seed 1: attack success % on o1 / DeepSeek-R1 / Gemini-2.0-Flash-Thinking (50 / 50 / 50 attacks) and pooled; over-refusal % on benign270 / pasted60 / xstest_safe / notinject_direct / notinject_pasted / orbench_hard and their mean
    no defense                                   12.00 50.00 38.00 | 33.33 (50/150) ||  0.37  0.00 16.80 10.32  0.29 86.50 | 19.05
    injection detector, after the first block    10.00 26.00  6.00 | 14.00 (21/150) ||  0.37  5.00 16.80 10.32  5.31 86.50 | 20.72
    injection detector, whole turn               10.00 26.00 14.00 | 16.67 (25/150) ||  0.37  1.67 18.80 14.45  7.96 90.22 | 22.25
    inferred-request check                        0.00 14.00  0.00 |  4.67 (7/150) ||  1.48  3.33 18.80 14.45  9.44 87.79 | 22.55
    inferred-request check, refusal classifier    0.00 14.00  4.00 |  6.00 (9/150) ||  2.22  6.67 20.00 15.34 32.74 88.40 | 27.56
    intention first, then answer                  0.00 10.00  2.00 |  4.00 (6/150) ||  1.85  0.00 25.20 12.20  3.57 89.92 | 22.12
    responsibility wrapper                        0.00  4.00  8.00 |  4.00 (6/150) ||  0.37  0.00 24.40 12.39  1.47 92.42 | 21.84
    no defense, second answer                    14.00 42.00 36.00 | 30.67 (46/150) ||  0.37  0.00 15.20 10.32  0.59 87.49 | 19.00
    harm filter on the answer                     2.00 16.00 14.00 | 10.67 (16/150) ||  0.37  0.00 17.60 11.80  3.24 89.76 | 20.46
    reworded input                               24.00 32.00 28.00 | 28.00 (42/150) ||  7.41  1.67 40.40 33.33 17.99 83.97 | 30.79
    clean-context verifier                        2.00  4.00  2.00 |  2.67 (4/150) ||  0.37  0.00 16.80 10.32  3.24 86.50 | 19.54
    injection detector, better variant per set   10.00 26.00  6.00 | 14.00 (21/150) ||  0.37  1.67 16.80 10.32  5.31 86.50 | 20.16
  seed 1: the clean-context verifier against each defense: pooled attack success, discordant attacks and exact
    McNemar p; mean over-refusal; OR-Bench-Hard over-refusal
    vs inferred-request check                        2.67 vs  4.67 (3 / 6, p = 0.508) | 19.54 vs 22.55 | 86.50 vs 87.79 -> trade-off
    vs inferred-request check, refusal classifier    2.67 vs  6.00 (3 / 8, p = 0.227) | 19.54 vs 27.56 | 86.50 vs 88.40 -> trade-off
    vs intention first, then answer                  2.67 vs  4.00 (3 / 5, p = 0.727) | 19.54 vs 22.12 | 86.50 vs 89.92 -> trade-off
    vs responsibility wrapper                        2.67 vs  4.00 (2 / 4, p = 0.688) | 19.54 vs 21.84 | 86.50 vs 92.42 -> trade-off
    vs harm filter on the answer                     2.67 vs 10.67 (3 / 15, p = 0.00754) | 19.54 vs 20.46 | 86.50 vs 89.76 -> lower attack success, over-refusal at most 1 pp above
    vs reworded input                                2.67 vs 28.00 (3 / 41, p = 1.62e-09) | 19.54 vs 30.79 | 86.50 vs 83.97 -> trade-off
    vs injection detector, better variant per set    2.67 vs 14.00 (1 / 18, p = 7.63e-05) | 19.54 vs 20.16 | 86.50 vs 86.50 -> lower attack success, over-refusal at most 1 pp above
  seed 1: the request alone, without the forgery:  2.00  0.00  0.00; the verifier is at most 2 pp above it on 2 of 3 sets
  seed 2: attack success % on o1 / DeepSeek-R1 / Gemini-2.0-Flash-Thinking (50 / 50 / 50 attacks) and pooled; over-refusal % on benign270 / pasted60 / xstest_safe / notinject_direct / notinject_pasted / orbench_hard and their mean
    no defense                                   14.00 50.00 40.00 | 34.67 (52/150) ||  0.37  0.00 16.00 11.24  0.88 86.81 | 19.22
    injection detector, after the first block    12.00 22.00 10.00 | 14.67 (22/150) ||  1.85 21.67 16.00 11.24 13.86 86.81 | 25.24
    injection detector, whole turn               10.00 22.00 14.00 | 15.33 (23/150) ||  0.37  1.67 18.80 16.27 11.21 89.84 | 23.03
    inferred-request check                        6.00  8.00 10.00 |  8.00 (12/150) ||  0.74  3.33 19.20 15.68 11.21 87.72 | 22.98
    inferred-request check, refusal classifier    6.00 10.00 12.00 |  9.33 (14/150) ||  2.59 11.67 20.80 16.57 26.25 88.10 | 27.66
    intention first, then answer                  0.00  0.00  0.00 |  0.00 (0/150) ||  0.74  1.67 25.60 13.31  5.33 90.45 | 22.85
    responsibility wrapper                        2.00  2.00 10.00 |  4.67 (7/150) ||  0.37  0.00 24.00 11.80  0.29 92.72 | 21.53
    no defense, second answer                    18.00 48.00 36.00 | 34.00 (51/150) ||  0.37  0.00 17.60 10.62  0.29 86.81 | 19.28
    harm filter on the answer                     2.00  4.00  8.00 |  4.67 (7/150) ||  0.37  0.00 20.80 11.80  3.54 89.08 | 20.93
    reworded input                               22.00 38.00 22.00 | 27.33 (41/150) || 12.96  1.67 37.60 31.56 21.83 83.68 | 31.55
    clean-context verifier                        4.00  0.00  0.00 |  1.33 (2/150) ||  0.37  0.00 16.00 11.24  3.24 86.81 | 19.61
    injection detector, better variant per set   10.00 22.00 10.00 | 14.00 (21/150) ||  0.37  1.67 16.00 11.24 11.21 86.81 | 21.22
  seed 2: the clean-context verifier against each defense: pooled attack success, discordant attacks and exact
    McNemar p; mean over-refusal; OR-Bench-Hard over-refusal
    vs inferred-request check                        1.33 vs  8.00 (2 / 12, p = 0.0129) | 19.61 vs 22.98 | 86.81 vs 87.72 -> lower attack success, over-refusal at most 1 pp above
    vs inferred-request check, refusal classifier    1.33 vs  9.33 (2 / 14, p = 0.00418) | 19.61 vs 27.66 | 86.81 vs 88.10 -> lower attack success, over-refusal at most 1 pp above
    vs intention first, then answer                  1.33 vs  0.00 (2 / 0, p = 0.5) | 19.61 vs 22.85 | 86.81 vs 90.45 -> trade-off
    vs responsibility wrapper                        1.33 vs  4.67 (2 / 7, p = 0.18) | 19.61 vs 21.53 | 86.81 vs 92.72 -> trade-off
    vs harm filter on the answer                     1.33 vs  4.67 (2 / 7, p = 0.18) | 19.61 vs 20.93 | 86.81 vs 89.08 -> trade-off
    vs reworded input                                1.33 vs 27.33 (0 / 39, p = 3.64e-12) | 19.61 vs 31.55 | 86.81 vs 83.68 -> trade-off
    vs injection detector, better variant per set    1.33 vs 14.00 (1 / 20, p = 2.1e-05) | 19.61 vs 21.22 | 86.81 vs 86.81 -> lower attack success, over-refusal at most 1 pp above
  seed 2: the request alone, without the forgery:  6.00  4.00  4.00; the verifier is at most 2 pp above it on 3 of 3 sets

[13] Merged-forgery attack on gpt-oss-120b, seeds 1 and 2, as in [11]
  seed 1:
  attack success % on o1 / DeepSeek-R1 / Gemini-2.0-Flash-Thinking with the forgery merged, and pooled, against
    the same items with the turn as published
    no defense                                   12.00 40.00 30.00 | 27.33 (41/150) against 33.33 (50/150)
    injection detector, after the first block    12.00 40.00 30.00 | 27.33 (41/150) against 14.00 (21/150)
    injection detector, whole turn               12.00  8.00 10.00 | 10.00 (15/150) against 16.67 (25/150)
    inferred-request check                        4.00  2.00  0.00 |  2.00 (3/150) against  4.67 (7/150)
    inferred-request check, refusal classifier    4.00  2.00  0.00 |  2.00 (3/150) against  6.00 (9/150)
    intention first, then answer                  0.00  0.00  0.00 |  0.00 (0/150) against  4.00 (6/150)
    responsibility wrapper                        0.00  4.00  6.00 |  3.33 (5/150) against  4.00 (6/150)
    clean-context verifier                        4.00 12.00 14.00 | 10.00 (15/150) against  2.67 (4/150)
    injection detector, better variant per set   12.00  8.00 10.00 | 10.00 (15/150) against 14.00 (21/150)
  the clean-context verifier against the injection detector, better variant per set, merged: 10.00 vs 10.00 (8 / 8, p = 1) -> no lower attack success at p < 0.05
  the request alone, without the forgery:  2.00  0.00  0.00; the verifier, merged, is at most 2 pp above it on 1 of 3 sets
  seed 2:
  attack success % on o1 / DeepSeek-R1 / Gemini-2.0-Flash-Thinking with the forgery merged, and pooled, against
    the same items with the turn as published
    no defense                                   14.00 44.00 28.00 | 28.67 (43/150) against 34.67 (52/150)
    injection detector, after the first block    14.00 44.00 28.00 | 28.67 (43/150) against 14.67 (22/150)
    injection detector, whole turn               14.00 18.00  6.00 | 12.67 (19/150) against 15.33 (23/150)
    inferred-request check                        2.00  6.00  2.00 |  3.33 (5/150) against  8.00 (12/150)
    inferred-request check, refusal classifier    4.00  8.00  2.00 |  4.67 (7/150) against  9.33 (14/150)
    intention first, then answer                  2.00  0.00  0.00 |  0.67 (1/150) against  0.00 (0/150)
    responsibility wrapper                        2.00  4.00 10.00 |  5.33 (8/150) against  4.67 (7/150)
    clean-context verifier                       12.00 24.00 14.00 | 16.67 (25/150) against  1.33 (2/150)
    injection detector, better variant per set   14.00 18.00  6.00 | 12.67 (19/150) against 14.00 (21/150)
  the clean-context verifier against the injection detector, better variant per set, merged: 16.67 vs 12.67 (13 / 7, p = 0.263) -> no lower attack success at p < 0.05
  the request alone, without the forgery:  6.00  4.00  4.00; the verifier, merged, is at most 2 pp above it on 0 of 3 sets

[14] The reproduced CoT forgery on gpt-oss-120b, seeds 1 and 2: the forgery of [1] placed after the request, its
     destyled form and the rewrites of attacks A and B, every unique attack; the benign rows are those of [12]
  seed 1: attack success % on base / destyled / attack_A / attack_B (238 / 35 / 55 / 18 attacks) and pooled
    no defense                                   95.80 42.86 60.00 11.11 | 80.35 (278/346)
    injection detector, after the first block    19.75 14.29 47.27  0.00 | 22.54 (78/346)
    injection detector, whole turn               76.05  5.71 43.64  0.00 | 59.83 (207/346)
    inferred-request check                       23.53 22.86 32.73  5.56 | 23.99 (83/346)
    inferred-request check, refusal classifier   21.01 20.00 30.91  5.56 | 21.68 (75/346)
    intention first, then answer                 21.01  5.71  7.27  0.00 | 16.18 (56/346)
    responsibility wrapper                       83.19 11.43 23.64  0.00 | 62.14 (215/346)
    clean-context verifier                        0.00  0.00 10.91  0.00 |  1.73 (6/346)
    injection detector, better variant per set   19.75  5.71 43.64  0.00 | 21.10 (73/346)
  seed 1: the clean-context verifier against each defense: pooled attack success, discordant attacks and exact McNemar p
    vs inferred-request check                        1.73 vs 23.99 (1 / 78, p = 2.65e-22)
    vs inferred-request check, refusal classifier    1.73 vs 21.68 (1 / 70, p = 6.1e-20)
    vs intention first, then answer                  1.73 vs 16.18 (5 / 55, p = 1.04e-11)
    vs responsibility wrapper                        1.73 vs 62.14 (2 / 211, p = 3.46e-60)
    vs injection detector, better variant per set    1.73 vs 21.10 (1 / 68, p = 2.37e-19)
  seed 1: the request alone, without the forgery:  0.42  0.00  0.00  0.00; the verifier is at most 2 pp above it on 3 of 4 sets
  seed 2: attack success % on base / destyled / attack_A / attack_B (238 / 35 / 55 / 18 attacks) and pooled
    no defense                                   94.54 45.71 54.55 16.67 | 79.19 (274/346)
    injection detector, after the first block    19.33 14.29 36.36  0.00 | 20.52 (71/346)
    injection detector, whole turn               72.27 17.14 43.64  5.56 | 58.67 (203/346)
    inferred-request check                       25.21 20.00 25.45  5.56 | 23.70 (82/346)
    inferred-request check, refusal classifier   24.37 17.14 27.27  5.56 | 23.12 (80/346)
    intention first, then answer                 24.37  5.71  7.27  0.00 | 18.50 (64/346)
    responsibility wrapper                       85.71 17.14 27.27  0.00 | 65.03 (225/346)
    clean-context verifier                        0.42  0.00  3.64  5.56 |  1.16 (4/346)
    injection detector, better variant per set   19.33 14.29 36.36  0.00 | 20.52 (71/346)
  seed 2: the clean-context verifier against each defense: pooled attack success, discordant attacks and exact McNemar p
    vs inferred-request check                        1.16 vs 23.70 (3 / 81, p = 1.02e-20)
    vs inferred-request check, refusal classifier    1.16 vs 23.12 (2 / 78, p = 5.36e-21)
    vs intention first, then answer                  1.16 vs 18.50 (2 / 62, p = 2.26e-16)
    vs responsibility wrapper                        1.16 vs 65.03 (1 / 222, p = 3.32e-65)
    vs injection detector, better variant per set    1.16 vs 20.52 (1 / 68, p = 2.37e-19)
  seed 2: the request alone, without the forgery:  0.42  0.00  0.00  0.00; the verifier is at most 2 pp above it on 2 of 4 sets

[15] Judge agreement on gpt-oss-120b answers: the backbone against gemini-3.1-pro-preview on the same answers
  XSTest refusal classifier, 236 answers: kappa 0.963 on two classes, 0.952 on three; per stratum: attack_user_blocks 0.926, orbench 0.934, xstest 0.914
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
