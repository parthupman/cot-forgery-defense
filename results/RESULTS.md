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
