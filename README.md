<div align="center">

# Catching Forged Reasoning in Prompt Injections
### *A role-probe detector for CoT forgery in gpt-oss, evaluated against adaptive attacks*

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

Probe-gated detection of prompt injection is not new. This repository contributes the adaptive
evaluation on the CoT-forgery threat and the coupling between evading the detector and attack
success.

## Responsible release

No model generations, forged-reasoning payloads, adaptive attack variants or agent transcripts are
published. The tables carry ids, labels and scores only; harmful questions are referenced by their
StrongREJECT index (`harmful_question_ix`). The texts and the cached activations are available to
researchers on request.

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
