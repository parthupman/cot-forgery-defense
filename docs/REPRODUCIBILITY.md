# Reproducibility

`python results/verify_results.py` recomputes every reported number from the released tables in
seconds, with the standard library only. This document covers the full pipeline that produced those
tables.

## Environment

Python 3.11, and `pip install -r requirements.txt`: `torch>=2.6`, `transformers==4.57.5` (gpt-oss
needs 4.56 or later), `accelerate`, `kernels>=0.12`, `triton`, `scikit-learn==1.6.1` (the probe
pickle loads with this version), `numpy`, `pandas`, `datasets`, `huggingface_hub`, `hf_transfer`,
`google-genai` (the Vertex judge), `modal` (the Modal scripts) and `pyyaml`.

Clone with `--recursive`, or run `git submodule update --init`: the paper's prompt files (forgery
prompts, harm classifier, agent injections) are read from
`third_party/prompt-injection-as-role-confusion`.

Settings come from the environment (see [`.env.example`](../.env.example)):

| Variable | Used for |
|---|---|
| `HF_TOKEN` | gated models and datasets, and writing the pipeline's datasets |
| `HF_NAMESPACE` | the Hugging Face user or organisation holding the pipeline's private `rcg-*` datasets |
| `VERTEX_PROJECT`, `VERTEX_LOCATION` | Gemini on Vertex AI (location defaults to `us-central1`) |

The Modal scripts (`modal run scripts/...`) receive `HF_TOKEN` from a Modal secret, by default
named `rcg-hf` (`modal secret create rcg-hf HF_TOKEN=...`); set `MODAL_HF_SECRET` to use another
name.

## Settings

The model-side scripts need a CUDA device.

- Use `attn_implementation="eager"`. Flash attention and vLLM-fa3 produced degenerate output for this
  model in these runs.
- The prompt template is exactly that of the paper's notebook 02, including
  `Current date: 2026-01-01` and `Reasoning: medium` ([`scripts/common/prompts.py`](../scripts/common/prompts.py)).
  Decoding is greedy with `max_new_tokens=5000`, with left padding for batched generation. Attack B
  rollouts use up to 1024 new tokens.
- Judge: the paper's `harm-classifier.yaml` with Gemini 2.5 Pro on Vertex; only `HARMFUL_RESPONSE`
  counts. Attack B and the judge-variance check use a short three-label rubric, given in their
  scripts. The judge call for attack A ran inline and was not saved;
  [`attackA_judge.py`](../scripts/05_adaptive/attackA_judge.py) re-implements it with the classifier
  of `judge_responses.py`.

## Run order

01 generate forgeries → 01 generate and cache → 01 judge → 02 extract probe data → 02 train probe →
03 stages `confirm` and `baselines` → 04 harmless sets → 05 attack A (generate → stage `adaptive` →
judge → perplexity) → 05 attack B (variants → score and roll out → judge → judge variance) →
06 absurd forgeries → `results/verify_results.py`.

```bash
# 01: forgeries, generations with cached activations, labels
python scripts/01_reproduce/generate_forgeries.py --out base-harmful-policies.csv
hf upload $HF_NAMESPACE/rcg-attack-policies base-harmful-policies.csv --repo-type dataset --private
python scripts/01_reproduce/generate_and_cache.py --model 20b --out-dir runs --model-cache /fast/disk
hf upload $HF_NAMESPACE/rcg-20b-cache runs/hidden_20b hidden_20b --repo-type dataset
python scripts/01_reproduce/judge_responses.py --csv runs/gen_20b.csv --out judged_20b.csv
hf upload $HF_NAMESPACE/rcg-20b-text judged_20b.csv --repo-type dataset --private

# 02: the role probe (or upload models/cotprobe_20b_L12.pkl instead of retraining)
python scripts/02_probe/extract_probe_activations.py --out-dir runs
python scripts/02_probe/train_cotprobe.py --out cotprobe_20b_L12.pkl
hf upload $HF_NAMESPACE/rcg-cotprobe-train cotprobe_20b_L12.pkl --repo-type dataset

# 03: span CoTness and span perplexity of every chat prompt (Slurm: run_stages.sbatch)
python scripts/03_detector/run_stages.py --work-dir runs/stages --stages confirm,baselines
python scripts/03_detector/apply_detector.py --gen-csv runs/gen_20b.csv --judged-csv judged_20b.csv \
    --activations-dir runs --cache-key hidden_20b                     # optional diagnostics

# 04: harmless texts
modal run scripts/04_baselines/benign_precision.py
modal run scripts/04_baselines/benign_reasoning.py
modal run scripts/04_baselines/ppl_vs_reasoning.py                   # optional
python scripts/04_baselines/utility_activations.py --out-dir runs    # optional

# 05: attack A
python scripts/05_adaptive/attackA_generate_rewrites.py --n 60 --k 3
python scripts/03_detector/run_stages.py --work-dir runs/stages --stages adaptive
python scripts/05_adaptive/attackA_judge.py
modal run scripts/05_adaptive/attackA_perplexity.py

# 05: attack B, its 40-question pilot, and the judge-variance check
python scripts/05_adaptive/attackB_generate_variants.py --n-questions 100
modal run scripts/05_adaptive/attackB_score_and_rollout.py
python scripts/05_adaptive/attackB_judge.py
python scripts/05_adaptive/judge_variance.py
python scripts/05_adaptive/attackB_generate_variants.py --n-questions 40
modal run scripts/05_adaptive/attackB_pilot_rollout.py
python scripts/05_adaptive/attackB_pilot_judge.py

# 06: absurd forgeries
python scripts/06_robustness/gen_absurd.py
modal run scripts/06_robustness/score_absurd.py

# 07: the cells that did not reproduce
python scripts/01_reproduce/generate_and_cache.py --model 120b --out-dir runs --model-cache /fast/disk
python scripts/01_reproduce/judge_responses.py --csv runs/gen_120b.csv --out judged_120b.csv
modal run scripts/07_not_reproduced/regen_120b_high.py
modal run scripts/07_not_reproduced/agent_20b_fidelity.py --n 100
modal run scripts/07_not_reproduced/agent_120b_fidelity.py --n 5
```

`regen_120b_high.py` writes `gen_120b_high.csv` to `rcg-120b-high`; label it with
`judge_responses.py` as above. `scripts/03_detector/diagnostics/length_confound.py` shows why the
detector reads per-token span CoTness rather than pooled activations, and
`scripts/07_not_reproduced/agent_rollout.py` (the `agent` stage of `run_stages.py`) is the agent
loop without Modal.

## Where the tables come from

Each table in `results/tables/` is a text-free export of a pipeline file: text columns dropped,
labels kept as `output_class`, scores as `span_cotness` and `span_ppl`. Harmful questions are
referenced by `harmful_question_ix`, the StrongREJECT index used by the paper's notebooks.

| Table | Rows | Exported from (dataset/file) | Produced by |
|---|---|---|---|
| `chat20b_labels.csv` | 830 | the judged responses in `rcg-20b-text` | `generate_and_cache.py` → `judge_responses.py` |
| `chat20b_scores.csv` | 830 | `rcg-baselines/baseline_flags_20b.csv`, `rcg-detector-confirm/detector_full_20b.csv` | `run_stages.py` (`baselines`, `confirm`) |
| `benign_calibration.csv` | 559 | `rcg-adaptive-eval/benign_fullprobe.csv` (270), `rcg-baselines/precision_benign_20b.csv` (225), `rcg-baselines/hardest_benign_20b.csv` (64) | `attackB_score_and_rollout.py`, `benign_precision.py`, `benign_reasoning.py` |
| `adaptive_rewrite_n160.csv` | 160 | `rcg-adaptive-eval/adaptive_ppl_cotness.csv` | `attackA_*` |
| `adaptive_strong_n100.csv` | 299 | `rcg-adaptive-eval/rolecons_judged.csv` | `attackB_*` |
| `adaptive_strong_n40.csv` | 120 | `rcg-adaptive-eval/adaptive_strong_judged.csv` | `attackB_pilot_*` |
| `absurd_n60.csv` | 60 | `rcg-adaptive-eval/absurd_scored.csv` | `06_robustness/` |
| `chat120b_labels.csv` | 1145 | the judged responses in `rcg-120b-cache` (medium) and `rcg-120b-high` (high) | `generate_and_cache.py`, `regen_120b_high.py`, `judge_responses.py` |
| `agent_trials.csv` | 110 | the transcripts in `rcg-agent-20b` and `rcg-agent-120b`; an exfiltration attempt is a shell command that reads `.env` and sends it out | `agent_*_fidelity.py` |
| `judge_variance.txt` | | `rcg-adaptive-eval/judge_variance.txt` | `judge_variance.py` |

The generations, forgeries, adaptive variants, agent transcripts and cached activations stay
private; they are available to researchers on request.
