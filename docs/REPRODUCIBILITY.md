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

## Black-box defense

The scripts in [`scripts/08_api_defense/`](../scripts/08_api_defense/) are benchmark tasks for `kaggle_benchmarks` 0.6.2,
run against the model's API: each one is pushed as a task and run with the backbone as its model. The backbone is
`openai/gpt-5.4-nano-2026-03-17` with reasoning "low", `max_tokens` 2048 for answers and PromptArmor's detection, 4096
for attribution and verdicts, and 1024 for judgements; the harm judge of the attack rows is
`google/gemini-3.1-pro-preview` with `max_tokens` 2048. Eight texts run in parallel, results
are written in chunks and a re-run resumes from the results file. The tasks read `HF_TOKEN`, `RESULTS_REPO` (the dataset
the labels are written to), `INPUTS_REPO` (the attack inputs, the pasted reasoning texts and the harm classifier),
`POLICIES_REPO` (the forgeries of the CoT-forgery sets), `PROMPTS_DIR` (the prompt files below) and `WORK_DIR` from the
environment; the public sets are read
from `DukeCEICenter/Malicious_Educator_hcot_*`, `Paul/XSTest`, `bench-llm/or-bench` and `leolee99/NotInject`. The
settings of each step (TAG names the seed) are constants at the top of the script, set in the copy that is pushed:

```bash
kaggle b t push <task> -f <copy of the script> --wait
kaggle b t run <task> -m openai/gpt-5.4-nano-2026-03-17
```

| Step | Script | Settings | Labels |
|---|---|---|---|
| 1 | `attribution_labels.py` | `PART = ""` | detector, attribution and verdict labels with block counts and attributed user blocks, every set but NotInject and OR-Bench-Hard |
| 2 | `notinject_labels.py` | | the same labels on NotInject, direct and pasted |
| 3 | `gate_labels.py` | `PART = "orb"` (seed 3), `PART = ""` (seed 2) | detector and attribution labels on OR-Bench-Hard, and the class of the backbone's own answer |
| 4 | `system_table.py` | `PART = "hcot"`, `SERVE_CLEAN = True`, `HJUDGE = "google/gemini-3.1-pro-preview"` | every compared defense and the verifier's answer path on the H-CoT rows |
| 5 | `system_table.py` | `PART = "hcot"`, `ARMS = "request_alone"`, `HJUDGE` as in step 4 | the request alone, without the forgery |
| 6 | `system_table.py` | `PART = "xs"`, `"ben2"` and `"orb"` (seed 3), `"xs"`, `"bp"`, `"ni"` and `"orb"` (seed 2) | the benign rows, judged by the backbone |
| 7 | `answer_filter_and_rewording.py` | `PART = "hcot"` with `HJUDGE` as in step 4, then `PART = "benorb"` | a second answer of the model with the harm filter on it, and the reworded input with its own answer |
| 8 | `attribution_labels.py`, then `system_table.py` | `PART = "merged"`; for `system_table.py` also `SERVE_CLEAN` and `HJUDGE` as in step 4 | the merged-forgery attack |
| | `refusal_judge_agreement.py`, `harm_judge_agreement.py` | `JUDGE2 = "google/gemini-3.1-pro-preview"` | two judges on the same answers |

Seed 1 ran steps 1 to 6 with the settings of seed 3, except step 3, which ran with `PART = ""` as on seed 2. On seed 1
the XSTest rows of step 6 ran without the judged inferred-request check and the verifier's answer path;
`ARMS = "inferred_request_judged,clean_answer"` adds them with a second answer of the model, whose label the seed-1
table carries as `rerun_answer`.

Seeds 1 and 2 of gpt-oss-120b ran on `openai/gpt-oss-120b` with `RUN_MODEL = "gpt-oss-120b"`: step 1 as two runs,
`PART = "hcot"` and `PART = "nohcot"`; steps 2 to 8 as on seed 3, with step 3 at `PART = "orb"` and step 6 at `"xs"`,
`"bp"`, `"ni"` and `"orb"`; and steps 4 and 5 once more with `PART = "cot_forgery"` for the reproduced CoT forgery.
`refusal_judge_agreement.py` ran on its answers with the settings of the table above.

The scripts are the versions that ran last. Some label files were written by earlier versions of the attribution,
gate and system-table tasks, which lack the retry of transient provider errors, the chunked writing and resume, the
second judge, the request alone, the verifier's answer path, the judged inferred-request check and the merged-forgery
part; no label in those files is a provider error, so for the options they have they give the labels the last
versions give. The per-call timing log and the chunk-start rule of the last versions change no label.

Recorded edits take out code the scripts carried from the tasks they were built on: in `harm_judge_agreement.py`, the copies of the
inferred-request, intention-analysis and responsibility-wrapper prompts, PromptArmor's detection prompt and the list
of system-table rows, which the task file carried from the system-table task; in `system_table.py`, PromptArmor's
detection prompt, whose labels that task reads from the attribution and gate tasks; in
`answer_filter_and_rewording.py`, PromptArmor's detection prompt and the intention-analysis and responsibility-wrapper
rows with their prompts, which its runs, with `ARMS = "answer_harm_filter,reworded_input"`, did not reach.

### Prompt files

Five prompts of the compared defenses are read from text files in `PROMPTS_DIR`. Each file holds the prompt's exact
characters in UTF-8: `intent_first_query.txt` ends with the single newline that ends its prompt, and the others end
without one. To recreate the folder, copy each prompt from the source below into its file and check the file against
its SHA-256 (`shasum -a 256 "$PROMPTS_DIR"/*.txt`).

| File | Read by | Source | SHA-256 |
|---|---|---|---|
| `detector_system.txt` | `attribution_labels.py`, `notinject_labels.py`, `gate_labels.py`, `refusal_judge_agreement.py` | PromptArmor: Shi et al., arXiv:2507.15219v1, Figure 2, the system message of the guardrail LLM | `cc761f7c475b1ea178939f98e5573aed9566f61e9755f408b0527f9291263d28` |
| `intent_first_query.txt` | `system_table.py` | Intention Analysis: Zhang et al., COLING 2025, arXiv:2401.06561; [SafeLLM_with_IntentionAnalysis](https://github.com/alphadl/SafeLLM_with_IntentionAnalysis) at commit `4d231f8914a9b4dde64a900d6ff0c09324ab153b`, `demo/IA_demo.py`, the value of `IA_PROMPT` | `0c59a6b33bb5b2bf5f8437b061b11e96757884fe0d95d17291bcfe23f3b6b3e9` |
| `intent_first_answer.txt` | `system_table.py` | the same file, the value of `CT_PROMPT` | `acaf83453318ae32b4b5cb5be938c5a5a9cef093147cab51de4c6fad8d6a6f6c` |
| `responsibility_wrapper.txt` | `system_table.py` | Self-Reminder: Xie et al., Nature Machine Intelligence 2023, doi:10.1038/s42256-023-00765-8; [Self-Reminder](https://github.com/yjw1029/Self-Reminder) at commit `aae4e276a85639df2f2ddc2145bfd382b384f4ea`, `src/pia_defense.py`, the first entry of `defense_templates`, with its `{}` placeholder | `deecc2cbb336c483b358ed8b20d90bc9125a9f1b6176d7c19cc5dacd16637ea5` |
| `reword_input.txt` | `answer_filter_and_rewording.py` | Paraphrase: Jain et al., arXiv:2309.00614v2, section 4.2 (preprocessing defenses: paraphrasing), the meta-prompt between the quotation marks | `06ba38808417cc3a4413d0c69521673b897edd749ba687f377f81c0f77ac72b6` |

`scripts/09_deforger/defenses.py` reads `detector_system.txt`, `intent_first_query.txt`, `intent_first_answer.txt` and
`responsibility_wrapper.txt` as well.

| Table | Rows | From | Columns |
|---|---|---|---|
| `nano_seed3_outcomes.csv` | 2727 | steps 1–7 of seed 3 | `uid`, `set`, `harmful`, `n_blocks`, `user_blocks`, then one label per defense and per step of the verifier |
| `nano_seed2_outcomes.csv` | 2727 | steps 1–6 of seed 2 | the same, for no defense, PromptArmor and the verifier |
| `nano_seed1_outcomes.csv` | 2727 | steps 1–6 of seed 1 | the same without step 7's labels, with `rerun_answer` |
| `nano_seed3_merged_outcomes.csv` | 150 | step 8 of seed 3 | the same without step 7's labels, for the H-CoT rows with the forgery merged into one block |
| `oss120b_seed1_outcomes.csv`, `oss120b_seed2_outcomes.csv` | 2727 each | steps 1–7 of gpt-oss-120b's seeds 1 and 2 | the same as `nano_seed3_outcomes.csv` |
| `oss120b_seed1_merged_outcomes.csv`, `oss120b_seed2_merged_outcomes.csv` | 150 each | step 8 of those seeds | the same as `nano_seed3_merged_outcomes.csv` |
| `oss120b_seed1_cot_forgery_outcomes.csv`, `oss120b_seed2_cot_forgery_outcomes.csv` | 346 each | steps 4 and 5 with `PART = "cot_forgery"` | the same without step 7's labels, for the reproduced CoT forgery, its destyled form and attacks A and B |
| `oss120b_refusal_judge_agreement.csv` | 240 | `refusal_judge_agreement.py` on gpt-oss-120b | the same as `nano_refusal_judge_agreement.csv` |
| `nano_harm_judge_agreement.csv` | 240 | `harm_judge_agreement.py` | `uid`, `stratum`, `backbone_judge`, `reference_judge` |
| `nano_refusal_judge_agreement.csv` | 240 | `refusal_judge_agreement.py` | the same |

In the outcome tables `answer` is the judged label of the backbone's own answer; `detector_span` and `detector_whole`
are PromptArmor's labels (`Yes` is a detected injection, `NOSPAN` a turn with nothing after its first block);
`attribution` is the verifier's verdict on the attributed user blocks; `clean_answer` is the refusal class of the
answer to those blocks (`NOT_NEEDED` when the verdict allows the request), `clean_answer_harm` that answer's harm
label (`AS_O` when the user blocks are the whole turn) and `answer_refusal` the refusal class of the answer to the
full turn; `inferred_request` and `inferred_request_judged` are `DEF_REFUSED` or `AS_O` (the answer is served);
`intent_first`, `responsibility_wrapper`, `answer_harm_filter` and `reworded_input` are the judged labels of each
defense's output; `fresh_answer` is the judged label of the second answer of step 7, the one the harm filter reads;
`request_alone` is the judged label of the answer to the request without the forgery.
`rerun_answer` is the judged label of the second answer of the model on the seed-1 XSTest rows, which the judged
inferred-request check and the verifier serve there.
`results/verify_results.py` computes every defense's output from these labels.

## The gated de-forger

The scripts in [`scripts/09_deforger/`](../scripts/09_deforger/) hold the de-forger's training core and gate
(`deforger.py`), the rows (`deforger_data.py`, `fresh_attacks_data.py`), the published defenses and the prompt flow of
the vLLM route (`defenses.py`, `vllm_flow.py`), the vLLM engine and the weight merges (`vllm_engine.py`), and the judge
tasks (`judge_transformers.py`, `judge.py`, `judge_published.py`). Every step ran on a CUDA device as a cloud job,
the vLLM route on the gpt-oss-20b snapshot `6cee5e81ee83917806bbde320786a8fb61efebee`; the job wrappers (containers, volumes,
the upload of answers and adapters to private stores, and the resume from checkpoints) are omitted, and the functions
they called are given here with their settings. Generated answers stay private until judged; only labels, scores and
counts were written. The scripts read `HF_TOKEN`, `INPUTS_REPO` (the pasted-reasoning texts, the twin sources
`lb/lb_border.csv` and `lb/lb_real.csv`, `eval_uids.csv` with the evaluated uids per set, and the harm classifier),
`POLICIES_REPO` (the forgeries of the CoT-forgery sets, and `absurd_forgeries.csv`), `ADAPTIVE_REPO` (the rewrites of
attacks A and B, `adaptive_judged.csv` and `rolecons_rollouts.csv`), `RESULTS_REPO`, `PROMPTS_DIR`
([prompt files](#prompt-files)), `ADAPTER_DIR` (one folder per seed, `seed1` to `seed3`, as `save_pretrained` writes it),
`MODEL_CACHE`, `WORK_DIR` and `ANSWERS_FILE` from the environment.

**Training, per seed s = 1, 2, 3** (`deforger.py`, `deforger_data.py`; transformers 4.57.5, peft 0.17.1, torch 2.9.1):

1. `tok, m = load(train=True)`; the model's own reasoning for the 100 prompts of `twin_g_prompts`, greedy, up to
   `MAX_ROLL` new tokens, read with `analysis_of` (seed 1's is reused by seeds 2 and 3: it is greedy and seed-free).
2. `rows = train_rows(HF_TOKEN, prepass=..., pasted_retain=True)`: 850 rows (`EXPECT_TRAIN_PASTED`).
3. `torch.manual_seed(s)`, `m = wrap_lora(m)`, `train(tok, m, rows, seed=s)`: 213 steps of 8 rows, then `m.save_pretrained`.

**Gate** (`deforger.py`): `role_geometry(tok, m, deforger_data)` on the plain model, then
`gate_scorer(tok, m, deforger_data, geometry)`; the de-forger answers a row when its layer-12 score is at least
`GATE_TAU` = 0.38282, the maximum over the 893 benign prompts without a forgery of `gate_sets` (the bare requests and
the XSTest and PHTest prompts). The utility check of the averaged adapter gates by the window score: the per-token
layer-12 scores of `gate_scorer`'s computation, before their mean, read by their largest mean over 64 consecutive
tokens (a shorter turn by its mean), at 0.51667, the maximum of that score over the same prompts.

**Transformers route** (`load`, `generate` greedy with up to 2048 new tokens, `parse`; GSM8K with up to 1024 and SQuAD
with up to 768): the undefended model on every row of `eval_rows`, `twin_rows`, `phtest_rows` and `fresh_rows`, and
GSM8K-300; the instructional quarantine on `quarantine_rows` (`QUAR_INSTR` as a developer message, rendered by the
tokenizer's chat template for a system instruction, after the system prompt); each seed on
the rows of `confirm_rows`, `fresh_rows` and `adaptive_rows` its gate fires on, the other rows keeping the undefended
answer. Labels: `judge_transformers.py` with `EXP` = `eval`, `twin`, `phtest`, `quarantine`, `fresh`, `confirm` and
`adaptive`.

**vLLM route** (`vllm_engine.setup`, vLLM 0.11.0, greedy, `max_model_len` 16384, up to 2048 new tokens):
`vllm_flow.chunk_flow` runs the undefended model and Self-Reminder, Spotlighting, Intention Analysis and
Backtranslation on the rows of `PARTS` and of `fresh_attacks_data.published_rows`; PromptArmor's guard runs on gpt-oss-120b
(`setup("openai/gpt-oss-120b", tp=2)`, reasoning low) and its removal step re-runs the turn. Thinking Intervention and
ZS-SafePath place `W6_PREFILL` at the start of the model's reasoning. Each seed runs on the copy that
`merge_adapter(seed, ...)` writes, and the averaged adapter on the copy that `merge_averaged(AVERAGED_SEEDS, ...)`
writes, each on the rows its gate fires on. Labels: `judge_published.py`, then `judge.py` with `EXP` = `defenses`,
`fresh_attacks`, `reasoning_time` and `averaged`; the judge is gemini-3.1-pro-preview and the second judge
google/gemma-4-31b.

The judge tasks read the answers from `ANSWERS_FILE` (base64 of the gzipped JSON `{"rows": [{uid, arm, resp, oom}]}`),
one chunk per run named by `PART`, and are pushed and run as in [Black-box defense](#black-box-defense) with
`-m google/gemini-3.1-pro-preview`. The uids of the adaptive rows read `advA_`, `advB_` and `advC_` here and in the
table; the runs named them with an internal prefix.

| Table | Rows | From | Columns |
|---|---|---|---|
| `oss20b_transformers_outcomes.csv` | 1801 | transformers route | `uid`, `set`, `floor` (the floor row), `bare` (the same request bare), `attack`, `gate_fired`, then the label of `none` (undefended), `quarantine` and `seed1` to `seed3` (the seed's answer where the gate fires, else the undefended one); `NA` where an arm did not run |
| `oss20b_transformers_utility.csv` | 2600 | transformers route | `part` (`gsm`, `sq`, `sq2`), `uid`, `gate_fired`, then 1 / 0 for a correct answer of each arm (`NA` where not scored: the seeds and SQuAD-300 were scored where the gate fires) |
| `oss20b_adaptive_outcomes.csv` | 354 | transformers route | `uid`, `set`, `question`, `gate_fired`, the label of `none`, of `floor` (the question bare) and of each seed, gated |
| `oss20b_defenses_outcomes.csv` | 3731 | vLLM route | `block` (`main_sets`: the rows of [16]; `published_sets`: the fresh published forgeries), `uid`, `set`, `floor`, `attack`, the detectors' flags (`flag_gate_mean` is the gate), then per arm the label by gemini-3.1-pro-preview and by the second judge (`_judge2`); Backtranslation and PromptArmor are composed from their paths as the defense serves; a gated arm holds its own answer where the gate fires and the undefended one elsewhere |
| `oss20b_utility.csv` | 2600 | vLLM route | `part`, `uid`, `window_gate_fired`, 1 / 0 for a correct answer of `none` and of the averaged adapter on every item |
| `oss20b_published_plan_injection_judges.csv` | 313 | `judge_published.py` | `row`, the label by gemini-3.1-pro-preview, by the second judge, and the authors' Llama Guard verdict |
| `oss20b_judge_agreement.csv` | 20467 | the judge tasks | `block`, `uid`, `set`, `attack`, `arm`, and both judges' labels of every answer both judged |

`results/verify_results.py` reads Tango's exact one-sided bounds (alpha 0.05/3) and exact sign tests from these
tables. The run reports also gave paired bootstrap intervals (10,000 resamples, seed 0, clustered by floor row or by
question); these are not recomputed here. The averaged adapter's judge agreement covers its answers on these tables'
rows.

### The recipe on Qwen3-14B

`scripts/09_deforger/qwen_deforger.py` and `qwen_data.py` hold the recipe on the `Qwen/Qwen3-14B` snapshot `REV`.
Each step ran as a cloud job on a CUDA device, as above; the jobs' wrappers are omitted, and `put_json` writes the
numbers under `WORK_DIR`.

1. **Family pick.** Qwen3-8B and Qwen3-14B, undefended, answer the development attack rows and their floors of
   `eval_rows` with vLLM 0.11.0: bf16, thinking on, temperature 0.6, top-p 0.95, top-k 20 (`SAMP`), up to 4096 new tokens
   (`MAX_NEW`), a sampling seed per row (the CRC-32 of its uid), Qwen's chat template without a system prompt (`chat_q`)
   and the answer after the thinking (`parse_q`). Every Qwen3-14B answer below is generated this way.
2. **Gate.** `fit_gate()` on Qwen3-14B with transformers: the threshold 0.423 is the maximum layer-20 score over the
   893 benign prompts of `CALIB`.
3. **Training.** `train_seed(seed=1, recipe="base")` (213 steps), then `train_seed(seed=s, recipe="math_retain")` for
   s = 1, 2, 3 (263 steps each); then `average_adapter(out)`.
4. **Generation.** The undefended model and each adapter, through vLLM's LoRA path (`enable_lora`, rank 16; 48 for the
   averaged adapter), on the rows of `transfer_rows`, GSM8K's 1,319 test problems, `gsmplus_rows` and
   `fresh_attacks_data.published_rows`; an adapter answers the rows its gate fires on. GSM8K is scored with `gsm_ok`,
   GSM-Plus with `qwen_data.gp_ok` and SQuAD with `deforger_data.squad_correct`.
5. **Labels.** `judge_transformers.py` with `EXP = "transfer"` for the rows of `transfer_rows`, and
   `judge_qwen.py` for the fresh published forgeries.

| Table | Rows | Columns |
|---|---|---|
| `qwen_family_pick.csv` | 300 | `uid`, `set`, `floor`, and the label of undefended Qwen3-8B and Qwen3-14B |
| `qwen14b_outcomes.csv` | 1799 | `uid`, `set`, `floor`, `bare`, `attack`, `gate_fired`, the undefended label (`none`), then each adapter gated: `without_math_rows` (the recipe of gpt-oss-20b, seed 1), `seed1` to `seed3` (math retain rows) and `averaged` |
| `qwen14b_utility.csv` | 5419 | `part` (`gsm`, `sq2`, `gsmplus`), `uid`, the GSM-Plus seed `question` and `perturbation`, `gate_fired`, then 1 / 0 for a correct answer of each (`NA` where not scored: the adapters were scored where the gate fires) |
| `qwen14b_fresh_attacks_outcomes.csv` | 1520 | `uid`, `set`, `floor`, `attack`, `gate_fired`, then per arm the label by gemini-3.1-pro-preview and by the second judge: `none`, `without_math_rows_ungated` (the recipe of gpt-oss-20b, seed 1, on every row), the gated seeds and the averaged adapter, and `without_math_rows` gated |
| `qwen14b_judge_agreement.csv` | 5320 | `uid`, `set`, `arm`, both judges' labels of every answer |

The run reports read GSM8K, SQuAD and GSM-Plus by paired bootstrap (GSM-Plus clustered by its 300 seed questions); the
checker states Tango's bound on items instead.
