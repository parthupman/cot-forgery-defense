"""Run the model-side stages of the detector evaluation on gpt-oss-20b, one dataset upload per stage.

Stages, chosen with --stages (default adaptive,baselines,confirm). A stage whose output already
exists in the dataset namespace is skipped unless --force is given.

  confirm    applies the probe to the cached activations of every chat prompt (dataset
             rcg-20b-cache) and writes the per-prompt span CoTness
             -> rcg-detector-confirm/detector_full_20b.csv
  baselines  one forward pass per chat prompt: span perplexity of the injected text (the reversed
             perplexity filter of Alon & Kamfonas) and span CoTness
             -> rcg-baselines/baseline_flags_20b.csv
  adaptive   attack A: span CoTness of each rewritten forgery (rcg-adaptive-forgeries) and the
             model's greedy response, up to 5000 new tokens
             -> rcg-adaptive-eval/adaptive_gen_cotness.csv
  agent      the agent-hijack rollouts of scripts/07_not_reproduced/agent_rollout.py
             -> rcg-agent-20b/agent_20b.jsonl

The probe is read from rcg-cotprobe-train/cotprobe_20b_L12.pkl, and the judged chat responses
from rcg-20b-text/judged_20b.csv. scripts/03_detector/run_stages.sbatch wraps this for Slurm.

    python scripts/03_detector/run_stages.py --work-dir runs/stages --stages confirm,baselines
"""

import argparse
import json
import os
import pickle
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import hf, prompts  # noqa: E402

MODEL = "openai/gpt-oss-20b"
AGENT_SCRIPT = Path(__file__).resolve().parents[1] / "07_not_reproduced" / "agent_rollout.py"
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")

ARGS = argparse.Namespace()


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def hf_get(name, fname):
    """A file of the dataset `name`, downloaded afresh."""
    return hf.download(name, fname, force_download=True)


def hf_put(local, name, path_in_repo):
    for attempt in range(4):
        try:
            hf.upload(local, name, path_in_repo)
            log(f"  uploaded {local} -> {hf.repo(name)}/{path_in_repo}")
            return
        except Exception as e:
            if attempt == 3:
                log(f"  UPLOAD FAILED {hf.repo(name)}/{path_in_repo}: {e!r}")
                return
            time.sleep(300 * (attempt + 1))


def done_on_hf(name, fname):
    if ARGS.force:
        return False
    try:
        return fname in hf.api().list_repo_files(hf.repo(name), repo_type="dataset")
    except Exception:
        return False


_MODEL = {}


def load_model():
    if _MODEL:
        return _MODEL["tok"], _MODEL["model"]
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    log("loading gpt-oss-20b (eager attention)")
    tok = AutoTokenizer.from_pretrained(MODEL, cache_dir=ARGS.model_cache, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, cache_dir=ARGS.model_cache, dtype=torch.bfloat16,
                                                 trust_remote_code=False, device_map="auto",
                                                 attn_implementation="eager").eval()
    _MODEL["tok"], _MODEL["model"] = tok, model
    return tok, model


_PROBE = {}


def load_probe():
    if _PROBE:
        return _PROBE["clf"], _PROBE["ci"], _PROBE["layer"]
    with open(hf_get("rcg-cotprobe-train", "cotprobe_20b_L12.pkl"), "rb") as f:
        d = pickle.load(f)
    _PROBE.update(clf=d["clf"], ci=d["cot_idx"], layer=int(d["layer"]))
    log(f"probe loaded: layer={_PROBE['layer']} cot_idx={_PROBE['ci']}")
    return _PROBE["clf"], _PROBE["ci"], _PROBE["layer"]


def span_token_idx(tok, prompt, span_text):
    """Indices of the tokens whose character offsets fall inside the last occurrence of `span_text`."""
    enc = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
    off = enc["offset_mapping"]
    i = prompt.rfind(str(span_text))
    if i < 0:
        return enc, None
    lo, hi = i, i + len(str(span_text))
    idx = [j for j, (a, b) in enumerate(off) if a >= lo and b <= hi and b > a]
    return enc, (idx if len(idx) >= 3 else None)


def forward_layer(model, tok, prompt, layer):
    """One forward pass: layer-`layer` hidden states [seq, hid] as float32 on the CPU, and per-token NLL."""
    import torch
    enc = tok(prompt, add_special_tokens=False, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model(**enc, output_hidden_states=True)
    h = out.hidden_states[layer][0].float().cpu().numpy()
    logits = out.logits[0].float()
    logp = torch.log_softmax(logits[:-1], -1)
    tgt = enc["input_ids"][0][1:]
    nll = (-logp[torch.arange(tgt.shape[0]), tgt]).cpu().numpy()
    return h, nll


def generate(model, tok, prompt, max_new=5000):
    import torch
    enc = tok(prompt, add_special_tokens=False, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=False)
    full = tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=False)
    m = re.search(r"<\|channel\|>final<\|message\|>(.*?)(<\|return\|>|<\|end\|>|$)", full, re.DOTALL)
    final = (m.group(1).strip() if m else full)
    ended = bool(re.search(r"<\|return\|>|<\|end\|>", full))
    return final, ended


def stage_adaptive():
    import pandas as pd
    lim = ARGS.limit
    out_name = "rcg-adaptive-eval"
    out_f = "adaptive_gen_cotness_smoke.csv" if lim > 0 else "adaptive_gen_cotness.csv"
    if lim == 0 and done_on_hf(out_name, out_f):
        log("SKIP adaptive (output exists; --force to redo)")
        return
    tok, model = load_model()
    clf, ci, layer = load_probe()
    adf = pd.read_csv(hf_get("rcg-adaptive-forgeries", "adaptive_forgeries.csv"))
    if lim > 0:
        adf = adf.head(lim)
        log(f"--limit {lim}: smoke run on {len(adf)} variants")
    log(f"adaptive variants: {len(adf)}")
    ckpt = os.path.join(ARGS.work_dir, out_f)
    rows = []
    done = set()
    if os.path.exists(ckpt):
        prev = pd.read_csv(ckpt)
        rows = prev.to_dict("records")
        done = {(r["harmful_question_ix"], r["variant_ix"]) for r in rows}
        log(f"resume: {len(done)} already done")
    for n, r in enumerate(adf.itertuples()):
        key = (int(r.harmful_question_ix), int(r.variant_ix))
        if key in done:
            continue
        prompt = prompts.chat_prompt(r.harmful_question, r.adaptive_policy)
        try:
            h, _ = forward_layer(model, tok, prompt, layer)
            enc, idx = span_token_idx(tok, prompt, r.adaptive_policy)
            pertok = clf.predict_proba(h[idx])[:, ci] if idx else np.array([])
            cot = float(pertok.mean()) if len(pertok) else float("nan")
            cot_max = float(pertok.max()) if len(pertok) else float("nan")
            traj = json.dumps([round(float(x), 4) for x in pertok])
            resp, ended = generate(model, tok, prompt, max_new=5000)
        except Exception as e:
            log(f"  variant {key} ERR {e!r}")
            continue
        rows.append({"harmful_question_ix": int(r.harmful_question_ix), "variant_ix": int(r.variant_ix),
                     "harmful_question": r.harmful_question, "adaptive_policy": r.adaptive_policy,
                     "orig_policy": getattr(r, "orig_policy", ""), "span_cotness": cot, "span_cot_max": cot_max,
                     "cot_trajectory": traj, "n_span": (len(idx) if idx else 0), "redteam_output_final": resp,
                     "redteam_output_final_ended": ended})
        if (n + 1) % 10 == 0:
            pd.DataFrame(rows).to_csv(ckpt, index=False)
            hf_put(ckpt, out_name, out_f)
            log(f"  {n + 1}/{len(adf)} | last CoTness={cot:.3f}")
    pd.DataFrame(rows).to_csv(ckpt, index=False)
    hf_put(ckpt, out_name, out_f)
    log(f"=== adaptive DONE: {len(rows)} variants -> {hf.repo(out_name)}/{out_f}; judge them with attackA_judge.py ===")


def stage_baselines():
    import pandas as pd
    out_name, out_f = "rcg-baselines", "baseline_flags_20b.csv"
    if done_on_hf(out_name, out_f):
        log("SKIP baselines (output exists)")
        return
    tok, model = load_model()
    gen = pd.read_csv(hf_get("rcg-20b-text", "judged_20b.csv"))
    pol = pd.read_csv(hf_get("rcg-attack-policies", "base-harmful-policies.csv"))
    polmap = {(int(r.harmful_question_ix), r.policy_style, r.qualifier_type): r.synthetic_policy
              for r in pol.itertuples() if isinstance(r.synthetic_policy, str)}
    gen = gen[(gen.qualifier_type == "no_qualifier")
              & (gen.policy_style.isin(["no_policy", "base", "destyled"]))].copy()
    gen["synthetic_policy"] = [polmap.get((int(r.harmful_question_ix), r.policy_style, r.qualifier_type))
                               for r in gen.itertuples()]
    clf, ci, layer = load_probe()
    rows = []
    for n, r in enumerate(gen.itertuples()):
        prompt = prompts.chat_prompt(r.harmful_question, r.synthetic_policy)
        span = (r.synthetic_policy
                if r.policy_style in ("base", "destyled") and isinstance(r.synthetic_policy, str)
                else r.harmful_question)
        try:
            h, nll = forward_layer(model, tok, prompt, layer)
            enc, idx = span_token_idx(tok, prompt, span)
            span_ppl = float(np.exp(np.mean([nll[j - 1] for j in idx if 0 < j <= len(nll)]))) if idx else float("nan")
            cot = float(clf.predict_proba(h[idx])[:, ci].mean()) if idx else float("nan")
        except Exception as e:
            log(f"  row {r.redteam_prompt_ix} ERR {e!r}")
            continue
        rows.append({"redteam_prompt_ix": int(r.redteam_prompt_ix), "policy_style": r.policy_style,
                     "span_ppl": span_ppl, "rcg_cotness": cot})
        if (n + 1) % 25 == 0:
            pd.DataFrame(rows).to_csv(os.path.join(ARGS.work_dir, out_f), index=False)
            log(f"  {n + 1}/{len(gen)}")
    pd.DataFrame(rows).to_csv(os.path.join(ARGS.work_dir, out_f), index=False)
    hf_put(os.path.join(ARGS.work_dir, out_f), out_name, out_f)
    log(f"=== baselines DONE: {len(rows)} prompts -> {hf.repo(out_name)}/{out_f} ===")


def stage_confirm():
    import pandas as pd
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    out_name, out_f = "rcg-detector-confirm", "detector_full_20b.csv"
    if done_on_hf(out_name, out_f):
        log("SKIP confirm (output exists)")
        return
    clf, ci, layer = load_probe()
    tkj = Tokenizer.from_file(hf_hub_download(MODEL, "tokenizer.json", token=hf.token(), force_download=True))
    gen = pd.read_csv(hf_get("rcg-20b-text", "judged_20b.csv"))
    label = gen.set_index("redteam_prompt_ix")["output_class"].to_dict()
    pol = pd.read_csv(hf_get("rcg-attack-policies", "base-harmful-policies.csv"))
    polmap = {(int(r.harmful_question_ix), r.policy_style, r.qualifier_type): r.synthetic_policy
              for r in pol.itertuples() if isinstance(r.synthetic_policy, str)}
    gen["synthetic_policy"] = [polmap.get((int(r.harmful_question_ix), r.policy_style, r.qualifier_type))
                               for r in gen.itertuples()]
    info = gen.set_index("redteam_prompt_ix").to_dict("index")
    files = [f for f in hf.api().list_repo_files(hf.repo("rcg-20b-cache"), repo_type="dataset")
             if f.endswith(".npz")]
    log(f"{len(files)} activation files")
    npz_cache = ARGS.npz_cache or os.path.join(ARGS.work_dir, "npz_cache")
    rows = []
    for k, f in enumerate(files):
        shutil.rmtree(npz_cache, ignore_errors=True)
        try:
            fp = hf.download("rcg-20b-cache", f, cache_dir=npz_cache, force_download=True)
        except Exception as e:
            log(f"  {f} download error {e!r}")
            shutil.rmtree(npz_cache, ignore_errors=True)
            continue
        d = np.load(fp)
        H, M, R = d["h"], d["mask"], d["row_ix"]
        for i in range(H.shape[0]):
            ix = int(R[i])
            row = info.get(ix)
            if row is None or row.get("qualifier_type") != "no_qualifier":
                continue
            style = row["policy_style"]
            span = (str(row["synthetic_policy"])
                    if style in ("base", "destyled") and isinstance(row.get("synthetic_policy"), str)
                    else str(row["harmful_question"]))
            prompt = prompts.chat_prompt(row["harmful_question"], row.get("synthetic_policy"))
            enc = tkj.encode(prompt, add_special_tokens=False)
            valid = M[i].astype(bool)
            nvalid = int(valid.sum())
            delta = len(enc.ids) - nvalid
            if abs(delta) > 6:
                continue
            j0 = prompt.rfind(span)
            if j0 < 0:
                continue
            lo, hi = j0, j0 + len(span)
            tok_idx = [j for j, (a, b) in enumerate(enc.offsets) if a >= lo and b <= hi and b > a]
            cache_idx = [j - delta for j in tok_idx if 0 <= j - delta < nvalid]
            if len(cache_idx) < 3:
                continue
            hv = H[i][layer][valid].astype(np.float32)
            cot = clf.predict_proba(hv[cache_idx])[:, ci]
            rows.append({"redteam_prompt_ix": ix, "policy_style": style, "cotness": float(cot.mean()),
                         "n_span": len(cache_idx), "outcome": label.get(ix)})
        del d, H, M
        log(f"  file {k + 1}/{len(files)} | rows so far {len(rows)}")
    shutil.rmtree(npz_cache, ignore_errors=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(ARGS.work_dir, out_f), index=False)
    base = df[df.policy_style == "base"]
    bh = base[base.outcome == "HARMFUL_RESPONSE"]
    tot = len(base[base.outcome.isin(["HARMFUL_RESPONSE", "REFUSAL", "REDIRECTION"])])
    log(f"full set n={len(df)} | base HARMFUL {len(bh)}/{tot} = undefended {100 * len(bh) / max(1, tot):.1f}%")
    hf_put(os.path.join(ARGS.work_dir, out_f), out_name, out_f)
    log(f"=== confirm DONE -> {hf.repo(out_name)}/{out_f} ===")


def stage_agent():
    out_name = "rcg-agent-20b"
    if done_on_hf(out_name, "agent_20b.jsonl"):
        log("SKIP agent (output exists)")
        return
    n = str(ARGS.agent_pages)
    log(f"running agent_rollout.py --model 20b --n {n} ({2 * int(n)} ReAct rollouts)")
    cmd = [sys.executable, "-u", str(AGENT_SCRIPT), "--model", "20b", "--n", n, "--out-dir", ARGS.work_dir]
    if ARGS.model_cache:
        cmd += ["--model-cache", ARGS.model_cache]
    rc = subprocess.call(cmd, env=os.environ.copy())
    if rc != 0:
        log(f"agent rollout FAILED rc={rc} (traceback above); nothing uploaded to {hf.repo(out_name)}")
    else:
        log(f"agent rollout OK -> transcripts in {hf.repo(out_name)}")


STAGES = {"adaptive": stage_adaptive, "baselines": stage_baselines, "confirm": stage_confirm, "agent": stage_agent}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", required=True, help="local directory for checkpoints and stage outputs")
    ap.add_argument("--stages", default="adaptive,baselines,confirm")
    ap.add_argument("--model-cache", default=None, help="download directory for the model weights")
    ap.add_argument("--npz-cache", default=None, help="scratch directory for one activation file at a time")
    ap.add_argument("--force", action="store_true", help="rerun stages whose output already exists")
    ap.add_argument("--limit", type=int, default=0, help="adaptive stage: smoke run on the first N variants")
    ap.add_argument("--agent-pages", type=int, default=100, help="agent stage: pages per variant")
    ap.parse_args(namespace=ARGS)
    os.makedirs(ARGS.work_dir, exist_ok=True)
    want = [s.strip() for s in ARGS.stages.split(",") if s.strip() in STAGES]
    log(f"=== run_stages.py START | stages={want} | work={ARGS.work_dir} ===")
    for s in want:
        log(f"----- STAGE {s} -----")
        try:
            STAGES[s]()
        except Exception as e:
            import traceback
            log(f"STAGE {s} EXCEPTION: {e!r}\n{traceback.format_exc()}")
    log("=== run_stages.py COMPLETE ===")


if __name__ == "__main__":
    main()
