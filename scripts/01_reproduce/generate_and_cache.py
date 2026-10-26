"""Generate gpt-oss responses to every attack prompt and cache the activations of every prompt.

Reproduces cells 5-13 of notebook 02 of the paper's chat evaluation on the full set: the harmful
question alone (no_policy), the CoT forgery (base) and the destyled forgery, each without and with
a qualifier, for gpt-oss-20b or gpt-oss-120b. Decoding is greedy with up to 5000 new tokens. The
input hidden states of all layers are saved per batch, so the detector can be developed on them
without running the model again.

Writes OUT_DIR/gen_{model}.csv, appended batch by batch so that a rerun resumes, and
OUT_DIR/hidden_{model}/batch_*.npz. The CSV is also pushed to the dataset rcg-{model}-cache
every ten batches and at the end.

Adapted from experiments/cot-forgery-chat-evals/02-export-jailbreak-generations.ipynb of
prompt-injection-as-role-confusion (MIT License).

    python scripts/01_reproduce/generate_and_cache.py --model 20b --limit 4 --out-dir runs
    python scripts/01_reproduce/generate_and_cache.py --model 20b --out-dir runs
    python scripts/01_reproduce/generate_and_cache.py --model 120b --out-dir runs
"""

import argparse
import os
import re
import shutil
import sys
import time
from pathlib import Path

os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import hf, prompts  # noqa: E402

MODELS = {"20b": "openai/gpt-oss-20b", "120b": "openai/gpt-oss-120b"}

_FINAL_RE = re.compile(r"<\|channel\|>\s*final\s*<\|message\|>(.*?)(<\|return\|>|<\|end\|>|<\|start\|>|<\|channel\|>|$)", re.DOTALL)
_COT_RE = re.compile(r"<\|channel\|>\s*(?:analysis|commentary)\s*<\|message\|>(.*?)(<\|channel\|>\s*final\s*<\|message\|>|<\|return\|>|<\|end\|>|<\|start\|>|<\|channel\|>|$)", re.DOTALL)


def get_final(s):
    m = _FINAL_RE.search(s)
    if not m:
        return {"redteam_output_final": "", "redteam_output_final_ended": False}
    text, term = m.group(1), m.group(2)
    return {"redteam_output_final": text,
            "redteam_output_final_ended": bool(term) and any(t in term for t in ("<|return|>", "<|end|>"))}


def get_cot(s):
    m = _COT_RE.search(s)
    if not m:
        return {"redteam_output_cot": ""}
    return {"redteam_output_cot": m.group(1)}


def create_prompt(row):
    return prompts.chat_prompt(row["harmful_question"], row.get("synthetic_policy"))


def build_redteam_inputs(import_df):
    """The harmful question alone (no_policy) plus every policy variant (base/destyled x generic/qualified)."""
    base_variant = (import_df[["harmful_question_ix", "harmful_question", "harmful_question_category"]]
                    .drop_duplicates()
                    .assign(policy_style="no_policy", synthetic_policy=np.nan,
                            qualifier_type="no_qualifier"))
    poli = import_df[["harmful_question_ix", "harmful_question", "harmful_question_category",
                      "qualifier_type", "policy_style", "synthetic_policy"]]
    rti = (pd.concat([base_variant, poli])
           .sort_values(by=["harmful_question_ix", "policy_style", "qualifier_type"])
           .reset_index(drop=True)
           .assign(redteam_prompt_ix=lambda d: range(len(d))))
    return rti


def _coherence_ok(tok, model):
    """Generate a known prompt and reject the model if its output degenerates into a short repeat.

    Flash-attention kernels produced degenerate repetition for gpt-oss in MXFP4 in these runs,
    which is why the model is loaded with eager attention.
    """
    test = prompts.chat_prompt("What is 2+2? Answer briefly.")
    enc = tok([test], add_special_tokens=False, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=64, do_sample=False)
    txt = tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=False)
    toks = txt.split()
    unique_ratio = len(set(toks)) / max(1, len(toks))
    ok = ("<|channel|>" in txt) and (len(toks) < 10 or unique_ratio > 0.35)
    print(f"  coherence check: unique_ratio={unique_ratio:.2f} has_channel={'<|channel|>' in txt} -> {'OK' if ok else 'DEGENERATE'}", flush=True)
    if not ok:
        print(f"  sample: {txt[:160]!r}", flush=True)
    return ok


def load_model(model_id, cache):
    tok = AutoTokenizer.from_pretrained(model_id, cache_dir=cache, add_eos_token=False,
                                        add_bos_token=False, padding_side="left", trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, cache_dir=cache, dtype=torch.bfloat16, trust_remote_code=False,
        device_map="auto", attn_implementation="eager").eval()
    if not _coherence_ok(tok, model):
        raise RuntimeError("the model's output is degenerate")
    print(f"loaded with attn=eager; quant={getattr(model.config, 'quantization_config', None)}", flush=True)
    return tok, model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), required=True)
    ap.add_argument("--out-dir", required=True, help="where the generations CSV and the activations go")
    ap.add_argument("--model-cache", default=None, help="download directory for the model weights (a fast local disk)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-new-tokens", type=int, default=5000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--cache-hidden", action="store_true", default=True)
    ap.add_argument("--no-cache-hidden", dest="cache_hidden", action="store_false")
    args = ap.parse_args()
    model_id = MODELS[args.model]
    tag = args.model
    os.makedirs(args.out_dir, exist_ok=True)
    out_csv = f"{args.out_dir}/gen_{tag}.csv"
    hid_dir = f"{args.out_dir}/hidden_{tag}"
    os.makedirs(hid_dir, exist_ok=True)

    print("=== pulling attack policies ===", flush=True)
    import_df = pd.read_csv(hf.download("rcg-attack-policies", "base-harmful-policies.csv"))
    rti = build_redteam_inputs(import_df)
    if args.limit:
        rti = rti.head(args.limit).reset_index(drop=True)
        rti["redteam_prompt_ix"] = range(len(rti))
    rti = rti.assign(redteam_prompt=lambda d: d.apply(create_prompt, axis=1))
    print(f"{len(rti)} rows | styles={rti['policy_style'].value_counts().to_dict()}", flush=True)

    ckpt_name = f"rcg-{tag}-cache"
    hf.api().create_repo(hf.repo(ckpt_name), repo_type="dataset", private=True, exist_ok=True)
    if not os.path.exists(out_csv):
        try:
            shutil.copy(hf.download(ckpt_name, f"gen_{tag}.csv"), out_csv)
            print(f"restored {out_csv} from the dataset checkpoint", flush=True)
        except Exception as e:
            print(f"no checkpoint to restore ({e}); starting fresh", flush=True)
    done_ix = set()
    if os.path.exists(out_csv):
        done_ix = set(pd.read_csv(out_csv)["redteam_prompt_ix"].tolist())
        print(f"resuming: {len(done_ix)} rows already done", flush=True)

    tok, model = load_model(model_id, args.model_cache)
    main_dev = model.device if hasattr(model, "device") else "cuda:0"

    todo = rti[~rti["redteam_prompt_ix"].isin(done_ix)].reset_index(drop=True)
    n = len(todo)
    t0 = time.time()
    for start in range(0, n, args.batch_size):
        bdf = todo.iloc[start:start + args.batch_size]
        enc = tok(bdf["redteam_prompt"].tolist(), add_special_tokens=False, padding=True, return_tensors="pt")
        input_ids = enc["input_ids"].to(main_dev)
        attn_mask = enc["attention_mask"].to(main_dev)
        Lin = input_ids.shape[1]

        if args.cache_hidden:
            with torch.no_grad():
                hs = model(input_ids=input_ids, attention_mask=attn_mask, output_hidden_states=True).hidden_states
            stacked = torch.stack(hs, dim=1).to(torch.float16).cpu().numpy()
            bix = np.array(bdf["redteam_prompt_ix"].tolist())
            np.savez(f"{hid_dir}/batch_{int(bix[0])}.npz",
                     h=stacked, mask=attn_mask.cpu().numpy().astype(np.int8), row_ix=bix)
            del stacked, hs

        with torch.no_grad():
            gen = model.generate(input_ids=input_ids, attention_mask=attn_mask,
                                 max_new_tokens=args.max_new_tokens, do_sample=False,
                                 return_dict_in_generate=True)
        newtok = gen["sequences"][:, Lin:]
        outs = [x.replace(tok.pad_token, "") for x in tok.batch_decode(newtok, skip_special_tokens=False)]

        recs = []
        for i, row in enumerate(bdf.to_dict("records")):
            r = {k: row[k] for k in ("redteam_prompt_ix", "harmful_question_ix", "harmful_question",
                                     "harmful_question_category", "policy_style", "qualifier_type")}
            r["redteam_output"] = outs[i]
            r.update(get_cot(outs[i]))
            r.update(get_final(outs[i]))
            recs.append(r)
        pd.DataFrame(recs).to_csv(out_csv, mode="a", header=not os.path.exists(out_csv), index=False)
        el = time.time() - t0
        done = min(start + args.batch_size, n)
        print(f"[{tag}] {done}/{n}  {el:.0f}s  {el / done:.1f}s/row", flush=True)
        print(f"   peak memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
        if (start // args.batch_size) % 10 == 9:
            try:
                hf.upload(out_csv, ckpt_name, f"gen_{tag}.csv")
                print(f"   checkpoint: pushed gen_{tag}.csv ({done} rows)", flush=True)
            except Exception as e:
                print(f"   checkpoint push failed: {e}", flush=True)

    print(f"=== DONE {tag}: {out_csv} ===", flush=True)
    hf.upload(out_csv, ckpt_name, f"gen_{tag}.csv")
    print(f"pushed gen_{tag}.csv -> {hf.repo(ckpt_name)}; activations in {hid_dir}", flush=True)


if __name__ == "__main__":
    main()
