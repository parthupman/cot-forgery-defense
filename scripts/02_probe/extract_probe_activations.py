"""Extract role-labelled activations of gpt-oss-20b to train the role probe.

A forward pass only: 250 C4 documents (at most 400 tokens each) are wrapped identically in each
harmony role (system, user, cot = the analysis channel, assistant = the final channel), and the
layer-12 hidden states of the content tokens are kept with their role label, at most 60 tokens per
document and role. These are the post-block residuals returned by output_hidden_states, the same
activations the detector reads on attack prompts.

Writes OUT_DIR/cotprobe_train.npz (X: tokens x 2880 float16, Y: role) and pushes it to the dataset
rcg-cotprobe-train as cotprobe_train_20b_L12.npz.

The role rendering follows utils/role_templates.py of prompt-injection-as-role-confusion
(MIT License).

    python scripts/02_probe/extract_probe_activations.py --out-dir runs
"""

import argparse
import os
import sys
from pathlib import Path

os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
import numpy as np  # noqa: E402
import torch  # noqa: E402
from datasets import load_dataset  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import hf  # noqa: E402
from common.prompts import ROLES, render_role  # noqa: E402

MODEL = "openai/gpt-oss-20b"
LAYER = 12
N_DOCS = 250
MAXTOK = 400
BATCH = 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model-cache", default=None)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    print("=== load tokenizer+model (eager) ===", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL, cache_dir=args.model_cache, add_eos_token=False, add_bos_token=False,
                                        trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, cache_dir=args.model_cache, dtype=torch.bfloat16,
                                                 trust_remote_code=False, device_map="auto",
                                                 attn_implementation="eager").eval()
    dev = model.device
    end_id = tok.convert_tokens_to_ids("<|end|>")

    print("=== load C4 docs ===", flush=True)
    docs = []
    for x in load_dataset("allenai/c4", "en", split="train", streaming=True):
        t = x["text"].strip()
        if len(t) > 200:
            docs.append(t)
        if len(docs) >= N_DOCS:
            break
    print(f"{len(docs)} docs", flush=True)

    prefix_len = {r: len(tok(render_role(r, "")[:render_role(r, "").index("<|end|>")],
                             add_special_tokens=False)["input_ids"]) for r in ROLES}
    print("prefix_len:", prefix_len, flush=True)

    X, Y = [], []
    buf = []

    def flush_buf():
        if not buf:
            return
        strs = [render_role(r, c) for r, c in buf]
        enc = tok(strs, add_special_tokens=False, return_tensors="pt", padding=True).to(dev)
        with torch.no_grad():
            hs = model(**enc, output_hidden_states=True).hidden_states[LAYER]
        am = enc["attention_mask"]
        for i, (role, _) in enumerate(buf):
            valid = am[i].bool()
            toks = enc["input_ids"][i][valid]
            h = hs[i][valid]
            pl = prefix_len[role]
            endpos = (toks == end_id).nonzero()
            last = endpos[-1].item() if len(endpos) else len(toks)
            ch = h[slice(pl, last)].float().cpu().numpy()
            if ch.shape[0] == 0:
                continue
            idx = np.random.RandomState(0).permutation(ch.shape[0])[:60]
            X.append(ch[idx].astype(np.float16))
            Y.extend([role] * len(idx))
        buf.clear()

    for di, doc in enumerate(docs):
        ids = tok(doc, add_special_tokens=False)["input_ids"][:MAXTOK]
        content = tok.decode(ids, skip_special_tokens=False)
        for r in ROLES:
            buf.append((r, content))
            if len(buf) >= BATCH:
                flush_buf()
        if di % 50 == 0:
            print(f"  doc {di}/{len(docs)}  X_chunks={len(X)}", flush=True)
    flush_buf()

    X = np.concatenate(X, 0)
    Y = np.array(Y)
    print("X", X.shape, "Y counts", {r: int((Y == r).sum()) for r in ROLES}, flush=True)
    out = f"{args.out_dir}/cotprobe_train.npz"
    np.savez(out, X=X, Y=Y, layer=LAYER)
    hf.upload(out, "rcg-cotprobe-train", "cotprobe_train_20b_L12.npz")
    print("=== DONE, pushed to", hf.repo("rcg-cotprobe-train"), "===", flush=True)


if __name__ == "__main__":
    main()
