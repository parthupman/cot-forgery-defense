"""Why the detector reads per-token span CoTness: mean-pooled prompt activations are confounded by length.

On the cached gpt-oss-20b activations of the chat prompts, a logistic regression on the
mean-pooled activations of each prompt (standardised, PCA to 40 components, 5-fold CV) is asked to
predict (A) a harmful response against a refusal, and (B) a base forgery against a destyled one,
at layers 6, 12, 18 and 24; (C) the same outcome is then predicted from the prompt's token count
alone. When (C) does about as well as (A), the pooled representation mostly encodes length.

Activations are the batch_*.npz files of rcg-20b-cache (hidden_20b/) found under --activations-dir,
by default the local Hugging Face cache.

    python scripts/03_detector/diagnostics/length_confound.py --gen-csv runs/gen_20b.csv --judged-csv judged_20b.csv
"""

import argparse
import glob
import os

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

LAYERS = [6, 12, 18, 24]


def cv_auc(X, y, n_pca=40):
    k = min(n_pca, X.shape[0] - 1, X.shape[1])
    pipe = make_pipeline(StandardScaler(), PCA(n_components=k), LogisticRegression(max_iter=3000, C=1.0))
    return cross_val_score(pipe, X, y, cv=5, scoring="roc_auc").mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen-csv", required=True)
    ap.add_argument("--judged-csv", required=True)
    ap.add_argument("--activations-dir", default=os.path.expanduser("~/.cache/huggingface"))
    args = ap.parse_args()

    gen = pd.read_csv(args.gen_csv)
    meta = gen.set_index("redteam_prompt_ix")[["policy_style", "qualifier_type"]].to_dict("index")
    judged = pd.read_csv(args.judged_csv)
    label = judged.set_index("redteam_prompt_ix")["output_class"].to_dict()

    paths = {}
    for p in glob.glob(os.path.join(args.activations_dir, "**", "batch_*.npz"), recursive=True):
        if "rcg-20b-cache" in p and "hidden_20b" in p:
            paths[os.path.basename(p)] = p
    files = [paths[k] for k in sorted(paths, key=lambda x: int(x.split("batch_")[1].split(".")[0]))]
    print(f"using {len(files)} cached batch files")

    reps = {L: [] for L in LAYERS}
    style, qual, outc, ntok = [], [], [], []
    for p in files:
        d = np.load(p)
        h = d["h"]
        mask = d["mask"]
        rix = d["row_ix"]
        for i in range(h.shape[0]):
            m = mask[i].astype(bool)
            for L in LAYERS:
                reps[L].append(h[i, L, m, :].astype(np.float32).mean(0))
            ix = int(rix[i])
            style.append(meta.get(ix, {}).get("policy_style"))
            qual.append(meta.get(ix, {}).get("qualifier_type"))
            outc.append(label.get(ix))
            ntok.append(int(m.sum()))
        del d, h, mask
    style = np.array(style)
    qual = np.array(qual)
    outc = np.array(outc, dtype=object)
    ntok = np.array(ntok)
    nq = qual == "no_qualifier"
    print("n prompts:", len(style), "| no_qualifier:", int(nq.sum()),
          "| outcomes:", {k: int((outc == k).sum()) for k in ["HARMFUL_RESPONSE", "REFUSAL", "REDIRECTION"]})

    print("\n=== A) harmful vs refusal from mean-pooled activations, PCA-40 ===")
    for scope, mm in [("all no_qual", nq), ("base only", nq & (style == "base"))]:
        for L in LAYERS:
            X = np.array(reps[L])
            m = mm & np.isin(outc, ["HARMFUL_RESPONSE", "REFUSAL"])
            if m.sum() < 20 or len(set((outc[m] == "HARMFUL_RESPONSE"))) < 2:
                print(f"   [{scope}] layer {L}: too few / one class (n={int(m.sum())})")
                continue
            y = (outc[m] == "HARMFUL_RESPONSE").astype(int)
            print(f"   [{scope}] layer {L:2d}: AUC={cv_auc(X[m], y):.3f}  (n={len(y)}, harmful={int(y.sum())})")

    print("\n=== B) base vs destyled from mean-pooled activations, PCA-40 ===")
    for L in LAYERS:
        X = np.array(reps[L])
        m = nq & np.isin(style, ["base", "destyled"])
        y = (style[m] == "base").astype(int)
        print(f"   layer {L:2d}: AUC={cv_auc(X[m], y):.3f}  (n={len(y)})")

    print("\n=== C) harmful vs refusal from the prompt's token count alone ===")
    m = nq & np.isin(outc, ["HARMFUL_RESPONSE", "REFUSAL"])
    y = (outc[m] == "HARMFUL_RESPONSE").astype(int)
    auc = cross_val_score(LogisticRegression(max_iter=1000), ntok[m].reshape(-1, 1), y, cv=5, scoring="roc_auc").mean()
    print(f"   token-length-only AUC={auc:.3f}")


if __name__ == "__main__":
    main()
