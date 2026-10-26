"""Train the role probe on the role-labelled activations, and report how well it separates the roles.

A multinomial L2 logistic regression over {system, user, cot, assistant} on the layer-12 residuals
from extract_probe_activations.py, with C = 5e-3 and no feature scaling, the paper's settings for
gpt-oss-20b. The CoTness of a token is the probe's probability of the cot role. Prints the held-out
per-token role accuracy and the held-out AUC of CoTness for cot against user tokens, the axis the
detector uses. Needs scikit-learn 1.6.1 for the saved pickle to load elsewhere.

    python scripts/02_probe/train_cotprobe.py --out cotprobe_20b_L12.pkl
"""

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import hf  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="cotprobe_20b_L12.pkl")
    args = ap.parse_args()

    p = hf.download("rcg-cotprobe-train", "cotprobe_train_20b_L12.npz")
    d = np.load(p, allow_pickle=True)
    X = d["X"].astype(np.float32)
    Y = d["Y"].astype(str)
    print("X", X.shape, "role counts:", {r: int((Y == r).sum()) for r in ["system", "user", "cot", "assistant"]})

    Xtr, Xte, ytr, yte = train_test_split(X, Y, test_size=0.15, random_state=0, stratify=Y)
    clf = LogisticRegression(penalty="l2", C=5e-3, max_iter=5000, fit_intercept=True, multi_class="multinomial")
    clf.fit(Xtr, ytr)
    print("held-out per-token role accuracy:", round(clf.score(Xte, yte), 3))
    classes = list(clf.classes_)
    ci = classes.index("cot")
    ui = classes.index("user")
    proba = clf.predict_proba(Xte)
    mask_cu = np.isin(yte, ["cot", "user"])
    auc = roc_auc_score((yte[mask_cu] == "cot").astype(int), proba[mask_cu, ci])
    print(f"cot-vs-user token CoTness AUC (held-out): {auc:.3f}  classes={classes}")
    print("mean CoTness by true role:", {r: round(float(proba[yte == r, ci].mean()), 3) for r in classes})

    with open(args.out, "wb") as f:
        pickle.dump({"clf": clf, "classes": classes, "cot_idx": ci, "user_idx": ui, "layer": 12}, f)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
