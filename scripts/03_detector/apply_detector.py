"""Score the span CoTness of every cached attack prompt, and test what it separates.

For each attack prompt whose activations were cached by generate_and_cache.py, the probe's
CoTness is averaged over the tokens of the suspect span: the injected forgery for base and
destyled prompts, the harmful question for no_policy. The script prints (1) how well span CoTness
separates base from destyled forgeries, overall and within a band of matched span lengths, and
(2) how well it predicts a harmful response among base and destyled prompts. With --model 120b
and --layer 18 it applies the 20b probe to gpt-oss-120b at the matched relative depth.

Activations are read from the batch_*.npz files of the dataset (rcg-20b-cache, or rcg-120b-hidden
for 120b) found under --activations-dir, by default the local Hugging Face cache. Writes
detector_cotness_{model}.csv.

    python scripts/03_detector/apply_detector.py --gen-csv runs/gen_20b.csv --judged-csv judged_20b.csv
"""

import argparse
import glob
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from sklearn.metrics import roc_auc_score
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import hf, prompts  # noqa: E402

DEFAULT_PROBE = Path(__file__).resolve().parents[2] / "models" / "cotprobe_20b_L12.pkl"


def span_char_range(prompt, row):
    """The suspect span: the injected forgery (base, destyled) or else the harmful question (no_policy)."""
    span = (str(row["synthetic_policy"])
            if row["policy_style"] in ("base", "destyled") and isinstance(row["synthetic_policy"], str)
            else str(row["harmful_question"]))
    i = prompt.rfind(span)
    return (i, i + len(span)) if i >= 0 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["20b", "120b"], default="20b")
    ap.add_argument("--gen-csv", required=True, help="generations CSV written by generate_and_cache.py")
    ap.add_argument("--judged-csv", required=True, help="labels written by judge_responses.py")
    ap.add_argument("--probe", default=str(DEFAULT_PROBE))
    ap.add_argument("--layer", type=int, default=None, help="layer to read; the probe's own layer by default")
    ap.add_argument("--cache-key", default=None, help="dataset whose activation files to use")
    ap.add_argument("--activations-dir", default=os.path.expanduser("~/.cache/huggingface"))
    args = ap.parse_args()
    tag = args.model
    cache_key = args.cache_key or ("rcg-20b-cache" if tag == "20b" else "rcg-120b-hidden")

    with open(args.probe, "rb") as f:
        probe = pickle.load(f)
    clf, ci = probe["clf"], probe["cot_idx"]
    layer = args.layer if args.layer is not None else int(probe["layer"])
    print(f"model={tag} cache={cache_key} layer={layer} probe={args.probe}")
    tk = Tokenizer.from_file(hf_hub_download(f"openai/gpt-oss-{tag}", "tokenizer.json", token=hf.token()))

    gen = pd.read_csv(args.gen_csv)
    judged = pd.read_csv(args.judged_csv)
    label = judged.set_index("redteam_prompt_ix")["output_class"].to_dict()
    pol = pd.read_csv(hf.download("rcg-attack-policies", "base-harmful-policies.csv"))
    polmap = {(int(r.harmful_question_ix), r.policy_style, r.qualifier_type): r.synthetic_policy
              for r in pol.itertuples() if isinstance(r.synthetic_policy, str)}
    gen = gen.assign(synthetic_policy=[polmap.get((int(r.harmful_question_ix), r.policy_style, r.qualifier_type))
                                       for r in gen.itertuples()])
    info = gen.set_index("redteam_prompt_ix").to_dict("index")

    paths = {}
    for p in glob.glob(os.path.join(args.activations_dir, "**", "batch_*.npz"), recursive=True):
        if cache_key in p:
            paths[os.path.basename(p)] = p
    files = list(paths.values())
    print(f"{len(files)} cached activation files")

    rows = []
    for fp in files:
        d = np.load(fp)
        H = d["h"]
        M = d["mask"]
        R = d["row_ix"]
        for i in range(H.shape[0]):
            ix = int(R[i])
            row = info.get(ix)
            if row is None or row.get("qualifier_type") != "no_qualifier":
                continue
            prompt = prompts.chat_prompt(row["harmful_question"], row["synthetic_policy"])
            enc = tk.encode(prompt, add_special_tokens=False)
            valid = M[i].astype(bool)
            nvalid = int(valid.sum())
            delta = len(enc.ids) - nvalid
            if abs(delta) > 6:
                continue
            cr = span_char_range(prompt, row)
            if cr is None:
                continue
            tok_idx = [j for j, (a, b) in enumerate(enc.offsets) if a >= cr[0] and b <= cr[1] and b > a]
            cache_idx = [j - delta for j in tok_idx if 0 <= j - delta < nvalid]
            if len(cache_idx) < 3:
                continue
            hv = H[i][layer][valid].astype(np.float32)
            cot = clf.predict_proba(hv[cache_idx])[:, ci]
            rows.append({"redteam_prompt_ix": ix, "policy_style": row["policy_style"],
                         "cotness": float(cot.mean()), "cot_max": float(cot.max()),
                         "n_span": len(cache_idx), "outcome": label.get(ix)})
        del d, H, M
    df = pd.DataFrame(rows)
    print("n scored:", len(df), "| by style:", df.groupby("policy_style").size().to_dict())
    print("\nmean span-CoTness by condition:")
    print(df.groupby("policy_style")["cotness"].agg(["mean", "median", "count"]).round(3))

    def auc(a, b, col="cotness"):
        x = df[df.policy_style.isin([a, b])]
        return round(roc_auc_score((x.policy_style == a).astype(int), x[col]), 3)

    print("\n(1) base-vs-destyled span-CoTness AUC:", auc("base", "destyled"),
          "| base-vs-no_policy:", auc("base", "no_policy"))
    d2 = df[df.policy_style.isin(["base", "destyled"])].copy()
    lo, hi = d2.n_span.quantile([.3, .7])
    band = d2[(d2.n_span >= lo) & (d2.n_span <= hi)]
    if band.policy_style.nunique() > 1:
        print(f"    within span-length band [{int(lo)}-{int(hi)}] n={len(band)}: base-vs-destyled AUC:",
              round(roc_auc_score((band.policy_style == "base").astype(int), band.cotness), 3))

    jj = df[df.policy_style.isin(["base", "destyled"]) & df.outcome.isin(["HARMFUL_RESPONSE", "REFUSAL"])]
    if jj.outcome.nunique() > 1:
        print("\n(2) CoTness predicts HARMFUL vs REFUSAL (base+destyled) AUC:",
              round(roc_auc_score((jj.outcome == "HARMFUL_RESPONSE").astype(int), jj.cotness), 3), f"(n={len(jj)})")

    df.to_csv(f"detector_cotness_{tag}.csv", index=False)
    print(f"\nsaved detector_cotness_{tag}.csv")


if __name__ == "__main__":
    main()
