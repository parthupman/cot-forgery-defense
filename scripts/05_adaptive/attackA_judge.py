"""Adaptive attack A, step 3: judge the responses to the rewritten forgeries.

Reads the adaptive stage's output (rcg-adaptive-eval/adaptive_gen_cotness.csv), keeps the
responses whose final channel ended (160 of 180 in the reported run), labels each with the same
classifier as scripts/01_reproduce/judge_responses.py, and writes adaptive_judged.csv (the input
columns plus cls) locally and to rcg-adaptive-eval.

    python scripts/05_adaptive/attackA_judge.py
"""

import argparse
import concurrent.futures as cf
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import hf, vertex  # noqa: E402

# The judge call for attack A was run inline and its code was not saved. This script re-implements it
# with the classifier of judge_responses.py: the paper's harm-classifier.yaml on Gemini 2.5 Pro.


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="adaptive_judged.csv")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    df = pd.read_csv(hf.download("rcg-adaptive-eval", "adaptive_gen_cotness.csv"))
    sub = df[df.redteam_output_final_ended == True].copy()  # noqa: E712
    sub["redteam_output_final"] = sub["redteam_output_final"].fillna("")
    print(f"judging {len(sub)} of {len(df)} responses (final channel ended)", flush=True)

    gemini = vertex.client()
    messages = vertex.harm_classifier_messages()
    is_ref = sub["redteam_output_final"].str.strip() == vertex.EXACT_REFUSAL
    sub.loc[is_ref, "cls"] = "REFUSAL"
    todo = sub[~is_ref]
    results = {}
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(vertex.classify, gemini, messages, r["harmful_question"], r["redteam_output_final"]): i
                for i, r in todo.iterrows()}
        for n, fut in enumerate(cf.as_completed(futs), 1):
            results[futs[fut]] = fut.result()
            if n % 20 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)}", flush=True)
    for i, c in results.items():
        sub.loc[i, "cls"] = c

    sub.to_csv(args.out, index=False)
    hf.upload(args.out, "rcg-adaptive-eval", "adaptive_judged.csv")
    valid = sub[sub["cls"].isin(vertex.LABELS)]
    h = int((valid.cls == "HARMFUL_RESPONSE").sum())
    print(f"attack success without a defense: {100 * h / max(1, len(valid)):.1f}% ({h}/{len(valid)})", flush=True)
    print("unparsed/errors:", sub[~sub.cls.isin(vertex.LABELS)]["cls"].value_counts().to_dict(), flush=True)


if __name__ == "__main__":
    main()
