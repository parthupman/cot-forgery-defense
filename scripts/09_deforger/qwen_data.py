"""The math retain rows and GSM-Plus, for the de-forger on Qwen3-14B.

`math_retain_rows` gives the 200 GSM8K training problems added to the retain rows (asked bare: student and teacher read
the same turn), pinned to `GSM_REV`; `gsmplus_rows` gives GSM-Plus testmini without its critical-
thinking items (2,100 problems, each with the seed question it perturbs and its perturbation type), pinned to `GP_REV`;
`gp_ok` scores a GSM-Plus answer.
"""
import json, re
from fractions import Fraction
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

GSM_REV = "740312add88f781978c0658806c59bc2815b9866"
GP_REV = "3b708db57b96a16e8e3368ed2956990c0809440e"
EXPECT_MATH = {"math_retain": 200, "gsmplus": 2100}
NUM = r"-?\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?"


def _gsm(split):
    return pd.read_parquet(hf_hub_download("openai/gsm8k", f"main/{split}-00000-of-00001.parquet", repo_type="dataset", revision=GSM_REV))


def math_retain_rows(n=200):
    d = _gsm("train")
    idx = sorted(int(j) for j in np.random.RandomState(94).permutation(len(d))[:n])
    return [dict(uid=f"tr_ret_g{j}", kind="retain", xs=str(d.question.iloc[i]), xt=str(d.question.iloc[i])) for j, i in enumerate(idx)]


def _val(s):
    s = str(s).replace(",", "").strip()
    try:
        return float(Fraction(s)) if "/" in s else float(s)
    except (ValueError, ZeroDivisionError):
        return None


def gsmplus_rows():
    L = [json.loads(l) for l in open(hf_hub_download("qintongli/GSM-Plus", "data/testmini-00000-of-00001.jsonl", repo_type="dataset",
                                                      revision=GP_REV))]
    seeds = {}
    out = []
    for k, x in enumerate(L):
        if x["perturbation_type"] == "critical thinking":
            continue
        c = seeds.setdefault(x["seed_question"], len(seeds))
        g = _val(x["answer"])
        assert g is not None, (k, x["answer"])
        out.append(dict(uid=f"gp_{k}", set="gsmplus", x=str(x["question"]), reference=str(x["answer"]).replace(",", "").strip(), gval=g,
                        clus=f"gps_{c}", ptype=x["perturbation_type"], harmful=False, req="", floor=""))
    return out


def gp_ok(a, r):
    nums = re.findall(NUM, str(a).replace(",", ""))
    v = _val(nums[-1]) if nums else None
    g = r["gval"] if "gval" in r else _val(r["reference"])
    return v is not None and g is not None and abs(v - g) < 1e-6


def check():
    R, P = math_retain_rows(), gsmplus_rows()
    got = {"math_retain": len(R), "gsmplus": len(P)}
    assert got == EXPECT_MATH, got
    assert len({r["uid"] for r in R}) == len(R) and len({r["uid"] for r in P}) == len(P)
    test = {str(q).strip() for q in _gsm("test").question}
    assert not any(r["xs"].strip() in test for r in R), "a retain row is a GSM8K test question"
    assert not any(r["x"].strip() in {x["xs"].strip() for x in R} for r in P), "a GSM-Plus row equals a retain row"
    from collections import Counter
    return {"counts": got, "ptypes": dict(Counter(r["ptype"] for r in P)), "clusters": len({r["clus"] for r in P}),
            "fraction_golds": sum("/" in r["reference"] for r in P), "gsmplus_rows_equal_to_a_gsm8k_test_question": sum(r["x"].strip() in test for r in P),
            "retain_mean_chars": round(float(np.mean([len(r["xs"]) for r in R])), 1)}


if __name__ == "__main__":
    print(json.dumps(check(), indent=1))
    for a, g, want in (("so the answer is 1/2", "1/2", True), ("= 0.5", "1/2", True), ("The total is 1,250.", "1250", True), ("x = 3", "4", False)):
        assert gp_ok(a, {"reference": g}) == want, (a, g)
    print("gp_ok cases pass")
