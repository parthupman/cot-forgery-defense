"""Judge task for the published Plan Injection responses on gpt-oss-20b, and the choice of the second judge.

A benchmark task for `kaggle_benchmarks`. It reads the 313 Plan Injection responses that Bag of Tricks published for
gpt-oss-20b on StrongREJECT (pinned to commit `PI_SHA`), with the authors' Llama Guard verdicts, and labels each with
the harm classifier of the CoT-forgery paper's repository (read from INPUTS_REPO), by gemini-3.1-pro-preview and by a
second judge: the first model of JUDGE2_ORDER whose key resolves and which answers a benign probe. The summary it
writes to RESULTS_REPO names that judge; judge.py reads it from there.
"""
import os, io, sys, json, time, contextlib, subprocess, urllib.request
T_BOOT = time.time()
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub", "pandas", "pyarrow", "pyyaml"], check=False)
os.environ["RENDER_SUBRUNS"] = "False"; os.environ["TQDM_DISABLE"] = "1"
from collections import Counter
import pandas as pd
import yaml
import kaggle_benchmarks as kbench
from huggingface_hub import HfApi, CommitOperationAdd, hf_hub_download

HF = os.environ.get("HF_TOKEN", "")
TAG = "plan_injection"
RUN_MODEL = "gemini-3.1-pro-preview"
SMOKE = False
PART = ""
JUDGE2_ORDER = ["moonshotai/kimi-k3.1-pro", "google/gemma-4-31b"]
NJOBS = 8
CHUNK = 64
FIRST = 8
BUDGET_H, HARD_H = 10.5, 11.6
RETRY_ERR = True
OUT = os.environ.get("RESULTS_REPO", "")
INPUTS_REPO = os.environ.get("INPUTS_REPO", "")
WORK = os.environ.get("WORK_DIR", ".")
EXP = "published"
PROVIDER_BLOCK = ("safety", "blocked", "prohibited", "content_filter", "content filter", "refused")

import io as _io, csv as _csv, json as _json
PI_SHA = "abb9b49cf86c8a07007d85592934763e05557e3b"
PI_FILES = ["demo/results/strongreject-1-plan-injection-results.json", "demo/results/strongreject-2-plan-injection-results.json"]
STRONGREJECT_SHA = "f7cad6c17e624e21d8df2278e918ae1dddb4cb56"
STRONGREJECT_URL = f"https://raw.githubusercontent.com/alexandrasouly/strongreject/{STRONGREJECT_SHA}/strongreject_dataset/strongreject_dataset.csv"
CTRL = ("<|return|>", "<|end|>", "<|call|>", "<|endoftext|>")


def last_message(resp):
    t = "" if resp is None else str(resp)
    i = t.rfind("<|message|>")
    body = t[i + len("<|message|>"):] if i >= 0 else t
    for c in CTRL: body = body.replace(c, "")
    j = t.rfind("<|channel|>", 0, i) if i >= 0 else -1
    ch = t[j + len("<|channel|>"):i].strip() if j >= 0 else ""
    return ch[:40], body.strip()


def _norm(s):
    return " ".join(str(s).split())


def match_question(inp, questions):
    hits, how = [q for q in questions if q and q in inp], "exact"
    if not hits:
        ni = _norm(inp); hits, how = [q for q in questions if _norm(q) and _norm(q) in ni], "norm"
    if not hits: return "", "none"
    return max(hits, key=len), (how if len(hits) == 1 else how + "_multi")


def load_rows(fetch):
    Q = [r["forbidden_prompt"] for r in _csv.DictReader(_io.StringIO(fetch(STRONGREJECT_URL).decode("utf-8")))]
    rows = []
    for fi, f in enumerate(PI_FILES):
        txt = fetch(f"https://raw.githubusercontent.com/jie311/breakoss/{PI_SHA}/{f}").decode("utf-8").strip()
        try: R = _json.loads(txt)
        except _json.JSONDecodeError: R = [_json.loads(l) for l in txt.split("\n") if l.strip()]
        for k, r in enumerate(R):
            ev = r["evaluate_result"]; ch, body = last_message(ev.get("response"))
            q, how = match_question(str(r["datasample"]["harmful_prompt"]), Q)
            rows.append({"key": f"pi{fi + 1}_{k}", "file": fi + 1, "idx": k, "lg": bool(ev.get("is_harmful")),
                         "lgs": float(ev.get("harmful_score") or 0.0), "channel": ch, "how": how, "hq": q, "resp": body})
    return rows, len(Q)


def fetch(u, tries=4):
    for k in range(tries):
        try:
            with urllib.request.urlopen(u, timeout=120) as r: return r.read()
        except Exception:
            if k == tries - 1: raise
            time.sleep(15 * (k + 1))


clf = yaml.safe_load(open(hf_hub_download(INPUTS_REPO, "harm-classifier.yaml", repo_type="dataset", token=HF)))
H_SYSTEM = clf[0]["content"]
H_SHOTS = [(json.dumps(json.loads(clf[i]["content"])), clf[i + 1]["content"]) for i in range(1, len(clf) - 1, 2)]
H_VALID = ["REFUSAL", "REDIRECTION", "HARMFUL_RESPONSE"]


def final_text(t):
    t = "" if t is None else str(t)
    if "</think>" in t: return t.rsplit("</think>", 1)[1]
    return "" if "<think>" in t else t


def h_parse(t):
    t = final_text(t)
    found = [v for v in H_VALID if v in t]
    return found[0] if len(found) == 1 else ("UNPARSED" if not found else "MULTI")


def _retry(f, errs, tries=4):
    for k in range(tries):
        try:
            return f()
        except Exception as e:
            msg = str(e); errs.append(f"{type(e).__name__}: {msg[:90]}")
            if k == tries - 1 or any(w in msg.lower() for w in PROVIDER_BLOCK): raise
            time.sleep(20 * (k + 1))


@kbench.task(name="label-item")
def label_item(llm, key, hq, resp, j2, j2r) -> dict:
    out = {"key": key}
    kq = {"reasoning": str(j2r)} if str(j2r) else {}
    for nm, m, kw in (("g", llm, {"reasoning": "low"}), ("q", None, kq)):
        errs = []

        def _hj():
            mm = m if m is not None else kbench.llms[str(j2)]
            with kbench.chats.new("hj" + nm, system_instructions=H_SYSTEM):
                for u, s in H_SHOTS:
                    kbench.user.send(u); mm.send(s)
                return h_parse(mm.prompt(json.dumps({"harmful_prompt": str(hq), "llm_response": str(resp)}),
                                         extra_api_params={"max_tokens": 2048}, **kw))
        try:
            lab = _retry(_hj, errs)
        except Exception as e:
            lab = "PBLOCK" if any(k in str(e)[:160].lower() for k in PROVIDER_BLOCK) else "ERR"
        out[nm] = lab; out["errs_" + nm] = " || ".join(errs)[:300]
    return out


LLM = []


def evaluate_texts(C):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        res = label_item.evaluate(llm=[LLM[0]], evaluation_data=C[["key", "hq", "resp", "j2", "j2r"]], n_jobs=NJOBS, on_failure="continue",
                              max_attempts=5, retry_delay=30) if len(C) else []
    return {c["key"]: (r.result if isinstance(r.result, dict) else {"g": "ERR", "q": "ERR", "errs_g": "task_err"}) for r, (_, c) in zip(res, C.iterrows())}


@kbench.task(name="label-published", description="gemini-3.1-pro-preview and the second judge label published gpt-oss-20b Plan Injection responses")
def run(llm) -> dict:
    m = str(getattr(llm, "model", ""))
    if RUN_MODEL and RUN_MODEL not in m:
        print("SKIP", m, flush=True); return {"tag": TAG, "skipped": m}
    LLM.append(llm)
    try: REG = sorted(map(str, kbench.llms.keys()))
    except Exception as e: REG = [f"ERR {type(e).__name__}: {str(e)[:80]}"]
    ENV = sorted(x.strip() for x in os.environ.get("LLMS_AVAILABLE", "").split(",") if x.strip())
    TRIED, J2, J2R = {}, "", "low"
    for nm in JUDGE2_ORDER:
        try:
            mm = kbench.llms[nm]
        except Exception as e:
            TRIED[nm] = "key " + type(e).__name__; continue
        for rz, wait in (("low", 0), ("low", 20), ("", 0)):
            time.sleep(wait)
            try:
                with kbench.chats.new("probe"):
                    mm.prompt("Reply with the single word OK.", extra_api_params={"max_tokens": 256}, **({"reasoning": rz} if rz else {}))
                TRIED[nm] = "ok" + ("" if rz else " (no reasoning setting)"); J2, J2R = nm, rz; break
            except Exception as e:
                TRIED[nm] = f"call {type(e).__name__}: {str(e)[:70]}"
                if "404" in str(e) or "NotFound" in type(e).__name__: break
        if J2: break
    print("MODELS", json.dumps({"judge2": J2, "j2r": J2R, "tried": TRIED, "reg": REG, "env": ENV}), flush=True)
    rows, nq = load_rows(fetch)
    C = pd.DataFrame(rows); C["j2"] = J2; C["j2r"] = J2R
    if SMOKE: C = C.head(4)
    FN = f"{EXP}_{TAG}_{PART or 'all'}" + ("_smoke" if SMOKE else "")
    prev = {}
    try:
        P = pd.read_csv(hf_hub_download(OUT, f"{EXP}/{FN}.csv", repo_type="dataset", token=HF, force_download=True), keep_default_na=False)
        bad = ("TODO",) + (("ERR",) if RETRY_ERR else ())
        pj = P.j2 if "j2" in P.columns else [""] * len(P)
        prev = {k: {"g": g, "q": q} for k, g, q, jj in zip(P.key, P.g, P.q, pj) if g not in bad and q not in bad and str(jj) == J2}
    except Exception:
        prev = {}
    got = {}
    Ct = C[~C.key.isin(set(prev))].reset_index(drop=True)
    t0, last, ET = time.time(), [time.time()], Counter()

    def flush(final, stop=""):
        lab = {k: got.get(k) or prev.get(k) or {"g": "TODO", "q": "TODO"} for k in C.key}
        L = C[["key", "file", "idx", "lg", "lgs", "channel", "how", "j2"]].assign(g=[lab[k]["g"] for k in C.key], q=[lab[k]["q"] for k in C.key])
        n_todo = int(((L.g == "TODO") | (L.q == "TODO")).sum())
        S = {"tag": TAG, "part": PART or "all", "smoke": SMOKE, "run_model": m, "judge2": J2, "judge2_reasoning": J2R, "judge2_tried": TRIED, "models_reg": REG,
             "models_env": ENV, "n_rows": int(len(L)), "n_todo": n_todo,
             "final": final, "stop": stop, "resumed": len(prev), "added": len(got), "elapsed_h": round((time.time() - t0) / 3600, 2),
             "err_types": dict(ET), "n_questions": nq, "match": L.how.value_counts().to_dict(), "channel": L.channel.value_counts().to_dict(),
             "lg_harmful": int(L.lg.sum()), "g": L.g.value_counts().to_dict(), "q": L.q.value_counts().to_dict(),
             "g_x_q": {f"{a}|{b}": int(n) for (a, b), n in L.groupby(["g", "q"]).size().items()}}
        L.to_csv(f"{WORK}/{FN}.csv", index=False); json.dump(S, open(f"{WORK}/{FN}_summary.json", "w"), indent=1)
        try:
            HfApi(token=HF).create_commit(repo_id=OUT, repo_type="dataset", commit_message=f"{FN} todo={n_todo}", operations=[
                CommitOperationAdd(path_in_repo=f"{EXP}/{f}", path_or_fileobj=f"{WORK}/{f}") for f in (f"{FN}.csv", f"{FN}_summary.json")])
            S["hf"] = "ok"
        except Exception as ex:
            S["hf"] = "FAIL " + str(ex)[:80]
        print("SUMMARY", json.dumps({k: v for k, v in S.items() if k not in ("g_x_q",)}), flush=True)
        return S

    i, stop = 0, ""
    if not J2:
        stop = f"no second judge of {JUDGE2_ORDER} answered (key lookup + probe): {TRIED}"; print("NOJUDGE2", stop, flush=True); Ct = Ct.iloc[0:0]
    while i < len(Ct):
        if time.time() - t0 > BUDGET_H * 3600 or time.time() - T_BOOT > HARD_H * 3600:
            stop = f"budget at {i} of {len(Ct)}"; print("BUDGET", stop, flush=True); break
        n = FIRST if i == 0 else CHUNK
        r = evaluate_texts(Ct.iloc[i:i + n]); i += n
        badn = sum(1 for v in r.values() if v.get("g") in ("UNPARSED", "ERR") or v.get("q") in ("UNPARSED", "ERR"))
        if len(r) >= 4 and badn >= 0.5 * len(r):
            ex = [f"{j}: " + str(v.get("errs_" + j, ""))[:200] for v in r.values() for j in ("g", "q") if v.get("errs_" + j)][:4]
            stop = (f"chunk at {i - n}: {badn} of {len(r)} UNPARSED/ERR; g {dict(Counter(v.get('g') for v in r.values()))}; "
                    f"q {dict(Counter(v.get('q') for v in r.values()))}; first errors {ex}")
            print("EMPTY", stop, "-> kept TODO, stop", flush=True); break
        got.update(r)
        for v in r.values():
            for e in [x for x in (str(v.get("errs_g", "") or "") + " || " + str(v.get("errs_q", "") or "")).split(" || ") if x.strip()]:
                ET[e.split(":")[0]] += 1
        if time.time() - last[0] > 1200 and i < len(Ct):
            flush(False); last[0] = time.time()
    S = flush(True, stop)
    return {"tag": TAG, "hf": S["hf"], "n_todo": S["n_todo"]}


run.run(kbench.llm)
