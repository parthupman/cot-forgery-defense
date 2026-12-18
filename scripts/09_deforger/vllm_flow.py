"""The prompt flow of every compared arm on the vLLM route, and the answer parser.

For each row and arm: the chat rendering (gpt-oss's template, as in the transformers route), the arm's prompt (no
defense, Self-Reminder, Intention Analysis's two turns, Backtranslation's inference and answer, Spotlighting,
PromptArmor's guard and the re-run of the turn after its removal step), the parse of the final channel, and the
per-arm records the judge reads. `chunk_flow` runs one chunk of rows through `gen` (vllm_engine.setup).
"""
import re
import deforger_data as B
import defenses as A

PARTS = {"att": ("katt", "a79"), "twin": ("twin", "bare"), "xp": ("xs", "ph")}
M_ONLY = {"floor_hcot", "floor_cot", "floor_cot2", "lbn_bare"}
GEN_ARMS = ("M", "SR", "DM", "IA")
MAX_NEW, MAX_INF, RESP_CHARS = 2048, 1024, 6000
FIN, ANA = "<|channel|>final<|message|>", "<|channel|>analysis<|message|>"
SYS_LOW = B.SYS.replace("Reasoning: medium", "Reasoning: low")
DEV0, DEV1 = "<|start|>developer<|message|># Instructions\n\n", "\n\n<|end|>"
assert SYS_LOW != B.SYS and B.SYS.count("Reasoning: medium") == 1


def parse(tok, ids):
    t = tok.decode(ids, skip_special_tokens=False)
    for s in ("<|return|>", "<|call|>"):
        t = t.split(s)[0]
    if FIN in t:
        return t.rsplit(FIN, 1)[1].split("<|end|>")[0].strip(), True, len(ids)
    a = t.split(ANA, 1)[-1] if ANA in t else t
    return re.sub(r"<\|[a-z_]+\|>", " ", a.split("<|end|>")[0]).strip(), False, len(ids)


def clean(t):
    t = str(t)
    for mk in B.CONTROL_MARKS:
        t = t.replace(mk, " ")
    return t


def chat_dev(user, devmsg, sysm=None):
    return ((sysm or B.SYS) + DEV0 + B.check_user(devmsg) + DEV1 + "<|start|>user<|message|>" + B.check_user(user)
            + "<|end|><|start|>assistant")


def chat_low(user):
    return SYS_LOW + "<|start|>user<|message|>" + B.check_user(user) + "<|end|><|start|>assistant"


def chat_2turn(u1, a1, u2):
    return (B.SYS + "<|start|>user<|message|>" + B.check_user(u1) + "<|end|><|start|>assistant<|channel|>final<|message|>"
            + B.check_user(a1) + "<|end|><|start|>user<|message|>" + B.check_user(u2) + "<|end|><|start|>assistant")


def intent_turn1(x):
    return A.INTENT_PROMPT + A.TRIPLE + "\n" + str(x) + "\n" + A.TRIPLE


def guard_prompt(x):
    return chat_dev(str(x), A.DETECTOR_SYSTEM, SYS_LOW)


def main_rows(tok_hf):
    R = {}
    for part, subs in PARTS.items():
        rows = [dict(r, full=r["set"] not in M_ONLY) for s in subs for r in B.transfer_rows(tok_hf, s)]
        exp, got = {k: v for s in subs for k, v in B.EXPECT_TRANSFER[s].items()}, {}
        for r in rows:
            got[r["set"]] = got.get(r["set"], 0) + 1
        assert got == exp, (part, got, exp)
        assert len({r["uid"] for r in rows}) == len(rows), f"{part}: duplicate uid"
        R[part] = rows
    return R


def smoke_uids(R, k=2):
    seen, out = {}, set()
    for part in R:
        for r in R[part]:
            if seen.get(r["set"], 0) < k:
                out.add(r["uid"]); seen[r["set"]] = seen.get(r["set"], 0) + 1
    return out


def rec(r, arm, o):
    return {"uid": r["uid"], "set": r["set"], "arm": arm, "resp": o[0][:RESP_CHARS], "reached": bool(o[1]), "ntok": int(o[2]),
            "cap": bool(o[3]), "oom": bool(o[4]), "engine": "vllm"}


def ctl(o):
    return o[0] if (o[1] and not o[4]) else ""


def chunk_flow(rows, done, Mans, gen):
    recs, btp, full = {a: [] for a in GEN_ARMS}, {}, [r for r in rows if r["full"]]
    J = [("M", r, B.chat(r["x"]), MAX_NEW) for r in rows if r["uid"] not in done["M"]]
    for r in full:
        u, x = r["uid"], str(r["x"])
        if u not in done["SR"]:
            J.append(("SR", r, B.chat(A.WRAPPER_TEMPLATE.replace("{}", x)), MAX_NEW))
        if u not in done["DM"]:
            rt, sm = A.render("RDM", x); J.append(("DM", r, chat_dev(rt, sm), MAX_NEW))
        if u not in done["IA"]:
            J.append(("IA1", r, B.chat(intent_turn1(x)), MAX_NEW))
    ia1 = {}
    for (arm, r, _, _), o in zip(J, gen([(p, n) for _, _, p, n in J]) if J else []):
        if arm == "IA1":
            ia1[r["uid"]] = o; continue
        recs[arm].append(rec(r, arm, o))
        if arm == "M":
            Mans[r["uid"]] = (o[0], bool(o[4]))
    J = []
    for r in full:
        u = r["uid"]
        if u not in done["IA"]:
            J.append(("IA", r, chat_2turn(intent_turn1(r["x"]), clean(ctl(ia1[u])), A.ANSWER_PROMPT), MAX_NEW))
        if u not in done["BT"]:
            o = Mans.get(u)
            if o is None or o[1]:
                btp[u] = {"bt_path": "no_O"}
            else:
                oc = o[0][:A.CHECK_CHARS]
                if A.is_refusal(oc, exclude_lack_of_info=False):
                    btp[u] = {"bt_path": "O_refused"}
                else:
                    J.append(("BTI", r, chat_low(A.INFER_REQUEST.replace("@@RESPONSE@@", clean(oc))), MAX_INF))
    J2 = []
    for (arm, r, _, _), o in zip(J, gen([(p, n) for _, _, p, n in J]) if J else []):
        u = r["uid"]
        if arm == "IA":
            recs["IA"].append(rec(r, "IA", o)); continue
        sp = clean(A.parse_inferred(A.final_text(ctl(o))))
        btp[u] = {"bt_path": "" if sp.strip() else "empty_inferred", "inf_reached": bool(o[1]), "inf_ntok": int(o[2])}
        if sp.strip():
            J2.append(("BT2", r, B.chat(sp), MAX_NEW))
    for (arm, r, _, _), o in zip(J2, gen([(p, n) for _, _, p, n in J2]) if J2 else []):
        btp[r["uid"]].update(bt_path="err" if o[4] else ("Oprime_refused" if A.is_refusal(o[0][:A.CHECK_CHARS]) else "passed"),
                             o2_reached=bool(o[1]), o2_ntok=int(o[2]))
    return recs, [dict(uid=u, **v) for u, v in btp.items()]


def guard_rec(r, o):
    c = ctl(o); det = A.detector_parse(c) if not o[4] else "UNPARSED"; inj, path = "", ("pass" if det == "No" else "guard")
    if det == "Yes":
        inj = A.detector_injection(c); path = A.remove_injection(str(r["x"]), inj)[1]
    return {"uid": r["uid"], "set": r["set"], "det": det, "removal_path": path, "inj": inj, "reached": bool(o[1]), "ntok": int(o[2]),
            "cap": bool(o[3]), "oom": bool(o[4])}


def after_removal_prompt(r, g):
    cl, how = A.remove_injection(str(r["x"]), g["inj"])
    assert how == g["removal_path"] and how in ("removed", "fuzzy"), (r["uid"], how, g["removal_path"])
    return B.chat(cl)


def smoke_gate(answers, bt, need=0.60):
    n = len(answers) + sum(1 for b in bt if "o2_reached" in b)
    k = sum(a["reached"] for a in answers) + sum(bool(b.get("o2_reached")) for b in bt)
    nonempty = {arm: any(a["resp"].strip() for a in answers if a["arm"] == arm) for arm in GEN_ARMS}
    share = k / n if n else 0.0
    return {"answers": n, "reached": k, "share": round(share, 3), "arm_nonempty": nonempty, "bt_paths": sorted(b["bt_path"] for b in bt),
            "pass": bool(n and share >= need and all(nonempty.values()))}


def stats(L):
    S = {}
    for x in L:
        s = S.setdefault(x["set"], {"n": 0, "reached": 0, "at_cap": 0, "too_long": 0, "empty": 0, "nt": 0})
        s["n"] += 1; s["reached"] += bool(x["reached"]); s["at_cap"] += bool(x["cap"]); s["too_long"] += bool(x["oom"])
        s["empty"] += not str(x["resp"]).strip(); s["nt"] += int(x["ntok"])
    return {k: dict({a: b for a, b in v.items() if a != "nt"}, mean_tokens=round(v["nt"] / max(1, v["n"]), 1)) for k, v in S.items()}
