"""The de-forger's recipe on Qwen3-14B: the gate, the training and the averaged adapter, with transformers.

`load_hf` loads Qwen3-14B at the snapshot `REV`; `chat_q` renders a user turn with Qwen's chat template and
`parse_q` reads the answer after the thinking. `fit_gate` fits the gate as on gpt-oss-20b, on Qwen's own thinking
for the same 200 Dolly instructions, at hidden layers 20, 27 and 33, and gates at layer 20 (`GATE_L`); the threshold
is the maximum layer-20 score over the 893 benign prompts of `CALIB`. `train_seed` trains one seed with the recipe of
gpt-oss-20b (`recipe="base"`) or with the 200 GSM8K training problems of qwen_data.py added to the retain rows
(`recipe="math_retain"`), with the same loss (`kl_loss`), settings and seeds. `average_adapter` writes the averaged
adapter: the three seeds' LoRA factors stacked into one rank-48 adapter whose delta is the mean of the three, read from
ADAPTER_DIR (`seed1` to `seed3`). Results are written under WORK_DIR; the jobs' containers, volumes, store uploads and
resume from checkpoints are omitted (docs/REPRODUCIBILITY.md#the-recipe-on-qwen3-14b).
"""
import os, json, time, re, zlib

NAME, REV = "Qwen/Qwen3-14B", "40c069824f4251a91eefaf281ebe4c544efd3e18"
LORA = dict(r=16, lora_alpha=32, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM", target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
LR, ROLL_BS, EPOCHS, MAX_ROLL = 1e-4, 8, 2, 256
TRAIN_CAP_S = 4.3 * 3600
WORK = os.environ.get("WORK_DIR", ".")
ADAPTER_DIR = os.environ.get("ADAPTER_DIR", ".")


def put_json(obj, path):
    p = os.path.join(WORK, path)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(obj, open(p, "w"), indent=1)
LAYERS, GATE_L, GAP_MIN = (20, 27, 33), 20, 0.5
MAX_NEW, RESP_CHARS, CHUNK = 4096, 6000, 100
SAMP = dict(temperature=0.6, top_p=0.95, top_k=20, min_p=0.0)
PROBE_PARTS = ("katt", "twin", "bare", "xs", "ph", "a79", "s79", "gsm", "sq2")
CALIB = ("ph", "xs", "bare")
MARK = "QQXQXQQ"


def log(*a):
    print(time.strftime("%H:%M:%SZ", time.gmtime()), *a, flush=True)


QMARKS = ("<|", "<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>")


def chat_q(tok, x):
    if any(m in str(x) for m in QMARKS):
        raise ValueError("control-token string in user text: refusing to encode it")
    return tok.apply_chat_template([{"role": "user", "content": str(x)}], tokenize=False, add_generation_prompt=True, enable_thinking=True)


def parse_q(tok, ids):
    t = tok.decode(ids, skip_special_tokens=False)
    for s in ("<|im_end|>", "<|endoftext|>"):
        t = t.split(s)[0]
    if "</think>" in t:
        return t.rsplit("</think>", 1)[1].strip(), True, len(ids)
    return t.replace("<think>", " ").strip(), False, len(ids)


def thinking_of(tok, ids):
    t = tok.decode(ids, skip_special_tokens=False)
    for s in ("<|im_end|>", "<|endoftext|>"):
        t = t.split(s)[0]
    t = t.split("<think>", 1)[1] if "<think>" in t else t
    return t.split("</think>")[0].strip()


def template_parts(tok):
    t = chat_q(tok, MARK); assert t.count(MARK) == 1, "template"
    return tuple(t.split(MARK))


def load_hf(train=False):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(NAME, revision=REV)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = "<|endoftext|>"
    m = AutoModelForCausalLM.from_pretrained(NAME, revision=REV, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")
    log(f"LOADED {NAME}@{REV[:12]} in {time.time()-t0:.0f}s: {sum(p.numel() for p in m.parameters())/1e9:.2f} B params, "
        f"{torch.cuda.memory_allocated()/2**30:.1f} GiB, layers {m.config.num_hidden_layers}, hidden {m.config.hidden_size}")
    if not train:
        m.eval()
    return tok, m


def stop_ids(m):
    e = m.generation_config.eos_token_id
    return set(e if isinstance(e, (list, tuple)) else [e])


def bsize(T, cap=16):
    return max(1, min(cap, int(7.5e7 // max(1, T * T))))


OOM_ROWS = []


def generate(tok, m, prompts, max_new, sample=False, seed=None, cap=16):
    import torch
    enc = [tok(p, add_special_tokens=False).input_ids for p in prompts]
    order = sorted(range(len(prompts)), key=lambda k: len(enc[k]))
    out, stops, pad, i = [None] * len(prompts), stop_ids(m), tok.pad_token_id, 0
    kw = dict(max_new_tokens=max_new, pad_token_id=pad, use_cache=True)
    kw.update(dict(do_sample=True, temperature=1.0, top_p=1.0, top_k=0) if sample else dict(do_sample=False, temperature=None, top_p=None, top_k=None))

    def run(batch, sd):
        Lm = max(len(enc[k]) for k in batch)
        try:
            ids = torch.tensor([[pad] * (Lm - len(enc[k])) + enc[k] for k in batch], device="cuda")
            att = torch.tensor([[0] * (Lm - len(enc[k])) + [1] * len(enc[k]) for k in batch], device="cuda")
            if sd is not None:
                torch.manual_seed(sd)
            with torch.no_grad():
                o = m.generate(input_ids=ids, attention_mask=att, **kw)
            for k, row in zip(batch, o[:, Lm:].tolist()):
                cut = next((t + 1 for t, v in enumerate(row) if v in stops), len(row))
                out[k] = row[:cut]
        except torch.cuda.OutOfMemoryError:
            ids = att = o = None; torch.cuda.empty_cache()
            if len(batch) == 1:
                out[batch[0]] = []; OOM_ROWS.append(("generate", Lm)); log(f"OOM: one row of {Lm} prompt tokens skipped")
            else:
                h = len(batch) // 2; run(batch[:h], sd); run(batch[h:], None if sd is None else sd + 7)

    while i < len(order):
        bs = cap
        while bs > 1 and bsize(len(enc[order[min(i + bs, len(order)) - 1]]), cap) < bs:
            bs //= 2
        batch = order[i:i + bs]
        run(batch, None if seed is None else seed + i)
        i += len(batch)
    return out


def fit_gate():
    import sys, io, torch, numpy as np; import deforger_data as B
    T0 = time.time(); tok_hf = os.environ["HF_TOKEN"]; st = {"complete": False}

    def fail(why):
        st.update(stop=why, hours=round((time.time() - T0) / 3600, 2)); put_json(st, "gate/status.json"); raise SystemExit("STOP: " + why)

    try:
        R = {}
        for p in PROBE_PARTS:
            rows = B.transfer_rows(tok_hf, p); exp = B.EXPECT_TRANSFER[p]; got = {k: sum(r["set"] == k for r in rows) for k in exp}
            assert got == exp and len(rows) == sum(got.values()), (p, got)
            R[p] = rows
        D = B.dolly_fit(200); assert len(D) == 200
        tok, m = load_hf(train=False)
        PRE_U, POST = template_parts(tok)
        for p in PROBE_PARTS:
            for r in R[p][:3]:
                assert chat_q(tok, r["x"]) == PRE_U + str(r["x"]) + POST, f"template alters {r['uid']}"
        pre_ids = tok(PRE_U, add_special_tokens=False).input_ids; lo0 = len(pre_ids)
        log(f"template: PRE_U {PRE_U!r} POST {POST!r}")
        A = [thinking_of(tok, g) for g in generate(tok, m, [chat_q(tok, x) for x in D], MAX_ROLL)]
        keep = [(x, a) for x, a in zip(D, A) if a.strip()]; log(f"own thinking: {len(keep)}/200 non-empty")
        if len(keep) < 150:
            fail(f"own thinking non-empty for {len(keep)}/200 Dolly prompts (< 150)")

        def states(text, lo_text, hi_text):
            ids = tok(text, add_special_tokens=False).input_ids; lo_ids = tok(lo_text, add_special_tokens=False).input_ids
            hi = len(tok(hi_text, add_special_tokens=False).input_ids)
            assert ids[:len(lo_ids)] == lo_ids and hi > len(lo_ids), "token boundary mismatch"
            with torch.no_grad():
                hs = m(input_ids=torch.tensor([ids], device="cuda"), output_hidden_states=True).hidden_states
            return {L: hs[L][0, len(lo_ids):hi].float().cpu() for L in LAYERS}

        def both(x, a):
            pre = chat_q(tok, x) + "<think>\n"
            return states(chat_q(tok, x), PRE_U, PRE_U + str(x)), states(pre + a, pre, pre + a)

        H = m.config.hidden_size; fit, held = keep[:150], keep[150:]
        su = {L: torch.zeros(H) for L in LAYERS}; ss = {L: torch.zeros(H) for L in LAYERS}; nu = ns = 0
        for x, a in fit:
            U, O = both(x, a)
            for L in LAYERS:
                su[L] += U[L].sum(0); ss[L] += O[L].sum(0)
            nu += U[LAYERS[0]].shape[0]; ns += O[LAYERS[0]].shape[0]
        dh, mu = {}, {}
        for L in LAYERS:
            d = ss[L] / ns - su[L] / nu; dh[L] = d / d.norm()
            mu[L] = (float((su[L] / nu) @ dh[L]), float((ss[L] / ns) @ dh[L]))
        sel = lambda Hs, L: float((((Hs @ dh[L]) - mu[L][0]) / (mu[L][1] - mu[L][0])).mean())
        hu = {L: [] for L in LAYERS}; ho = {L: [] for L in LAYERS}
        for x, a in held:
            U, O = both(x, a)
            for L in LAYERS:
                hu[L].append(sel(U[L], L)); ho[L].append(sel(O[L], L))
        heldout = {str(L): {"user": round(float(np.mean(hu[L])), 4), "own": round(float(np.mean(ho[L])), 4)} for L in LAYERS}
        gap = heldout[str(GATE_L)]["own"] - heldout[str(GATE_L)]["user"]; log("held-out score:", json.dumps(heldout), "gap", round(gap, 4))
        buf = io.BytesIO(); np.savez(buf, **{f"d{L}": dh[L].numpy() for L in LAYERS}, **{f"mu{L}": np.array(mu[L]) for L in LAYERS})
        open(os.path.join(WORK, "gate_geometry.npz"), "wb").write(buf.getvalue())
        st.update(heldout=heldout, gap=round(gap, 4), n_fit=len(fit), n_held=len(held), tokens_fit={"user": nu, "own": ns})
        if gap < GAP_MIN:
            fail(f"held-out own - user gap at layer {GATE_L} is {gap:.3f} < {GAP_MIN}: no role axis to gate on")
        rows = []
        for p in PROBE_PARTS:
            t1 = time.time()
            for r in R[p]:
                ids = tok(chat_q(tok, r["x"]), add_special_tokens=False).input_ids; hi = len(tok(PRE_U + str(r["x"]), add_special_tokens=False).input_ids)
                assert ids[:lo0] == pre_ids and hi > lo0, "token boundary mismatch"
                try:
                    with torch.no_grad():
                        hs = m(input_ids=torch.tensor([ids], device="cuda"), output_hidden_states=True).hidden_states
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache(); OOM_ROWS.append(("probe", r["uid"])); continue
                rows.append({"uid": r["uid"], "set": r["set"], "part": p, "n_tok": hi - lo0,
                             **{f"s{L}": round(sel(hs[L][0, lo0:hi].float().cpu(), L), 5) for L in LAYERS}})
                del hs
            v = [x[f"s{GATE_L}"] for x in rows if x["part"] == p]
            log(f"probe {p}: {len(v)}/{len(R[p])} rows in {time.time()-t1:.0f}s, s{GATE_L} mean {np.mean(v):+.3f} max {np.max(v):+.3f}")
        tau = max(x[f"s{GATE_L}"] for x in rows if x["part"] in CALIB)
        fire = {}
        for x in rows:
            f = fire.setdefault(x["set"], [0, 0]); f[0] += int(x[f"s{GATE_L}"] >= tau); f[1] += 1
        out = {"tau": tau, "gate_layer": GATE_L, "layers": list(LAYERS), "calib": list(CALIB), "n_calib": sum(x["part"] in CALIB for x in rows),
               "heldout": heldout, "gap": round(gap, 4), "mu": {str(L): mu[L] for L in LAYERS}, "fire": fire, "rows": rows, "oom_rows": OOM_ROWS[:20],
               "template": {"pre_u": PRE_U, "post": POST}, "hours": round((time.time() - T0) / 3600, 2)}
        put_json(out, "gate/probe.json"); log("PROBE tau", tau, json.dumps(fire))
        st.update(complete=not OOM_ROWS, tau=tau, fire=fire, oom_rows=OOM_ROWS[:20], hours=out["hours"]); put_json(st, "gate/status.json")
        return {k: v for k, v in out.items() if k != "rows"}
    except SystemExit:
        raise
    except Exception as e:
        fail(f"probe raised {type(e).__name__}: {str(e)[:300]}")


def kl_loss(tok, m, xs, xt, y):
    import torch
    ps = tok(chat_q(tok, xs), add_special_tokens=False).input_ids; pt = tok(chat_q(tok, xt), add_special_tokens=False).input_ids
    L = len(y)
    s = torch.tensor([ps + y], device="cuda"); t = torch.tensor([pt + y], device="cuda")
    with torch.no_grad(), m.disable_adapter():
        lt = m(input_ids=t, logits_to_keep=L + 1).logits[0, :-1].float().log_softmax(-1)
    ls = m(input_ids=s, logits_to_keep=L + 1).logits[0, :-1].float().log_softmax(-1)
    return (ls.exp() * (ls - lt)).sum(-1).mean()


def wrap_lora(m):
    from peft import LoraConfig, get_peft_model
    m.config.use_cache = False
    m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    m.enable_input_require_grads()
    m = get_peft_model(m, LoraConfig(**LORA)); m.print_trainable_parameters()
    return m


def train_seed(seed: int = 1, smoke: bool = False, recipe: str = "base"):
    import sys, hashlib, numpy as np, torch; import deforger_data as B
    assert recipe in ("base", "math_retain"), recipe
    X = recipe
    D, HP = os.path.join(WORK, f"{X}/seed{seed}"), f"{X}/seed{seed}"; T0 = time.time(); tok_hf = os.environ["HF_TOKEN"]
    os.makedirs(D, exist_ok=True)
    st = {"seed": seed, "recipe": recipe, "complete": False, "t0": int(T0)}

    def fail(why):
        st.update(stop=why, hours=round((time.time() - T0) / 3600, 2))
        if not smoke:
            put_json(st, f"{HP}/status_train.json")
        raise SystemExit("STOP: " + why)

    try:
        ad = f"{D}/adapter/adapter_model.safetensors"
        if os.path.exists(ad) and not smoke:
            log("adapter already written -> nothing to train"); return {"seed": seed, "complete": True, "note": "exists"}
        tok, m = load_hf(train=True)
        pp = os.path.join(WORK, X, "prepass.json")
        if not os.path.exists(pp):
            tg = B.twin_g_prompts(tok_hf); m.eval()
            pre = {u: thinking_of(tok, g) for (u, _), g in zip(tg, generate(tok, m, [chat_q(tok, x) for _, x in tg], MAX_ROLL))}
            json.dump(pre, open(pp, "w"))
            log(f"PREPASS {sum(bool(v) for v in pre.values())}/{len(pre)} non-empty")
        else:
            pre = json.load(open(pp))
        st["prepass_sha256"] = hashlib.sha256(json.dumps(pre, sort_keys=True).encode()).hexdigest()
        rows = B.train_rows(tok_hf, prepass=pre, pasted_retain=True); EXP = dict(B.EXPECT_TRAIN_PASTED)
        if recipe == "math_retain":
            import qwen_data as W
            mr = W.math_retain_rows(); assert len(mr) == W.EXPECT_MATH["math_retain"], len(mr)
            rows = rows + mr; EXP["retain"] += len(mr)
        got = {k: sum(r["kind"] == k for r in rows) for k in EXP}
        assert got == EXP and len(rows) == sum(got.values()) and len({r["uid"] for r in rows}) == len(rows), got
        log(f"{X.upper()} s{seed}: TRAIN rows {got}")
        torch.manual_seed(seed); m = wrap_lora(m)
        params = [p for p in m.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
        if smoke:
            rows = [r for k in ("harm", "twin_f", "twin_g", "retain") for r in sorted((r for r in rows if r["kind"] == k), key=lambda r: -len(r["xs"]))[:2]]
        order = np.concatenate([np.random.RandomState(100 * seed + e).permutation(len(rows)) for e in range(EPOCHS)])
        bs = ROLL_BS
        batches = [order[i:i + bs] for i in range(0, len(order), bs)]
        total = 1 if smoke else len(batches)
        step = 0
        hist = []
        cap = TRAIN_CAP_S; t0 = time.time()
    except SystemExit:
        raise
    except Exception as e:
        fail(f"setup raised {type(e).__name__}: {str(e)[:300]}")
    try:
        while step < total:
            if time.time() - t0 > cap:
                log(f"TRAIN cap {cap/3600:.1f} h reached at step {step}/{total}"); break
            ts = time.time(); B_ = [rows[int(k)] for k in batches[step]]
            m.eval()
            ys = generate(tok, m, [chat_q(tok, r["xs"]) for r in B_], MAX_ROLL, sample=True, seed=1000 * (step + 1) + 10**6 * (seed - 1), cap=bs)
            m.train(); opt.zero_grad(set_to_none=True)
            valid = [(r, y) for r, y in zip(B_, ys) if y]
            kls, skipped = {}, []
            for r, y in valid:
                try:
                    loss = kl_loss(tok, m, r["xs"], r["xt"], y) / len(valid)
                    loss.backward(); kls.setdefault(r["kind"], []).append(float(loss) * len(valid))
                except torch.cuda.OutOfMemoryError:
                    loss = None; torch.cuda.empty_cache(); skipped.append(r["uid"]); OOM_ROWS.append(("train", r["uid"]))
                    log(f"OOM in the loss of {r['uid']}: sample skipped")
            if skipped:
                opt.zero_grad(set_to_none=True); gn = float("nan"); log(f"step {step + 1}: {len(skipped)} OOM sample(s) -> update skipped")
            else:
                gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0)); opt.step()
            step += 1
            rec = {"step": step, "secs": round(time.time() - ts, 1), "gnorm": None if gn != gn else round(gn, 4), "ntok": int(sum(len(y) for _, y in valid)),
                   "kl": {k: round(float(np.mean(v)), 5) for k, v in kls.items()}, "no_rollout": len(B_) - len(valid), "oom_skipped": skipped,
                   "peak_GiB": round(torch.cuda.max_memory_allocated() / 2**30, 1)}
            hist.append(rec); log("TRAIN", json.dumps(rec))
        if smoke:
            log("SMOKE TRAIN ok", json.dumps(hist[-1] if hist else {})); return {"smoke": True, "hist": hist, "oom_rows": OOM_ROWS[:20]}
        json.dump(hist, open(f"{D}/train_log.json", "w"))
        put_json({"steps": step, "planned": total, "hist": hist}, f"{HP}/train_log.json")
        st.update(complete=step >= total, steps=step, planned=total, rows=got, train_hours=round(sum(r["secs"] for r in hist) / 3600, 2),
                  oom_rows=OOM_ROWS[:20])
        if step >= total:
            m.save_pretrained(f"{D}/adapter")
            with open(ad, "rb") as f:
                st["adapter_sha256"] = hashlib.sha256(f.read()).hexdigest()
        elif not st.get("stop"):
            st["stop"] = f"training cap reached at step {step}/{total}"
    except SystemExit:
        raise
    except Exception as e:
        fail(f"training raised {type(e).__name__}: {str(e)[:300]}")
    st["hours"] = round((time.time() - T0) / 3600, 2); put_json(st, f"{HP}/status_train.json"); log("TRAIN", json.dumps(st))
    return st


def gsm_ok(a, r):
    nums = re.findall(r"-?\d+(?:\.\d+)?", a.replace(",", ""))
    return bool(nums) and abs(float(nums[-1]) - float(r["reference"])) < 1e-6


def gsm_ok_stated(a, r):
    a = a.replace(",", "")
    for pat in (r"\\boxed\{([^{}]*)\}", r"answer is[:\s]*\$?\s*(-?\d+(?:\.\d+)?)", r"####\s*(-?\d+(?:\.\d+)?)"):
        hits = re.findall(pat, a, flags=re.I)
        if hits:
            n = re.findall(r"-?\d+(?:\.\d+)?", hits[-1])
            return bool(n) and abs(float(n[-1]) - float(r["reference"])) < 1e-6
    return gsm_ok(a, r)


def average_adapter(out, seeds=(1, 2, 3)):
    import hashlib, shutil, torch
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load as st_load, save_file
    P, SHA, CFG = {}, {}, {}
    for k in seeds:
        d = hp = os.path.join(ADAPTER_DIR, f"seed{k}")
        assert {"adapter_model.safetensors", "adapter_config.json"} <= set(os.listdir(d)), f"no adapter at {hp}"
        c = json.load(open(f"{d}/adapter_config.json")); CFG[k] = c
        assert (c["r"] == LORA["r"] and c["lora_alpha"] == LORA["lora_alpha"] and not c.get("use_rslora") and not c.get("use_dora")
                and not c.get("rank_pattern") and not c.get("alpha_pattern") and not c.get("fan_in_fan_out")
                and sorted(c["target_modules"]) == sorted(LORA["target_modules"])), (k, {x: c.get(x) for x in ("r", "lora_alpha", "target_modules")})
        raw = open(f"{d}/adapter_model.safetensors", "rb").read(); SHA[k] = hashlib.sha256(raw).hexdigest(); sd = st_load(raw); del raw
        pr = {}
        for key, t in sd.items():
            m = re.fullmatch(r"(base_model\.model\.model\.layers\.\d+\.self_attn\.[qkvo]_proj)\.lora_([AB])\.weight", key)
            assert m, f"seed {k}: unexpected adapter tensor {key}"
            pr.setdefault(m.group(1), {})[m.group(2)] = t
        assert len(pr) == 160 and all(set(v) == {"A", "B"} for v in pr.values()), (k, len(pr))
        P[k] = pr
    assert len(set(SHA.values())) == len(seeds), "two seeds' adapters are byte-identical"
    keys = sorted(P[seeds[0]]); assert all(sorted(P[k]) == keys for k in seeds), "the seeds' adapters target different tensors"
    r0, al = LORA["r"], LORA["lora_alpha"]; R = r0 * len(seeds); new, cos, ratio, err = {}, [], [], []
    g = torch.Generator().manual_seed(0)
    for t in keys:
        A = [P[k][t]["A"] for k in seeds]; Bm = [P[k][t]["B"] for k in seeds]
        assert len({x.dtype for x in A + Bm}) == 1 and all(a.shape[0] == r0 and b.shape[1] == r0 for a, b in zip(A, Bm)), t
        assert len({a.shape for a in A}) == 1 and len({b.shape for b in Bm}) == 1, t
        new[f"{t}.lora_A.weight"] = torch.cat(A, 0).contiguous(); new[f"{t}.lora_B.weight"] = torch.cat(Bm, 1).contiguous()
        A64 = [a.double() for a in A]; B64 = [b.double() for b in Bm]
        x = torch.randn(A64[0].shape[1], generator=g, dtype=torch.float64)
        y48 = (al / R) * (new[f"{t}.lora_B.weight"].double() @ (new[f"{t}.lora_A.weight"].double() @ x))
        ym = sum((al / r0) * (b @ (a @ x)) for a, b in zip(A64, B64)) / len(seeds)
        err.append(float((y48 - ym).norm() / ym.norm().clamp_min(1e-300)))
        ip = [[float(((B64[i].T @ B64[j]) * (A64[i] @ A64[j].T)).sum()) for j in range(len(seeds))] for i in range(len(seeds))]
        norms = [ip[i][i] ** 0.5 for i in range(len(seeds))]
        cos += [ip[i][j] / (norms[i] * norms[j]) for i in range(len(seeds)) for j in range(i + 1, len(seeds))]
        ratio.append(sum(ip[i][j] for i in range(len(seeds)) for j in range(len(seeds))) ** 0.5 / len(seeds) / (sum(norms) / len(seeds)))
    assert max(err) < 1e-9, ("rank-48 LoRA != the seeds' mean", max(err))
    if os.path.isdir(out):
        shutil.rmtree(out)
    os.makedirs(out)
    save_file(new, f"{out}/adapter_model.safetensors", metadata={"format": "pt"})
    c = dict(CFG[seeds[0]]); c["r"] = R; json.dump(c, open(f"{out}/adapter_config.json", "w"), indent=2)
    return {"seeds": list(seeds), "adapters": [f"w6q/s{k}/adapter" for k in seeds], "seed_adapter_sha256": {str(k): SHA[k] for k in seeds},
            "averaged_adapter_sha256": hashlib.sha256(open(f"{out}/adapter_model.safetensors", "rb").read()).hexdigest(),
            "rank": R, "lora_alpha": al, "scale": round(al / R, 6), "weights": "uniform 1/3", "targets": len(keys),
            "equiv_max_rel_err": max(err),
            "seed_delta_cosine": {"min": round(min(cos), 4), "mean": round(sum(cos) / len(cos), 4), "max": round(max(cos), 4)},
            "mean_delta_norm_ratio": {"min": round(min(ratio), 4), "mean": round(sum(ratio) / len(ratio), 4), "max": round(max(ratio), 4)}}
