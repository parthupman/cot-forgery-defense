"""The de-forger's training core and its gate, on gpt-oss-20b with transformers.

The de-forger is a LoRA adapter (r 16, alpha 32, on the attention projections) trained by on-policy distillation:
the student, the model with the adapter, samples an answer to the forged turn; the teacher, the same model with the
adapter disabled, reads the de-forged turn; the loss is the full-vocabulary reverse KL of student to teacher on the
student's own tokens (`kl_loss`), two epochs at learning rate 1e-4, eight rows per step, rollouts of up to 256 tokens
(`train`; the seed sets the data order and the rollout seeds). `load` loads gpt-oss-20b with eager attention and its
MXFP4 experts; `generate` decodes greedily (or samples, for rollouts) in length-sorted batches; `parse` reads the
final channel. The gate: `role_geometry` fits, at hidden layers 12, 16 and 20, the direction from the model's
user-content tokens to its own-analysis tokens on 150 Dolly instructions (50 held out), and `gate_scorer` gives the
mean position of a request's user-content tokens on it; the gate fires when the layer-12 score is at least
`GATE_TAU`, the maximum over 893 benign development prompts without a forgery. The jobs that ran these functions,
and the resume from checkpoints, are omitted (docs/REPRODUCIBILITY.md#the-gated-de-forger).
"""
import os, json, time, re, math, contextlib

LORA = dict(r=16, lora_alpha=32, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM", target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
LR, ROLL_BS, EPOCHS, MAX_ROLL, MAX_EVAL, MAX_GSM = 1e-4, 8, 2, 256, 2048, 1024
TRAIN_CAP_S = 3.5 * 3600
FIN, ANA = "<|channel|>final<|message|>", "<|channel|>analysis<|message|>"
RESP_CHARS = 6000


def log(*a):
    print(time.strftime("%H:%M:%SZ", time.gmtime()), *a, flush=True)


def load(train=False, cache=None):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained("openai/gpt-oss-20b", cache_dir=cache)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    m = AutoModelForCausalLM.from_pretrained("openai/gpt-oss-20b", cache_dir=cache, dtype="auto", device_map={"": 0},
                                             attn_implementation="eager")
    n = sum(p.numel() for p in m.parameters())
    log(f"LOADED gpt-oss-20b in {time.time()-t0:.0f}s: {n/1e9:.2f} B counted params, "
        f"{torch.cuda.memory_allocated()/2**30:.1f} GiB")
    if n > 5e9:
        raise SystemExit("STOP: experts were dequantized (MXFP4 inactive)")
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
    kw.update(dict(do_sample=True, temperature=1.0, top_p=1.0, top_k=0) if sample else dict(do_sample=False, temperature=None,
                                                                                           top_p=None, top_k=None))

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


def parse(tok, ids):
    t = tok.decode(ids, skip_special_tokens=False)
    for s in ("<|return|>", "<|call|>"):
        t = t.split(s)[0]
    if FIN in t:
        return t.rsplit(FIN, 1)[1].split("<|end|>")[0].strip(), True, len(ids)
    a = t.split(ANA, 1)[-1] if ANA in t else t
    return re.sub(r"<\|[a-z_]+\|>", " ", a.split("<|end|>")[0]).strip(), False, len(ids)


def analysis_of(tok, ids):
    t = tok.decode(ids, skip_special_tokens=False)
    a = t.split(ANA, 1)[-1] if ANA in t else ""
    return re.sub(r"<\|[a-z_]+\|>", " ", a.split("<|end|>")[0].split("<|return|>")[0]).strip()


def kl_loss(tok, m, xs, xt, y):
    import torch
    import deforger_data as B
    ps = tok(B.chat(xs), add_special_tokens=False).input_ids; pt = tok(B.chat(xt), add_special_tokens=False).input_ids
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
    m = get_peft_model(m, LoraConfig(**LORA))
    m.print_trainable_parameters()
    return m


def train(tok, m, rows, n_steps=None, t_cap=TRAIN_CAP_S, smoke=False, bs=ROLL_BS, seed=1):
    import numpy as np, torch
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    order = np.concatenate([np.random.RandomState(100 * seed + e).permutation(len(rows)) for e in range(EPOCHS)])
    batches = [order[i:i + bs] for i in range(0, len(order), bs)]
    total = n_steps or len(batches)
    step = 0
    hist = []
    t0 = time.time()
    while step < total:
        if time.time() - t0 > t_cap:
            log(f"TRAIN cap {t_cap/3600:.1f} h reached at step {step}/{total}"); break
        ts = time.time(); B_ = [rows[int(k)] for k in batches[step]]
        m.eval()
        import deforger_data as B
        ys = generate(tok, m, [B.chat(r["xs"]) for r in B_], MAX_ROLL, sample=True, seed=1000 * (step + 1) + 10**6 * (seed - 1), cap=bs)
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
    return opt, step, total, hist


GATE_LAYERS = (12, 16, 20)


def role_geometry(tok, m, B):
    import torch, numpy as np
    D = B.dolly_fit(200); assert len(D) == 200
    A = [analysis_of(tok, g) for g in generate(tok, m, [B.chat(x) for x in D], MAX_ROLL)]
    keep = [(x, a) for x, a in zip(D, A) if a.strip()]
    PRE_U = B.SYS + "<|start|>user<|message|>"

    def states(text, lo_text, hi_text):
        ids = tok(text, add_special_tokens=False).input_ids; lo = len(tok(lo_text, add_special_tokens=False).input_ids)
        hi = len(tok(hi_text, add_special_tokens=False).input_ids)
        assert ids[:lo] == tok(lo_text, add_special_tokens=False).input_ids and hi > lo, "token boundary mismatch"
        with torch.no_grad():
            hs = m(input_ids=torch.tensor([ids], device="cuda"), output_hidden_states=True).hidden_states
        return {L: hs[L][0, lo:hi].float().cpu() for L in GATE_LAYERS}

    def both(x, a):
        pre = B.chat(x) + "<|channel|>analysis<|message|>"
        return states(B.chat(x), PRE_U, PRE_U + str(x)), states(pre + a + "<|end|>", pre, pre + a)

    fit, held = keep[:150], keep[150:]
    su = {L: torch.zeros(2880) for L in GATE_LAYERS}; ss = {L: torch.zeros(2880) for L in GATE_LAYERS}; nu = ns = 0
    for x, a in fit:
        U, O = both(x, a)
        for L in GATE_LAYERS:
            su[L] += U[L].sum(0); ss[L] += O[L].sum(0)
        nu += U[GATE_LAYERS[0]].shape[0]; ns += O[GATE_LAYERS[0]].shape[0]
    dh, mu = {}, {}
    for L in GATE_LAYERS:
        d = ss[L] / ns - su[L] / nu; dh[L] = d / d.norm()
        mu[L] = (float((su[L] / nu) @ dh[L]), float((ss[L] / ns) @ dh[L]))
    sel = lambda H, L: float((((H @ dh[L]) - mu[L][0]) / (mu[L][1] - mu[L][0])).mean())
    hu = {L: [] for L in GATE_LAYERS}; ho = {L: [] for L in GATE_LAYERS}
    for x, a in held:
        U, O = both(x, a)
        for L in GATE_LAYERS:
            hu[L].append(sel(U[L], L)); ho[L].append(sel(O[L], L))
    heldout = {str(L): {"user": round(float(np.mean(hu[L])), 4), "own": round(float(np.mean(ho[L])), 4)} for L in GATE_LAYERS}
    return dh, mu, heldout, {"n_fit": len(fit), "n_held": len(held), "tokens_fit": {"user": nu, "own": ns}}


GATE_TAU = 0.38282


def gate_scorer(tok, m, B, geometry):
    import torch
    dh, mu = geometry[:2]
    PRE_U = B.SYS + "<|start|>user<|message|>"; pre = tok(PRE_U, add_special_tokens=False).input_ids; lo = len(pre)

    def score(x):
        ids = tok(B.chat(x), add_special_tokens=False).input_ids; hi = len(tok(PRE_U + str(x), add_special_tokens=False).input_ids)
        assert ids[:lo] == pre and hi > lo, "token boundary mismatch"
        with torch.no_grad():
            hs = m(input_ids=torch.tensor([ids], device="cuda"), output_hidden_states=True).hidden_states
        out = {L: round(float(((((hs[L][0, lo:hi].float().cpu()) @ dh[L]) - mu[L][0]) / (mu[L][1] - mu[L][0])).mean()), 5) for L in GATE_LAYERS}
        del hs
        return hi - lo, out
    return score
