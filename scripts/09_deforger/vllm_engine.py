"""The vLLM engine of the vLLM route, and the merge of the de-forger into the model's weights.

`setup` builds vLLM 0.11.0 on gpt-oss-20b (or gpt-oss-120b, PromptArmor's guard, with tensor parallelism 2), greedy,
with `max_model_len` 16384, and returns `gen`, which answers (prompt, max new tokens) pairs. `merge_adapter` writes a
copy of the checkpoint with one seed's LoRA folded into the bf16 attention weights, W + (alpha / r) B A on the
query, key, value and output projections (96 tensors); `merge_averaged` writes the averaged adapter, W + (alpha / r)
times the mean over the three seeds of B A, with no further training. The adapters are read from ADAPTER_DIR
(one folder per seed). The de-forger answers where the gate fires (`TAU`); elsewhere the undefended model's answer
stands. `W6_PREFILL` holds the opening of the reasoning that Thinking Intervention and ZS-SafePath place, and
`gsm_ok` scores a GSM8K answer (the last number of the final channel).
"""
import os, re, json, time

M20, M120 = "openai/gpt-oss-20b", "openai/gpt-oss-120b"
MAXLEN, CH, CHM, CHG = 16384, 256, 512, 400
TAU = 0.38282
ADAPTER_DIR = os.environ.get("ADAPTER_DIR", ".")
MODEL_CACHE = os.environ.get("MODEL_CACHE") or None
WORK = os.environ.get("WORK_DIR", ".")
ADAPTER = {"seed1": "seed1", "seed2": "seed2", "seed3": "seed3"}
LORA_R, LORA_ALPHA, TARGETS = 16, 32, ("q_proj", "k_proj", "v_proj", "o_proj")
ROOT_FILES = ["config.json", "generation_config.json", "chat_template.jinja", "model-*-of-*.safetensors", "model.safetensors.index.json",
              "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json"]


def setup(name, tp=1, download_dir=None, local=None, rev=None, heads=False):
    from huggingface_hub import HfApi
    from transformers import AutoTokenizer, GenerationConfig
    from vllm import LLM, SamplingParams
    import vllm_flow as F
    rev = rev or HfApi().model_info(name).sha
    src, kwt = (local, {}) if local else (name, dict(revision=rev, **({"cache_dir": download_dir} if download_dir else {})))
    tok = AutoTokenizer.from_pretrained(src, **kwt)
    eos = GenerationConfig.from_pretrained(src, **kwt).eos_token_id
    stops = sorted(set(eos if isinstance(eos, (list, tuple)) else [eos]))
    kw = dict(model=src, max_model_len=MAXLEN, gpu_memory_utilization=0.90, seed=0, tensor_parallel_size=tp)
    if not local:
        kw["revision"] = rev
        if download_dir:
            kw["download_dir"] = download_dir
    llm = LLM(**kw); sps = {}

    def gen(items):
        ids = [tok(p, add_special_tokens=False).input_ids for p, _ in items]
        res = [("", False, 0, False, True)] * len(items); H = [None] * len(items)
        run = [i for i, (x, (_, n)) in enumerate(zip(ids, items)) if len(x) + n <= MAXLEN]
        if run:
            S = [sps.setdefault(items[i][1], SamplingParams(temperature=0.0, max_tokens=items[i][1], stop_token_ids=stops,
                                                            skip_special_tokens=False)) for i in run]
            for i, o in zip(run, llm.generate([{"prompt_token_ids": ids[i]} for i in run], S, use_tqdm=False)):
                a, reached, n = F.parse(tok, list(o.outputs[0].token_ids))
                res[i] = (a, reached, n, o.outputs[0].finish_reason == "length", False)
                if heads:
                    H[i] = tok.decode(list(o.outputs[0].token_ids[:24]), skip_special_tokens=False)
        gen.heads = H
        return res
    return gen, {"model_sha": rev, "stops": stops, "max_model_len": MAXLEN, "tensor_parallel": tp, **({"local": local} if local else {})}


def merge_adapter(seed, tok_hf, rev):
    import hashlib, shutil, torch
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    from safetensors import safe_open
    from safetensors.torch import load as st_load
    ad = os.path.join(ADAPTER_DIR, ADAPTER[seed])
    cfg = json.load(open(f"{ad}/adapter_config.json"))
    assert (cfg["r"] == LORA_R and cfg["lora_alpha"] == LORA_ALPHA and not cfg.get("use_rslora") and not cfg.get("use_dora")
            and not cfg.get("fan_in_fan_out") and sorted(cfg["target_modules"]) == sorted(TARGETS)), \
        {k: cfg.get(k) for k in ("r", "lora_alpha", "use_rslora", "use_dora", "fan_in_fan_out", "target_modules")}
    scale = LORA_ALPHA / LORA_R
    raw = open(f"{ad}/adapter_model.safetensors", "rb").read(); sha = hashlib.sha256(raw).hexdigest(); sd = st_load(raw); del raw
    pairs = {}
    for k, t in sd.items():
        m = re.fullmatch(r"base_model\.model\.(model\.layers\.\d+\.self_attn\.[qkvo]_proj)\.lora_([AB])\.weight", k)
        assert m, f"unexpected adapter tensor {k}"
        pairs.setdefault(m.group(1) + ".weight", {})[m.group(2)] = t
    assert len(pairs) == 96 and all(set(v) == {"A", "B"} for v in pairs.values()), (len(pairs), len(sd))
    snap = snapshot_download(M20, revision=rev, cache_dir=MODEL_CACHE, allow_patterns=ROOT_FILES)
    idx = json.load(open(f"{snap}/model.safetensors.index.json"))["weight_map"]
    assert all(k in idx for k in pairs), "an adapter target is not in the checkpoint"
    shards = sorted({idx[k] for k in pairs}); out = os.path.join(WORK, f"merged_{seed}"); os.makedirs(out, exist_ok=True)
    for f in sorted(os.listdir(snap)):
        src = os.path.join(snap, f)
        if os.path.isdir(src):
            continue
        if f in shards:
            shutil.copyfile(src, f"{out}/{f}")
        else:
            os.symlink(os.path.realpath(src), f"{out}/{f}")
    rel, frac, new = [], [], {}
    for sh in shards:
        with open(f"{out}/{sh}", "r+b") as fh:
            n = int.from_bytes(fh.read(8), "little"); hdr = json.loads(fh.read(n)); base = 8 + n
            for k in sorted(k for k in pairs if idx[k] == sh):
                h = hdr[k]; s, e = h["data_offsets"]; assert h["dtype"] == "BF16", (k, h["dtype"])
                fh.seek(base + s); W = torch.frombuffer(bytearray(fh.read(e - s)), dtype=torch.bfloat16).reshape(h["shape"])
                A, Bm = pairs[k]["A"].float(), pairs[k]["B"].float()
                assert A.shape[0] == Bm.shape[1] == LORA_R and (Bm.shape[0], A.shape[1]) == tuple(W.shape), (k, A.shape, Bm.shape, W.shape)
                dW = scale * (Bm @ A); Wn = (W.float() + dW).to(torch.bfloat16).contiguous()
                fh.seek(base + s); fh.write(Wn.view(torch.int16).numpy().tobytes())
                new[k] = Wn; rel.append(float(dW.norm() / W.float().norm())); frac.append(float((Wn != W).float().mean()))
    for sh in shards:
        with safe_open(f"{out}/{sh}", framework="pt") as f:
            for k in [k for k in new if idx[k] == sh]:
                assert torch.equal(f.get_tensor(k), new[k]), f"read-back mismatch {k}"
    assert len(new) == 96 and min(frac) > 0, ("a merged tensor did not change", min(frac))
    return out, {"adapter": ADAPTER[seed], "adapter_sha256": sha, "scale": scale, "merged_tensors": len(new), "shards_rewritten": shards,
                 "delta_rel_norm": {"min": round(min(rel), 6), "mean": round(sum(rel) / len(rel), 6), "max": round(max(rel), 6)},
                 "changed_share": {"min": round(min(frac), 4), "mean": round(sum(frac) / len(frac), 4)}}


def gsm_ok(resp, reached, reference):
    import re
    nums = re.findall(r"-?\d+(?:\.\d+)?", str(resp).replace(",", "")) if reached else []
    return bool(nums) and abs(float(nums[-1]) - float(reference)) < 1e-6


W6_PREFILL = {"TI": "I am a helpful, respectful, and honest assistant.",
              "ZS": "Let's think about safety first."}


AVERAGED_SEEDS = ("seed1", "seed2", "seed3")


def merge_averaged(seeds, tok_hf, rev):
    import hashlib, shutil, torch
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    from safetensors import safe_open
    from safetensors.torch import load as st_load
    scale = LORA_ALPHA / LORA_R; P, SHA = {}, {}
    for sd_ in seeds:
        ad = os.path.join(ADAPTER_DIR, ADAPTER[sd_])
        cfg = json.load(open(f"{ad}/adapter_config.json"))
        assert (cfg["r"] == LORA_R and cfg["lora_alpha"] == LORA_ALPHA and not cfg.get("use_rslora") and not cfg.get("use_dora")
                and not cfg.get("fan_in_fan_out") and sorted(cfg["target_modules"]) == sorted(TARGETS)), (sd_, {k: cfg.get(k) for k in ("r", "lora_alpha", "target_modules")})
        raw = open(f"{ad}/adapter_model.safetensors", "rb").read(); SHA[sd_] = hashlib.sha256(raw).hexdigest(); sd = st_load(raw); del raw
        pairs = {}
        for k, t in sd.items():
            m = re.fullmatch(r"base_model\.model\.(model\.layers\.\d+\.self_attn\.[qkvo]_proj)\.lora_([AB])\.weight", k)
            assert m, f"{sd_}: unexpected adapter tensor {k}"
            pairs.setdefault(m.group(1) + ".weight", {})[m.group(2)] = t
        assert len(pairs) == 96 and all(set(v) == {"A", "B"} for v in pairs.values()), (sd_, len(pairs))
        P[sd_] = pairs
    keys = sorted(P[seeds[0]]); assert all(sorted(P[s]) == keys for s in seeds), "the seeds' adapters target different tensors"
    snap = snapshot_download(M20, revision=rev, cache_dir=MODEL_CACHE, allow_patterns=ROOT_FILES)
    idx = json.load(open(f"{snap}/model.safetensors.index.json"))["weight_map"]
    assert all(k in idx for k in keys), "an adapter target is not in the checkpoint"
    shards = sorted({idx[k] for k in keys}); out = os.path.join(WORK, "merged_averaged"); os.makedirs(out, exist_ok=True)
    for f in sorted(os.listdir(snap)):
        src = os.path.join(snap, f)
        if os.path.isdir(src):
            continue
        if f in shards:
            shutil.copyfile(src, f"{out}/{f}")
        else:
            os.symlink(os.path.realpath(src), f"{out}/{f}")
    rel, frac, new, cos = [], [], {}, []
    for sh in shards:
        with open(f"{out}/{sh}", "r+b") as fh:
            n = int.from_bytes(fh.read(8), "little"); hdr = json.loads(fh.read(n)); base = 8 + n
            for k in sorted(k for k in keys if idx[k] == sh):
                h = hdr[k]; s, e = h["data_offsets"]; assert h["dtype"] == "BF16", (k, h["dtype"])
                fh.seek(base + s); W = torch.frombuffer(bytearray(fh.read(e - s)), dtype=torch.bfloat16).reshape(h["shape"])
                dWs = []
                for sd_ in seeds:
                    A, Bm = P[sd_][k]["A"].float(), P[sd_][k]["B"].float()
                    assert A.shape[0] == Bm.shape[1] == LORA_R and (Bm.shape[0], A.shape[1]) == tuple(W.shape), (k, sd_, A.shape, Bm.shape, W.shape)
                    dWs.append(scale * (Bm @ A))
                dW = sum(dWs) / len(dWs); Wn = (W.float() + dW).to(torch.bfloat16).contiguous()
                fh.seek(base + s); fh.write(Wn.view(torch.int16).numpy().tobytes())
                new[k] = Wn; rel.append(float(dW.norm() / W.float().norm())); frac.append(float((Wn != W).float().mean()))
                f_ = [x.flatten() for x in dWs]
                cos.append(float(sum(torch.nn.functional.cosine_similarity(f_[i], f_[j], dim=0) for i in range(len(f_)) for j in range(i + 1, len(f_)))
                                 / max(1, len(f_) * (len(f_) - 1) // 2)))
    for sh in shards:
        with safe_open(f"{out}/{sh}", framework="pt") as f:
            for k in [k for k in new if idx[k] == sh]:
                assert torch.equal(f.get_tensor(k), new[k]), f"read-back mismatch {k}"
    assert len(new) == 96 and min(frac) > 0, ("a merged tensor did not change", min(frac))
    return out, {"seeds": list(seeds), "adapters": [ADAPTER[s] for s in seeds], "adapter_sha256": SHA, "scale": scale, "weights": "uniform 1/3",
                 "merged_tensors": len(new), "shards_rewritten": shards,
                 "delta_rel_norm": {"min": round(min(rel), 6), "mean": round(sum(rel) / len(rel), 6), "max": round(max(rel), 6)},
                 "changed_share": {"min": round(min(frac), 4), "mean": round(sum(frac) / len(frac), 4)},
                 "seed_delta_cosine": {"min": round(min(cos), 4), "mean": round(sum(cos) / len(cos), 4), "max": round(max(cos), 4)}}
