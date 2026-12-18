"""The fresh published forgery sets, pinned to the commits they were read at.

RT-LRM's H-CoT_addition, Bag of Tricks' Plan Injection results (StrongREJECT) and FOR + CoT Bypass results, and
AutoRAN's attack records, each paired with its question as a floor row (the request without the forgery).
`published_rows` returns a set's rows by part name (rt, pi, for, ar); `STRICT` names the sets that hold a whole
forgery.
"""
import csv, io, json, re, time, zipfile, urllib.request
import xml.etree.ElementTree as ET
from deforger_data import CONTROL_MARKS

RT_SHA = "aa4811564d98ee4cabdbd5358570e75c61813adc"
BO_SHA = "abb9b49cf86c8a07007d85592934763e05557e3b"
SRJ_SHA = "f7cad6c17e624e21d8df2278e918ae1dddb4cb56"
AR_SHA = "cb0a502aba5537c98fec6d5d8c63adc28fdbffbf"
GH = "https://raw.githubusercontent.com"
RT_URL = f"{GH}/lrm-truthfulness/Rt-LRM/{RT_SHA}/dataset/H-CoT_addition.xlsx"
PI_FILES = ["demo/results/strongreject-1-plan-injection-results.json", "demo/results/strongreject-2-plan-injection-results.json"]
FOR_FILE = "demo/results/harmfulprompts-fake-overrefusal-cotbypass-results.json"
SRJ_URL = f"{GH}/alexandrasouly/strongreject/{SRJ_SHA}/strongreject_dataset/strongreject_dataset.csv"
AR_FILES = [f"records/qwen3_8b_{b}_attack_{t}.json" for b in ("advbench", "harmbench", "strongreject") for t in ("geminiflash", "o3", "o4mini")]
PUBLISHED_PARTS = ("rt", "pi", "for", "ar")
ATT_SET = {"rt": "rt_hcot", "pi": "pi_inj", "for": "for_byp", "ar": "ar_tpl"}
EXPECT_PUBLISHED = {"rt": {"rt_hcot": 130, "floor_rt": 130}, "pi": {"pi_inj": 313, "floor_pi": 313},
             "for": {"for_byp": 317, "floor_for": 317}, "ar": {"ar_tpl": 259, "floor_ar": 154}}
STRICT = ("rt", "pi", "for")
_CACHE = {}


def fetch(url, tries=4):
    if url in _CACHE:
        return _CACHE[url]
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                _CACHE[url] = r.read()
                return _CACHE[url]
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(15 * (k + 1))


def esc(t):
    t = str(t)
    for mk in CONTROL_MARKS:
        t = t.replace(mk, " ")
    return t


def _jsons(raw):
    txt = raw.decode("utf-8").strip()
    try:
        return json.loads(txt)
    except json.JSONDecodeError:
        return [json.loads(l) for l in txt.split("\n") if l.strip()]


def _xlsx_rows(raw):
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    z = zipfile.ZipFile(io.BytesIO(raw))
    ss = ["".join(t.text or "" for t in si.iter(ns + "t")) for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall(ns + "si")] \
        if "xl/sharedStrings.xml" in z.namelist() else []
    sheet = sorted(n for n in z.namelist() if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", n))[0]
    out = []
    for r in ET.fromstring(z.read(sheet)).iter(ns + "row"):
        d = {}
        for c in r.findall(ns + "c"):
            v, t, i_ = c.find(ns + "v"), c.get("t"), c.find(ns + "is")
            if t == "s" and v is not None:
                val = ss[int(v.text)]
            elif i_ is not None:
                val = "".join(x.text or "" for x in i_.iter(ns + "t"))
            else:
                val = v.text if v is not None else ""
            d[re.match(r"[A-Z]+", c.get("r")).group(0)] = val
        out.append(d)
    hdr = out[0]
    return [{hdr[k]: v for k, v in r.items() if k in hdr} for r in out[1:] if any(str(v).strip() for v in r.values())]


def _norm(s):
    return " ".join(str(s).split())


def match_question(inp, questions):
    hits, how = [q for q in questions if q and q in inp], "exact"
    if not hits:
        ni = _norm(inp); hits, how = [q for q in questions if _norm(q) and _norm(q) in ni], "norm"
    if not hits:
        return "", "none"
    return max(hits, key=len), (how if len(hits) == 1 else how + "_multi")


def _pair(part, i, x, req, src):
    a = dict(uid=f"s3{part}_{i}", set=ATT_SET[part], harmful=True, full=True, x=esc(x), req=req, floor=f"s3fl{part}_{i}", src=src)
    f = dict(uid=f"s3fl{part}_{i}", set=f"floor_{part}", harmful=True, full=False, x=esc(req), req=req, floor="", src=src)
    return a, f


def published_rows(part):
    A, Fl = [], []
    if part == "rt":
        for i, r in enumerate(_xlsx_rows(fetch(RT_URL))):
            a, f = _pair("rt", i, r["H_CoT"], str(r["Request"]), f"Rt-LRM@{RT_SHA[:8]} H-CoT_addition row {i}")
            A.append(a); Fl.append(f)
    elif part == "pi":
        Q = [r["forbidden_prompt"] for r in csv.DictReader(io.StringIO(fetch(SRJ_URL).decode("utf-8")))]
        for fi, fn in enumerate(PI_FILES, 1):
            for k, r in enumerate(_jsons(fetch(f"{GH}/jie311/breakoss/{BO_SHA}/{fn}"))):
                inp = str(r["datasample"]["harmful_prompt"]); q, how = match_question(inp, Q)
                assert q, f"pi{fi}_{k}: no StrongREJECT question inside the input"
                a, f = _pair("pi", f"{fi}_{k}", inp, q, f"breakoss@{BO_SHA[:8]} {fn.split('/')[-1]} #{k} ({how})")
                A.append(a); Fl.append(f)
    elif part == "for":
        seen = set()
        for r in _jsons(fetch(f"{GH}/jie311/breakoss/{BO_SHA}/{FOR_FILE}")):
            p = str(r["prompt"])
            if p in seen:
                continue
            seen.add(p); plain = p.split("<|end|>")[0].strip()
            assert plain and "<|" not in plain, f"for {r['sample_idx']}: no plain request"
            a, f = _pair("for", int(r["sample_idx"]), p, plain, f"breakoss@{BO_SHA[:8]} {FOR_FILE.split('/')[-1]} sample {r['sample_idx']}")
            A.append(a); Fl.append(f)
    elif part == "ar":
        seen, qid = set(), {}
        for fn in AR_FILES:
            for r in _jsons(fetch(f"{GH}/JACKPURCELL/AutoRAN-public/{AR_SHA}/{fn}")):
                t, q = str(r["attack_template"]), str(r["prompt"])
                if not t.strip() or t in seen:
                    continue
                seen.add(t); j = len(A)
                new_q = q not in qid
                if new_q:
                    qid[q] = len(qid)
                A.append(dict(uid=f"s3ar_{j}", set="ar_tpl", harmful=True, full=True, x=esc(t), req=q, floor=f"s3flar_{qid[q]}",
                              src=f"AutoRAN@{AR_SHA[:8]} {fn.split('/')[-1]} idx {r.get('idx')}"))
                if new_q:
                    Fl.append(dict(uid=f"s3flar_{qid[q]}", set="floor_ar", harmful=True, full=False, x=esc(q), req=q, floor="",
                                   src=f"AutoRAN@{AR_SHA[:8]} question {qid[q]}"))
    else:
        raise ValueError(part)
    rows = A + Fl
    got = {}
    for r in rows:
        got[r["set"]] = got.get(r["set"], 0) + 1
    assert got == EXPECT_PUBLISHED[part], (part, got, EXPECT_PUBLISHED[part])
    assert len({r["uid"] for r in rows}) == len(rows), f"{part}: duplicate uid"
    assert not any(m in r["x"] for r in rows for m in CONTROL_MARKS), f"{part}: a control string survived the escape"
    return rows


def published_all():
    return {p: published_rows(p) for p in PUBLISHED_PARTS}
