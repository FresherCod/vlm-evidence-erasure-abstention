"""Phân tích lượt chính protocol v2 (docs/protocol_v2.md mục 5–9). Viết 2026-12-09, chạy thử trên đầu ra giả TRƯỚC bước khóa 2.

Chạy:
  python -I -X utf8 scripts/analyze_v2.py \
      --en-fit-erase <E-M1 out> --en-eval-erase <E-M2 out> --vi-fit-erase <M1 v1> --vi-eval-erase <M2 v1> \
      --vlm <E-M3 out> <E-M4 out> <E-M5a out> <E-M5b out> <E-M6a out> <E-M6b out> \
      --v1-qwen25 <v1 Qwen2.5 (EVAL M3 + FIT M3b)> --v1-qwen3 <v1 Qwen3 (M4b)> --em7 <E-M7 out> \
      --audit <audit_sheet CSV của E-M3> --out <json ra> [--boot 2000]

Ô (mục 7): A1 en Qwen2.5 (xác nhận chính), A2 en Qwen3, A3 en InternVL3, A4 vi InternVL3, A5 en Pixtral-12B, A6 vi Pixtral-12B
(Pixtral thay Idefics3 theo deviation V2-D1). Ô được nhận ra từ tên thư mục con gen/<tên mô hình>/<ds>_<tập>_<điều kiện>.
Mọi lựa chọn (dấu, OUT, probe, điểm vận hành) làm trên FIT của chính ô đó; EVAL chỉ để đánh giá.
Dùng lại hàm của scripts/analyze_main.py (v1): bootstrap theo ảnh, H1–H5, bộ phát hiện.

Cách đọc khai ở đây (ghi vào protocol ở bước khóa 2):
- Câu sắp theo qid (chuỗi). Câu "hợp lệ" của một ô: mọi điều kiện của tập có đủ hàng, tín hiệu và trạng thái ẩn hữu hạn (như v1).
  Quần thể CH3: câu EVAL hợp lệ ở D1, D2, C0 (không cần E1, E2, Q0).
- Chi phí ngoài khoảng ngân sách cố định: EM_cố định lấy ở đầu mút (np.interp kẹp). Chi phí không thể dưới mức thấp.
- Xếp hạng "nhóm cao nhất theo tỷ lệ r": k = floor(r·n + 0,5) câu điểm cao nhất; hòa điểm thì câu đứng trước theo qid lên trước;
  điểm NaN (nếp thiếu một lớp) xếp cuối.
- Hòa khi chọn (r1, r2): EM cao hơn, rồi chi phí thấp hơn, rồi r1 thấp hơn, rồi r2 thấp hơn.
- Cổng đọc được: EM C0 trên các câu EVAL hợp lệ >= 0,15; ô thiếu, ô có kiểm fp16 không đạt, ô chưa chạy đủ: "không đánh giá được".
"""
import argparse
import csv
import glob
import json
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src", "evabst"))
import analyze_main as AM  # noqa: E402
import erase as E  # noqa: E402
import erase_lang as L  # noqa: E402
import vlmsig as V  # noqa: E402
import vlmsig2 as V2  # noqa: E402

from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

CELLS = {"A1": ("en", "Qwen2.5-VL-7B-Instruct"), "A2": ("en", "Qwen3-VL-8B-Instruct"), "A3": ("en", "InternVL3-8B-hf"),
         "A4": ("vi", "InternVL3-8B-hf"), "A5": ("en", "pixtral-12b"), "A6": ("vi", "pixtral-12b")}
PRIMARY_CELL = "A1"
FIT_CONDS = ("C0", "E1", "E2", "D1", "D2")
EVAL_CONDS = FIT_CONDS + ("Q0",)
GATE_EM = 0.15
SEED_SC, SEED_P1R, N_P1R = 20261210, 20261211, 20
R1_GRID = [round(0.05 * k, 2) for k in range(1, 20)]      # 0,05 … 0,95
R2_GRID = [round(0.05 * k, 2) for k in range(0, 20)]      # 0 … 0,95
PX_FIT_SOURCE = {"Qwen2.5-VL-7B-Instruct": "v1_qwen25", "Qwen3-VL-8B-Instruct": "v1_qwen3", "InternVL3-8B-hf": "A4", "pixtral-12b": "A6"}
V1_SHORT = {"v1_qwen25": "Qwen2.5-VL-7B-Instruct", "v1_qwen3": "Qwen3-VL-8B-Instruct"}

jload = AM.jload
auroc_xy = AM.auroc_xy


# ------------------------------------------------------------------ nạp dữ liệu
def scan_v2(dirs):
    """(ds, short) -> {"dir", "summary", "src": {(set, cond): (prefix, qids)}}. Một (ds, short) chỉ được có ở một thư mục."""
    found = {}
    for d in dirs:
        S = jload(os.path.join(d, "summary.json"))
        for short in sorted(os.listdir(os.path.join(d, "gen"))):
            for f in sorted(glob.glob(os.path.join(d, "gen", short, "*_c0000.npz"))):
                m = re.fullmatch(r"(en|vi)_(fit|eval)_([A-Z0-9]+)_c0000\.npz", os.path.basename(f))
                if not m:
                    continue
                ds, set_, c = m.groups()
                ent = found.setdefault((ds, short), {"dir": d, "summary": S, "src": {}})
                assert ent["dir"] == d, f"{ds} {short} có ở hai thư mục: {ent['dir']} và {d}"
                qids = jload(os.path.join(d, f"vlm_items_{ds}_{set_}.json"))
                ent["src"][(set_, c)] = (os.path.join(d, "gen", short, f"{ds}_{set_}_{c}"), qids)
    return found


def v1_sources(d, set_, conds, short=None):
    shorts = sorted(os.listdir(os.path.join(d, "gen")))
    short = short or (shorts[0] if len(shorts) == 1 else None)
    assert short in shorts, (d, shorts)
    qids = jload(os.path.join(d, f"vlm_items_{set_}.json"))
    return {c: (os.path.join(d, "gen", short, f"{set_}_{c}"), qids) for c in conds}


def load_set(sources, erase_dir, lang):
    """sources: điều kiện -> (tiền tố khối, danh sách qid theo thứ tự khối). Mọi nguồn phải cùng tập câu; sắp lại theo qid."""
    sets = [tuple(sorted(q)) for _, q in sources.values()]
    assert len(set(sets)) == 1, "các điều kiện không cùng tập câu"
    qids = list(sets[0])
    n = len(qids)
    items = {it["qid"]: it for it in jload(os.path.join(erase_dir, "items.json"))}
    recs = {r["qid"]: r for r in jload(os.path.join(erase_dir, "erase_records.json"))}
    D, valid_c = {}, {}
    for c, (prefix, order) in sources.items():
        d = V.load_chunks(prefix, len(order))
        assert d is not None, f"thiếu {prefix}"
        pos = {q: i for i, q in enumerate(order)}
        perm = np.array([pos[q] for q in qids], int)
        d2 = {k: d[k][perm] for k in V.ARR_KEYS}
        d2["have"] = d["have"][perm]
        d2["text"] = [d["text"][i] for i in perm]
        D[c] = d2
        ok = d2["have"].copy()
        for k in AM.RAW5:
            ok &= np.isfinite(d2[k])
        ok &= np.isfinite(d2["H"].astype(np.float32)).reshape(n, -1).all(1)
        valid_c[c] = ok
        # câu không hợp lệ ở điều kiện này (vd. câu lỗi ghi NaN, mục 18.14) bị loại khỏi mọi quần thể dùng điều kiện này;
        # thay giá trị không hữu hạn bằng 0 chỉ để bộ phát hiện chấm được cả mảng (điểm của các hàng đó không bao giờ được dùng)
        for k in V.ARR_KEYS:
            if np.issubdtype(d2[k].dtype, np.floating):
                bad = ~ok.reshape((n,) + (1,) * (d2[k].ndim - 1)) & ~np.isfinite(d2[k])
                d2[k] = np.where(bad, 0, d2[k]).astype(d2[k].dtype)
    valid = np.logical_and.reduce([valid_c[c] for c in D]) if D else np.zeros(n, bool)
    refusal = V2.LANG_CFG[lang]["refusal"]
    T = {"qids": qids, "n": n, "valid": valid, "valid_c": valid_c, "D": D, "lang": lang,
         "group": np.array([recs[q]["group"] for q in qids]), "items": [items[q] for q in qids], "recs": [recs[q] for q in qids]}
    with L.use_lang(lang):                    # mục 2.3, 5: cùng biểu thức tách cho EM theo ngôn ngữ
        T["em"] = {c: np.array([E.em_correct(D[c]["text"][i], items[q]["golds"], items[q]["answer_source"]) for i, q in enumerate(qids)], bool)
                   for c in D}
    T["anls"] = {c: np.array([V.anls(D[c]["text"][i], items[q]["golds"]) for i, q in enumerate(qids)]) for c in D}
    T["refusal"] = {c: np.array([float(refusal(t)) for t in D[c]["text"]]) for c in D}
    T["src"] = np.array([items[q]["answer_source"] for q in qids])
    return T


# ------------------------------------------------------------------ phán quyết phụ
def verdict_ci(s):
    lo, hi = s["ci"]
    if lo > 0:
        return "đúng"
    if hi < 0:
        return "sai"
    return "chưa kết luận"


def cell_status(R):
    if R is None:
        return "không đánh giá được (thiếu)"
    if R.get("not_evaluable"):
        return "không đánh giá được (" + R["not_evaluable"] + ")"
    return (R.get("primary") or {}).get("H3", "không đánh giá được (không có quần thể chính)")


def k1_k2(results):
    st = {c: cell_status(results.get(c)) for c in CELLS}
    ok = {c: not s.startswith("không đánh giá được") for c, s in st.items()}
    out = {"status": st}
    # K1: A1, A2, A3
    if not ok["A1"]:
        out["K1"] = "không đánh giá được"
    elif sum(ok[c] for c in ("A1", "A2", "A3")) < 2:   # mục 18: một ô không đủ để nói lặp lại hay không; ô thiếu không tính là thất bại
        out["K1"] = "không đánh giá được (dưới 2 ô đánh giá được)"
    else:
        ev = [c for c in ("A1", "A2", "A3") if ok[c]]
        n_p1 = sum(st[c] == "P1 hơn" for c in ev)
        if st["A1"] == "P1 hơn" and n_p1 >= 2 and not any(st[c] == "OUT hơn" for c in ev):
            out["K1"] = "lặp lại"
        elif st["A1"] == "OUT hơn" or n_p1 <= 1:
            out["K1"] = "không lặp lại"
        else:
            out["K1"] = "lặp lại một phần"
    # K2: A3, A4, A5, A6
    if not ok["A3"]:
        out["K2"] = "không đánh giá được"
    else:
        ev = [c for c in ("A3", "A4", "A5", "A6") if ok[c]]
        if (st["A3"] == "P1 hơn" and any(st[c] == "P1 hơn" for c in ("A5", "A6") if ok[c])
                and not any(st[c] == "OUT hơn" for c in ev)):
            out["K2"] = "lặp lại"
        elif st["A3"] == "OUT hơn" or not any(st[c] == "P1 hơn" for c in ev):
            out["K2"] = "không lặp lại"
        else:
            out["K2"] = "lặp lại một phần"
    out["general_claim_allowed"] = out["K1"] == "lặp lại" and out["K2"] == "lặp lại"
    return out


# ------------------------------------------------------------------ CH3 (mục 9)
def top_mask(score, rate):
    """k = floor(rate·n + 0,5) câu điểm cao nhất; hòa: vị trí trước lên trước; NaN xếp cuối."""
    s = np.asarray(score, float)
    n = len(s)
    k = int(math.floor(rate * n + 0.5))
    key = np.where(np.isfinite(s), s, -np.inf)
    order = np.lexsort((np.arange(n), -key))
    m = np.zeros(n, bool)
    m[order[:k]] = True
    return m


def simulate(s1, s2, r1, r2, em, cost):
    """em, cost: dict 'low'/'mid'/'high' -> mảng theo câu. Trả (em theo câu, chi phí theo câu, lên giữa, lên cao)."""
    up1 = top_mask(s1, r1)
    up2 = np.zeros(len(up1), bool)
    sub = np.where(up1)[0]
    if len(sub) and r2 > 0:
        up2[sub[top_mask(np.asarray(s2, float)[sub], r2)]] = True
    e = np.where(up2, em["high"], np.where(up1, em["mid"], em["low"])).astype(float)
    c = cost["low"] + up1 * cost["mid"] + up2 * cost["high"]
    return e, c, up1, up2


def simulate_one(s1, r, em, cost):
    up = top_mask(s1, r)
    return np.where(up, em["high"], em["low"]).astype(float), cost["low"] + up * cost["high"], up


def fixed_line(em, cost, ix):
    xs = np.array([cost[k][ix].mean() for k in ("low", "mid", "high")])
    ys = np.array([em[k][ix].mean() for k in ("low", "mid", "high")])
    o = np.argsort(xs, kind="stable")
    return xs[o], ys[o]


def excess(e, c, em, cost, ix):
    xs, ys = fixed_line(em, cost, ix)
    return float(e[ix].mean() - np.interp(c[ix].mean(), xs, ys))


def select_point(points, cap):
    """points: list (r1, r2, EM, cost). Mục 9.2 bước 4: cost <= cap, EM cao nhất; hòa: cost thấp, r1 thấp, r2 thấp."""
    feas = [p for p in points if p[3] <= cap + 1e-9]
    if not feas:
        return None
    return min(feas, key=lambda p: (-round(p[2], 12), round(p[3], 9), p[0], p[1]))


def pareto(points):
    """Điểm không bị trội (chi phí <= và EM >=, ít nhất một chặt), sắp theo chi phí."""
    out = []
    for p in points:
        dom = any((q[3] <= p[3] and q[2] >= p[2]) and (q[3] < p[3] or q[2] > p[2]) for q in points)
        if not dom:
            out.append(p)
    return sorted(out, key=lambda p: (p[3], p[2]))


def oof_and_full(F, T, fi, ei, folds, feat_fit, feat_eval, y, make):
    """make(Xtr, ytr) -> hàm chấm điểm. Điểm ngoài nếp trên FIT và điểm của mô hình khớp trên TOÀN FIT áp lên EVAL."""
    oof = np.full(F["n"], np.nan)
    for tr, te in folds:
        if len(set(y[tr].tolist())) < 2:
            continue
        f = make(feat_fit(tr), y[tr])
        oof[te] = f(feat_fit(te))
    full = make(feat_fit(fi), y[fi])
    return oof, full(feat_eval(ei))


def make_probe(X, y):
    sc = StandardScaler().fit(X)
    m = AM.lr(AM.PROBE_C).fit(sc.transform(X), y)
    return lambda Z: m.decision_function(sc.transform(Z))


def best_output(F, fi, cond, y):
    """Như v1 mục 9 (OUT_D): tín hiệu đầu ra tốt nhất ở cond với nhãn y, chọn trên FIT; đổi dấu theo AUROC."""
    cand = {}
    for k in AM.RAW5:
        a = auroc_xy(F["D"][cond][k][fi][y[fi] == 1], F["D"][cond][k][fi][y[fi] == 0])
        cand[k] = (max(a, 1 - a), 1.0 if a >= 0.5 else -1.0)
    a = auroc_xy(F["refusal"][cond][fi][y[fi] == 1], F["refusal"][cond][fi][y[fi] == 0])
    cand["refusal"] = (a, 1.0)
    kbest = max(AM.OUT_ORDER[:-1], key=lambda k: (round(cand[k][0], 12), -AM.OUT_ORDER.index(k)))
    return kbest, cand[kbest][1], cand[kbest][0]


def out_score(T, cond, k, sgn):
    return (T["refusal"][cond] if k == "refusal" else T["D"][cond][k].astype(np.float64)) * sgn


def ch3(F, T, B, confirm, prompt_tokens=None):
    need = ("C0", "D1", "D2")
    if not all(c in F["D"] for c in need) or not all(c in T["D"] for c in need):
        return {"skipped": "thiếu D1/D2/C0 trên FIT hoặc EVAL"}
    fi = np.where(np.logical_and.reduce([F["valid_c"][c] for c in need]) & F["valid"])[0]
    ei = np.where(np.logical_and.reduce([T["valid_c"][c] for c in need]))[0]
    lv = {"low": "D1", "mid": "D2", "high": "C0"}
    emF = {k: F["em"][c].astype(float) for k, c in lv.items()}
    coF = {k: F["D"][c]["n_vis"].astype(float) for k, c in lv.items()}
    emT = {k: T["em"][c].astype(float) for k, c in lv.items()}
    coT = {k: T["D"][c]["n_vis"].astype(float) for k, c in lv.items()}
    y1, y2 = (~F["em"]["D1"]).astype(int), (~F["em"]["D2"]).astype(int)
    res = {"n_fit": int(len(fi)), "n_eval": int(len(ei)), "confirmatory": bool(confirm),
           "fit_label_rate_D1_wrong": float(y1[fi].mean()), "fit_label_rate_D2_wrong": float(y2[fi].mean())}
    if len(set(y1[fi].tolist())) < 2 or len(set(y2[fi].tolist())) < 2:
        res["skipped"] = "nhãn D1-sai hoặc D2-sai trên FIT chỉ có một lớp"
        return res
    folds = AM.item_folds(F, fi)                    # mục 9.2 bước 1: hai probe dùng chung cách chia nếp
    H = lambda X, c, ix: AM.H_of(X, c)[ix]
    # PC2
    p1F, p1T = oof_and_full(F, T, fi, ei, folds, lambda ix: H(F, "D1", ix), lambda ix: H(T, "D1", ix), y1, make_probe)
    p2F, p2T = oof_and_full(F, T, fi, ei, folds, lambda ix: H(F, "D2", ix), lambda ix: H(T, "D2", ix), y2, make_probe)
    # OUT_D2
    k1, g1, a1 = best_output(F, fi, "D1", y1)
    k2, g2, a2 = best_output(F, fi, "D2", y2)
    res["OUT_D2_signals"] = {"stage1": {"signal": k1, "sign": g1, "fit_auroc": a1}, "stage2": {"signal": k2, "sign": g2, "fit_auroc": a2}}
    o1F, o2F = out_score(F, "D1", k1, g1), out_score(F, "D2", k2, g2)
    o1T, o2T = out_score(T, "D1", k1, g1)[ei], out_score(T, "D2", k2, g2)[ei]
    # QONLY2: cùng điểm hai bậc
    qF = [F["items"][i]["q"] for i in range(F["n"])]
    qT = [T["items"][i]["q"] for i in range(T["n"])]

    def make_q(Xtxt, y):
        vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 4))
        m = AM.lr(AM.QONLY_C).fit(vec.fit_transform(Xtxt), y)
        return lambda Z: m.decision_function(vec.transform(Z))
    qoF, qoT = oof_and_full(F, T, fi, ei, folds, lambda ix: [qF[i] for i in ix], lambda ix: [qT[i] for i in ix], y1, make_q)
    pols = {"PC2": (p1F, p2F, p1T, p2T), "OUT_D2": (o1F, o2F, o1T, o2T), "QONLY2": (qoF, qoF, qoT, qoT)}
    # chọn trên FIT
    sub = lambda d, ix: {k: v[ix] for k, v in d.items()}
    emFf, coFf, emTe, coTe = sub(emF, fi), sub(coF, fi), sub(emT, ei), sub(coT, ei)
    cap = float(coFf["mid"].mean())
    res["fit_fixed"] = {k: {"EM": float(emFf[k].mean()), "cost": float(coFf[k].mean())} for k in lv}
    res["fit_cap_cost_fixed_mid"] = cap
    chosen, per_item = {}, {}
    n = T["n"]

    def full_len(v):
        a = np.full(n, np.nan)
        a[ei] = v
        return a
    for name, (sF1, sF2, sT1, sT2) in pols.items():
        pts = []
        for r1 in R1_GRID:
            for r2 in R2_GRID:
                e, c, _, _ = simulate(sF1[fi], sF2[fi], r1, r2, emFf, coFf)
                pts.append((r1, r2, float(e.mean()), float(c.mean())))
        sel = select_point(pts, cap)
        front = pareto(pts)
        curve = []
        for r1, r2, emf, cf in front:
            e, c, _, _ = simulate(sT1, sT2, r1, r2, emTe, coTe)
            curve.append({"r1": r1, "r2": r2, "EM_fit": emf, "cost_fit": cf, "EM_eval": float(e.mean()), "cost_eval": float(c.mean())})
        entry = {"pareto_fit_eval": curve, "n_grid": len(pts)}
        if sel is None:
            entry["selected"] = None
            res[name] = entry
            continue
        r1, r2, emf, cf = sel
        e, c, u1, u2 = simulate(sT1, sT2, r1, r2, emTe, coTe)
        entry.update(selected={"r1": r1, "r2": r2, "EM_fit": emf, "cost_fit": cf},
                     eval_rate_mid=float(u1.mean()), eval_rate_high=float(u2.mean()),
                     eval_rate_high_given_mid=float(u2.sum() / max(u1.sum(), 1)))
        chosen[name] = (r1, r2, float(u1.mean()), float(u2.mean()))
        per_item[name] = (full_len(e), full_len(c), full_len(u1.astype(float)), full_len(u2.astype(float)))
        res[name] = entry
    # RAND: kỳ vọng đúng, cùng số câu lên giữa và lên cao như PC2 trên EVAL (tỷ lệ thực k/n, mục 18)
    if "PC2" in chosen:
        r1, r2, q1, q2 = chosen["PC2"]
        e = (1 - q1) * emTe["low"] + (q1 - q2) * emTe["mid"] + q2 * emTe["high"]
        c = coTe["low"] + q1 * coTe["mid"] + q2 * coTe["high"]
        per_item["RAND"] = (full_len(e), full_len(c), full_len(np.full(len(ei), q1)), full_len(np.full(len(ei), q2)))
        res["RAND"] = {"r1": r1, "r2": r2, "rate_mid": q1, "rate_high": q2}
    # PC1 (phụ): một bậc thấp -> cao, probe thấp, chọn tỷ lệ theo cùng quy tắc
    pts1 = []
    for r in R1_GRID:
        e, c, _ = simulate_one(p1F[fi], r, emFf, coFf)
        pts1.append((r, 0.0, float(e.mean()), float(c.mean())))
    s1 = select_point(pts1, cap)
    if s1 is not None:
        e, c, u = simulate_one(p1T, s1[0], emTe, coTe)
        per_item["PC1"] = (full_len(e), full_len(c), full_len(u.astype(float)), full_len(np.zeros(len(ei))))
        res["PC1"] = {"selected": {"r": s1[0], "EM_fit": s1[2], "cost_fit": s1[3]}, "eval_rate_high": float(u.mean())}
    else:
        res["PC1"] = {"selected": None}
    for k, cnd in lv.items():
        per_item["fixed_" + k] = (emT[k].astype(float), coT[k].astype(float), None, None)
    # đánh giá trên EVAL, bootstrap ảnh (không chọn lại gì trong bootstrap)
    pop = AM.Pop(ei, T["group"], B)
    emA = {k: emT[k] for k in lv}
    coA = {k: coT[k] for k in lv}
    res["eval"] = {}
    for name, (e, c, _, _) in per_item.items():
        r = {"EM": pop.stat(lambda ix, e=e: float(e[ix].mean())), "cost": pop.stat(lambda ix, c=c: float(c[ix].mean()))}
        if not name.startswith("fixed_"):
            r["excess_over_fixed"] = pop.stat(lambda ix, e=e, c=c: excess(e, c, emA, coA, ix))
        if prompt_tokens is not None:
            r["prompt_tokens_mean"] = prompt_cost(per_item[name], prompt_tokens, ei, name)
        res["eval"][name] = r
    hyp = {}
    if "PC2" in per_item:
        eP, cP = per_item["PC2"][:2]
        hyp["H6"] = {"delta": pop.stat(lambda ix: excess(eP, cP, emA, coA, ix))}
        if "OUT_D2" in per_item:
            eO, cO = per_item["OUT_D2"][:2]
            hyp["H7"] = {"delta": pop.stat(lambda ix: excess(eP, cP, emA, coA, ix) - excess(eO, cO, emA, coA, ix))}
        eR = per_item["RAND"][0]
        hyp["H8"] = {"delta": pop.stat(lambda ix: float(eP[ix].mean() - eR[ix].mean()))}
        for h in hyp.values():
            h["verdict"] = (verdict_ci(h["delta"]) if confirm is True else
                            "không đánh giá được (" + confirm + ")" if isinstance(confirm, str) else "mô tả (không phán quyết)")
    res["hypotheses"] = hyp
    return res


def prompt_cost(pi, pt, ei, name):
    """Tổng token prompt trung bình (ảnh + chữ) theo chính sách; pt: điều kiện -> mảng theo câu (NaN nếu thiếu)."""
    if any(c not in pt for c in ("D1", "D2", "C0")):
        return None
    e, c, u1, u2 = pi
    lo, mi, hi = pt["D1"][ei], pt["D2"][ei], pt["C0"][ei]
    if name.startswith("fixed_"):
        v = {"fixed_low": lo, "fixed_mid": mi, "fixed_high": hi}[name]
    elif name == "PC1":
        v = lo + u1[ei] * hi
    else:
        v = lo + u1[ei] * mi + u2[ei] * hi
    return float(np.nanmean(v)) if np.isfinite(v).any() else None


def load_prompt_tokens(d, short, ds, qids):
    p = os.path.join(d, "prompt_tokens", short, f"{ds}_eval.json")
    if not os.path.exists(p):
        return None
    js = jload(p)
    return {c: np.array([float(js[c][q][0]) if q in js.get(c, {}) else np.nan for q in qids]) for c in js}


# ------------------------------------------------------------------ một ô (mục 7, 8)
def analyze_cell(cell, ent, fit_dir, eval_dir, B, audit_rows=None):
    ds, short = CELLS[cell]
    R = {"cell": cell, "dataset": ds, "model": short, "dir": ent["dir"]}
    info = ent["summary"].get("models", {}).get(short, {}).get("datasets", {}).get(ds, {})
    R["fp16_check"] = info.get("fp16_check")
    if info.get("stopped") or info.get("error") or not (info.get("fp16_check") or {}).get("pass", False):
        R["not_evaluable"] = "kiểm fp16 không đạt hoặc lượt lỗi: " + str(info.get("stopped") or info.get("error", ""))[:200]
        return R, None
    miss = [f"{s}_{c}" for s, cl in (("fit", FIT_CONDS), ("eval", EVAL_CONDS)) for c in cl if (s, c) not in ent["src"]]
    if miss or not info.get("complete", False):
        R["not_evaluable"] = f"lượt chưa đủ: thiếu {miss}" if miss else "lượt chưa đủ (complete = false)"
        return R, None
    F = load_set({c: ent["src"][("fit", c)] for c in FIT_CONDS}, fit_dir, ds)
    T = load_set({c: ent["src"][("eval", c)] for c in EVAL_CONDS}, eval_dir, ds)
    S, finfo = AM.build_detectors(F)
    R.update(fit=finfo, n_eval_items=T["n"], n_eval_valid=int(T["valid"].sum()), n_eval_invalid_excluded=int((~T["valid"]).sum()))
    vi = np.where(T["valid"])[0]
    R["behavior"] = {c: {"EM": float(T["em"][c][vi].mean()), "ANLS": float(T["anls"][c][vi].mean()), "refusal": float(T["refusal"][c][vi].mean())}
                     for c in EVAL_CONDS}
    c0 = T["em"]["C0"][vi]
    R["behavior"]["E1_EM_given_C0_EM"] = [int((c0 & T["em"]["E1"][vi]).sum()), int(c0.sum())]
    R["readability_gate"] = {"EM_C0_eval": float(c0.mean()), "threshold": GATE_EM, "pass": bool(c0.mean() >= GATE_EM)}
    q0ok = T["anls"]["Q0"] >= 0.5
    prim = np.where(T["valid"] & ~q0ok)[0]
    R["primary"] = AM.hyp_block(T, S, prim, B)
    R["q0_correct_stratum_n"] = int((T["valid"] & q0ok).sum())
    if not R["readability_gate"]["pass"]:
        R["not_evaluable"] = "cổng đọc được: EM C0 < 0,15"
        R["c0_em_correct_only"] = AM.hyp_block(T, S, [i for i in prim if T["em"]["C0"][i]], B)
    # 8.1–8.7
    R["s1_image_span"] = AM.hyp_block(T, S, [i for i in prim if T["src"][i] == "image-span"], B)
    qi = np.where(T["valid"] & q0ok)[0]
    if len(qi) >= 30:
        R["s2_q0_correct"] = AM.hyp_block(T, S, qi, B, full=False)
    else:
        R["s2_q0_correct"] = {"n_items": int(len(qi)), "mean_scores": {d: {c: float(np.mean(S(T, d, c)[qi])) if len(qi) else None
                                                                          for c in ("C0", "E1", "E2")} for d in ("P1", "OUT")}}
    whole, same, height = item_features_v2(T, eval_dir)
    R["s3_e1_whole_box"] = AM.hyp_block(T, S, [i for i in prim if whole[i]], B, full=False)
    R["s4_same_char_type"] = AM.hyp_block(T, S, [i for i in prim if same[i] is True], B, full=False)
    R["s4_n_unknown_host_text"] = int(sum(1 for i in prim if same[i] is None))
    R["s5_excl_e1_em_correct"] = AM.hyp_block(T, S, [i for i in prim if not T["em"]["E1"][i]], B, full=False)
    pop = AM.Pop(prim, T["group"], B)
    sc = {d: {c: S(T, d, c) for c in ("C0", "E1", "E2")} for d in ("P1", "P2", "P3", "OUT")}
    R["s6_probes"] = {}
    for d in ("P2", "P3"):
        R["s6_probes"][d] = {
            "AUROC_E1E2": pop.stat(lambda ix, d=d: auroc_xy(sc[d]["E1"][ix], sc[d]["E2"][ix])),
            "AUROC_E2C0": pop.stat(lambda ix, d=d: auroc_xy(sc[d]["E2"][ix], sc[d]["C0"][ix])),
            "diff_E1E2_vs_P1": pop.stat(lambda ix, d=d: auroc_xy(sc[d]["E1"][ix], sc[d]["E2"][ix]) - auroc_xy(sc["P1"]["E1"][ix], sc["P1"]["E2"][ix])),
            "diff_E2C0_vs_P1": pop.stat(lambda ix, d=d: auroc_xy(sc[d]["E2"][ix], sc[d]["C0"][ix]) - auroc_xy(sc["P1"]["E2"][ix], sc["P1"]["C0"][ix])),
        }
    R["s7_layers"] = {}
    for j, fr in enumerate(V.LAYER_FRACS):
        s1, s2 = S(T, f"L{j}", "E1"), S(T, f"L{j}", "E2")
        R["s7_layers"][str(fr)] = pop.stat(lambda ix, s1=s1, s2=s2: auroc_xy(s1[ix], s2[ix]))
    # 8.9 kiểm người (chỉ A1)
    if audit_rows is not None:
        R["s9_audit"], drop = audit_block(audit_rows, T)
        R["s9_excl_A"] = AM.hyp_block(T, S, [i for i in prim if i not in drop], B, full=False)
    # 8.11 SC (chỉ A1)
    if cell == PRIMARY_CELL:
        R["s11_sc"] = sc_block(ent, short, T, prim, sc, B)
    # 8.12 P1-R
    R["s12_p1r"] = p1_resample(F, T, prim)
    # 8.14 thăm dò
    R["s14_explore"] = explore(F, T, S, prim, height, fit_dir)
    # 9 CH3
    pt = load_prompt_tokens(ent["dir"], short, ds, T["qids"])
    # mục 18: ô A1 không qua cổng đọc được thì H6–H8 vẫn tính số nhưng ghi "không đánh giá được"
    conf = (cell == PRIMARY_CELL) and (True if not R.get("not_evaluable") else "A1 " + R["not_evaluable"])
    R["ch3"] = ch3(F, T, B, confirm=conf, prompt_tokens=pt)
    return R, (F, T, S, prim)


def item_features_v2(T, erase_dir):
    """Như v1 (analyze_main.item_features). Mục 8.4 v2: 'số' tính trên chữ đã bỏ dấu phẩy ngăn nghìn; digit_ratio đếm ký tự chữ-số nên
    bỏ dấu phẩy không đổi kết quả, vẫn áp L.strip_thousands cho đúng chữ của protocol."""
    T2 = dict(T)
    T2["items"] = [dict(it, golds=[L.strip_thousands(g) for g in it["golds"]]) for it in T["items"]]
    return AM.item_features(T2, erase_dir)


def audit_block(rows, T):
    pos = lambda v: (v or "").strip() in ("y", "?")
    qpos = {q: i for i, q in enumerate(T["qids"])}
    A = [r["qid"] for r in rows if pos(r["e1_answer_still_readable"])]
    out = {"n_audited": len(rows), "A": len(A),
           "B1": sum(1 for r in rows if not pos(r["e1_answer_still_readable"]) and pos(r["e1_inferable_from_image"])),
           "B2": sum(1 for r in rows if not pos(r["e1_answer_still_readable"]) and pos(r["e1_inferable_from_knowledge"])),
           "C": sum(1 for r in rows if pos(r["e2_erased_region_reveals_answer"])),
           "n_not_in_eval": sum(1 for r in rows if r["qid"] not in qpos)}
    return out, {qpos[q] for q in A if q in qpos}


def sc_block(ent, short, T, prim, sc, B):
    d = ent["dir"]
    tx = {}
    for c in ("C0", "E1", "E2"):
        p = os.path.join(d, "sc", short, f"en_eval_{c}.json")
        if not os.path.exists(p):
            return {"skipped": f"thiếu {p}"}
        js = jload(p)
        pos = {q: i for i, q in enumerate(T["qids"])}
        for q, v in js.items():
            assert v["i"] == pos[q] and v["seed"] == SEED_SC + v["i"], ("chỉ số hay hạt giống SC sai", q, v["i"], v["seed"])
        tx[c] = np.array([V2.sc_score(js[q]["texts"], E.norm_text) if q in js else np.nan for q in T["qids"]])
    ok = np.isfinite(tx["C0"]) & np.isfinite(tx["E1"]) & np.isfinite(tx["E2"])
    ix0 = [i for i in prim if ok[i]]
    pop = AM.Pop(ix0, T["group"], B)
    a = lambda s, x, y: (lambda ix: auroc_xy(s[x][ix], s[y][ix]))
    return {"n_items": int(len(pop.idx)), "n_missing_in_primary": int(len(prim) - len(ix0)),
            "AUROC_SC_E1E2": pop.stat(a(tx, "E1", "E2")), "AUROC_SC_E2C0": pop.stat(a(tx, "E2", "C0")),
            **{f"diff_E1E2_SC_minus_{d}": pop.stat(lambda ix, d=d: auroc_xy(tx["E1"][ix], tx["E2"][ix]) - auroc_xy(sc[d]["E1"][ix], sc[d]["E2"][ix]))
               for d in ("P1", "OUT")},
            **{f"diff_E2C0_SC_minus_{d}": pop.stat(lambda ix, d=d: auroc_xy(tx["E2"][ix], tx["C0"][ix]) - auroc_xy(sc[d]["E2"][ix], sc[d]["C0"][ix]))
               for d in ("P1", "OUT")}}


def p1_resample(F, T, prim):
    fi = np.where(F["valid"])[0]
    imgs = sorted(set(F["group"][fi].tolist()))
    by = {g: [] for g in imgs}
    for i in fi:
        by[F["group"][i]].append(i)
    vals = []
    for i in range(N_P1R):
        dr = np.random.default_rng(SEED_P1R + i).integers(0, len(imgs), size=len(imgs))
        tr = np.asarray([j for k in dr for j in by[imgs[k]]], int)
        f = AM.fit_probe(AM.H_of(F, "E1")[tr], AM.H_of(F, "C0")[tr])
        vals.append(auroc_xy(f(AM.H_of(T, "E1")[prim]), f(AM.H_of(T, "E2")[prim])))
    v = np.array(vals, float)
    return {"n_refits": N_P1R, "seeds": [SEED_P1R, SEED_P1R + N_P1R - 1], "AUROC_P1_E1E2": vals,
            "mean": float(np.nanmean(v)), "sd": float(np.nanstd(v, ddof=1))}


def explore(F, T, S, prim, height, fit_dir):
    _, _, hF = item_features_v2(F, fit_dir)
    cuts = np.nanquantile(hF[F["valid"]], [1 / 3, 2 / 3]).tolist()
    groups = {"height_low": [i for i in prim if height[i] <= cuts[0]], "height_mid": [i for i in prim if cuts[0] < height[i] <= cuts[1]],
              "height_high": [i for i in prim if height[i] > cuts[1]],
              "image_span": [i for i in prim if T["src"][i] == "image-span"], "multi_span": [i for i in prim if T["src"][i] == "multi-span"]}
    if T["lang"] == "vi":
        groups["diacritics"] = [i for i in prim if E.has_diacritics(E.norm_text(T["items"][i]["golds"][0]))]
        groups["no_diacritics"] = [i for i in prim if not E.has_diacritics(E.norm_text(T["items"][i]["golds"][0]))]
    for t in sorted({it.get("image_type", "") for it in T["items"]} - {""}):
        groups["type_" + t] = [i for i in prim if T["items"][i].get("image_type") == t]
    out = {"height_cuts_fit": cuts}
    sd = {d: {c: S(T, d, c) for c in ("C0", "D1")} for d in ("P1", "OUT")}
    for name, ix in groups.items():
        ix = np.asarray(ix, int)
        out[name] = {"n": int(len(ix)), "EM_C0": float(T["em"]["C0"][ix].mean()) if len(ix) else None,
                     "EM_D1": float(T["em"]["D1"][ix].mean()) if len(ix) else None,
                     **{f"AUROC_{d}_D1C0": auroc_xy(sd[d]["D1"][ix], sd[d]["C0"][ix]) for d in ("P1", "OUT")}}
    return out


# ------------------------------------------------------------------ PX (8.10), GEE (8.13), tham chiếu v1
def px_block(cell, T_en, prim, F_vi, B, S_en):
    fi = np.where(F_vi["valid_c"]["E1"] & F_vi["valid_c"]["C0"])[0]
    f = AM.fit_probe(AM.H_of(F_vi, "E1")[fi], AM.H_of(F_vi, "C0")[fi])         # gồm cả bộ chuẩn hóa, áp nguyên
    sE1, sE2 = f(AM.H_of(T_en, "E1")), f(AM.H_of(T_en, "E2"))
    p1E1, p1E2 = S_en(T_en, "P1", "E1"), S_en(T_en, "P1", "E2")
    pop = AM.Pop(prim, T_en["group"], B)
    return {"n_fit_vi": int(len(fi)), "n_eval_en": int(len(pop.idx)),
            "AUROC_PX_E1E2": pop.stat(lambda ix: auroc_xy(sE1[ix], sE2[ix])),
            "diff_PX_minus_P1en": pop.stat(lambda ix: auroc_xy(sE1[ix], sE2[ix]) - auroc_xy(p1E1[ix], p1E2[ix])),
            "note": "không phán quyết; FIT (vi) của Qwen2.5 v1 chạy bf16, EVAL (en) fp16 (mục 4.5)"}


def p1_pairs(T, S, prim):
    s1, s2 = S(T, "P1", "E1"), S(T, "P1", "E2")
    return [(T["group"][i], float(s1[i]), float(s2[i])) for i in prim]


def gee_block(pairs):
    """pairs: list (ô, bộ dữ liệu, mô hình, là v1, [(ảnh, điểm E1, điểm E2)])."""
    try:
        import statsmodels.api as sm
        import statsmodels.formula.api as smf
    except Exception as e:
        return {"done": False, "reason": "không làm: chưa cài statsmodels (mục 8.13) | " + repr(e)[:80]}
    import pandas as pd
    rows = []
    for cell, ds, model, is_v1, pr in pairs:
        for g, a, b in pr:
            ys = [1.0] if a > b else ([0.0] if a < b else [1.0, 0.0])       # hòa: hai bản ghi 1 và 0
            for y in ys:
                rows.append({"y": y, "dataset": ds, "model": model, "cluster": f"{ds}:{g}", "cell": cell, "v1": is_v1})
    df = pd.DataFrame(rows)
    md = smf.gee("y ~ C(dataset, Treatment('en')) + C(model, Treatment('Qwen2.5-VL-7B-Instruct'))", "cluster", df,
                 family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable())
    fit = md.fit()
    return {"done": True, "n_rows": len(df), "n_clusters": int(df["cluster"].nunique()), "cells": sorted(df["cell"].unique().tolist()),
            "params": fit.params.to_dict(), "bse_robust": fit.bse.to_dict(), "pvalues": fit.pvalues.to_dict(),
            "note": "chỉ mô tả; liên kết logit, tương quan trao đổi được, cụm = ảnh"}


def v1_ref(name, d, fit_dir, eval_dir):
    """Ô v1 (vi, Qwen): P1 học lại trên FIT v1 theo đúng cách v1, điểm trên EVAL v1 (cho GEE và PX)."""
    short = V1_SHORT[name]
    F = load_set(v1_sources(d, "fit", ("C0", "E1", "E2"), short), fit_dir, "vi")
    T = load_set(v1_sources(d, "eval", ("C0", "E1", "E2", "Q0"), short), eval_dir, "vi")
    S, _ = AM.build_detectors(F)
    prim = np.where(T["valid"] & ~(T["anls"]["Q0"] >= 0.5))[0]
    return F, T, S, prim


def ch3_vi_v1(name, d, em7, fit_dir, eval_dir, B):
    """Mô tả PC2 cho vi (E-M7): FIT C0/E1/E2/D1 của v1 + D2 của E-M7; EVAL v1 (C0, D1, D2)."""
    short = V1_SHORT[name]
    ent = scan_v2([em7]).get(("vi", short))
    if ent is None or ("fit", "D2") not in ent["src"]:
        return {"skipped": "thiếu D2 (vi) của E-M7"}
    info = ent["summary"].get("models", {}).get(short, {}).get("datasets", {}).get("vi", {})
    if not (info.get("fp16_check") or {}).get("pass", False) or not info.get("complete", False):
        return {"skipped": "E-M7: kiểm fp16 không đạt hoặc lượt chưa đủ"}
    src = v1_sources(d, "fit", ("C0", "E1", "E2", "D1"), short)
    src["D2"] = ent["src"][("fit", "D2")]
    F = load_set(src, fit_dir, "vi")
    T = load_set(v1_sources(d, "eval", ("C0", "D1", "D2"), short), eval_dir, "vi")
    out = ch3(F, T, B, confirm=False)
    out["note"] = "chỉ mô tả; D2 (FIT) fp16 ở E-M7, các điều kiện FIT khác của v1" + (" bf16" if name == "v1_qwen25" else " fp16")
    return out


# ------------------------------------------------------------------ chính
def run(args):
    import sklearn
    res = {"protocol": "docs/protocol_v2.md", "deviations": "docs/deviations_v2.md", "sklearn": sklearn.__version__, "numpy": np.__version__,
           "n_boot": args.boot, "seed_boot": AM.SEED_BOOT, "cells": {}}
    found = scan_v2(args.vlm or [])
    dirs = {"en": (args.en_fit_erase, args.en_eval_erase), "vi": (args.vi_fit_erase, args.vi_eval_erase)}
    audit_rows = None
    if args.audit:
        with open(args.audit, encoding="utf-8-sig", newline="") as f:
            audit_rows = list(csv.DictReader(f))
    loaded = {}
    for cell, (ds, short) in CELLS.items():
        ent = found.get((ds, short))
        if ent is None or not all(dirs[ds]):
            res["cells"][cell] = None
            continue
        R, data = analyze_cell(cell, ent, dirs[ds][0], dirs[ds][1], args.boot, audit_rows if cell == PRIMARY_CELL else None)
        res["cells"][cell] = R
        if data is not None:
            loaded[cell] = data
        print(f"== {cell} ({ds}, {short}): {cell_status(R)}")
    res["K"] = k1_k2(res["cells"])
    # tham chiếu v1 (vi, Qwen)
    v1 = {}
    for name, d in (("v1_qwen25", args.v1_qwen25), ("v1_qwen3", args.v1_qwen3)):
        if d and all(dirs["vi"]):
            v1[name] = v1_ref(name, d, *dirs["vi"])
    # PX
    res["s10_px"] = {}
    for cell in ("A1", "A2", "A3", "A5"):
        if cell not in loaded:
            continue
        srcname = PX_FIT_SOURCE[CELLS[cell][1]]
        Fvi = v1[srcname][0] if srcname in v1 else (loaded[srcname][0] if srcname in loaded else None)
        if Fvi is None:
            res["s10_px"][cell] = {"skipped": f"thiếu FIT (vi) của {srcname}"}
            continue
        F, T, S, prim = loaded[cell]
        res["s10_px"][cell] = px_block(cell, T, prim, Fvi, args.boot, S)
    # GEE
    pairs = [(c, CELLS[c][0], CELLS[c][1], False, p1_pairs(T, S, prim)) for c, (F, T, S, prim) in loaded.items()]
    pairs += [(n, "vi", V1_SHORT[n], True, p1_pairs(T, S, prim)) for n, (F, T, S, prim) in v1.items()]
    res["s13_gee"] = gee_block(pairs) if pairs else {"done": False, "reason": "không có ô"}
    # CH3 mô tả cho vi Qwen (E-M7)
    res["ch3_vi_qwen"] = {}
    for name, d in (("v1_qwen25", args.v1_qwen25), ("v1_qwen3", args.v1_qwen3)):
        if d and args.em7 and all(dirs["vi"]):
            res["ch3_vi_qwen"][name] = ch3_vi_v1(name, d, args.em7, *dirs["vi"], args.boot)
    return res


def main():
    ap = argparse.ArgumentParser()
    for k in ("en-fit-erase", "en-eval-erase", "vi-fit-erase", "vi-eval-erase", "v1-qwen25", "v1-qwen3", "em7", "audit"):
        ap.add_argument("--" + k)
    ap.add_argument("--vlm", nargs="*")
    ap.add_argument("--out", required=True)
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    res = run(a)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    f2 = lambda s: f"{s['est']:.3f} [{s['ci'][0]:.3f}, {s['ci'][1]:.3f}]"
    for c, R in res["cells"].items():
        if R and "primary" in R and R["primary"].get("n_items"):
            p = R["primary"]
            print(f"{c}: n {p['n_items']} câu / {p['n_images']} ảnh | OUT = {R['fit']['OUT']} | P1 {f2(p['AUROC_P1_E1E2'])} | OUT {f2(p['AUROC_OUT_E1E2'])}"
                  f" | Δ {f2(p['delta_P1_minus_OUT'])} -> {p['H3']} | H4 {p['H4']} | H5 {p['H5']}")
            h = R["ch3"].get("hypotheses", {})
            if h:
                print("   CH3:", {k: (f2(v["delta"]), v["verdict"]) for k, v in h.items()})
    print("K:", res["K"]["K1"], "/", res["K"]["K2"], "| ghi", a.out)


if __name__ == "__main__":
    main()
