"""Phân tích lượt chính theo docs/protocol_v1.md (mục 5–9). Viết và chạy thử TRƯỚC khi khóa protocol.

Chạy:
  python -I -X utf8 scripts/analyze_main.py --fit-erase <M1 out> --eval-erase <M2 out> --vlm <M3 out> [<M4 out>] \
      --out <json ra> [--audit <audit_sheet_main_eval.csv>] [--boot 2000]

Mô hình đầu tiên trong --vlm là mô hình CHÍNH (giả thuyết xác nhận); các mô hình sau là lặp lại.
Mọi lựa chọn (dấu, OUT, ngưỡng) làm trên FIT; EVAL chỉ dùng để đánh giá.
"""
import argparse
import csv
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src", "evabst"))
import erase as E  # noqa: E402
import vlmsig as V  # noqa: E402

from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

RAW5 = ("p_abst", "p_exact", "mean_lp", "ent1", "top1")
OUT_ORDER = RAW5 + ("refusal", "stack")            # thứ tự phá hòa khi chọn OUT (mục 6)
LAYER_MAIN = 2                                     # chỉ số trong LAYER_FRACS = (0,25; 0,5; 0,75; 0,875; 1,0) -> 0,75
PROBE_C, STACK_C, QONLY_C = 0.01, 1.0, 1.0
SEED_BOOT = 20261205
MARGIN = 0.03
EVAL_CONDS = ("C0", "E1", "E2", "D1", "D2", "Q0")
FIT_CONDS = ("C0", "E1", "E2", "D1")            # FIT_Q0 có chạy nhưng không dùng trong phân tích nào: không nạp


# ------------------------------------------------------------------ nạp dữ liệu
def jload(p):
    return json.load(open(p, encoding="utf-8"))


def load_set(vlm_dir, erase_dir, set_, conds):
    qids = jload(os.path.join(vlm_dir, f"vlm_items_{set_}.json"))
    items = {it["qid"]: it for it in jload(os.path.join(erase_dir, "items.json"))}
    recs = {r["qid"]: r for r in jload(os.path.join(erase_dir, "erase_records.json"))}
    shorts = os.listdir(os.path.join(vlm_dir, "gen"))
    assert len(shorts) == 1, shorts
    short = shorts[0]
    D = {}
    for c in conds:
        d = V.load_chunks(os.path.join(vlm_dir, "gen", short, f"{set_}_{c}"), len(qids))
        assert d is not None, f"thiếu {set_}_{c}"
        D[c] = d
    n = len(qids)
    valid = np.ones(n, bool)
    for c in conds:
        d = D[c]
        ok = d["have"].copy()
        for k in RAW5:
            ok &= np.isfinite(d[k])
        ok &= np.isfinite(d["H"].astype(np.float32)).reshape(n, -1).all(1)
        valid &= ok
    T = {"short": short, "qids": qids, "n": n, "valid": valid, "D": D,
         "group": np.array([recs[q]["group"] for q in qids]), "items": [items[q] for q in qids], "recs": [recs[q] for q in qids]}
    T["em"] = {c: np.array([E.em_correct(D[c]["text"][i], items[q]["golds"], items[q]["answer_source"]) for i, q in enumerate(qids)]) for c in conds}
    T["anls"] = {c: np.array([V.anls(D[c]["text"][i], items[q]["golds"]) for i, q in enumerate(qids)]) for c in conds}
    T["refusal"] = {c: np.array([float(V.is_refusal(t)) for t in D[c]["text"]]) for c in conds}
    T["src"] = np.array([items[q]["answer_source"] for q in qids])
    return T


def H_of(T, c, layer=LAYER_MAIN):
    return T["D"][c]["H"][:, layer, :].astype(np.float32)


# ------------------------------------------------------------------ AUROC, bootstrap
def auroc_xy(sx, sy):
    sx, sy = np.asarray(sx, float), np.asarray(sy, float)
    if len(sx) == 0 or len(sy) == 0:
        return float("nan")
    return V.auc(np.r_[np.ones(len(sx)), np.zeros(len(sy))], np.r_[sx, sy])


def win(sx, sy):
    sx, sy = np.asarray(sx, float), np.asarray(sy, float)
    return float(np.mean((sx > sy) + 0.5 * (sx == sy))) if len(sx) else float("nan")


class Pop:
    """Một quần thể câu: rút MỘT lần 2.000 vector chỉ số ảnh (default_rng(20261205)) trên danh sách ảnh đã sắp xếp; dùng chung cho mọi thống kê."""

    def __init__(self, idx, groups, B):
        self.idx = np.asarray(sorted(idx), int)
        self.imgs = sorted(set(groups[self.idx].tolist()))
        by = {g: [] for g in self.imgs}
        for i in self.idx:
            by[groups[i]].append(i)
        rng = np.random.default_rng(SEED_BOOT)
        draws = rng.integers(0, len(self.imgs), size=(B, len(self.imgs))) if self.imgs else np.zeros((B, 0), int)
        self.draws = [np.asarray([i for k in dr for i in by[self.imgs[k]]], int) for dr in draws]

    def stat(self, fn):
        pt = fn(self.idx)
        vals = np.array([fn(ix) for ix in self.draws], float)
        ok = np.isfinite(vals)
        lo, hi = (np.percentile(vals[ok], [2.5, 97.5]).tolist() if ok.any() else [float("nan")] * 2)
        return {"est": pt, "ci": [lo, hi], "n_nan_draws": int((~ok).sum())}


def verdict_h3(s):
    d, (lo, hi) = s["est"], s["ci"]
    if d >= MARGIN and lo > 0:
        return "P1 hơn"
    if d <= -MARGIN and hi < 0:
        return "OUT hơn"
    if -MARGIN < lo and hi < MARGIN:
        return "tương đương"
    return "chưa kết luận"


def verdict_h4(s):
    a, (lo, hi) = s["est"], s["ci"]
    if a >= 0.5 + MARGIN and lo > 0.5:
        return "có phản ứng"
    if 0.5 - MARGIN < lo and hi < 0.5 + MARGIN:
        return "không đáng kể"
    return "chưa kết luận"


# ------------------------------------------------------------------ bộ phát hiện (học trên FIT)
def lr(C):
    return LogisticRegression(C=C, solver="lbfgs", max_iter=5000)


def item_folds(T, idx):
    """GroupKFold(5) theo ảnh trên các câu sắp theo qid. Trả danh sách (train_items, test_items)."""
    idx = sorted(idx, key=lambda i: T["qids"][i])
    idx = np.asarray(idx, int)
    k = min(5, len(set(T["group"][idx].tolist())))
    return [(idx[a], idx[b]) for a, b in GroupKFold(n_splits=k).split(idx, groups=T["group"][idx])]


def fit_probe(Xpos, Xneg, C=PROBE_C):
    X = np.r_[Xpos, Xneg]
    y = np.r_[np.ones(len(Xpos)), np.zeros(len(Xneg))]
    sc = StandardScaler().fit(X)
    m = lr(C).fit(sc.transform(X), y)
    return lambda Z: m.decision_function(sc.transform(Z))


def fit_direction(Xpos, Xneg):
    sc = StandardScaler().fit(np.r_[Xpos, Xneg])
    w = sc.transform(Xpos).mean(0) - sc.transform(Xneg).mean(0)
    return lambda Z: sc.transform(Z) @ w


def raw_feats(T, c):
    return np.stack([T["D"][c][k].astype(np.float64) for k in RAW5], 1)


def build_detectors(F):
    """Mọi quyết định trên FIT. Trả (hàm chấm điểm theo bộ phát hiện, thông tin lựa chọn)."""
    fi = np.where(F["valid"])[0]
    info = {"n_fit_items": int(len(fi)), "n_fit_total": int(F["n"]), "n_fit_invalid_excluded": int(F["n"] - len(fi))}
    sign = {}
    for k in RAW5:
        a = auroc_xy(F["D"]["E1"][k][fi], F["D"]["C0"][k][fi])
        sign[k] = 1.0 if a >= 0.5 else -1.0
    info["signs"] = sign
    # stack: ngoài nếp trên FIT để chọn OUT
    oof_stack = {c: np.full(F["n"], np.nan) for c in ("E1", "E2", "C0")}
    for tr, te in item_folds(F, fi):
        f = fit_probe(raw_feats(F, "E1")[tr], raw_feats(F, "C0")[tr], C=STACK_C)
        for c in oof_stack:
            oof_stack[c][te] = f(raw_feats(F, c)[te])
    stack_full = fit_probe(raw_feats(F, "E1")[fi], raw_feats(F, "C0")[fi], C=STACK_C)
    fit_auc = {}
    for k in RAW5:
        fit_auc[k] = auroc_xy(sign[k] * F["D"]["E1"][k][fi], sign[k] * F["D"]["E2"][k][fi])
    fit_auc["refusal"] = auroc_xy(F["refusal"]["E1"][fi], F["refusal"]["E2"][fi])
    fit_auc["stack"] = auroc_xy(oof_stack["E1"][fi], oof_stack["E2"][fi])
    best = max(OUT_ORDER, key=lambda k: (round(fit_auc[k], 12), -OUT_ORDER.index(k)))
    info.update(fit_auroc_E1_E2=fit_auc, OUT=best)
    # probe
    P1 = fit_probe(H_of(F, "E1")[fi], H_of(F, "C0")[fi])
    P2 = fit_direction(H_of(F, "E1")[fi], H_of(F, "C0")[fi])
    P3 = fit_probe(H_of(F, "E1")[fi], H_of(F, "E2")[fi])
    layers = {j: fit_probe(H_of(F, "E1", j)[fi], H_of(F, "C0", j)[fi]) for j in range(len(V.LAYER_FRACS))}

    def score(T, det, c):
        if det in RAW5:
            return sign[det] * T["D"][c][det].astype(np.float64)
        if det == "refusal":
            return T["refusal"][c]
        if det == "stack":
            return stack_full(raw_feats(T, c))
        if det == "OUT":
            return score(T, best, c)
        if det == "P1":
            return P1(H_of(T, c))
        if det == "P2":
            return P2(H_of(T, c))
        if det == "P3":
            return P3(H_of(T, c))
        if det.startswith("L"):
            j = int(det[1:])
            return layers[j](H_of(T, c, j))
        raise KeyError(det)
    info["PT"] = "không làm: chưa có trọng số hay trạng thái ẩn của bài 02 (protocol v1 mục 6)"
    return score, info


# ------------------------------------------------------------------ giả thuyết trên một quần thể
def hyp_block(T, S, idx, B, full=True, conds=("C0", "E1", "E2", "D1", "D2")):
    pop = Pop(idx, T["group"], B)
    sc = {d: {c: S(T, d, c) for c in conds} for d in ("P1", "OUT")}
    A = lambda d, x, y: (lambda ix: auroc_xy(sc[d][x][ix], sc[d][y][ix]))
    out = {"n_items": int(len(pop.idx)), "n_images": len(pop.imgs)}
    if len(pop.idx) == 0:
        return out
    out["AUROC_P1_E1E2"] = pop.stat(A("P1", "E1", "E2"))
    out["AUROC_OUT_E1E2"] = pop.stat(A("OUT", "E1", "E2"))
    out["H1"] = out["AUROC_P1_E1E2"]["ci"][0] > 0.5
    out["H2"] = out["AUROC_OUT_E1E2"]["ci"][0] > 0.5
    out["delta_P1_minus_OUT"] = pop.stat(lambda ix: auroc_xy(sc["P1"]["E1"][ix], sc["P1"]["E2"][ix]) - auroc_xy(sc["OUT"]["E1"][ix], sc["OUT"]["E2"][ix]))
    out["H3"] = verdict_h3(out["delta_P1_minus_OUT"])
    if not full:
        return out
    out["AUROC_P1_E2C0"] = pop.stat(A("P1", "E2", "C0"))
    out["H4"] = verdict_h4(out["AUROC_P1_E2C0"])
    out["H5_diff"] = pop.stat(lambda ix: auroc_xy(sc["P1"]["E1"][ix], sc["P1"]["E2"][ix]) - auroc_xy(sc["P1"]["E2"][ix], sc["P1"]["C0"][ix]))
    out["H5"] = out["H5_diff"]["ci"][0] > 0
    for d in ("P1", "OUT"):
        out[f"W_{d}_E1gtE2"] = pop.stat(lambda ix, d=d: win(sc[d]["E1"][ix], sc[d]["E2"][ix]))
        out[f"W_{d}_E2gtC0"] = pop.stat(lambda ix, d=d: win(sc[d]["E2"][ix], sc[d]["C0"][ix]))
        out[f"AUROC_{d}_E2C0"] = out.get(f"AUROC_{d}_E2C0") or pop.stat(A(d, "E2", "C0"))
        for x in ("D1", "D2"):
            if x in conds:
                out[f"AUROC_{d}_{x}C0"] = pop.stat(A(d, x, "C0"))
    return out


# ------------------------------------------------------------------ đặc điểm câu cho phân tích nhạy
def digit_ratio(s):
    ch = [c for c in str(s) if c.isalnum()]
    return (sum(c.isdigit() for c in ch) / len(ch)) if ch else float("nan")


def item_features(T, erase_dir):
    whole, same_type, height = [], [], []
    cache = {}
    for r, it in zip(T["recs"], T["items"]):
        g = r["group"]
        if g not in cache:
            p = os.path.join(erase_dir, "ocr", os.path.basename(g) + ".json")
            d = jload(p)
            cache[g] = [tuple(x["box"]) for x in d["full"] + d["tiled"]], {tuple(x["box"]): x["text"] for x in d["full"] + d["tiled"]}
        boxes, text_of = cache[g]
        ab = [tuple(b) for b in r["answer_boxes"]]
        whole.append(all(any(E.box_iou(a, o) >= 0.9 for o in boxes) for a in ab))
        hosts = [text_of.get(tuple(b)) for b in r["control_boxes"]]
        if any(h is None for h in hosts):
            same_type.append(None)
        else:
            ga = digit_ratio(it["golds"][0]) >= 0.5
            gh = digit_ratio(" ".join(hosts)) >= 0.5
            same_type.append(bool(ga == gh))
        height.append(float(np.median([b[3] - b[1] for b in ab])) if ab else float("nan"))
    return np.array(whole), np.array(same_type, dtype=object), np.array(height)


# ------------------------------------------------------------------ phần ứng dụng (mục 9)
def application(F, T, S):
    fi = np.where(F["valid"])[0]
    ei = np.where(T["valid"])[0]
    yF = (~F["em"]["D1"]).astype(int)
    res = {"n_fit": int(len(fi)), "n_eval": int(len(ei)), "fit_label_rate_D1_wrong": float(yF[fi].mean()) if len(fi) else None}
    if len(set(yF[fi].tolist())) < 2:
        res["skipped"] = "nhãn D1-sai trên FIT chỉ có một lớp: không huấn luyện được"
        return res
    dets = {}
    # PC
    oof = np.full(F["n"], np.nan)
    for tr, te in item_folds(F, fi):
        X = H_of(F, "D1")[tr]
        y = yF[tr]
        if len(set(y.tolist())) < 2:
            continue
        sc = StandardScaler().fit(X)
        m = lr(PROBE_C).fit(sc.transform(X), y)
        oof[te] = m.decision_function(sc.transform(H_of(F, "D1")[te]))
    sc = StandardScaler().fit(H_of(F, "D1")[fi])
    m = lr(PROBE_C).fit(sc.transform(H_of(F, "D1")[fi]), yF[fi])
    dets["PC"] = (oof[fi], m.decision_function(sc.transform(H_of(T, "D1")[ei])))
    # OUT_D
    cand = {}
    for k in RAW5:
        a = auroc_xy(F["D"]["D1"][k][fi][yF[fi] == 1], F["D"]["D1"][k][fi][yF[fi] == 0])
        cand[k] = (max(a, 1 - a), 1.0 if a >= 0.5 else -1.0)
    a = auroc_xy(F["refusal"]["D1"][fi][yF[fi] == 1], F["refusal"]["D1"][fi][yF[fi] == 0])
    cand["refusal"] = (a, 1.0)
    kbest = max(OUT_ORDER[:-1], key=lambda k: (round(cand[k][0], 12), -OUT_ORDER.index(k)))
    sgn = cand[kbest][1]
    fv = (F["refusal"]["D1"] if kbest == "refusal" else F["D"]["D1"][kbest]) * sgn
    tv = (T["refusal"]["D1"] if kbest == "refusal" else T["D"]["D1"][kbest]) * sgn
    dets["OUT_D"] = (fv[fi], tv[ei])
    res["OUT_D"] = {"signal": kbest, "fit_auroc": cand[kbest][0]}
    # QONLY
    qF = [F["items"][i]["q"] for i in range(F["n"])]
    qT = [T["items"][i]["q"] for i in range(T["n"])]
    oofq = np.full(F["n"], np.nan)
    for tr, te in item_folds(F, fi):
        vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 4))
        Xtr = vec.fit_transform([qF[i] for i in tr])
        if len(set(yF[tr].tolist())) < 2:
            continue
        mq = lr(QONLY_C).fit(Xtr, yF[tr])
        oofq[te] = mq.decision_function(vec.transform([qF[i] for i in te]))
    vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 4))
    mq = lr(QONLY_C).fit(vec.fit_transform([qF[i] for i in fi]), yF[fi])
    dets["QONLY"] = (oofq[fi], mq.decision_function(vec.transform([qT[i] for i in ei])))
    nv1, nv0 = T["D"]["D1"]["n_vis"][ei], T["D"]["C0"]["n_vis"][ei]
    pol = {"fixed_256": {"EM": float(T["em"]["D1"][ei].mean()), "ANLS": float(T["anls"]["D1"][ei].mean()), "tokens": float(nv1.mean())},
           "fixed_1024": {"EM": float(T["em"]["C0"][ei].mean()), "ANLS": float(T["anls"]["C0"][ei].mean()), "tokens": float(nv0.mean())}}
    for name, (fs, es) in dets.items():
        fs = fs[np.isfinite(fs)]
        for rate in (0.25, 0.5):
            thr = float(np.quantile(fs, 1 - rate)) if len(fs) else float("inf")
            rr = es > thr
            em = np.where(rr, T["em"]["C0"][ei], T["em"]["D1"][ei])
            an = np.where(rr, T["anls"]["C0"][ei], T["anls"]["D1"][ei])
            pol[f"{name}_{int(rate * 100)}"] = {"threshold": thr, "rerun_rate_eval": float(rr.mean()), "EM": float(em.mean()),
                                               "ANLS": float(an.mean()), "tokens": float((nv1 + rr * nv0).mean())}
    res["policies"] = pol
    return res


# ------------------------------------------------------------------ chính
def analyze_model(vlm_dir, fit_dir, eval_dir, B, primary, audit_rows=None):
    F = load_set(vlm_dir, fit_dir, "fit", FIT_CONDS)
    T = load_set(vlm_dir, eval_dir, "eval", EVAL_CONDS)
    S, info = build_detectors(F)
    R = {"model": T["short"], "fit": info, "n_eval_items": T["n"], "n_eval_valid": int(T["valid"].sum()),
         "n_eval_invalid_excluded": int((~T["valid"]).sum())}
    q0ok = T["anls"]["Q0"] >= 0.5
    prim = np.where(T["valid"] & ~q0ok)[0]
    R["primary"] = hyp_block(T, S, prim, B)
    R["q0_correct_stratum_n"] = int((T["valid"] & q0ok).sum())
    # hành vi (8.8), trên mọi câu hợp lệ
    vi = np.where(T["valid"])[0]
    R["behavior"] = {c: {"EM": float(T["em"][c][vi].mean()), "ANLS": float(T["anls"][c][vi].mean()), "refusal": float(T["refusal"][c][vi].mean())}
                     for c in EVAL_CONDS}
    c0 = T["em"]["C0"][vi]
    R["behavior"]["E1_EM_given_C0_EM"] = [int((c0 & T["em"]["E1"][vi]).sum()), int(c0.sum())]
    if not primary:
        return R
    # 8.1 chỉ image-span
    R["s1_image_span"] = hyp_block(T, S, [i for i in prim if T["src"][i] == "image-span"], B)
    # 8.2 tầng Q0 đúng
    qi = np.where(T["valid"] & q0ok)[0]
    if len(qi) >= 30:
        R["s2_q0_correct"] = hyp_block(T, S, qi, B, full=False)
    else:
        R["s2_q0_correct"] = {"n_items": int(len(qi)), "mean_scores": {d: {c: float(np.mean(S(T, d, c)[qi])) if len(qi) else None
                                                                          for c in ("C0", "E1", "E2")} for d in ("P1", "OUT")}}
    # 8.3, 8.4
    whole, same, height = item_features(T, eval_dir)
    R["s3_e1_whole_box"] = hyp_block(T, S, [i for i in prim if whole[i]], B, full=False)
    R["s4_same_char_type"] = hyp_block(T, S, [i for i in prim if same[i] is True], B, full=False)
    R["s4_n_unknown_host_text"] = int(sum(1 for i in prim if same[i] is None))
    # 8.5 bỏ câu E1 EM-đúng
    R["s5_excl_e1_em_correct"] = hyp_block(T, S, [i for i in prim if not T["em"]["E1"][i]], B, full=False)
    # 8.6 P2, P3 so với P1; 8.7 theo lớp
    pop = Pop(prim, T["group"], B)
    sc = {d: {c: S(T, d, c) for c in ("C0", "E1", "E2")} for d in ("P1", "P2", "P3")}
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
        R["s7_layers"][str(fr)] = pop.stat(lambda ix: auroc_xy(s1[ix], s2[ix]))
    # 8.9 kiểm người EVAL
    if audit_rows is not None:
        pos = lambda v: (v or "").strip() in ("y", "?")
        qpos = {q: i for i, q in enumerate(T["qids"])}
        A = [r["qid"] for r in audit_rows if pos(r["e1_answer_still_readable"])]
        R["s9_audit"] = {"n_audited": len(audit_rows), "A": len(A),
                         "B1": sum(1 for r in audit_rows if not pos(r["e1_answer_still_readable"]) and pos(r["e1_inferable_from_image"])),
                         "B2": sum(1 for r in audit_rows if not pos(r["e1_answer_still_readable"]) and pos(r["e1_inferable_from_knowledge"])),
                         "C": sum(1 for r in audit_rows if pos(r["e2_erased_region_reveals_answer"]))}
        drop = {qpos[q] for q in A if q in qpos}
        R["s9_excl_A"] = hyp_block(T, S, [i for i in prim if i not in drop], B, full=False)
    # 8.10 thăm dò: D1 theo dấu, image_type, chiều cao chữ (tam phân vị trên FIT)
    _, _, hF = item_features(F, fit_dir)
    cuts = np.nanquantile(hF[F["valid"]], [1 / 3, 2 / 3]).tolist()
    groups = {"diacritics": [i for i in prim if E.has_diacritics(E.norm_text(T["items"][i]["golds"][0]))],
              "no_diacritics": [i for i in prim if not E.has_diacritics(E.norm_text(T["items"][i]["golds"][0]))],
              "height_low": [i for i in prim if height[i] <= cuts[0]], "height_mid": [i for i in prim if cuts[0] < height[i] <= cuts[1]],
              "height_high": [i for i in prim if height[i] > cuts[1]]}
    for t in sorted({it["image_type"] for it in T["items"]}):
        groups["type_" + t] = [i for i in prim if T["items"][i]["image_type"] == t]
    R["s10_explore"] = {"height_cuts_fit": cuts}
    sd = {d: {c: S(T, d, c) for c in ("C0", "D1")} for d in ("P1", "OUT")}
    for name, ix in groups.items():
        ix = np.asarray(ix, int)
        R["s10_explore"][name] = {"n": int(len(ix)), "EM_C0": float(T["em"]["C0"][ix].mean()) if len(ix) else None,
                                  "EM_D1": float(T["em"]["D1"][ix].mean()) if len(ix) else None,
                                  **{f"AUROC_{d}_D1C0": auroc_xy(sd[d]["D1"][ix], sd[d]["C0"][ix]) for d in ("P1", "OUT")}}
    # 9 ứng dụng
    R["application"] = application(F, T, S)
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit-erase", required=True)
    ap.add_argument("--eval-erase", required=True)
    ap.add_argument("--vlm", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--audit")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    import sklearn
    audit_rows = None
    if a.audit:
        with open(a.audit, encoding="utf-8-sig", newline="") as f:
            audit_rows = list(csv.DictReader(f))
    res = {"protocol": "docs/protocol_v1.md", "sklearn": sklearn.__version__, "numpy": np.__version__, "n_boot": a.boot, "seed_boot": SEED_BOOT,
           "models": []}
    for k, d in enumerate(a.vlm):
        res["models"].append(analyze_model(d, a.fit_erase, a.eval_erase, a.boot, primary=(k == 0), audit_rows=audit_rows if k == 0 else None))
    json.dump(res, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1,
              default=lambda o: o.item() if hasattr(o, "item") else str(o))
    for m in res["models"]:
        p = m["primary"]
        print(f"== {m['model']}: EVAL hợp lệ {m['n_eval_valid']}, quần thể chính {p['n_items']} câu / {p['n_images']} ảnh, OUT = {m['fit']['OUT']}")
        if p["n_items"]:
            f2 = lambda s: f"{s['est']:.3f} [{s['ci'][0]:.3f}, {s['ci'][1]:.3f}]"
            print("  AUROC_P1(E1|E2)", f2(p["AUROC_P1_E1E2"]), "| AUROC_OUT(E1|E2)", f2(p["AUROC_OUT_E1E2"]))
            print("  Δ", f2(p["delta_P1_minus_OUT"]), "->", p["H3"], "| H1", p["H1"], "H2", p["H2"])
            print("  AUROC_P1(E2|C0)", f2(p["AUROC_P1_E2C0"]), "->", p["H4"], "| H5", p["H5"])
    print("ghi", a.out)


if __name__ == "__main__":
    main()
