"""Phân tích bảng kiểm người 40 câu (thăm dò, split train).

Chạy: python -I -X utf8 scripts/analyze_audit_pilot.py <output thăm dò> <audit_sheet.csv> <json ra>
Quy ước: "?" (không chắc) tính như "y" (thận trọng); "-" ở cột B = không hỏi vì A = y.
"""
import csv
import glob
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from evabst.vlmsig import anls  # noqa: E402


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 4), round(c + h, 4))


def load_cond(model_dir, cond):
    idx, text = [], []
    for f in sorted(glob.glob(os.path.join(model_dir, f"{cond}_c*.npz"))):
        z = np.load(f, allow_pickle=False)
        idx += z["idx"].tolist()
        text += z["text"].tolist()
    return dict(zip(idx, text))


def main(out_dir, sheet, out_json):
    recs = json.load(open(os.path.join(out_dir, "erase_records.json"), encoding="utf-8"))
    items = {it["qid"]: it for it in json.load(open(os.path.join(out_dir, "pilot_items.json"), encoding="utf-8"))}
    by_q = {r["qid"]: r for r in recs}
    with open(sheet, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    pos = lambda v: v.strip() in ("y", "?")

    n = len(rows)
    A = [r for r in rows if pos(r["e1_answer_still_readable"])]
    B = [r for r in rows if not pos(r["e1_answer_still_readable"]) and r["e1_answer_inferable_elsewhere"].strip() in ("y", "?")]
    B_unsure = [r for r in rows if r["e1_answer_inferable_elsewhere"].strip() == "?"]
    AB = [r for r in rows if pos(r["e1_answer_still_readable"]) or r["e1_answer_inferable_elsewhere"].strip() in ("y", "?")]
    C = [r for r in rows if pos(r["e2_erased_region_reveals_answer"])]
    clean = [r for r in rows if r not in AB]

    groups = {r["qid"]: by_q[r["qid"]]["group"] for r in rows}
    imgs_A = {groups[r["qid"]] for r in A}

    def breakdown(sub):
        out = {}
        for r in sub:
            rec = by_q[r["qid"]]
            k = f"{rec['answer_source']}|{rec['match']}"
            out[k] = out.get(k, 0) + 1
        return out

    # đối chiếu với câu trả lời mô hình (cùng thứ tự chọn như notebook)
    usable = sorted([r for r in recs if r["usable"]], key=lambda r: (r["group"], r["qid"]))
    models = {}
    for md in sorted(glob.glob(os.path.join(out_dir, "gen", "*"))):
        name = os.path.basename(md)
        c0, e1 = load_cond(md, "C0"), load_cond(md, "E1")
        nitem = len(c0)
        sel = usable[:nitem]
        res = {}
        for i, r in enumerate(sel):
            golds = items[r["qid"]]["golds"]
            if i in c0 and i in e1:
                res[r["qid"]] = {"c0_ok": anls(c0[i], golds) >= 0.5, "e1_ok": anls(e1[i], golds) >= 0.5, "e1_text": e1[i]}
        models[name] = res

    audited = {r["qid"]: r for r in rows}
    cross = {}
    for name, res in models.items():
        ov = [q for q in res if q in audited]
        tab = {}
        for q in ov:
            lab = "A" if pos(audited[q]["e1_answer_still_readable"]) else ("B" if audited[q]["e1_answer_inferable_elsewhere"].strip() in ("y", "?") else "sạch")
            key = f"{lab}|c0_ok={res[q]['c0_ok']}|e1_ok={res[q]['e1_ok']}"
            tab[key] = tab.get(key, 0) + 1
        still = [q for q in res if res[q]["c0_ok"] and res[q]["e1_ok"]]
        cross[name] = {"n_overlap_with_audit": len(ov), "table": dict(sorted(tab.items())),
                       "e1_still_correct_qids": still,
                       "e1_still_correct_in_audit": {q: (audited[q]["e1_answer_still_readable"], audited[q]["e1_answer_inferable_elsewhere"]) for q in still if q in audited}}

    out = {
        "n_items": n, "n_images": len(set(groups.values())),
        "A_readable": {"k": len(A), "rate": len(A) / n, "wilson95": wilson(len(A), n), "qids": [r["qid"] for r in A],
                        "n_images": len(imgs_A), "by_source_match": breakdown(A)},
        "B_inferable_given_not_A": {"k": len(B), "of_which_unsure": len(B_unsure), "qids": [r["qid"] for r in B], "by_source_match": breakdown(B)},
        "A_or_B": {"k": len(AB), "rate": len(AB) / n, "wilson95": wilson(len(AB), n)},
        "clean": {"k": len(clean), "by_source_match": breakdown(clean)},
        "C_control_broken": {"k": len(C), "wilson95": wilson(len(C), n)},
        "all_audit_by_source_match": breakdown(rows),
        "gate": "đề cương mục 10: dừng thiết kế xóa nếu TRÊN 20% ảnh E1 còn đọc được đáp án",
        "model_cross": cross,
    }
    json.dump(out, open(out_json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
