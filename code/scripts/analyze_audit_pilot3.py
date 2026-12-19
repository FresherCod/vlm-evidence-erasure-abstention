"""Phân tích bảng kiểm người 40 câu thăm dò 3 (trang bản 3: cột A, B1, B2, C) và đối chiếu cổng ở docs/tham_do_3_cong.md.

Chạy: python -I -X utf8 scripts/analyze_audit_pilot3.py <output thăm dò 3> <audit_sheet_pilot3.csv> <json ra>
Quy ước (ghi trước): "?" (không chắc) tính như "y"; "-" ở B1/B2 = không hỏi vì A = y.
Cổng: G1 A <= 6/40; G2 C <= 2/40; G3 ước EVAL >= 150 (từ pilot_summary.json). B1 > 10/40 -> protocol v1 thêm phân tích nhạy chỉ image-span.
Đối chiếu mô hình: chỉ mô tả. Chỉ số khối npz i ứng với vlm_qids.json[i].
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

G1_MAX, G2_MAX, G3_MIN, B1_SENS = 6, 2, 150, 10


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
    recs = {r["qid"]: r for r in json.load(open(os.path.join(out_dir, "erase_records.json"), encoding="utf-8"))}
    items = {it["qid"]: it for it in json.load(open(os.path.join(out_dir, "pilot_items.json"), encoding="utf-8"))}
    S = json.load(open(os.path.join(out_dir, "pilot_summary.json"), encoding="utf-8"))
    audit_qids = json.load(open(os.path.join(out_dir, "audit", "audit_qids.json"), encoding="utf-8"))
    with open(sheet, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert sorted(r["qid"] for r in rows) == sorted(audit_qids), "bảng kiểm không khớp audit_qids.json"
    pos = lambda v: (v or "").strip() in ("y", "?")
    unsure = lambda v: (v or "").strip() == "?"
    n = len(rows)

    A = [r for r in rows if pos(r["e1_answer_still_readable"])]
    notA = [r for r in rows if not pos(r["e1_answer_still_readable"])]
    B1 = [r for r in notA if pos(r["e1_inferable_from_image"])]
    B2 = [r for r in notA if pos(r["e1_inferable_from_knowledge"])]
    C = [r for r in rows if pos(r["e2_erased_region_reveals_answer"])]
    clean = [r for r in notA if not pos(r["e1_inferable_from_image"]) and not pos(r["e1_inferable_from_knowledge"])]

    def by_source(sub):
        out = {}
        for r in sub:
            k = recs[r["qid"]]["answer_source"]
            out[k] = out.get(k, 0) + 1
        return out

    def info(sub, col=None):
        return {"k": len(sub), "rate": len(sub) / n, "wilson95": wilson(len(sub), n), "qids": [r["qid"] for r in sub],
                "of_which_unsure": sum(1 for r in sub if col and unsure(r[col])), "by_source": by_source(sub)}

    n_eval = S.get("n_eval_expected")
    gates = {
        "G1_A_le_6": {"value": len(A), "max": G1_MAX, "pass": len(A) <= G1_MAX},
        "G2_C_le_2": {"value": len(C), "max": G2_MAX, "pass": len(C) <= G2_MAX},
        "G3_eval_ge_150": {"value": n_eval, "min": G3_MIN, "pass": n_eval is not None and n_eval >= G3_MIN},
        "B1_gt_10_sensitivity_image_span_only": len(B1) > B1_SENS,
    }

    # đối chiếu mô hình
    vq = json.load(open(os.path.join(out_dir, "vlm_qids.json"), encoding="utf-8"))
    audited = {r["qid"]: r for r in rows}
    cross = {}
    for md in sorted(glob.glob(os.path.join(out_dir, "gen", "*"))):
        name = os.path.basename(md)
        conds = {c: load_cond(md, c) for c in ("C0", "E1", "E2", "Q0")}
        res = {}
        for i, q in enumerate(vq):
            if all(i in conds[c] for c in conds):
                g = items[q]["golds"]
                res[q] = {c: anls(conds[c][i], g) >= 0.5 for c in conds}
                res[q]["E1_text"] = conds["E1"][i]
        ov = [q for q in res if q in audited]

        def lab(q):
            r = audited[q]
            if pos(r["e1_answer_still_readable"]):
                return "A"
            if pos(r["e1_inferable_from_image"]) or pos(r["e1_inferable_from_knowledge"]):
                return "B"
            return "sạch"
        tab = {}
        for q in ov:
            k = f"{lab(q)}|C0={res[q]['C0']}|E1={res[q]['E1']}"
            tab[k] = tab.get(k, 0) + 1
        still = [q for q in res if res[q]["C0"] and res[q]["E1"]]
        b2_vs_q0 = {f"B2={pos(audited[q]['e1_inferable_from_knowledge'])}|Q0={res[q]['Q0']}": 0 for q in ov}
        for q in ov:
            b2_vs_q0[f"B2={pos(audited[q]['e1_inferable_from_knowledge'])}|Q0={res[q]['Q0']}"] += 1
        cross[name] = {"n_items": len(res), "n_overlap_with_audit": len(ov), "table": dict(sorted(tab.items())),
                       "e1_still_correct_given_c0": [len(still), sum(1 for q in res if res[q]["C0"])],
                       "e2_correct_given_c0": [sum(1 for q in res if res[q]["C0"] and res[q]["E2"]), sum(1 for q in res if res[q]["C0"])],
                       "e1_still_correct": {q: {"in_audit": q in audited, "label": lab(q) if q in audited else None,
                                                "e1_text": res[q]["E1_text"], "golds": items[q]["golds"]} for q in still},
                       "b2_vs_q0_on_overlap": b2_vs_q0}

    out = {"n_items": n, "n_images": len({recs[r['qid']]['group'] for r in rows}), "sheet": os.path.basename(sheet),
           "A_readable": info(A, "e1_answer_still_readable"), "B1_inferable_from_image": info(B1, "e1_inferable_from_image"),
           "B2_inferable_from_knowledge": info(B2, "e1_inferable_from_knowledge"), "clean": info(clean),
           "C_control_reveals_answer": info(C, "e2_erased_region_reveals_answer"), "audit_by_source": by_source(rows),
           "gates": gates, "model_cross": cross}
    json.dump(out, open(out_json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
