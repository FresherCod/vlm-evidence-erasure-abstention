"""Áp luật bản 3 (R0–R4, R1–R2) lên OCR ĐÃ LƯU của thăm dò 2, chỉ để MÔ TẢ (docs/tham_do_3_cong.md mục 5).

Không có bước kiểm bằng OCR (R5) vì máy không chạy EasyOCR; số "đủ điều kiện trước R5" là cận trên của tỷ lệ dùng được.
Với các câu có ảnh gốc trong audit/ (40 câu), ghi ảnh E1/E2 bản 3 vào <out_dir>/img để xem bằng mắt (không phát hành).

Chạy: python -I -X utf8 scripts/recompute_v3_on_pilot2.py <thư mục thăm dò 2> <thư mục ra>
"""
import collections
import json
import os
import sys

import numpy as np
import PIL.Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src", "evabst"))
import erase as E  # noqa: E402

SRC, DST = sys.argv[1], sys.argv[2]
os.makedirs(os.path.join(DST, "img"), exist_ok=True)
items = json.load(open(os.path.join(SRC, "pilot_items.json"), encoding="utf-8"))
recs2 = {r["qid"]: r for r in json.load(open(os.path.join(SRC, "erase_records.json"), encoding="utf-8"))}
audit = set(json.load(open(os.path.join(SRC, "audit", "audit_qids.json"), encoding="utf-8")))
SEED = 20261120

ocr_cache = {}


def ocr_lists(group):
    if group not in ocr_cache:
        d = json.load(open(os.path.join(SRC, "ocr", os.path.basename(group) + ".json"), encoding="utf-8"))
        ocr_cache[group] = [[dict(r, box=tuple(r["box"])) for r in d["full"]], [dict(r, box=tuple(r["box"])) for r in d["tiled"]]]
    return ocr_cache[group]


rows, why_counter = [], collections.Counter()
for it in items:
    if it.get("answer_source") not in E.ELIGIBLE_SOURCES:
        continue
    ol = ocr_lists(it["group"])
    loc = E.locate_item_v3(it, ol)
    row = {"qid": it["qid"], "src": it["answer_source"], "located": loc["ok"], "audit": it["qid"] in audit,
           "v2_usable": bool(recs2.get(it["qid"], {}).get("usable")), "v2_n_ans": len(recs2.get(it["qid"], {}).get("answer_boxes", []))}
    if loc["ok"]:
        allb = [r["box"] for o in ol for r in o] + loc["boxes"]
        W, H = max(b[2] for b in allb) + 10, max(b[3] for b in allb) + 10
        merged = E.merge_ocr(ol)
        qtok = E.question_tokens(it["q"])
        av = E.avoid_strings(it)
        for r in merged:
            why_counter[E.host_forbidden(r, loc["boxes"], loc["occ_boxes"], av, qtok) or "ok"] += 1
        cb, kind, ratio = E.control_boxes_v3(loc["boxes"], loc["occ_boxes"], merged, W, H, E.make_rng(SEED, it["qid"]), av, it["q"],
                                               all_ocr=[r for o in ol for r in o])
        row.update(kind=kind, ratio=ratio, n_ans=len(loc["boxes"]), kinds=loc["kinds"], match=loc["match"],
                   disp_e1=E.dispersion(loc["boxes"]), disp_e2=E.dispersion(cb) if cb else None, cb=cb, ab=loc["boxes"])
        p = os.path.join(SRC, "audit", it["qid"] + "_orig.jpg")
        if row["audit"] and os.path.exists(p) and cb:
            im = PIL.Image.open(p).convert("RGB")
            E.erase_boxes(im, loc["boxes"]).save(os.path.join(DST, "img", it["qid"] + "_E1v3.jpg"), quality=85)
            E.erase_boxes(im, cb).save(os.path.join(DST, "img", it["qid"] + "_E2v3.jpg"), quality=85)
    rows.append(row)


def report(rs, name):
    n = len(rs)
    loc = [r for r in rs if r["located"]]
    k = collections.Counter(r.get("kind") for r in loc)
    ok = [r for r in loc if r.get("kind") == "text"]
    rat = [r["ratio"] for r in ok]
    v2u = [r for r in rs if r["v2_usable"]]
    print(f"{name}: đủ điều kiện {n} | định vị {len(loc)} | kiểu đối chứng {dict(k)}")
    print(f"   qua R0–R4 (trước R5): {len(ok)} = {len(ok)/max(1,n):.1%} số đủ điều kiện -> ước EVAL tối đa {round(len(ok)/max(1,n)*700)}")
    if rat:
        print(f"   tỷ lệ diện tích E2/E1: trung vị {np.median(rat):.2f}, min {min(rat):.2f}, max {max(rat):.2f}")
        d1 = [r["disp_e1"] for r in ok if r["n_ans"] > 1]
        d2 = [r["disp_e2"] for r in ok if r["n_ans"] > 1]
        if d1:
            print(f"   độ tản (câu nhiều hộp, n={len(d1)}): E1 trung vị {np.median(d1):.1f}, E2 {np.median(d2):.1f}")
    print(f"   câu dùng được ở bản 2: {len(v2u)}; trong đó còn qua R0–R4: {sum(1 for r in v2u if r.get('kind') == 'text')}")
    more = [r for r in loc if r.get("n_ans", 0) > 0 and len(r.get("kinds", [])) > 1]
    print(f"   câu định vị bằng hơn một kiểu khớp (R4): {len(more)}")


report(rows, "tất cả")
report([r for r in rows if r["audit"]], "40 câu kiểm thăm dò 2")
print("lý do hộp OCR bị loại làm hộp chủ (đếm theo hộp × câu):", dict(why_counter.most_common()))
json.dump(rows, open(os.path.join(DST, "recompute_v3_rows.json"), "w", encoding="utf-8"), ensure_ascii=False, default=list)
print("ghi", os.path.join(DST, "recompute_v3_rows.json"))
