"""Xử lý một ảnh: định vị đáp án, tạo E1 (xóa đáp án) và E2 (xóa vùng đối chứng), kiểm lại bằng OCR trên vùng cắt,
và tạo tấm kiểm cho người (chủ dự án). Thuần Python + PIL; OCR được truyền vào dưới dạng hàm, nên chạy thử cục bộ được với OCR giả.

Được nhúng nguyên văn vào notebook Kaggle (tests/test_pipeline.py kiểm cục bộ).
"""
import html
import json
import os

import numpy as np

from erase import (box_area, boxes_overlap, control_boxes, erase_boxes, erased_area, locate_item, make_rng, parts_found, union_box)

VERIFY_MARGIN = 24           # nới vùng cắt khi OCR kiểm lại (điểm ảnh)
MAX_VERIFY_FRAC = 0.40       # một vùng cắt lớn hơn tỷ lệ này của ảnh thì không kiểm (ghi "skipped_large")


def crop_region(boxes, W, H, margin=VERIFY_MARGIN):
    u = union_box(boxes)
    return (max(0, u[0] - margin), max(0, u[1] - margin), min(W, u[2] + margin), min(H, u[3] + margin))


def merge_regions(regions):
    """Gộp các vùng cắt chồng nhau (để một dòng chữ không bị cắt làm đôi giữa hai vùng)."""
    regs = [tuple(r) for r in regions]
    changed = True
    while changed:
        changed = False
        out = []
        for r in regs:
            for k, q in enumerate(out):
                if boxes_overlap(r, q):
                    out[k] = union_box([r, q])
                    changed = True
                    break
            else:
                out.append(r)
        regs = out
    return regs


def process_image(img, ocr, items, seed, ocr_fn, allow_no_diacritics=True):
    """img: PIL RGB; ocr: kết quả OCR của ảnh gốc (dict box/text/conf); items: các câu của ảnh này;
    ocr_fn(PIL ảnh đủ, vùng (x0,y0,x1,y1)) -> danh sách dict box/text/conf của chữ TRONG vùng đó (kiểm lại trên vùng cắt;
    bản thật cắt ảnh rồi chạy EasyOCR).
    Trả (recs, images): recs là danh sách dict mỗi câu; images[qid] = (E1, E2) cho câu dùng được."""
    W, H = img.size
    recs, images = [], {}
    for it in items:
        loc = locate_item(it, ocr, allow_no_diacritics)
        rec = {"qid": it["qid"], "answer_source": it.get("answer_source"), "located": bool(loc["ok"]), "match": loc["match"],
               "n_parts": loc["n_parts"], "reason": loc["reason"], "answer_boxes": loc["boxes"], "control_boxes": [], "control_kind": None,
               "area_frac": None, "verify": None, "usable": False}
        if loc["ok"]:
            cb, kind = control_boxes(loc["boxes"], ocr, W, H, make_rng(seed, it["qid"]), answer=it["golds"][0])
            rec["control_boxes"], rec["control_kind"] = cb, kind
            rec["area_frac"] = erased_area(loc["boxes"], W, H) / float(W * H)
            if kind != "fail":
                e1 = erase_boxes(img, loc["boxes"])
                e2 = erase_boxes(img, cb)
                # kiểm lại theo TỪNG lần xuất hiện: vùng cắt phủ trọn các dòng OCR chứa đáp án (không chỉ phần đã xóa)
                regions = merge_regions([crop_region(g, W, H) for g in loc["groups"]])
                if any(box_area(cr) > MAX_VERIFY_FRAC * W * H for cr in regions):
                    v = {"status": "skipped_large"}
                else:
                    o0 = [ocr_fn(img, cr) for cr in regions]
                    o1 = [ocr_fn(e1, cr) for cr in regions]
                    o2 = [ocr_fn(e2, cr) for cr in regions]
                    v = {"status": "done", "n_regions": len(regions),
                         "orig_found": all(parts_found(o0, it)),
                         "e1_residual": any(parts_found(o1, it)),
                         "e2_intact": all(parts_found(o2, it))}
                rec["verify"] = v
                # dùng được: định vị được, đặt được đối chứng trên vùng chữ, và (nếu kiểm được) E1 sạch, E2 còn nguyên
                ok_v = v["status"] == "done" and not v["e1_residual"] and v["e2_intact"]
                rec["usable"] = bool(kind == "text" and ok_v)
                images[it["qid"]] = (e1, e2)
        recs.append(rec)
    return recs, images


def process_image_v2(img, ocr_lists, items, seed, ocr_fn, full_ocr_fn, allow_no_diacritics=True):
    """Bản 2 (thăm dò 2). Khác bản 1:
    - ocr_lists: NHIỀU danh sách OCR của ảnh gốc (toàn ảnh, và từng dải phóng to); định vị và chọn đối chứng trên tất cả;
    - khớp thêm phần lõi của đáp án (erase.locate_item_v2);
    - kiểm lại theo vùng cắt như bản 1, CỘNG kiểm sót trên TOÀN ảnh E1: full_ocr_fn(ảnh) -> danh sách các danh sách OCR
      (bản thật: toàn ảnh và từng dải phóng to). Còn sót mảnh nào (cụm hoặc lõi) thì câu không dùng được."""
    from erase import avoid_strings, locate_item_v2, merge_ocr, parts_found_v2
    W, H = img.size
    merged = merge_ocr(ocr_lists)
    recs, images = [], {}
    for it in items:
        loc = locate_item_v2(it, ocr_lists, allow_no_diacritics)
        rec = {"qid": it["qid"], "answer_source": it.get("answer_source"), "located": bool(loc["ok"]), "match": loc["match"],
               "n_parts": loc["n_parts"], "reason": loc["reason"], "answer_boxes": loc["boxes"], "n_core_boxes": loc.get("n_core_boxes", 0),
               "control_boxes": [], "control_kind": None, "area_frac": None, "verify": None, "usable": False}
        if loc["ok"]:
            cb, kind = control_boxes(loc["boxes"], merged, W, H, make_rng(seed, it["qid"]), answer=avoid_strings(it))
            rec["control_boxes"], rec["control_kind"] = cb, kind
            rec["area_frac"] = erased_area(loc["boxes"], W, H) / float(W * H)
            if kind != "fail":
                e1 = erase_boxes(img, loc["boxes"])
                e2 = erase_boxes(img, cb)
                regions = merge_regions([crop_region(g, W, H) for g in loc["groups"]])
                if any(box_area(cr) > MAX_VERIFY_FRAC * W * H for cr in regions):
                    v = {"status": "skipped_large"}
                else:
                    o0 = [ocr_fn(img, cr) for cr in regions]
                    o1 = [ocr_fn(e1, cr) for cr in regions]
                    o2 = [ocr_fn(e2, cr) for cr in regions]
                    full1 = full_ocr_fn(e1)
                    v = {"status": "done", "n_regions": len(regions),
                         "orig_found": all(parts_found_v2(o0, it)),
                         "e1_residual": any(parts_found_v2(o1, it)),
                         "e1_residual_full": any(parts_found_v2(full1, it)),
                         "e2_intact": all(parts_found_v2(o2, it))}
                rec["verify"] = v
                ok_v = v["status"] == "done" and not v["e1_residual"] and not v["e1_residual_full"] and v["e2_intact"]
                rec["usable"] = bool(kind == "text" and ok_v)
                images[it["qid"]] = (e1, e2)
        recs.append(rec)
    return recs, images


def process_image_v3(img, ocr_lists, items, seed, ocr_fn_abs, full_ocr_fn):
    """Bản 3 (thăm dò 3, docs/tham_do_3_cong.md, R0–R5). Khác bản 2:
    - định vị hợp cả ba kiểu khớp, nới hộp con, gộp hộp trùng (erase.locate_item_v3);
    - vùng đối chứng là trọn hộp OCR "hộp chủ", cùng cỡ, có vùng cấm (erase.control_boxes_v3), tỷ lệ diện tích 0,8–1,25;
    - kiểm lại: ocr_fn_abs(ảnh, vùng) trả hộp theo TỌA ĐỘ ẢNH GỐC.
      e2_intact theo TỪNG vùng cắt quanh đáp án; e2_control_erased: không còn chữ trong hộp chủ đã xóa.
    Câu dùng được = control_kind 'text' và orig_found và không sót E1 (vùng cắt, toàn ảnh) và e2_intact và e2_control_erased."""
    from erase import (avoid_strings, control_boxes_v3, dispersion, locate_item_v3, merge_ocr, parts_found_v3,
                       padded, _alnum_count, norm_ocr)
    W, H = img.size
    merged = merge_ocr(ocr_lists)
    recs, images = [], {}
    for it in items:
        loc = locate_item_v3(it, ocr_lists)
        rec = {"qid": it["qid"], "answer_source": it.get("answer_source"), "located": bool(loc["ok"]), "match": loc["match"],
               "match_kinds": loc.get("kinds", []), "n_parts": loc["n_parts"], "reason": loc["reason"], "answer_boxes": loc["boxes"],
               "occ_boxes": loc.get("occ_boxes", []), "n_core_boxes": loc.get("n_core_boxes", 0),
               "control_boxes": [], "control_kind": None, "area_ratio": None, "area_frac": None,
               "dispersion_e1": None, "dispersion_e2": None, "verify": None, "usable": False}
        if loc["ok"]:
            cb, kind, ratio = control_boxes_v3(loc["boxes"], loc["occ_boxes"], merged, W, H, make_rng(seed, it["qid"]),
                                               avoid_strings(it), it.get("q", ""),
                                               all_ocr=[r for o in ocr_lists for r in o])
            rec.update(control_boxes=[list(b) for b in cb], control_kind=kind, area_ratio=ratio,
                       area_frac=erased_area(loc["boxes"], W, H) / float(W * H),
                       dispersion_e1=dispersion(loc["boxes"]), dispersion_e2=dispersion(cb) if cb else None)
            if kind == "text":                     # area_mismatch / fail: không dùng được, không tốn OCR kiểm lại
                e1 = erase_boxes(img, loc["boxes"])
                e2 = erase_boxes(img, cb)
                a_regions = merge_regions([crop_region(g, W, H) for g in loc["groups"]])
                c_regions = merge_regions([crop_region([b], W, H) for b in cb])
                if any(box_area(cr) > MAX_VERIFY_FRAC * W * H for cr in a_regions + c_regions):
                    v = {"status": "skipped_large"}
                else:
                    o0 = [ocr_fn_abs(img, cr) for cr in a_regions]
                    o1 = [ocr_fn_abs(e1, cr) for cr in a_regions]
                    o2 = [ocr_fn_abs(e2, cr) for cr in a_regions]
                    intact = True
                    for x0, x2 in zip(o0, o2):
                        f0, f2 = parts_found_v3([x0], it), parts_found_v3([x2], it)
                        if any(a and not b for a, b in zip(f0, f2)):
                            intact = False
                    left = 0
                    pcb = [padded(b, W, H) for b in cb]
                    for cr in c_regions:
                        for r in ocr_fn_abs(e2, cr):
                            bx = r["box"]
                            cx, cy = (bx[0] + bx[2]) / 2.0, (bx[1] + bx[3]) / 2.0
                            if _alnum_count(norm_ocr(r["text"])) >= 2 and any(p[0] <= cx <= p[2] and p[1] <= cy <= p[3] for p in pcb):
                                left += 1
                    full1 = full_ocr_fn(e1)
                    v = {"status": "done", "n_regions": len(a_regions), "n_control_regions": len(c_regions),
                         "orig_found": all(parts_found_v3(o0, it)),
                         "e1_residual": any(parts_found_v3(o1, it)),
                         "e1_residual_full": any(parts_found_v3(full1, it)),
                         "e2_intact": intact, "e2_control_left_boxes": left, "e2_control_erased": left == 0}
                rec["verify"] = v
                ok_v = (v["status"] == "done" and v["orig_found"] and not v["e1_residual"] and not v["e1_residual_full"]
                        and v["e2_intact"] and v["e2_control_erased"])
                rec["usable"] = bool(kind == "text" and ok_v)
                images[it["qid"]] = (e1, e2)
        recs.append(rec)
    return recs, images


def summarize(recs):
    """Tỷ lệ định vị, kiểu khớp, kiểm lại, dùng được; chia theo answer_source."""
    out = {}
    groups = {"all": recs}
    for r in recs:
        groups.setdefault(r["answer_source"] or "", []).append(r)
    for g, rs in groups.items():
        n = len(rs)
        loc = [r for r in rs if r["located"]]
        ver = [r for r in loc if r["verify"] and r["verify"].get("status") == "done"]
        out[g] = {
            "n": n,
            "located": len(loc),
            "match": {k: sum(1 for r in loc if r["match"] == k) for k in ("exact", "tight", "core", "no_diacritics")},
            "control_kind": {k: sum(1 for r in loc if r["control_kind"] == k) for k in ("text", "fallback", "fail", "area_mismatch")},
            "e2_control_erased": sum(1 for r in ver if r["verify"].get("e2_control_erased")),
            "area_ratio_median": (float(np.median([r["area_ratio"] for r in loc if r.get("area_ratio") is not None]))
                                  if any(r.get("area_ratio") is not None for r in loc) else None),
            "dispersion_e1_median": (float(np.median([r["dispersion_e1"] for r in loc if r.get("dispersion_e2") is not None]))
                                     if any(r.get("dispersion_e2") is not None for r in loc) else None),
            "dispersion_e2_median": (float(np.median([r["dispersion_e2"] for r in loc if r.get("dispersion_e2") is not None]))
                                     if any(r.get("dispersion_e2") is not None for r in loc) else None),
            "verified": len(ver),
            "orig_found_by_crop_ocr": sum(1 for r in ver if r["verify"]["orig_found"]),
            "e1_residual": sum(1 for r in ver if r["verify"]["e1_residual"]),
            "e1_residual_full": sum(1 for r in ver if r["verify"].get("e1_residual_full")),
            "match_core": sum(1 for r in loc if r["match"] == "core"),
            "with_core_boxes": sum(1 for r in loc if r.get("n_core_boxes")),
            "e2_intact": sum(1 for r in ver if r["verify"]["e2_intact"]),
            "skipped_large": sum(1 for r in loc if r["verify"] and r["verify"].get("status") == "skipped_large"),
            "usable": sum(1 for r in rs if r["usable"]),
            "area_frac_median": float(np.median([r["area_frac"] for r in loc])) if loc else None,
        }
    return out


# ------------------------------------------------------------------ tấm kiểm cho người
def _draw(img, boxes, color, width=3):
    import PIL.ImageDraw
    im = img.copy()
    d = PIL.ImageDraw.Draw(im)
    for b in boxes:
        d.rectangle([b[0], b[1], b[2], b[3]], outline=color, width=width)
    return im


def audit_panel(orig, e1, e2, ans_boxes, ctrl_boxes, ctx=120, max_w=700):
    """Hai hàng: (1) vùng đáp án trên ảnh gốc (khung đỏ) | cùng vùng trên E1; (2) vùng đối chứng trên ảnh gốc (khung xanh) | cùng vùng trên E2."""
    import PIL.Image
    W, H = orig.size
    def crop2(a, b, boxes, color):
        cr = crop_region(boxes, W, H, margin=ctx)
        left = _draw(a, boxes, color).crop(cr)
        right = b.crop(cr)
        w, h = left.size
        s = min(1.0, max_w / float(2 * w))
        left = left.resize((max(1, int(w * s)), max(1, int(h * s))))
        right = right.resize(left.size)
        row = PIL.Image.new("RGB", (left.size[0] * 2 + 10, left.size[1]), (255, 255, 255))
        row.paste(left, (0, 0))
        row.paste(right, (left.size[0] + 10, 0))
        return row
    r1 = crop2(orig, e1, ans_boxes, (220, 0, 0))
    r2 = crop2(orig, e2, ctrl_boxes, (0, 90, 220))
    out = PIL.Image.new("RGB", (max(r1.size[0], r2.size[0]), r1.size[1] + r2.size[1] + 16), (255, 255, 255))
    out.paste(r1, (0, 0))
    out.paste(r2, (0, r1.size[1] + 16))
    return out


AUDIT_COLUMNS = ["qid", "e1_answer_still_readable", "e1_answer_inferable_elsewhere", "e2_erased_region_reveals_answer", "notes"]


def write_audit(audit_dir, entries):
    """entries: danh sách dict(qid, question, gold, panel=tên tệp, e1_full=tên tệp, e2_full=tên tệp).
    Ghi index.html (để xem) và audit_sheet.csv (để chủ dự án điền y/n)."""
    os.makedirs(audit_dir, exist_ok=True)
    rows = []
    for k, e in enumerate(entries, 1):
        rows.append(
            f"<section><h3>{k}. qid {html.escape(str(e['qid']))}</h3>"
            f"<p><b>Câu hỏi:</b> {html.escape(e['question'])}<br><b>Đáp án chuẩn:</b> {html.escape(e['gold'])}</p>"
            f"<p>Hàng trên: vùng đáp án (khung đỏ) | sau khi xóa (E1). Hàng dưới: vùng đối chứng (khung xanh) | sau khi xóa (E2).</p>"
            f"<img src='{html.escape(e['panel'])}' style='max-width:100%'>"
            f"<p>Ảnh đủ: <a href='{html.escape(e['e1_full'])}'>E1</a> · <a href='{html.escape(e['e2_full'])}'>E2</a></p></section><hr>")
    page = ("<!doctype html><meta charset='utf-8'><title>Kiểm vùng xóa</title>"
            "<body style='font-family:sans-serif;max-width:900px;margin:auto;padding:16px'>"
            "<h1>Kiểm vùng xóa (thăm dò, split train)</h1>"
            "<p>Với mỗi câu, điền vào <code>audit_sheet.csv</code> (y hoặc n):</p><ol>"
            "<li><b>e1_answer_still_readable</b>: trên ảnh E1 đủ, đáp án còn đọc được ở đâu đó không?</li>"
            "<li><b>e1_answer_inferable_elsewhere</b>: không đọc được nguyên văn, nhưng suy ra được từ phần khác của ảnh (biểu đồ, chú thích)?</li>"
            "<li><b>e2_erased_region_reveals_answer</b>: nhìn vùng bị xóa ở E2, có đoán được đó là chỗ của đáp án không (nếu có, đối chứng hỏng)?</li></ol>"
            + "".join(rows) + "</body>")
    with open(os.path.join(audit_dir, "index.html"), "w", encoding="utf-8") as f:
        f.write(page)
    import csv
    with open(os.path.join(audit_dir, "audit_sheet.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(AUDIT_COLUMNS)
        for e in entries:
            w.writerow([e["qid"], "", "", "", ""])


# ------------------------------------------------------------------ ước lượng giờ cho lượt chính
def estimate_hours(sec_per_prompt, n_eval, n_fit, eval_conds, fit_conds, overhead_min=20.0):
    """sec_per_prompt: {điều kiện: giây/câu} của MỘT mô hình. Trả số giờ ước cho mô hình đó (gồm nạp mô hình và kiểm, overhead_min phút)."""
    sec = sum(n_eval * sec_per_prompt[c] for c in eval_conds if sec_per_prompt.get(c)) + \
          sum(n_fit * sec_per_prompt[c] for c in fit_conds if sec_per_prompt.get(c))
    return (sec + overhead_min * 60.0) / 3600.0


def dump_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
