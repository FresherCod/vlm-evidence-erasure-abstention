"""Dựng trang kiểm người (bản 2, dễ đọc hơn) từ output thăm dò Kaggle.

Không sửa thư mục output gốc (đã băm SHA-256). Ghi ra thư mục mới.
Ảnh gốc đầy đủ không được lưu trên Kaggle; dựng lại = E2, rồi chép vùng đối chứng từ E1
(E1 chỉ xóa vùng đáp án, E2 chỉ xóa vùng đối chứng, hai vùng không chồng nhau -> khớp ảnh gốc,
sai khác duy nhất là nén JPEG). Script kiểm điều kiện không chồng nhau cho từng câu.

Trang KHÔNG hiện câu trả lời của mô hình (kiểm mù).

Chạy:  python -I -X utf8 scripts/build_audit_view.py <thư mục output> <thư mục ra>
"""
import csv
import html
import json
import os
import sys

from PIL import Image, ImageDraw

PAD = 6        # khung vẽ cách mép vùng xóa vài px để không che chữ sát bên
LINE = 7
CTX = 140      # lề quanh vùng phóng to
RED = (220, 0, 0)
BLUE = (0, 90, 220)


def overlap(a, b):
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def frame(img, boxes, color):
    im = img.copy()
    d = ImageDraw.Draw(im)
    W, H = im.size
    for x0, y0, x1, y1 in boxes:
        # viền trắng bên ngoài để khung nổi trên mọi màu nền
        d.rectangle([max(0, x0 - PAD - 3), max(0, y0 - PAD - 3), min(W - 1, x1 + PAD + 3), min(H - 1, y1 + PAD + 3)], outline=(255, 255, 255), width=LINE + 6)
        d.rectangle([max(0, x0 - PAD), max(0, y0 - PAD), min(W - 1, x1 + PAD), min(H - 1, y1 + PAD)], outline=color, width=LINE)
    return im


def region(boxes, W, H):
    x0 = min(b[0] for b in boxes) - CTX
    y0 = min(b[1] for b in boxes) - CTX
    x1 = max(b[2] for b in boxes) + CTX
    y1 = max(b[3] for b in boxes) + CTX
    return (max(0, x0), max(0, y0), min(W, x1), min(H, y1))


def main(out_dir, view_dir):
    aud = os.path.join(out_dir, "audit")
    recs = {r["qid"]: r for r in json.load(open(os.path.join(out_dir, "erase_records.json"), encoding="utf-8"))}
    items = {it["qid"]: it for it in json.load(open(os.path.join(out_dir, "pilot_items.json"), encoding="utf-8"))}
    if os.path.exists(os.path.join(aud, "audit_qids.json")) and "_main_" in os.path.basename(os.path.normpath(out_dir)):   # lượt chính, EVAL
        qids = json.load(open(os.path.join(aud, "audit_qids.json"), encoding="utf-8"))
        ver, title, key = "v3", "Kiểm vùng xóa: EVAL lượt chính (split test)", "evabst_audit_main_eval_v3"
        csv_name = "audit_sheet_main_eval.csv"
    elif os.path.exists(os.path.join(aud, "audit_qids.json")) and "_v2_EM3_" in os.path.basename(os.path.normpath(out_dir)):   # v2, EVAL (en), E-M3
        qids = json.load(open(os.path.join(aud, "audit_qids.json"), encoding="utf-8"))
        ver, title, key = "v3", "Kiểm vùng xóa: EVAL tiếng Anh (protocol v2, E-M3)", "evabst_audit_v2_EM3_eval_en"
        csv_name = "audit_sheet_v2_EM3_eval_en.csv"
    elif os.path.exists(os.path.join(aud, "audit_qids.json")) and "_v2_T_" in os.path.basename(os.path.normpath(out_dir)):   # v2, thăm dò T (en)
        qids = json.load(open(os.path.join(aud, "audit_qids.json"), encoding="utf-8"))
        ver, title, key = "v3", "Kiểm vùng xóa: 40 câu PILOT tiếng Anh (protocol v2, thăm dò T)", "evabst_audit_v2_T_pilot_en"
        csv_name = "audit_sheet_v2_T.csv"
    elif os.path.exists(os.path.join(aud, "audit_qids.json")) and "pilot3" in os.path.basename(os.path.normpath(out_dir)):   # thăm dò 3
        qids = json.load(open(os.path.join(aud, "audit_qids.json"), encoding="utf-8"))
        ver, title, key = "v3", "Kiểm vùng xóa lần 3: 40 câu (thăm dò 3, split train)", "evabst_audit_pilot3_20261120_v3"
        csv_name = "audit_sheet_pilot3.csv"
    elif os.path.exists(os.path.join(aud, "audit_qids.json")):        # thăm dò 2
        qids = json.load(open(os.path.join(aud, "audit_qids.json"), encoding="utf-8"))
        ver, title, key = "v3", "Kiểm vùng xóa lần 2: 40 câu (thăm dò 2, split train)", "evabst_audit_pilot2_20261120_v3"
        csv_name = "audit_sheet_pilot2.csv"
    else:                                                               # thăm dò 1
        with open(os.path.join(aud, "audit_sheet.csv"), encoding="utf-8-sig", newline="") as f:
            qids = [row["qid"] for row in csv.DictReader(f)]
        ver, title, key = "v2", "Kiểm vùng xóa: 40 câu (thăm dò, split train)", "evabst_audit_pilot_20261119_v2"
        csv_name = "audit_sheet.csv"
    os.makedirs(os.path.join(view_dir, "img"), exist_ok=True)

    data = []
    for k, qid in enumerate(qids, 1):
        r, it = recs[qid], items[qid]
        ab, cb = r["answer_boxes"], r["control_boxes"]
        bad = [(a, c) for a in ab for c in cb if overlap(a, c)]
        if bad:
            raise SystemExit(f"qid {qid}: vùng đáp án và đối chứng chồng nhau, không dựng lại ảnh gốc được: {bad}")
        nm = qid.replace("/", "_").replace("#", "_")
        e1 = Image.open(os.path.join(aud, nm + "_E1.jpg")).convert("RGB")
        e2 = Image.open(os.path.join(aud, nm + "_E2.jpg")).convert("RGB")
        if e1.size != e2.size:
            raise SystemExit(f"qid {qid}: E1 và E2 khác cỡ")
        W, H = e1.size
        po = os.path.join(aud, nm + "_orig.jpg")
        if os.path.exists(po):                                          # thăm dò 2 lưu ảnh gốc
            orig = Image.open(po).convert("RGB")
        else:                                                           # thăm dò 1: dựng lại từ E2 + vùng đối chứng của E1
            orig = e2.copy()
            for x0, y0, x1, y1 in cb:
                orig.paste(e1.crop((x0, y0, x1, y1)), (x0, y0))

        f = {}
        def save(key, im):
            fn = f"img/{nm}_{key}.jpg"
            im.save(os.path.join(view_dir, fn), quality=88)
            f[key] = fn
        save("goc", frame(frame(orig, ab, RED), cb, BLUE))
        save("e1", e1)
        save("e2", frame(e2, cb, BLUE))
        ra, rc = region(ab, W, H), region(cb, W, H)
        save("z_goc_ans", frame(orig, ab, RED).crop(ra))
        save("z_e1_ans", e1.crop(ra))
        save("z_goc_ctl", frame(orig, cb, BLUE).crop(rc))
        save("z_e2_ctl", frame(e2, cb, BLUE).crop(rc))
        data.append({"k": k, "qid": qid, "q": it["q"], "golds": it["golds"],
                     "multi": r["answer_source"] == "multi-span", "n_parts": r.get("n_parts", 1),
                     "img": f})

    tpl = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "audit_view_template.html"), encoding="utf-8").read()
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    page = tpl.replace("/*__DATA__*/[]", payload).replace("/*__TITLE__*/", title).replace("/*__KEY__*/", key).replace("/*__VER__*/", ver).replace("/*__CSV__*/", csv_name)
    with open(os.path.join(view_dir, "kiem_tra.html"), "w", encoding="utf-8") as fh:
        fh.write(page)
    print(f"xong: {len(data)} câu -> {os.path.join(view_dir, 'kiem_tra.html')}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
