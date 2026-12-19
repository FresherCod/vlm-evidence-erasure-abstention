"""Chạy thử cục bộ phần xử lý ảnh với ảnh tổng hợp và OCR giả (không cần GPU, mạng hay EasyOCR)."""
import os
import sys

import numpy as np
import PIL.Image
import PIL.ImageDraw

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "evabst"))
import pipeline as P  # noqa: E402

# "infographic" giả: mỗi dòng chữ là một khối đen; OCR giả đọc lại chữ của khối nào còn đủ điểm đen
LINES = [((20, 20, 300, 44), "Luật Đầu tư nước ngoài"), ((20, 60, 140, 84), "29/12/1987"), ((160, 60, 300, 84), "năm thông qua"),
         ((20, 100, 300, 124), "Tổng vốn FDI tăng"), ((20, 140, 200, 164), "Nguồn TTXVN"), ((20, 180, 300, 204), "Ghi chú khác")]


def make_img():
    arr = np.full((240, 320, 3), 235, dtype=np.uint8)
    for (x0, y0, x1, y1), _ in LINES:
        arr[y0 + 4:y1 - 4, x0 + 2:x1 - 2] = 10
    return PIL.Image.fromarray(arr)


def fake_ocr_full(im):
    """OCR giả: đọc lại chữ của khối nào còn trên 50% điểm đen."""
    a = np.asarray(im)
    out = []
    for (x0, y0, x1, y1), t in LINES:
        if (a[y0:y1, x0:x1].mean(-1) < 100).mean() > 0.5:
            out.append({"box": (x0, y0, x1, y1), "text": t, "conf": 0.9})
    return out


def fake_ocr_region(im, region):
    """Như bản thật: chỉ trả chữ nằm trọn trong vùng cắt (tọa độ trong vùng cắt không quan trọng cho kiểm lại)."""
    x0, y0, x1, y1 = region
    return [r for r in fake_ocr_full(im) if r["box"][0] >= x0 and r["box"][1] >= y0 and r["box"][2] <= x1 and r["box"][3] <= y1]


def test_process_image_end_to_end(tmp_path):
    img = make_img()
    ocr = fake_ocr_full(img)
    items = [
        {"qid": "a", "q": "Ngày nào?", "golds": ["29/12/1987"], "answer_source": "image-span"},
        {"qid": "b", "q": "Gì tăng?", "golds": ["Tổng vốn FDI"], "answer_source": "image-span"},
        {"qid": "c", "q": "Bao nhiêu?", "golds": ["5"], "answer_source": "non-extractive"},
        {"qid": "d", "q": "Không có", "golds": ["không tồn tại"], "answer_source": "image-span"},
    ]
    recs, images = P.process_image(img, ocr, items, 20261119, fake_ocr_region)
    by = {r["qid"]: r for r in recs}
    assert by["a"]["located"] and by["a"]["match"] == "exact" and by["a"]["control_kind"] == "text"
    assert not by["c"]["located"] and not by["d"]["located"]
    assert set(images) == {"a", "b"}
    e1, e2 = images["a"]
    # E1: khối chữ đáp án đã thành nền; E2: khối đáp án còn nguyên
    x0, y0, x1, y1 = LINES[1][0]
    assert np.asarray(e1)[y0 + 6:y1 - 6, x0 + 4:x1 - 4].mean() > 200
    assert np.asarray(e2)[y0 + 6:y1 - 6, x0 + 4:x1 - 4].mean() < 50
    v = by["a"]["verify"]
    assert v["status"] == "done" and v["orig_found"] and not v["e1_residual"] and v["e2_intact"]
    assert by["a"]["usable"]
    s = P.summarize(recs)
    assert s["all"]["n"] == 4 and s["all"]["located"] == 2
    assert s["image-span"]["n"] == 3


def test_audit_files(tmp_path):
    img = make_img()
    ocr = fake_ocr_full(img)
    items = [{"qid": "a", "q": "Ngày nào?", "golds": ["29/12/1987"], "answer_source": "image-span"}]
    recs, images = P.process_image(img, ocr, items, 1, fake_ocr_region)
    r = recs[0]
    e1, e2 = images["a"]
    panel = P.audit_panel(img, e1, e2, r["answer_boxes"], r["control_boxes"])
    assert panel.size[0] > 0 and panel.size[1] > 0
    d = tmp_path / "audit"
    panel.save(d.mkdir() or d / "a_panel.jpg")
    P.write_audit(str(d), [{"qid": "a", "question": "Ngày nào?", "gold": "29/12/1987", "panel": "a_panel.jpg", "e1_full": "a_E1.jpg", "e2_full": "a_E2.jpg"}])
    txt = (d / "index.html").read_text(encoding="utf-8")
    assert "29/12/1987" in txt and "a_panel.jpg" in txt
    csv_ = (d / "audit_sheet.csv").read_text(encoding="utf-8-sig").splitlines()
    assert csv_[0].startswith("qid,") and csv_[1].startswith("a,")


def test_estimate_hours():
    h = P.estimate_hours({"C0": 1.0, "E1": 1.0, "E2": 1.0, "D1": 0.5}, n_eval=100, n_fit=200,
                         eval_conds=("C0", "E1", "E2", "D1"), fit_conds=("C0", "E1"), overhead_min=0)
    assert abs(h - (100 * 3.5 + 200 * 2) / 3600) < 1e-9
