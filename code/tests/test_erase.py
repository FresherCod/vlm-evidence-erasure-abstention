import os
import random
import sys

import numpy as np
import PIL.Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "evabst"))
import erase as E  # noqa: E402


def R(box, text, conf=0.9):
    return {"box": box, "text": text, "conf": conf}


OCR = [
    R((10, 10, 210, 30), "Luật Đầu tư nước ngoài"),
    R((10, 40, 110, 60), "năm 1987"),
    R((120, 40, 220, 60), "29/12/1987"),
    R((10, 80, 60, 100), "26"),
    R((62, 80, 70, 100), "."),
    R((72, 80, 120, 100), "438"),
    R((10, 120, 200, 140), "Tổng vốn FDI tăng"),
    R((10, 200, 200, 220), "Ghi chú khác"),
    R((10, 260, 200, 280), "Nguồn: TTXVN"),
]


def test_norm_keeps_diacritics():
    assert E.norm_text("  Năm  1987. ") == "năm 1987"
    assert E.strip_diacritics("Đầu tư") == "Dau tu"
    assert E.has_diacritics("năm") and not E.has_diacritics("nam")


def test_exact_single_box_full():
    r = E.find_answer_boxes(OCR, "29/12/1987")
    assert r["match"] == "exact" and r["n_occ"] == 1
    assert r["boxes"] == [(120, 40, 220, 60)]


def test_exact_substring_gives_sub_box():
    r = E.find_answer_boxes(OCR, "1987")
    assert r["match"] == "exact"
    # '1987' ở cuối 'năm 1987' và cuối '29/12/1987': hai lần, mỗi lần một phần hộp
    assert r["n_occ"] == 2
    xs = sorted(b[0] for b in r["boxes"])
    assert xs[0] > 10 and xs[1] > 120          # chỉ phần cuối của dòng, không cả hộp
    for b in r["boxes"]:
        assert b[1] in (40,) and b[3] == 60


def test_tight_joins_split_number():
    r = E.find_answer_boxes(OCR, "26.438")
    assert r["match"] == "tight"
    assert sorted(r["boxes"]) == sorted([(10, 80, 60, 100), (62, 80, 70, 100), (72, 80, 120, 100)])


def test_no_diacritics_fallback_and_flag():
    ocr = [R((0, 0, 100, 20), "Tong von FDI tang")]
    r = E.find_answer_boxes(ocr, "Tổng vốn FDI")
    assert r["match"] == "no_diacritics" and r["boxes"] == [(0, 0, 100, 20)]
    r2 = E.find_answer_boxes(ocr, "Tổng vốn FDI", allow_no_diacritics=False)
    assert r2["match"] == "none"


def test_not_found_and_too_short():
    assert E.find_answer_boxes(OCR, "không có ở đây")["match"] == "none"
    assert E.find_answer_boxes(OCR, "a")["match"] == "too_short"


def test_window_not_across_far_lines():
    ocr = [R((0, 0, 50, 20), "xin"), R((0, 300, 50, 320), "chào")]
    assert E.find_answer_boxes(ocr, "xin chào")["match"] == "none"
    ocr2 = [R((0, 0, 50, 20), "xin"), R((55, 0, 100, 20), "chào")]
    r = E.find_answer_boxes(ocr2, "xin chào")
    assert r["match"] == "exact" and len(r["boxes"]) == 2


def test_control_boxes_same_size_no_overlap():
    ans = [(120, 40, 220, 60)]
    rng = random.Random(1)
    cb, kind = E.control_boxes(ans, OCR, 300, 300, rng, answer="29/12/1987")
    assert kind == "text" and len(cb) == 1
    c = cb[0]
    assert (c[2] - c[0], c[3] - c[1]) == (100, 20)
    assert not E.boxes_overlap(c, ans[0], 2)
    assert 0 <= c[0] and c[2] <= 300 and 0 <= c[1] and c[3] <= 300


def test_control_boxes_deterministic_by_seed():
    ans = [(120, 40, 220, 60)]
    a = E.control_boxes(ans, OCR, 300, 300, E.make_rng(7, "q1"), answer="x")
    b = E.control_boxes(ans, OCR, 300, 300, E.make_rng(7, "q1"), answer="x")
    assert a == b


def test_control_fallback_when_no_text():
    ans = [(0, 0, 50, 20)]
    cb, kind = E.control_boxes(ans, [R((0, 0, 50, 20), "x")], 400, 400, random.Random(0), answer="x")
    assert kind == "fallback" and len(cb) == 1 and not E.boxes_overlap(cb[0], ans[0], 2)


def test_erase_fills_with_ring_median():
    arr = np.full((60, 80, 3), 200, dtype=np.uint8)
    arr[20:30, 20:50] = 0                       # "chữ" đen trên nền xám
    img = PIL.Image.fromarray(arr)
    out = np.asarray(E.erase_boxes(img, [(20, 20, 50, 30)], pad=2, ring=3))
    assert (out[18:32, 18:52] == 200).all()      # chữ biến mất, màu nền
    assert (np.asarray(img)[20:30, 20:50] == 0).all()   # ảnh gốc không đổi
    assert E.erased_area([(20, 20, 50, 30)], 80, 60, pad=2) == 14 * 34


def test_locate_item_multispan_requires_all_parts():
    it = {"answer_source": "multi-span", "golds": ["29/12/1987, Tổng vốn FDI"]}
    r = E.locate_item(it, OCR)
    assert r["ok"] and r["n_parts"] == 2 and len(r["boxes"]) == 2
    it2 = {"answer_source": "multi-span", "golds": ["29/12/1987, không tồn tại"]}
    assert not E.locate_item(it2, OCR)["ok"]
    it3 = {"answer_source": "non-extractive", "golds": ["5"]}
    assert not E.locate_item(it3, OCR)["ok"]


def test_residual_found():
    it = {"answer_source": "image-span", "golds": ["29/12/1987"]}
    assert E.residual_found(OCR, it)
    assert not E.residual_found([R((0, 0, 10, 10), "khác")], it)
