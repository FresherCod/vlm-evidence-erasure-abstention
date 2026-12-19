"""Kiểm phần sửa cho thăm dò 2: phần lõi đáp án, nhiều lượt OCR, kiểm sót toàn ảnh (không cần GPU)."""
import os
import sys

import numpy as np
import PIL.Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "evabst"))
import erase as E  # noqa: E402
import pipeline as P  # noqa: E402


def test_core_of():
    assert E.core_of("nhạc sĩ xuân giao") == "xuân giao"
    assert E.core_of("người tày") == "tày"
    assert E.core_of("(tính đến 8/11/2021)") == "8/11/2021"
    assert E.core_of("ít nhất 3 người đã chết") == "3 người đã chết"
    assert E.core_of("bệnh viện") == "bệnh viện"          # không nằm trong danh sách, giữ nguyên
    assert E.core_of("người") == "người"                  # không bỏ khi chỉ còn từ chung
    assert E.core_variant("tháng 9") is None              # lõi '9' quá ngắn
    assert E.core_variant("xuân giao") is None            # không có từ chung ở đầu


def test_find_core_boxes_word_boundary():
    ocr = [{"box": (0, 0, 160, 20), "text": "Tên khai sinh: Trương Xuân Giao", "conf": 1},
           {"box": (0, 30, 100, 50), "text": "Tàyy khác", "conf": 1},
           {"box": (0, 60, 40, 80), "text": "Tày", "conf": 1}]
    b = E.find_core_boxes(ocr, "xuân giao")
    assert len(b) == 1 and b[0][0] > 60 and b[0][2] == 160     # hộp con ở cuối dòng
    assert E.find_core_boxes(ocr, "tày") == [(0, 60, 40, 80)]  # không khớp giữa 'Tàyy'


def test_locate_v2_core_and_multi_lists():
    # 'Nhạc sĩ Xuân Giao' ở danh sách 1; 'Trương Xuân Giao' chỉ lượt OCR thứ hai đọc được
    o1 = [{"box": (10, 10, 210, 40), "text": "Nhạc sĩ Xuân Giao", "conf": 1}]
    o2 = [{"box": (10, 10, 210, 40), "text": "Nhạc sĩ Xuân Giao", "conf": 1},
          {"box": (10, 300, 170, 320), "text": "Trương Xuân Giao", "conf": 1}]
    it = {"qid": "q", "golds": ["nhạc sĩ xuân giao"], "answer_source": "image-span"}
    old = E.locate_item(it, o1)
    assert old["ok"] and len(old["boxes"]) == 1
    new = E.locate_item_v2(it, [o1, o2])
    assert new["ok"] and new["match"] == "exact"
    assert any(b[1] == 300 for b in new["boxes"]), new["boxes"]
    assert new["n_core_boxes"] >= 1


def test_locate_v2_core_only_part():
    # mảnh 'người tày' không có nguyên cụm, chỉ có 'Tày' đứng riêng -> vẫn định vị (kiểu core)
    ocr = [{"box": (0, 0, 40, 20), "text": "Tày", "conf": 1}, {"box": (60, 0, 110, 20), "text": "Nùng", "conf": 1}]
    it = {"qid": "q", "golds": ["người tày, nùng"], "answer_source": "multi-span"}
    r = E.locate_item_v2(it, [ocr])
    assert r["ok"] and r["match"] == "core" and len(r["boxes"]) == 2
    assert E.parts_found_v2([ocr], it) == [True, True]
    assert E.parts_found_v2([[ocr[1]]], it) == [False, True]


def test_tile_regions_cover():
    for H in (500, 800, 801, 2133, 3333):
        t = E.tile_regions(1200, H, 800, 120)
        assert t[0][1] == 0 and t[-1][3] == H
        for a, b in zip(t, t[1:]):
            assert b[1] < a[3]                                  # chồng nhau, không hở
    assert E.tile_regions(1200, 500) == [(0, 0, 1200, 500)]


def test_merge_ocr_dedup():
    a = [{"box": (0, 0, 100, 20), "text": "a", "conf": 1}]
    b = [{"box": (1, 0, 100, 21), "text": "a", "conf": 1}, {"box": (0, 50, 100, 70), "text": "b", "conf": 1}]
    assert len(E.merge_ocr([a, b])) == 2


def test_control_avoids_core():
    ocr = [{"box": (0, 0, 100, 20), "text": "Nhạc sĩ Xuân Giao", "conf": 1},
           {"box": (0, 100, 100, 120), "text": "Trương Xuân Giao", "conf": 1},
           {"box": (0, 200, 100, 220), "text": "Ghi chú khác", "conf": 1}]
    import random
    cb, kind = E.control_boxes([(0, 0, 100, 20)], ocr, 200, 300, random.Random(0), answer=["nhạc sĩ xuân giao", "xuân giao"])
    assert kind == "text" and cb[0][1] >= 190                   # chỉ còn dòng 'Ghi chú khác'


# ---------------------------------------------------------------- process_image_v2 với OCR giả
LINES = [((20, 20, 300, 44), "Nhạc sĩ Xuân Giao"), ((20, 60, 300, 84), "Ghi chú một"), ((20, 100, 300, 124), "Ghi chú hai"),
         ((20, 140, 300, 164), "Xuân Giao"), ((20, 180, 300, 204), "Ghi chú ba")]


def make_img():
    arr = np.full((240, 320, 3), 235, dtype=np.uint8)
    for (x0, y0, x1, y1), _ in LINES:
        arr[y0 + 4:y1 - 4, x0 + 2:x1 - 2] = 10
    return PIL.Image.fromarray(arr)


def ocr_read(im, hide=()):
    a = np.asarray(im)
    return [{"box": b, "text": t, "conf": 0.9} for b, t in LINES if t not in hide and (a[b[1]:b[3], b[0]:b[2]].mean(-1) < 100).mean() > 0.5]


def test_process_image_v2_second_list_and_full_residual():
    img = make_img()
    it = {"qid": "q", "golds": ["nhạc sĩ xuân giao"], "answer_source": "image-span"}
    region = lambda im, cr: [r for r in ocr_read(im) if r["box"][0] >= cr[0] and r["box"][1] >= cr[1] and r["box"][2] <= cr[2] and r["box"][3] <= cr[3]]
    full = lambda im: [ocr_read(im)]
    # lượt 1 sót dòng 'Xuân Giao'; lượt 2 thấy -> cả hai chỗ bị xóa -> dùng được
    recs, imgs = P.process_image_v2(img, [ocr_read(img, hide=("Xuân Giao",)), ocr_read(img)], [it], 1, region, full)
    r = recs[0]
    assert r["located"] and r["usable"], r
    e1 = np.asarray(imgs["q"][0])
    assert e1[146:158, 30:290].mean() > 200                     # dòng 'Xuân Giao' đã xóa
    assert not r["verify"]["e1_residual_full"]
    # chỉ một lượt OCR và lượt đó sót dòng thứ hai -> kiểm sót toàn ảnh bắt được -> không dùng được
    recs2, _ = P.process_image_v2(img, [ocr_read(img, hide=("Xuân Giao",))], [it], 1, region, full)
    assert recs2[0]["located"] and recs2[0]["verify"]["e1_residual_full"] and not recs2[0]["usable"]
