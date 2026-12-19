"""Kiểm luật bản 3 (thăm dò 3, docs/tham_do_3_cong.md R0–R5). Không cần GPU."""
import os
import random
import sys

import numpy as np
import PIL.Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "evabst"))
import erase as E  # noqa: E402
import pipeline as P  # noqa: E402


def test_merge_answer_boxes_near_duplicates():
    # L1: hai hộp gần trùng (OCR toàn ảnh và OCR dải) phải thành một
    bs = [(1896, 289, 2410, 522), (1831, 307, 2408, 516), (2072, 1006, 2359, 1106)]
    m = E.merge_answer_boxes(bs)
    assert len(m) == 2
    assert (1831, 289, 2410, 522) in m
    assert E.merge_answer_boxes([(0, 0, 10, 10), (20, 0, 30, 10)]) == [(0, 0, 10, 10), (20, 0, 30, 10)]


def test_find_v3_unions_all_kinds():
    # L7: lần xuất hiện có dấu và lần OCR đọc mất dấu đều phải được tìm
    ocr = [{"box": (0, 0, 100, 20), "text": "Lai Châu", "conf": 0.9},
           {"box": (0, 100, 100, 120), "text": "NHÀ MÁY THỦY ĐIỆN", "conf": 0.9},
           {"box": (0, 200, 100, 220), "text": "LAI CHAU", "conf": 0.9}]
    r = E.find_answer_boxes_v3(ocr, "lai châu")
    assert r["match"] == "exact" and set(r["kinds"]) >= {"exact", "no_diacritics"}
    assert (0, 0, 100, 20) in r["boxes"] and (0, 200, 100, 220) in r["boxes"]
    # lần xuất hiện exact trong hộp dài: kiểu sau không được thêm trọn hộp
    r2 = E.find_answer_boxes_v3([{"box": (0, 0, 340, 20), "text": "trong ngày 17/7/2022: 590.125 liều", "conf": 0.9}], "590.125")
    assert len(r2["boxes"]) == 1 and r2["boxes"][0] != (0, 0, 340, 20) and r2["kinds"] == ["exact"]
    # bản 2 dừng ở exact và bỏ sót "LAI CHAU"
    assert (0, 200, 100, 220) not in E.find_answer_boxes(ocr, "lai châu")["boxes"]


def test_sub_box_widened():
    # L6: hộp con nới mỗi bên max(2 ký tự, 1 chiều cao), không ra ngoài hộp OCR
    box, text = (0, 0, 340, 20), "trong ngày 17/7/2022: 590.125 liều"
    k = text.find("590.125")
    old = E.sub_box(box, text, k, k + 7)
    new = E.sub_box_widened(box, text, k, k + 7)
    assert new[0] <= old[0] - 20 and new[2] >= old[2] + 20       # 2 ký tự = 20 điểm ảnh, chiều cao = 20
    assert new[0] >= 0 and new[2] <= 340
    assert E.sub_box_widened((0, 0, 50, 20), "abcde", 0, 5) == (0, 0, 50, 20)


def test_contains_any_form_no_diacritics():
    # L2: hộp "ĐOAN" chứa đáp án "đoàn" khi bỏ dấu
    assert E.contains_any_form("ĐOAN", ["đoàn"])
    assert E.contains_any_form("NHÀ MÁY THỦY ĐIỆN LAI CHAU", ["lai châu"])
    assert E.contains_any_form("26 . 438", ["26.438"])
    assert not E.contains_any_form("Indonesia", ["đoàn"])


def test_question_words():
    q = E.question_tokens("Tổng số liều vaccine phòng COVID-19 đã tiêm trong ngày 17/7/2022 là bao nhiêu?")
    assert "vaccine" in q and "covid" in q and "bao" not in q and "nhieu" not in q
    assert E.shares_question_words("Liều vaccine phòng COVID-19 được tiêm", q)
    assert E.shares_question_words("năm 2022", q)                  # số >= 2 chữ số trùng
    assert not E.shares_question_words("Bộ Y tế", q)
    assert not E.shares_question_words("7 tỉnh", q)                 # số một chữ số không tính


def _ocr(boxes_texts, conf=0.9):
    return [{"box": b, "text": t, "conf": conf} for b, t in boxes_texts]


def test_control_v3_host_rules():
    ans = [(100, 500, 200, 520)]                      # hộp đáp án 100x20
    ocr = _ocr([
        ((100, 500, 200, 520), "590.125"),            # chính đáp án
        ((300, 500, 400, 520), "Hà Nội"),             # cùng dòng -> cấm
        ((100, 540, 200, 560), "Hải Phòng"),          # cách 20 < 2*20 -> cấm
        ((100, 800, 200, 820), "ĐOAN"),               # chứa đáp án khi bỏ dấu -> cấm
        ((100, 900, 200, 920), "vaccine mới"),        # trùng từ câu hỏi -> cấm
        ((100, 1000, 300, 1040), "Đà Nẵng"),          # cao gấp đôi -> loại theo R1
        ((400, 1100, 500, 1120), "Cần Thơ"),          # hợp lệ
        ((400, 1200, 480, 1220), "Huế 12"),           # hợp lệ nhưng diện tích xa hơn
    ])
    rng = random.Random(0)
    cb, kind, ratio = E.control_boxes_v3(ans, ans, ocr, 1000, 2000, rng, ["590.125", "đoàn"], "Số liều vaccine là bao nhiêu?")
    assert kind == "text" and cb == [(400, 1100, 500, 1120)], (cb, kind)
    assert 0.8 <= ratio <= 1.25
    why = {t: E.host_forbidden(r, ans, ans, ["590.125", "đoàn"], E.question_tokens("Số liều vaccine là bao nhiêu?"))
           for r, t in zip(ocr, ["a", "same", "near", "doan", "q", "tall", "ok", "ok2"])}
    assert why["same"] == "same_line" and why["near"] == "near_answer" and why["doan"] == "answer_text"
    assert why["q"] == "question_words" and why["ok"] is None and why["a"] == "answer_text"
    # không có hộp chủ hợp lệ -> fail, không đặt ngẫu nhiên
    cb, kind, _ = E.control_boxes_v3(ans, ans, ocr[:6], 1000, 2000, random.Random(0), ["590.125", "đoàn"], "Số liều vaccine?")
    assert kind == "fail" and cb == []


def test_control_v3_one_host_per_merged_box():
    # L1: hai hộp đáp án gần trùng -> sau R0 chỉ một hộp chủ, tỷ lệ diện tích gần 1
    ans = E.merge_answer_boxes([(100, 100, 200, 120), (98, 101, 201, 121)])
    ocr = _ocr([((500, 700, 603, 721), "Cần Thơ"), ((500, 900, 603, 921), "Huế xa")])
    cb, kind, ratio = E.control_boxes_v3(ans, ans, ocr, 1000, 1000, random.Random(1), ["x"], "câu hỏi?")
    assert kind == "text" and len(cb) == 1 and 0.8 <= ratio <= 1.25


# ------------------------------------------------------------------ process_image_v3 với OCR giả đọc theo độ tối của ảnh
LAYOUT = [((40, 40, 240, 64), "Đoàn thể thao"), ((40, 300, 240, 324), "LAI CHAU"), ((40, 600, 240, 624), "Lai Châu"),
          ((40, 900, 240, 924), "Ghi chú khác"), ((400, 1200, 600, 1224), "Nguồn TTXVN")]


def _img():
    a = np.full((1400, 700, 3), 235, np.uint8)
    for (x0, y0, x1, y1), _ in LAYOUT:
        a[y0 + 4:y1 - 4, x0 + 2:x1 - 2] = 10
    return PIL.Image.fromarray(a)


def _fake_ocr(im, region=None):
    a = np.asarray(im)
    out = []
    for b, t in LAYOUT:
        x0, y0, x1, y1 = b
        if region and not (x0 >= region[0] and y0 >= region[1] and x1 <= region[2] and y1 <= region[3]):
            continue
        if (a[y0:y1, x0:x1].mean(-1) < 100).mean() > 0.3:
            out.append({"box": b, "text": t, "conf": 0.9})
    return out


def test_process_image_v3_end_to_end():
    img = _img()
    o = _fake_ocr(img)
    items = [{"qid": "q1", "q": "Nhà máy thủy điện ở đâu?", "golds": ["lai châu"], "answer_source": "image-span"}]
    recs, ims = P.process_image_v3(img, [o, o], items, 7, _fake_ocr, lambda im: [_fake_ocr(im)])
    r = recs[0]
    assert r["located"] and len(r["answer_boxes"]) == 2               # cả "LAI CHAU" và "Lai Châu"
    assert r["control_kind"] == "text", r
    assert len(r["control_boxes"]) == 2
    for c in r["control_boxes"]:
        assert tuple(c) in [b for b, _ in LAYOUT] and tuple(c) not in [(40, 300, 240, 324), (40, 600, 240, 624)]
    v = r["verify"]
    assert v["status"] == "done" and v["orig_found"] and not v["e1_residual"] and not v["e1_residual_full"]
    assert v["e2_intact"] and v["e2_control_erased"] and r["usable"]
    e1, e2 = ims["q1"]
    assert all(t not in ("LAI CHAU", "Lai Châu") for t in [x["text"] for x in _fake_ocr(e1)])
    assert {x["text"] for x in _fake_ocr(e2)} >= {"LAI CHAU", "Lai Châu"}
    s = P.summarize(recs)["all"]
    assert s["usable"] == 1 and s["e2_control_erased"] == 1 and s["area_ratio_median"] is not None


def test_process_image_v3_detects_missed_occurrence():
    # OCR định vị chỉ thấy một lần xuất hiện; OCR kiểm lại toàn ảnh thấy lần thứ hai -> e1_residual_full, không dùng được
    img = _img()
    o = [x for x in _fake_ocr(img) if x["text"] != "LAI CHAU"]
    items = [{"qid": "q1", "q": "Nhà máy ở đâu?", "golds": ["lai châu"], "answer_source": "image-span"}]
    recs, _ = P.process_image_v3(img, [o], items, 7, _fake_ocr, lambda im: [_fake_ocr(im)])
    v = recs[0]["verify"]
    assert v["e1_residual_full"] and not recs[0]["usable"]


def test_token_aligned_tight_and_nd():
    # sửa trước khi chạy (rà lần 2): tight / no_diacritics phải canh theo ranh giới từ
    o = [{"box": (0, 0, 30, 20), "text": "12", "conf": 0.9}, {"box": (35, 0, 50, 20), "text": "6", "conf": 0.9}]
    assert E.find_answer_boxes_v3(o, "26")["match"] == "none"
    o = [{"box": (0, 0, 400, 30), "text": "NHỮNG NGÀY SỐ CA MẮC VƯỢT HÀNG TRIỆU", "conf": 0.9}]
    assert E.find_answer_boxes_v3(o, "nga")["match"] == "none"
    o = [{"box": (0, 0, 200, 20), "text": "26 . 438 người", "conf": 0.9}]
    assert E.find_answer_boxes_v3(o, "26.438")["match"] == "tight"
    o = [{"box": (0, 0, 300, 20), "text": "NHÀ MÁY THỦY ĐIỆN LAI CHAU", "conf": 0.9}]
    assert E.find_answer_boxes_v3(o, "lai châu")["match"] == "no_diacritics"


def test_host_inside_longer_line_with_question_words():
    # hộp chủ "giữ" là mảnh của dòng "Thu giữ 121 kg" ở lượt OCR kia -> cấm
    ans = [(100, 100, 160, 120)]
    host = {"box": (500, 700, 560, 720), "text": "giữ đội", "conf": 0.9}
    longer = {"box": (440, 698, 700, 722), "text": "Thu giữ 121 kg", "conf": 0.9}
    q = "Lực lượng chức năng thu giữ bao nhiêu kg ma túy?"
    cb, kind, _ = E.control_boxes_v3(ans, ans, [host], 1000, 1000, random.Random(0), ["50"], q, all_ocr=[host, longer])
    assert kind == "fail", (cb, kind)
    cb, kind, _ = E.control_boxes_v3(ans, ans, [host], 1000, 1000, random.Random(0), ["50"], q, all_ocr=[host])
    assert kind == "text"


def test_em_correct():
    assert E.em_correct("Hà Nội.", ["hà nội"], "image-span")
    assert not E.em_correct("0,68", ["0,69"], "image-span")
    assert not E.em_correct("Hà Nội", ["hà nam"], "image-span")
    assert E.em_correct("1.616 và 34", ["1.616, 34"], "multi-span")
    assert E.em_correct("- 34\n- 1.616", ["1.616, 34"], "multi-span")
    assert not E.em_correct("1.616", ["1.616, 34"], "multi-span")
    assert E.em_correct("“Hộ chiếu vaccine”", ["“hộ chiếu vaccine”"], "image-span")
