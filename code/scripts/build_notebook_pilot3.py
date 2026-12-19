"""Sinh notebooks/03_pilot3_kaggle.ipynb (THĂM DÒ 3, split train, 150 ảnh MỚI) từ build_notebook_pilot2.py và src/evabst/.

Khác thăm dò 2 (docs/tham_do_3_cong.md, viết TRƯỚC khi chạy):
- loại 300 ảnh của thăm dò 1 và 2; hạt giống 20261121;
- xóa và kiểm theo bản 3: pipeline.process_image_v3 (R0–R5): hợp ba kiểu khớp, nới hộp con, gộp hộp trùng,
  đối chứng là trọn hộp OCR cùng cỡ ngoài vùng cấm, kiểm E2 theo từng vùng cắt và kiểm hộp chủ đã bị xóa;
- OCR kiểm lại trên vùng cắt trả tọa độ ẢNH GỐC (ocr_region_abs);
- chốt 3,0 giờ.

Chạy: python scripts/build_notebook_pilot3.py ; chạy thử khô: python -I -X utf8 scripts/dryrun_pilot3.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_notebook_pilot2 as B2  # noqa: E402

ROOT = B2.ROOT
B = B2.B
OUT_NAME = "nckh2_evabst_pilot3_20261120"
PILOT2_IMAGES = json.load(open(os.path.join(ROOT, "data", "kaggle_out_pilot2", "nckh2_evabst_pilot2_20261120", "pilot_images.json"), encoding="utf-8"))
assert len(PILOT2_IMAGES) == 150 and not set(PILOT2_IMAGES) & set(B2.PILOT1_IMAGES)
PRIOR_IMAGES = list(B2.PILOT1_IMAGES) + list(PILOT2_IMAGES)
rep = B2.rep

MD_HEAD = r"""# Thăm dò 3: xóa vùng bản 3 (split train, 150 ảnh mới)

Đề tài `vietnamese_infographic_evidence_abstention`. **THĂM DÒ trên split TRAIN**: không dùng split test, không tính AUROC. Luật, cổng và deviation ghi trước khi chạy ở `docs/tham_do_3_cong.md`.

**Vì sao chạy lại.** Rà mã thăm dò 2 (trước khi có nhãn người) thấy vùng đối chứng E2 chưa sạch:
- xóa nhiều diện tích hơn E1;
- có lúc đè lên đáp án OCR đọc mất dấu;
- cắt dở chữ;
- xóa chữ mà câu hỏi nhắc;
- bước kiểm `e2_intact` không loại câu nào.

E1 cũng còn hai lỗi: hộp con lệch và bỏ sót lần xuất hiện không dấu.

**Bản 3:**
- R0: gộp hộp đáp án trùng.
- R4: hợp ba kiểu khớp; nới hộp con.
- R1–R2: đối chứng là trọn một hộp OCR cùng cỡ, nằm ngoài vùng cấm (đáp án khớp không dấu, cùng dòng, gần đáp án, trùng từ câu hỏi). Tỷ lệ diện tích E2/E1 trong khoảng 0,8–1,25.
- R5: kiểm E2 theo từng vùng cắt quanh đáp án, và kiểm chữ trong hộp chủ đã bị xóa.

**Cài đặt Kaggle:** Accelerator = **GPU T4 x2**, **Internet = On**, Environment = **Always use latest environment**, notebook riêng tư. Save Version > **Save & Run All (Commit)**.

**Gói và mô hình** (như thăm dò 2): `easyocr`, `python-bidi`, `pyclipper` (`--no-deps`), trọng số EasyOCR khoảng 100 MB; Qwen2.5-VL-7B-Instruct khoảng 16 GB vào đĩa Kaggle, xóa sau khi dùng.

**Chốt thời gian:** `MAX_HOURS = 3.0`, ước khoảng 2–2,5 giờ.

**Tải về:** tab Output > thư mục `%(OUT)s` (hoặc `results.zip`) về Downloads. Lưu một bản lên Drive rồi báo Claude.
""".replace("%(OUT)s", OUT_NAME)

CELL_SETUP = B2.CELL_SETUP.replace(B2.OUT_NAME, OUT_NAME)
CELL_SETUP = rep(CELL_SETUP, "SEED = 20261120", "SEED = 20261121")
CELL_SETUP = rep(CELL_SETUP, 'float(globals().get("MAX_HOURS_OVERRIDE", 2.5))', 'float(globals().get("MAX_HOURS_OVERRIDE", 3.0))')
CELL_SETUP = rep(CELL_SETUP, 'SUMMARY = {"stage": "pilot2",', 'SUMMARY = {"stage": "pilot3",')
CELL_SETUP = rep(CELL_SETUP, "PILOT1_IMAGES = ", "PRIOR_IMAGES = " + json.dumps(PRIOR_IMAGES, ensure_ascii=False) +
                 "      # 300 ảnh của thăm dò 1 và 2: KHÔNG lấy lại\nPILOT1_IMAGES = ")

CELL_DATA = rep(B2.CELL_DATA, "pool_ = [p for p in all_paths if p not in set(PILOT1_IMAGES)]",
                "pool_ = [p for p in all_paths if p not in set(PRIOR_IMAGES)]")
CELL_DATA = rep(CELL_DATA, "assert not set(pick) & set(PILOT1_IMAGES)", "assert not set(pick) & set(PRIOR_IMAGES)")
CELL_DATA = rep(CELL_DATA, '"| loại ảnh thăm dò 1:"', '"| loại ảnh thăm dò 1 và 2:"')

CELL_OCR = rep(B2.CELL_OCR, "    ocr_full, ocr_region, ocr_tiled = DRY_OCR_FULL, DRY_OCR_REGION, DRY_OCR_TILED\n",
               "    ocr_full, ocr_region, ocr_tiled = DRY_OCR_FULL, DRY_OCR_REGION, DRY_OCR_TILED\n"
               "    ocr_region_abs = DRY_OCR_REGION                      # OCR giả đã trả tọa độ ảnh gốc\n")
CELL_OCR = rep(CELL_OCR, "    def ocr_tiled(im):\n",
               "    def ocr_region_abs(im, region):\n"
               "        # bản 3: hộp theo tọa độ ẢNH GỐC (cần để kiểm chữ còn trong hộp chủ đã xóa)\n"
               "        return [dict(r_, box=(r_[\"box\"][0] + region[0], r_[\"box\"][1] + region[1], r_[\"box\"][2] + region[0], r_[\"box\"][3] + region[1]))\n"
               "                for r_ in ocr_region(im, region)]\n"
               "    def ocr_tiled(im):\n")
CELL_OCR = rep(CELL_OCR, "recs_, imgs_ = P.process_image_v2(im_, [of_, ot_], its_, SEED, ocr_region, full_ocr_fn)",
               "recs_, imgs_ = P.process_image_v3(im_, [of_, ot_], its_, SEED, ocr_region_abs, full_ocr_fn)")
CELL_OCR = rep(CELL_OCR, '"tile": [TILE, TILE_OVERLAP, TILE_MAG], "generic_prefixes": list(E.GENERIC_PREFIXES)}',
               '"tile": [TILE, TILE_OVERLAP, TILE_MAG], "generic_prefixes": list(E.GENERIC_PREFIXES),\n'
               '                  "v3_params": {k: getattr(E, k) for k in ("SUBBOX_WIDEN_CHARS", "SUBBOX_WIDEN_H", "MERGE_FRAC", "HOST_H_TOL",\n'
               '                                "HOST_AREA_RANGE", "HOST_MIN_CONF", "HOST_MIN_ALNUM", "AREA_RATIO_RANGE", "FORBID_PAD_H",\n'
               '                                "SAME_LINE_FRAC", "FORBID_GAP_H")},\n'
               '                  "question_stopwords": sorted(E.QUESTION_STOPWORDS)}')
CELL_OCR = rep(CELL_OCR, 'tick("OCR hai lượt, định vị, xóa, kiểm lại", t_)', 'tick("OCR hai lượt, định vị, xóa, kiểm lại (bản 3)", t_)')


def code_cells():
    return [CELL_SETUP, B.CELL_INSTALL, B.cell_code(), CELL_DATA, CELL_OCR, B2.CELL_AUDIT, B2.CELL_VLM_FUNCS, B2.CELL_VLM_RUN, B2.CELL_FINAL]


def nb():
    cells = [("markdown", MD_HEAD)] + [("code", c) for c in code_cells()]
    out = []
    for k, (t, src) in enumerate(cells):
        c = {"cell_type": t, "id": f"c{k:02d}", "metadata": {}, "source": src.splitlines(keepends=True)}
        if t == "code":
            c.update(execution_count=None, outputs=[])
        out.append(c)
    return {"cells": out, "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"},
                         "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True, "language": "python"}}}


if __name__ == "__main__":
    import ast
    for c in code_cells():
        ast.parse(c)
    p = os.path.join(ROOT, "notebooks", "03_pilot3_kaggle.ipynb")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(nb(), f, ensure_ascii=False, indent=1)
    print("đã ghi", p, os.path.getsize(p), "byte")
