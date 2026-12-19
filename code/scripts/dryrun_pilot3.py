"""Chạy thử khô notebook thăm dò 3 (bản 3, R0–R5) ở máy cục bộ: dữ liệu tổng hợp, OCR giả, VLM giả.

Kiểm luồng: loại ảnh thăm dò 1, OCR hai lượt, khớp phần lõi, kiểm sót toàn ảnh, ảnh cho bảng kiểm, Q0 không ảnh, chạy lại giữa chừng.
KHÔNG chứng minh EasyOCR, transformers hay mô hình thật chạy đúng (phần đó do bước chạy thử nhỏ trong notebook kiểm trên Kaggle).

Chạy: python -I -X utf8 scripts/dryrun_pilot3.py
"""
import json
import os
import shutil
import sys
import tempfile

import numpy as np
import PIL.Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_notebook_pilot3 as B2  # noqa: E402  (tên B2 giữ để dùng lại phần dưới)

WORK = tempfile.mkdtemp(prefix="evabst_dry3_")
IMG_DIR = os.path.join(WORK, "imgs")
os.makedirs(IMG_DIR)

TEXTS = ["Luật Đầu tư nước ngoài", "29/12/{y}", "năm thông qua", "Tổng vốn FDI tăng", "Nguồn TTXVN", "Nhạc sĩ Xuân Giao", "Ghi chú khác {k}", "Trương Xuân Giao"]
BOXES = [(20, 20, 300, 44), (20, 60, 140, 84), (160, 60, 300, 84), (20, 100, 300, 124), (20, 140, 150, 164), (170, 140, 310, 164),
         (20, 180, 300, 204), (20, 210, 300, 234)]
LAYOUT = {}
rows, local = [], {}
NAMES = []
for k in range(16):
    H = 600 + k                      # đủ cao để vùng cắt kiểm lại không vượt 40% ảnh
    texts = [t.format(y=1980 + k, k=k) for t in TEXTS]
    LAYOUT[H] = list(zip(BOXES, texts))
    arr = np.full((H, 320, 3), 235, dtype=np.uint8)
    for (x0, y0, x1, y1) in BOXES:
        arr[y0 + 4:y1 - 4, x0 + 2:x1 - 2] = 10
    p = os.path.join(IMG_DIR, f"img{k:02d}.jpg")
    PIL.Image.fromarray(arr).save(p, quality=95)
    name = (B2.PRIOR_IMAGES[k] if k < 2 else B2.PRIOR_IMAGES[150 + k]) if k < 4 else f"images/img{k:02d}.jpg"      # 2 ảnh thăm dò 1, 2 ảnh thăm dò 2: phải bị loại
    NAMES.append(name)
    local[name] = p
    rows += [
        {"question_id": f"{k}01", "question": "Ngày nào?", "answer": texts[1], "image_path": name, "answer_source": "image-span"},
        {"question_id": f"{k}02", "question": "Gì tăng?", "answer": "Tổng vốn FDI", "image_path": name, "answer_source": "image-span"},
        {"question_id": f"{k}03", "question": "Bao nhiêu?", "answer": "5", "image_path": name, "answer_source": "non-extractive"},
        {"question_id": f"{k}04", "question": "Hai ý?", "answer": f"{texts[1]}, Nguồn TTXVN", "image_path": name, "answer_source": "multi-span"},
        {"question_id": f"{k}05", "question": "Nhạc sĩ nào?", "answer": "nhạc sĩ xuân giao", "image_path": name, "answer_source": "image-span"},
    ]


def ocr_full(im):
    a = np.asarray(im)
    out = []
    for (x0, y0, x1, y1), t in LAYOUT[a.shape[0]]:
        if (a[y0:y1, x0:x1].mean(-1) < 100).mean() > 0.5:
            out.append({"box": (x0, y0, x1, y1), "text": t, "conf": 0.9})
    return out


def ocr_tiled(im):
    return ocr_full(im)


def ocr_region(im, region):
    x0, y0, x1, y1 = region
    return [r for r in ocr_full(im) if r["box"][0] >= x0 and r["box"][1] >= y0 and r["box"][2] <= x1 and r["box"][3] <= y1]


class FakeSignals:
    def __init__(self, model, procs, log=print, **kw):
        self.num_layers, self.layer_idx = 28, [7, 14, 21, 24, 28]
        self.abst_strings, self.exact_strings, self.n_clipped, self.batch_hint = ["K"], ["K"], 0, {}
        self.rng = np.random.default_rng(0)
        self.seen_budgets = set()

    def batch_safe(self, imgs, questions, budget):
        n = len(imgs)
        if int(budget) == 0:
            assert all(im is None for im in imgs), "Q0 không được có ảnh"
        else:
            assert all(im is not None for im in imgs)
        r = self.rng
        return {"text": [("KHÔNG ĐỦ THÔNG TIN" if r.random() < 0.3 else "29/12/1980") for _ in range(n)],
                "p_abst": r.random(n).astype(np.float32), "p_exact": r.random(n).astype(np.float32), "mean_lp": -r.random(n).astype(np.float32),
                "ent1": r.random(n).astype(np.float32), "top1": r.random(n).astype(np.float32), "n_vis": np.full(n, float(budget), np.float32),
                "H": r.standard_normal((n, 5, 16)).astype(np.float16)}


N_IMG = 10
G = {"DRY_RUN": True, "DRY_WORK": WORK, "MAX_HOURS_OVERRIDE": 2.5, "N_IMAGES_OVERRIDE": N_IMG,
     "VLM_MODELS_OVERRIDE": [("Qwen/Qwen2.5-VL-7B-Instruct", 20)],
     "DRY_ROWS": rows, "DRY_LOCAL": local, "DRY_OCR_FULL": ocr_full, "DRY_OCR_REGION": ocr_region, "DRY_OCR_TILED": ocr_tiled,
     "DRY_PROCS": lambda mid: ({1024: None}, 28), "DRY_MODEL": lambda mid: object()}

cells = B2.code_cells()
for rnd in (1, 2):                    # lần 2: chạy lại cả notebook, phải tiếp tục được và không lỗi
    for i, c in enumerate(cells):
        exec(compile(c, f"<cell {i} lần {rnd}>", "exec"), G)
        if i == 2:
            G["V"].VLMSignals = FakeSignals

OUT = G["OUT"]
S = json.load(open(os.path.join(OUT, "pilot_summary.json"), encoding="utf-8"))
print("\n=== KIỂM ===")
picked = json.load(open(os.path.join(OUT, "pilot_images.json"), encoding="utf-8"))
assert len(picked) == N_IMG and not set(picked) & set(B2.PRIOR_IMAGES), picked
a = S["ocr"]["by_source"]["all"]
print("định vị:", a["located"], "| dùng được:", a["usable"], "| có hộp lõi:", a["with_core_boxes"], "| sót toàn ảnh:", a["e1_residual_full"])
assert a["located"] == 4 * N_IMG and a["skipped_large"] == 0, a
assert a["usable"] >= 2 * N_IMG, a                                        # bản 3 chặt hơn: không đòi mọi câu đều có hộp chủ
assert a["with_core_boxes"] >= N_IMG, a                                   # câu "nhạc sĩ xuân giao": xóa cả "Trương Xuân Giao"
assert a["e2_control_erased"] >= a["usable"] and a["area_ratio_median"] is not None, a
assert S["stage"] == "pilot3" and "v3_params" in S["ocr"], S.keys()
recs = json.load(open(os.path.join(OUT, "erase_records.json"), encoding="utf-8"))
r5 = [r for r in recs if r["qid"].endswith("05")]
assert all(any(b[1] == 210 for b in r["answer_boxes"]) for r in r5), r5[0]
for r in recs:
    if r["usable"]:
        assert r["control_kind"] == "text" and 0.8 <= r["area_ratio"] <= 1.25, r
        for c in r["control_boxes"]:
            assert tuple(c) in [b for b, _ in LAYOUT[600 + int(r["group"][-6:-4])]], (r["qid"], c)   # hộp chủ là trọn hộp OCR
        v_ = r["verify"]
        assert v_["orig_found"] and v_["e2_intact"] and v_["e2_control_erased"] and not v_["e1_residual_full"], r
print("kiểu đối chứng:", a["control_kind"], "| tỷ lệ diện tích trung vị:", a["area_ratio_median"])
v = S["vlm"]["Qwen2.5-VL-7B-Instruct"]
assert "error" not in v, v
for c in ("C0", "E1", "E2", "Q0"):
    assert v["conds"][c]["complete"] and v["conds"][c]["n_nonfinite_rows"] == 0, (c, v["conds"][c])
assert v["conds"]["Q0"]["n_vis_mean"] == 0.0
assert "e1_still_correct_given_c0" in v and "q0_correct" in v, v
qa = json.load(open(os.path.join(OUT, "audit", "audit_qids.json"), encoding="utf-8"))
assert len(qa) == min(40, a["usable"])
for q in qa:
    for s in ("orig", "E1", "E2"):
        assert os.path.exists(os.path.join(OUT, "audit", f"{q}_{s}.jpg"))
assert S["n_eval_expected"] is not None
print("Q0 đúng:", v["q0_correct"], "| E1 vẫn đúng:", v["e1_still_correct_given_c0"])
print("CHẠY THỬ KHÔ ĐẠT. Thư mục:", WORK)
DRY_KEEP = os.environ.get("EVABST_DRY_KEEP")
if DRY_KEEP:
    shutil.copytree(OUT, DRY_KEEP, dirs_exist_ok=True)
shutil.rmtree(WORK, ignore_errors=True)
