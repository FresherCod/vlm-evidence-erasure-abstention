"""Chạy thử khô notebook thăm dò ở máy cục bộ: dữ liệu tổng hợp, OCR giả, VLM giả (tín hiệu ngẫu nhiên).

Kiểm luồng: lấy mẫu ảnh, định vị, xóa, kiểm lại, tấm kiểm, lưu khối, đọc khối, tóm tắt, ước lượng giờ.
KHÔNG chứng minh EasyOCR, transformers hay mô hình thật chạy đúng (phần đó do bước chạy thử nhỏ trong notebook kiểm trên Kaggle).

Chạy: python -I -X utf8 scripts/dryrun_pilot.py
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
import build_notebook_pilot as B  # noqa: E402

WORK = tempfile.mkdtemp(prefix="evabst_dry_")
IMG_DIR = os.path.join(WORK, "imgs")
os.makedirs(IMG_DIR)

# mỗi ảnh có chiều cao riêng (240 + k) để OCR giả biết bố cục chữ của ảnh nào
TEXTS = ["Luật Đầu tư nước ngoài", "29/12/{y}", "năm thông qua", "Tổng vốn FDI tăng", "Nguồn TTXVN", "Ghi chú khác {k}"]
BOXES = [(20, 20, 300, 44), (20, 60, 140, 84), (160, 60, 300, 84), (20, 100, 300, 124), (20, 140, 200, 164), (20, 180, 300, 204)]
LAYOUT = {}
rows, local = [], {}
for k in range(14):
    H = 240 + k
    texts = [t.format(y=1980 + k, k=k) for t in TEXTS]
    LAYOUT[H] = list(zip(BOXES, texts))
    arr = np.full((H, 320, 3), 235, dtype=np.uint8)
    for (x0, y0, x1, y1) in BOXES:
        arr[y0 + 4:y1 - 4, x0 + 2:x1 - 2] = 10
    p = os.path.join(IMG_DIR, f"img{k:02d}.jpg")
    PIL.Image.fromarray(arr).save(p, quality=95)
    name = f"images/img{k:02d}.jpg"
    local[name] = p
    rows += [
        {"question_id": f"{k}01", "question": "Ngày nào?", "answer": texts[1], "image_path": name, "answer_source": "image-span"},
        {"question_id": f"{k}02", "question": "Gì tăng?", "answer": "Tổng vốn FDI", "image_path": name, "answer_source": "image-span"},
        {"question_id": f"{k}03", "question": "Bao nhiêu?", "answer": "5", "image_path": name, "answer_source": "non-extractive"},
        {"question_id": f"{k}04", "question": "Hai ý?", "answer": f"{texts[1]}, Nguồn TTXVN", "image_path": name, "answer_source": "multi-span"},
    ]


def ocr_full(im):
    a = np.asarray(im)
    out = []
    for (x0, y0, x1, y1), t in LAYOUT[a.shape[0]]:
        if (a[y0:y1, x0:x1].mean(-1) < 100).mean() > 0.5:
            out.append({"box": (x0, y0, x1, y1), "text": t, "conf": 0.9})
    return out


def ocr_region(im, region):
    x0, y0, x1, y1 = region
    return [r for r in ocr_full(im) if r["box"][0] >= x0 and r["box"][1] >= y0 and r["box"][2] <= x1 and r["box"][3] <= y1]


class FakeSignals:
    def __init__(self, model, procs, log=print, **kw):
        self.num_layers, self.layer_idx = 28, [7, 14, 21, 24, 28]
        self.abst_strings, self.exact_strings, self.n_clipped, self.batch_hint = ["K"], ["K"], 0, {}
        self.rng = np.random.default_rng(0)

    def batch_safe(self, imgs, questions, budget):
        n = len(imgs)
        r = self.rng
        return {"text": [("KHÔNG ĐỦ THÔNG TIN" if r.random() < 0.3 else "29/12/1980") for _ in range(n)],
                "p_abst": r.random(n).astype(np.float32), "p_exact": r.random(n).astype(np.float32), "mean_lp": -r.random(n).astype(np.float32),
                "ent1": r.random(n).astype(np.float32), "top1": r.random(n).astype(np.float32), "n_vis": np.full(n, float(budget), np.float32),
                "H": r.standard_normal((n, 5, 16)).astype(np.float16)}


G = {"DRY_RUN": True, "DRY_WORK": WORK, "MAX_HOURS_OVERRIDE": 3.0, "N_IMAGES_OVERRIDE": 10,
     "VLM_MODELS_OVERRIDE": [("Qwen/Qwen2.5-VL-7B-Instruct", 12), ("Qwen/Qwen3-VL-8B-Instruct", 6)],
     "DRY_ROWS": rows, "DRY_LOCAL": local, "DRY_OCR_FULL": ocr_full, "DRY_OCR_REGION": ocr_region,
     "DRY_CONFIGS": {"Qwen/Qwen2.5-7B-Instruct": {"model_type": "qwen2", "hidden_size": 3584, "num_hidden_layers": 28, "vocab_size": 152064},
                     "Qwen/Qwen2.5-VL-7B-Instruct": {"model_type": "qwen2_5_vl", "text_config": {"hidden_size": 3584, "num_hidden_layers": 28, "vocab_size": 152064}}},
     "DRY_PROCS": lambda mid: ({256: None, 1024: None}, 28), "DRY_MODEL": lambda mid: object()}

cells = B.code_cells()
for i, c in enumerate(cells):
    exec(compile(c, f"<cell {i}>", "exec"), G)
    if i == 2:                                   # sau ô nạp mã: thay VLM thật bằng VLM giả
        G["V"].VLMSignals = FakeSignals

OUT = G["OUT"]
S = json.load(open(os.path.join(OUT, "pilot_summary.json"), encoding="utf-8"))
print("\n=== KIỂM ===")
a = S["ocr"]["by_source"]["all"]
print("định vị:", a["located"], "| dùng được:", a["usable"], "| e1_residual:", a["e1_residual"], "| e2_intact:", a["e2_intact"])
assert a["located"] == 3 * 10 and a["usable"] == 3 * 10, a          # 3 câu định vị được mỗi ảnh (image-span x2, multi-span x1)
assert S["transfer_config_check"]["same_hidden_and_layers"] is True
for m in ("Qwen2.5-VL-7B-Instruct", "Qwen3-VL-8B-Instruct"):
    v = S["vlm"][m]
    assert "error" not in v, v
    for c in ("C0", "E1", "E2", "D1"):
        assert v["conds"][c]["complete"], (m, c, v["conds"][c])
        assert v["conds"][c]["n_nonfinite_rows"] == 0
assert S["main_run_estimate"]["per_model_hours"], S["main_run_estimate"]
assert os.path.exists(os.path.join(OUT, "audit", "index.html"))
n_aud = len(open(os.path.join(OUT, "audit", "audit_sheet.csv"), encoding="utf-8-sig").read().splitlines()) - 1
assert n_aud == 30, n_aud
# chạy lại cả notebook: phải tiếp tục được (khối đã có được bỏ qua) và không lỗi
for i, c in enumerate(cells):
    exec(compile(c, f"<cell {i} (lần 2)>", "exec"), G)
    if i == 2:
        G["V"].VLMSignals = FakeSignals
print("ước lượng:", S["main_run_estimate"])
print("CHẠY THỬ KHÔ ĐẠT. Thư mục:", WORK)
shutil.rmtree(WORK, ignore_errors=True)
