"""Chạy thử khô chuỗi M1 -> M2 -> M3 của lượt chính ở máy: dữ liệu tổng hợp, OCR giả, VLM giả.

Kiểm luồng:
- loại ảnh thăm dò khỏi FIT;
- M1/M2 ghi bản ghi có mã băm điểm ảnh;
- M3 tìm đầu ra M1/M2, kiểm mã nhúng trùng, dựng lại E1/E2 và kiểm mã băm;
- chạy đủ điều kiện, EVAL trước;
- ảnh kiểm người EVAL;
- tùy chọn: chạy scripts/analyze_main.py trên đầu ra.

KHÔNG chứng minh EasyOCR, transformers hay mô hình thật chạy đúng.

Chạy: python -I -X utf8 scripts/dryrun_main.py [thư mục giữ đầu ra]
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
import build_notebook_main as BM  # noqa: E402

WORK = tempfile.mkdtemp(prefix="evabst_drymain_")
IMG_DIR = os.path.join(WORK, "imgs")
os.makedirs(IMG_DIR)

TEXTS = ["Luật Đầu tư nước ngoài", "29/12/{y}", "năm thông qua", "Tổng vốn FDI tăng", "Nguồn TTXVN", "Nhạc sĩ Xuân Giao", "Ghi chú khác {k}",
         "Trương Xuân Giao", "Cơ cấu ngành {k}", "Đồng Nai Bình Dương"]
BOXES = [(20, 20, 300, 44), (20, 60, 140, 84), (160, 60, 300, 84), (20, 100, 300, 124), (20, 140, 150, 164), (170, 140, 310, 164),
         (20, 180, 300, 204), (20, 210, 300, 234), (20, 400, 140, 424), (20, 500, 300, 524)]
LAYOUT, LOCAL, SPLITS = {}, {}, {"data/single_train.json": [], "data/single_test.json": []}


def add_image(name, split, k):
    H = 640 + k
    texts = [t.format(y=1980 + k, k=k) for t in TEXTS]
    LAYOUT[H] = list(zip(BOXES, texts))
    arr = np.full((H, 330, 3), 235, dtype=np.uint8)
    for (x0, y0, x1, y1) in BOXES:
        arr[y0 + 4:y1 - 4, x0 + 2:x1 - 2] = 10 + k
    p = os.path.join(IMG_DIR, f"img{k:03d}.png")
    PIL.Image.fromarray(arr).save(p)
    LOCAL[name] = p
    qn = len(SPLITS[split])
    SPLITS[split] += [
        {"question_id": f"{split[5:9]}{k}01", "question": "Ngày nào?", "answer": texts[1], "image_path": name, "answer_source": "image-span"},
        {"question_id": f"{split[5:9]}{k}02", "question": "Gì tăng?", "answer": "Tổng vốn FDI", "image_path": name, "answer_source": "image-span"},
        {"question_id": f"{split[5:9]}{k}03", "question": "Bao nhiêu?", "answer": "5", "image_path": name, "answer_source": "non-extractive"},
        {"question_id": f"{split[5:9]}{k}04", "question": "Hai ý?", "answer": f"{texts[1]}, Nguồn TTXVN", "image_path": name, "answer_source": "multi-span"},
        {"question_id": f"{split[5:9]}{k}05", "question": "Nhạc sĩ nào?", "answer": "nhạc sĩ xuân giao", "image_path": name, "answer_source": "image-span"},
    ]
    return qn


k = 0
for j in range(3):                                   # 3 ảnh thăm dò nằm trong train: phải bị loại
    add_image(BM.PILOT_IMAGES[j * 150], "data/single_train.json", k); k += 1
for j in range(9):
    add_image(f"images/tr{j:02d}.jpg", "data/single_train.json", k); k += 1
for j in range(7):
    add_image(f"images/te{j:02d}.jpg", "data/single_test.json", k); k += 1


def ocr_full(im):
    a = np.asarray(im)
    out = []
    for (x0, y0, x1, y1), t in LAYOUT[a.shape[0]]:
        if (a[y0:y1, x0:x1].mean(-1) < 100).mean() > 0.3:
            out.append({"box": (x0, y0, x1, y1), "text": t, "conf": 0.9})
    return out


def ocr_region(im, region):
    x0, y0, x1, y1 = region
    return [r for r in ocr_full(im) if r["box"][0] >= x0 and r["box"][1] >= y0 and r["box"][2] <= x1 and r["box"][3] <= y1]


class FakeSignals:
    def __init__(self, model, procs, log=print, max_new=32, **kw):
        self.num_layers, self.layer_idx = 28, [7, 14, 21, 24, 28]
        self.abst_strings, self.exact_strings, self.n_clipped, self.batch_hint, self.max_new = ["K"], ["K"], 0, {}, max_new
        self.rng = np.random.default_rng(0)

    def batch_safe(self, imgs, questions, budget):
        n = len(imgs)
        if int(budget) == 0:
            assert all(im is None for im in imgs), "Q0 không được có ảnh"
        else:
            assert all(im is not None for im in imgs)
        r = self.rng
        # tín hiệu giả: ảnh tối ở hàng 60–84 (ô ngày tháng) -> "đủ bằng chứng"
        dark = np.array([0.0 if im is None else float(np.asarray(im)[64:80, 30:130].mean() < 120) for im in imgs])
        H = r.standard_normal((n, 5, 16)).astype(np.float32)
        H[:, :, 0] += 2.0 * (1 - dark)[:, None]
        return {"text": [("29/12/1980" if d else "KHÔNG ĐỦ THÔNG TIN") for d in dark],
                "p_abst": (1 - dark + 0.3 * r.random(n)).astype(np.float32), "p_exact": r.random(n).astype(np.float32),
                "mean_lp": -r.random(n).astype(np.float32), "ent1": r.random(n).astype(np.float32), "top1": r.random(n).astype(np.float32),
                "n_vis": np.full(n, float(budget), np.float32), "H": H.astype(np.float16)}


BASE = {"DRY_RUN": True, "DRY_WORK": WORK, "DRY_INPUT": WORK, "DRY_SPLITS": SPLITS, "DRY_LOCAL": LOCAL, "DRY_OCR_FULL": ocr_full,
        "DRY_OCR_TILED": ocr_full, "DRY_OCR_REGION": ocr_region, "N_IMAGES_OVERRIDE": 6, "GATE_ITEMS_OVERRIDE": 5, "GATE_IMAGES_OVERRIDE": 3,
        "DRY_PROCS": lambda mid: ({1024: None, 512: None, 256: None}, 28), "DRY_MODEL": lambda mid: object()}


def run(key):
    G = dict(BASE)
    for i, c in enumerate(BM.cells_for(key)):
        exec(compile(c, f"<{key} ô {i}>", "exec"), G)
        if i == 2:
            G["V"].VLMSignals = FakeSignals
    return G


G1 = run("M1")
G2 = run("M2")
G3 = run("M3")
OUT1, OUT2, OUT3 = G1["OUT"], G2["OUT"], G3["OUT"]
S1 = json.load(open(os.path.join(OUT1, "summary.json"), encoding="utf-8"))
S2 = json.load(open(os.path.join(OUT2, "summary.json"), encoding="utf-8"))
S3 = json.load(open(os.path.join(OUT3, "summary.json"), encoding="utf-8"))
print("\n=== KIỂM ===")
picked = json.load(open(os.path.join(OUT1, "images.json"), encoding="utf-8"))
assert len(picked) == 6 and not set(picked) & set(BM.PILOT_IMAGES), picked
assert S1["data"]["n_excluded"] == 3, S1["data"]
assert S2["data"]["n_images_picked"] == 7 and S2["gate_eval"]["pass"], S2
for S in (S1, S2):
    assert S["ocr"]["complete"] and S["usable"]["n_items"] > 0, S["usable"]
print("FIT dùng được:", S1["usable"], "| EVAL dùng được:", S2["usable"])
m = S3["model"]
for set_, conds in (("eval", ("C0", "E1", "E2", "D1", "D2", "Q0")), ("fit", ("C0", "E1", "E2", "D1", "Q0"))):
    for c in conds:
        st = m["conds"][f"{set_}_{c}"]
        assert st["complete"] and st["n_nonfinite_rows"] == 0, (set_, c, st)
assert "fit_D2" not in m["conds"] and m["max_new"] == 32
qa = json.load(open(os.path.join(OUT3, "audit", "audit_qids.json"), encoding="utf-8"))
grp = json.load(open(os.path.join(OUT3, "audit", "audit_groups_PRIVATE.json"), encoding="utf-8"))
assert set(qa) == set(grp["random"]) | set(grp["e1_em_correct"]) and len(qa) >= 1
for q in qa:
    for s in ("orig", "E1", "E2"):
        assert os.path.exists(os.path.join(OUT3, "audit", f"{q}_{s}.jpg"))
print("ảnh kiểm EVAL:", S3["audit"])
# ảnh dựng lại sai thì M3 phải dừng
recs = json.load(open(os.path.join(OUT2, "erase_records.json"), encoding="utf-8"))
r0 = next(r for r in recs if r["usable"])
bak = r0["e1_sha"]
r0["e1_sha"] = "0" * 64
json.dump(recs, open(os.path.join(OUT2, "erase_records.json"), "w", encoding="utf-8"), ensure_ascii=False)
try:
    run("M3")
    raise SystemExit("LỖI: M3 không phát hiện ảnh dựng lại sai mã băm")
except AssertionError as e:
    assert "mã băm" in str(e), e
    print("M3 dừng đúng khi mã băm sai:", str(e)[:80])
r0["e1_sha"] = bak
json.dump(recs, open(os.path.join(OUT2, "erase_records.json"), "w", encoding="utf-8"), ensure_ascii=False)
print("CHẠY THỬ KHÔ LƯỢT CHÍNH ĐẠT. Thư mục:", WORK)
if len(sys.argv) > 1:
    shutil.copytree(WORK, sys.argv[1], dirs_exist_ok=True)
    print("đã chép vào", sys.argv[1])
shutil.rmtree(WORK, ignore_errors=True)
