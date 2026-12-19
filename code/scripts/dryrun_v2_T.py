"""Chạy thử khô notebook T của protocol v2 (thăm dò tiếng Anh) ở máy cục bộ: dữ liệu tổng hợp, OCR giả, VLM giả.

Kiểm luồng:
- chia theo tên ảnh, băm, thứ tự đọc dữ liệu (cột đáp án chỉ đọc cho dòng PILOT);
- lọc loại đáp án, luật tách tiếng Anh (", " tách; "1,200" và " and " không tách);
- OCR hai lượt, xóa bản 3, kiểm lại; ảnh kiểm người; G3;
- T2 (Qwen) và T3 (InternVL3, Idefics3): kiểm fp16, mô tả điều kiện, gợi ý ngân sách; chạy lại giữa chừng.
KHÔNG chứng minh pyarrow, EasyOCR, transformers hay mô hình thật chạy đúng (phần đó do thăm dò T trên Kaggle kiểm).

Chạy: python -I -X utf8 scripts/dryrun_v2_T.py
"""
import hashlib
import io
import json
import os
import random
import shutil
import sys
import tempfile

import numpy as np
import PIL.Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_notebook_v2 as BV  # noqa: E402

WORK = tempfile.mkdtemp(prefix="evabst_dry_v2T_")

TEXTS = ["Foreign investment law", "29/12/{y}", "year adopted", "Total FDI increased", "Source World Bank", "Population 1,200 people",
         "Other note {k}", "Bosnia and Herzegovina"]
BOXES = [(20, 20, 300, 44), (20, 60, 140, 84), (160, 60, 300, 84), (20, 100, 300, 124), (20, 140, 150, 164), (170, 140, 310, 164),
         (20, 180, 300, 204), (20, 210, 300, 234)]
N_IMG = 500
NAMES = [f"{30000 + 7 * k}.jpeg" for k in range(N_IMG)]
URL = {n: f"https://example.invalid/infographicvqa/{n}" for n in NAMES}
_ord = sorted(NAMES)
random.Random(20261208).shuffle(_ord)
CLASH = _ord[0]                                   # tên tệp rơi vào PILOT: thêm một ảnh KHÁC cùng tên, ở nguồn khác
URL2 = f"https://other.invalid/uploads/{CLASH}"
LAYOUT, ROWS = {}, []
for k, (n, url) in enumerate([(n, URL[n]) for n in NAMES] + [(CLASH, URL2)]):
    H = 600 + k
    texts = [t.format(y=1980 + k % 40, k=k) for t in TEXTS]
    LAYOUT[H] = list(zip(BOXES, texts))
    base = 100000 + 10 * k
    ROWS += [
        {"questionId": base + 1, "question": "What date?", "answers": [texts[1]], "answer_type": ["single span"]},
        {"questionId": base + 2, "question": "What increased?", "answers": ["Total FDI"], "answer_type": ["single span"]},
        {"questionId": base + 3, "question": "How many?", "answers": ["5"], "answer_type": ["non-extractive"]},
        {"questionId": base + 4, "question": "Date and source?", "answers": [f"{texts[1]}, Source World Bank"], "answer_type": ["multi-span", "single span"]},
        {"questionId": base + 5, "question": "Which country?", "answers": ["bosnia and herzegovina", "Bosnia & Herzegovina"], "answer_type": ["single span"]},
        {"questionId": base + 6, "question": "How many people?", "answers": ["1,200"], "answer_type": ["single span"]},
        {"questionId": base + 7, "question": "Is it the law?", "answers": ["law"], "answer_type": ["question span", "single span"]},
    ]
    for r in ROWS[-7:]:
        r["image_url"] = url
        r["_name"] = n
        r["_H"] = H


def image_bytes(H):
    arr = np.full((H, 320, 3), 235, dtype=np.uint8)
    for (x0, y0, x1, y1) in BOXES:
        arr[y0 + 4:y1 - 4, x0 + 2:x1 - 2] = 10
    b = io.BytesIO()
    PIL.Image.fromarray(arr).save(b, format="JPEG", quality=95)
    return b.getvalue()


READS = []
PQ = ["InfographicVQA/validation-00000-of-00002.parquet", "InfographicVQA/validation-00001-of-00002.parquet"]


def dry_read(path, cols, urls=None):
    READS.append((path, tuple(cols), None if urls is None else set(urls)))
    half = len(ROWS) // 2
    part = ROWS[:half] if path == PQ[0] else ROWS[half:]
    out = []
    for r in part:
        if urls is not None and r["image_url"] not in urls:
            continue
        d = {}
        for c in cols:
            d[c] = {"bytes": image_bytes(r["_H"]), "path": r["_name"]} if c == "image" else r[c]
        out.append(d)
    return out


def ocr_full(im):
    a = np.asarray(im)
    out = []
    for (x0, y0, x1, y1), t in LAYOUT[a.shape[0]]:
        if (a[y0:y1, x0:x1].mean(-1) < 100).mean() > 0.5:
            out.append({"box": (x0, y0, x1, y1), "text": t, "conf": 0.9})
    return out


def ocr_region_abs(im, region):
    x0, y0, x1, y1 = region
    return [r for r in ocr_full(im) if r["box"][0] >= x0 and r["box"][1] >= y0 and r["box"][2] <= x1 and r["box"][3] <= y1]


class FakeSignals2:
    def __init__(self, model, procs, family, lang, layer_fracs=None, max_new=32, log=print):
        assert lang == "en"
        self.family = family
        self.num_layers = {"idefics3": 32, "gemma3": 34, "pixtral": 40}.get(family, 28)
        self.layer_idx = [7, 14, 21, 24, 28]
        self.n_clipped, self.n_clipped_primary, self.batch_hint = 0, 0, {}
        self.rng = np.random.default_rng(0)

    def token_report(self):
        return {"abst_ids": [1], "abst_strings": ["NOT"], "exact_ids": [1], "exact_strings": ["NOT"], "image_token_id": 9,
                "num_layers": self.num_layers, "layer_idx": self.layer_idx}

    def n_vis_for(self, budget):
        b = int(budget)
        if self.family == "idefics3":
            return 169.0 * (1 + {1: 0, 2: 2, 3: 3, 4: 8}[b])
        if self.family in ("internvl", "gemma3"):
            return {256: 256.0, 512: 768.0, 1024: 1280.0}[b]
        if self.family == "pixtral":
            return {384: 230.0, 512: 410.0, 640: 640.0, 768: 922.0, 896: 1254.0}[b]
        return float(b)

    def batch_safe(self, imgs, questions, budget):
        n = len(imgs)
        if int(budget) == 0:
            assert all(im is None for im in imgs), "Q0 không được có ảnh"
        else:
            assert all(im is not None for im in imgs)
        r = self.rng
        return {"text": [("NOT ENOUGH INFORMATION" if r.random() < 0.3 else "Total FDI") for _ in range(n)],
                "p_abst": r.random(n).astype(np.float32), "p_exact": r.random(n).astype(np.float32), "mean_lp": -r.random(n).astype(np.float32),
                "ent1": r.random(n).astype(np.float32), "top1": r.random(n).astype(np.float32),
                "n_vis": np.full(n, 0.0 if int(budget) == 0 else self.n_vis_for(budget), np.float32),
                "H": r.standard_normal((n, 5, 16)).astype(np.float16)}


G = {"DRY_RUN": True, "DRY_WORK": WORK, "MAX_HOURS_OVERRIDE": 4.0,
     "DRY_PQ_FILES": PQ, "DRY_READ": dry_read,
     "DRY_OCR_FULL": ocr_full, "DRY_OCR_REGION": ocr_region_abs, "DRY_OCR_TILED": ocr_full,
     "DRY_PROCS2": lambda mid, fam, spec: ({c: None for c in spec}, {str(c): {"dry": v} for c, v in spec.items()}),
     "DRY_MODEL": lambda mid: object()}

MODE = sys.argv[1] if len(sys.argv) > 1 else "T"          # "T" hoặc "T3g" (Gemma 3, deviation V2-D1)
cells = BV.cells_T3g() if MODE == "T3g" else BV.cells_T()
for rnd in (1, 2):                    # lần 2: chạy lại cả notebook, phải tiếp tục được và không lỗi
    for i, c in enumerate(cells):
        exec(compile(c, f"<ô {i} lần {rnd}>", "exec"), G)
        if i == 2:
            G["V2"].VLMSignals2 = FakeSignals2

OUT = G["OUT"]
S = json.load(open(os.path.join(OUT, "summary.json"), encoding="utf-8"))
print("\n=== KIỂM ===")
# chia và băm
sp = S["split"]
assert sp["n_images"] == N_IMG and sp["sizes"] == {"pilot": 60, "fit": 200, "eval": 240}, sp
assert sp["n_image_urls"] == N_IMG + 1 and sp["sizes_images"] == {"pilot": 61, "fit": 200, "eval": 240}, sp
assert list(sp["basename_clashes"]) == [CLASH], sp["basename_clashes"]
ref_sha = hashlib.sha256(("\n".join(sorted(NAMES)) + "\n").encode("utf-8")).hexdigest()
assert sp["sha256_sorted_basenames"] == ref_sha
order = sorted(NAMES)
random.Random(20261208).shuffle(order)
SPL = json.load(open(os.path.join(OUT, "split_v2_en.json"), encoding="utf-8"))
assert SPL["pilot"] == order[:60] and SPL["fit"] == order[60:260] and SPL["eval"] == order[260:]
# thứ tự đọc: cột đáp án chỉ đọc cho dòng PILOT
pilot_urls = {URL[n] for n in SPL["pilot"]} | {URL2}
assert len(SPL["images"]["pilot"]) == 61 and sum(CLASH.split(".")[0] in i for i in SPL["images"]["pilot"]) == 2
for path, cols, urls in READS:
    if urls is None:
        assert cols == ("questionId", "image_url"), cols
    else:
        assert urls == pilot_urls, "đọc đáp án ngoài PILOT"
print("đọc dữ liệu:", len(READS), "lần; cột đáp án chỉ cho", len(pilot_urls), "ảnh PILOT")
# lọc loại đáp án
pd = S["pilot_data"]
assert pd["n_rows"] == 61 * 7 and pd["n_items_eligible"] == 61 * 5 and pd["n_images_loaded"] == 61, pd
assert pd["by_source"] == {"image-span": 244, "multi-span": 61}, pd["by_source"]
assert pd["answer_type_empty"] == 0 and pd["answers_empty"] == 0 and not pd["unknown_types"], pd
items = json.load(open(os.path.join(OUT, "items.json"), encoding="utf-8"))
assert not any(it["qid"].endswith(("3", "7")) for it in items)
cg = sorted({it["group"] for it in items if CLASH.split(".")[0] in it["group"]})
assert len(cg) == 2 and len(set(cg)) == 2, cg                       # hai ảnh cùng tên: hai nhóm riêng
from PIL import Image as _I
_hs = sorted(_I.open(os.path.join(G["IMG_DIR"], g)).size[1] for g in cg)
assert _hs[1] == 600 + N_IMG, _hs                                     # ảnh thứ hai không bị ghi đè
# luật tách tiếng Anh trên bản ghi xóa
recs = {r["qid"]: r for r in json.load(open(os.path.join(OUT, "erase_records.json"), encoding="utf-8"))}
for q, r in recs.items():
    if q.endswith("4"):
        assert r["n_parts"] == 2, (q, r["n_parts"])          # multi-span: tách ở ", "
    if q.endswith(("5", "6")):
        assert r["n_parts"] == 1, (q, r["n_parts"])          # không tách " and ", không tách "1,200"
a = S["ocr"]["by_source"]["all"]
print("định vị:", a["located"], "| dùng được:", a["usable"], "| kiểu khớp:", a["match"])
assert S["ocr"]["complete"] and S["ocr"]["erase_seed"] == 20261208
assert a["usable"] > 0 and S["erase_lang"]["lang"] == "en"
assert S["gate_G3"]["est_eval_items"] == round(S["usable"]["n_items"] / 61 * 240, 1), S["gate_G3"]
# VLM
if MODE == "T3g":
    v = S["vlm"]["gemma-3-4b-it"]
    assert "error" not in v, v.get("error")
    assert v["family"] == "gemma3" and v["id"] == "kaggle:google/gemma-3/transformers/gemma-3-4b-it", v
    assert v["suggested_codes"] == {"256": 256, "512": 512, "1024": 1024} and v["suggested_distinct_increasing"], v
    assert set(v["conds"]) == {"C0_b256", "C0_b512", "C0_b1024", "E1_b1024", "E2_b1024", "Q0"}, v["conds"].keys()
    for name, st in v["conds"].items():
        assert st["complete"] and st["n_total"] == 16, (name, st)
    assert v["fp16_check"]["n"] == 16 and v["fp16_check"]["budget"] == 1024
    assert list(S["vlm"]) == ["gemma-3-4b-it", "pixtral-12b"], list(S["vlm"])
    px = S["vlm"]["pixtral-12b"]
    assert "error" not in px and px["family"] == "pixtral", px.get("error")
    assert px["suggested_codes"] == {"256": 384, "512": 512, "1024": 768} and px["suggested_distinct_increasing"], px["suggested_codes"]
    assert set(px["conds"]) == {"C0_b384", "C0_b512", "C0_b640", "C0_b768", "C0_b896", "E1_b768", "E2_b768", "Q0"}, px["conds"].keys()
    assert "selection_rule" in S
    print("pixtral-12b | n_vis trung vị theo mã:", px["n_vis_median_by_code"], "| gợi ý:", px["suggested_codes"])
    assert not os.path.exists(os.path.join(OUT, "audit")), "T3g không dựng ảnh kiểm người"
    print("gemma-3-4b-it | n_vis trung vị theo mã:", v["n_vis_median_by_code"], "| nguồn:", S["gemma_source"]["handle"])
    print("CHẠY THỬ KHÔ T3g ĐẠT. Thư mục:", WORK)
    shutil.rmtree(WORK, ignore_errors=True)
    sys.exit(0)
q = S["vlm"]["Qwen2.5-VL-7B-Instruct"]
assert "error" not in q, q.get("error")
for c in ("C0", "E1", "E2", "Q0"):
    st = q["conds"][c]
    assert st["complete"] and st["describe"]["n_nonfinite_rows"] == 0, (c, st)
assert q["conds"]["Q0"]["describe"]["n_vis_median"] == 0.0 and q["conds"]["C0"]["describe"]["n_vis_median"] == 1024.0
assert q["fp16_check"]["n"] == 16 and "pass" in q["fp16_check"], q["fp16_check"]
for sh, sugg in (("InternVL3-8B-hf", {"256": 256, "512": 512, "1024": 1024}), ("Idefics3-8B-Llama3", {"256": 1, "512": 2, "1024": 3})):
    v = S["vlm"][sh]
    assert "error" not in v, v.get("error")
    assert v["suggested_codes"] == sugg, (sh, v["suggested_codes"], v["n_vis_median_by_code"])
    assert v["suggested_distinct_increasing"], sh
    for name, st in v["conds"].items():
        assert st["complete"] and st["n_total"] == 16, (sh, name, st)
    print(sh, "| n_vis trung vị theo mã:", v["n_vis_median_by_code"], "| gợi ý:", v["suggested_codes"])
# ảnh kiểm người
qa = json.load(open(os.path.join(OUT, "audit", "audit_qids.json"), encoding="utf-8"))
assert len(qa) == min(40, a["usable"])
for qq in qa:
    for s in ("orig", "E1", "E2"):
        assert os.path.exists(os.path.join(OUT, "audit", f"{qq}_{s}.jpg"))
print("G3:", S["gate_G3"])
print("CHẠY THỬ KHÔ ĐẠT. Thư mục:", WORK)
DRY_KEEP = os.environ.get("EVABST_DRY_KEEP")
if DRY_KEEP:
    shutil.copytree(OUT, DRY_KEEP, dirs_exist_ok=True)
shutil.rmtree(WORK, ignore_errors=True)
