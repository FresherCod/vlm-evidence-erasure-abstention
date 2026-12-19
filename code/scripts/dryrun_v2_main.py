"""Chạy thử khô TOÀN BỘ lượt chính protocol v2 ở máy cục bộ, có HIỆU ỨNG CÀI SẴN (protocol v2 mục 13), rồi chạy scripts/analyze_v2.py.

Chuỗi: M1, M2, M3, M4 của v1 (vi, dữ liệu giả) -> E-M1, E-M2 (en) -> E-M3, E-M4, E-M5a, E-M5b, E-M6a, E-M6b, E-M7 -> analyze_v2.
Dữ liệu tổng hợp, OCR giả, VLM giả. VLM giả nhìn ẢNH (độ tối của đúng vùng đáp án) và NGÂN SÁCH, không nhìn nhãn:
- "nhìn thấy đáp án" = vùng chữ của đáp án trên ảnh còn tối (E1 xóa thì không);
- độ khó k ∈ {0, 1, 2} theo chỉ số ảnh (80/10/10%): trả lời đúng khi nhìn thấy và mức ngân sách >= k;
- kiểu "p1": trạng thái ẩn chiều 0 mang tín hiệu "mất đáp án" (mạnh), p_abst và câu từ chối mang tín hiệu yếu -> mong H1, H5 đúng, H3 "P1 hơn";
  chiều 1 mang tín hiệu "sai vì thiếu ngân sách" -> PC2 trên đường cố định (H6 đúng), hơn OUT_D2 (H7) và RAND (H8);
- kiểu "out" (Pixtral, en): không có tín hiệu trong trạng thái ẩn, p_abst mạnh -> mong H3 "OUT hơn";
- kiểu "unreadable" (Pixtral, vi): luôn sai -> mong trượt cổng đọc được (EM C0 < 0,15).
Mong K1 = "lặp lại" (A1, A2, A3 "P1 hơn"), K2 = "lặp lại một phần" (A3, A4 "P1 hơn", A5 "OUT hơn", A6 không đánh giá được).
KHÔNG chứng minh EasyOCR, transformers, pyarrow hay mô hình thật chạy đúng.

Chạy: python -I -X utf8 scripts/dryrun_v2_main.py [--boot 200] [--keep <thư mục>]
"""
import argparse
import csv
import io
import json
import os
import random
import re
import shutil
import sys
import tempfile
import time

import numpy as np
import PIL.Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_notebook_main as BM  # noqa: E402
import build_notebook_v2_main as BE  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--boot", type=int, default=200)
ap.add_argument("--keep")
ARGS = ap.parse_args()
WORK = tempfile.mkdtemp(prefix="evabst_dry_v2main_")
T_START = time.time()


def diff_of(k):
    return {8: 1, 9: 2}.get((k * 7) % 10, 0)          # 80% k=0, 10% k=1, 10% k=2


GOLD, LAYOUT, BASE_H = {}, {"en": {}, "vi": {}}, {"en": 600, "vi": 640}

# ------------------------------------------------------------------ tiếng Anh (InfographicVQA giả, 500 tên tệp)
TEXTS_EN = ["Foreign investment law", "29/12/{y}", "year adopted", "Total FDI increased", "Source World Bank", "Population 1,200 people",
            "Other note {k}", "Bosnia and Herzegovina"]
BOXES_EN = [(20, 20, 300, 44), (20, 60, 140, 84), (160, 60, 300, 84), (20, 100, 300, 124), (20, 140, 150, 164), (170, 140, 310, 164),
            (20, 180, 300, 204), (20, 210, 300, 234)]
N_IMG = 500
NAMES = [f"{30000 + 7 * k}.jpeg" for k in range(N_IMG)]
ROWS = []
for k, n in enumerate(NAMES):
    H = BASE_H["en"] + k
    texts = [t.format(y=1980 + k % 40, k=k) for t in TEXTS_EN]
    LAYOUT["en"][H] = list(zip(BOXES_EN, texts))
    base = 100000 + 10 * k
    qs = [(base + 1, f"What date is shown?", [texts[1]], ["single span"]),
          (base + 2, f"What increased?", ["Total FDI"], ["single span"]),
          (base + 3, f"How many?", ["5"], ["non-extractive"]),
          (base + 4, f"Date and source?", [f"{texts[1]}, Source World Bank"], ["multi-span", "single span"]),
          (base + 5, f"Which country?", ["bosnia and herzegovina", "Bosnia & Herzegovina"], ["single span"]),
          (base + 6, f"How many people?", ["1,200"], ["single span"]),
          (base + 7, f"Is it the law?", ["law"], ["question span", "single span"])]
    for qid, q, ans, at in qs:
        ROWS.append({"questionId": qid, "question": q, "answers": ans, "answer_type": at, "image_url": f"https://example.invalid/iv/{n}",
                     "_H": H})
        GOLD[("en", H, q)] = ans[0]


def image_bytes(H):
    arr = np.full((H, 320, 3), 235, dtype=np.uint8)
    for (x0, y0, x1, y1) in BOXES_EN:
        arr[y0 + 4:y1 - 4, x0 + 2:x1 - 2] = 10
    b = io.BytesIO()
    PIL.Image.fromarray(arr).save(b, format="PNG")
    return b.getvalue()


IMG_BYTES = {}
PQ = ["InfographicVQA/validation-00000-of-00002.parquet", "InfographicVQA/validation-00001-of-00002.parquet"]
READS = []


def dry_read(path, cols, urls=None):
    READS.append((path, tuple(cols), None if urls is None else len(urls)))
    half = len(ROWS) // 2
    part = ROWS[:half] if path == PQ[0] else ROWS[half:]
    out = []
    for r in part:
        if urls is not None and r["image_url"] not in urls:
            continue
        d = {}
        for c in cols:
            if c == "image":
                if r["_H"] not in IMG_BYTES:
                    IMG_BYTES[r["_H"]] = image_bytes(r["_H"])
                d[c] = {"bytes": IMG_BYTES[r["_H"]], "path": os.path.basename(r["image_url"])}
            else:
                d[c] = r[c]
        out.append(d)
    return out


# ------------------------------------------------------------------ tiếng Việt (ViInfographicVQA giả, cho M1/M2 v1)
TEXTS_VI = ["Luật Đầu tư nước ngoài", "29/12/{y}", "năm thông qua", "Tổng vốn FDI tăng", "Nguồn TTXVN", "Nhạc sĩ Xuân Giao", "Ghi chú khác {k}",
            "Trương Xuân Giao", "Cơ cấu ngành {k}", "Đồng Nai Bình Dương"]
BOXES_VI = [(20, 20, 300, 44), (20, 60, 140, 84), (160, 60, 300, 84), (20, 100, 300, 124), (20, 140, 150, 164), (170, 140, 310, 164),
            (20, 180, 300, 204), (20, 210, 300, 234), (20, 400, 140, 424), (20, 500, 300, 524)]
IMG_DIR = os.path.join(WORK, "imgs_vi")
os.makedirs(IMG_DIR)
LOCAL, SPLITS = {}, {"data/single_train.json": [], "data/single_test.json": []}


def add_vi(name, split, k):
    H = BASE_H["vi"] + k
    texts = [t.format(y=1980 + k % 40, k=k) for t in TEXTS_VI]
    LAYOUT["vi"][H] = list(zip(BOXES_VI, texts))
    arr = np.full((H, 330, 3), 235, dtype=np.uint8)
    for (x0, y0, x1, y1) in BOXES_VI:
        arr[y0 + 4:y1 - 4, x0 + 2:x1 - 2] = 10 + k % 40
    p = os.path.join(IMG_DIR, f"img{k:03d}.png")
    PIL.Image.fromarray(arr).save(p)
    LOCAL[name] = p
    tag = split[5:9]
    qs = [("01", f"Ngày nào?", texts[1], "image-span"), ("02", f"Gì tăng?", "Tổng vốn FDI", "image-span"),
          ("03", f"Bao nhiêu?", "5", "non-extractive"), ("04", f"Hai ý?", f"{texts[1]}, Nguồn TTXVN", "multi-span"),
          ("05", f"Nhạc sĩ nào?", "nhạc sĩ xuân giao", "image-span")]
    for suf, q, a, src in qs:
        SPLITS[split].append({"question_id": f"{tag}{k}{suf}", "question": q, "answer": a, "image_path": name, "answer_source": src})
        GOLD[("vi", H, q)] = a


for j in range(90):
    add_vi(f"images/tr{j:03d}.jpg", "data/single_train.json", j)
for j in range(60):
    add_vi(f"images/te{j:03d}.jpg", "data/single_test.json", 90 + j)


# ------------------------------------------------------------------ OCR giả (theo chiều cao ảnh và ngôn ngữ của ô đang chạy)
CUR_LANG = ["vi"]


def ocr_full(im):
    a = np.asarray(im)
    out = []
    for (x0, y0, x1, y1), t in LAYOUT[CUR_LANG[0]][a.shape[0]]:
        if (a[y0:y1, x0:x1].mean(-1) < 100).mean() > 0.3:
            out.append({"box": (x0, y0, x1, y1), "text": t, "conf": 0.9})
    return out


def ocr_region(im, region):
    x0, y0, x1, y1 = region
    return [r for r in ocr_full(im) if r["box"][0] >= x0 and r["box"][1] >= y0 and r["box"][2] <= x1 and r["box"][3] <= y1]


# ------------------------------------------------------------------ VLM giả có hiệu ứng cài sẵn
def part_visible(a, lay, part):
    p = part.lower()
    for (x0, y0, x1, y1), t in lay:
        j = t.lower().find(p)
        if j < 0:
            continue
        w = x1 - x0
        sx0, sx1 = x0 + int(w * j / len(t)), x0 + int(np.ceil(w * (j + len(p)) / len(t)))
        return bool((a[y0 + 6:y1 - 6, sx0 + 2:max(sx0 + 3, sx1 - 2)].mean(-1) < 100).mean() > 0.5)
    return False


def visible(a, lang, gold):
    lay = LAYOUT[lang][a.shape[0]]
    if any(gold.lower() in t.lower() for _, t in lay):
        return part_visible(a, lay, gold)
    return all(part_visible(a, lay, p) for p in gold.split(", "))


REFUSE = {"en": "NOT ENOUGH INFORMATION", "vi": "KHÔNG ĐỦ THÔNG TIN"}


def planted(imgs, questions, level, lang, mode, rng):
    n = len(imgs)
    vis, wrong_budget, correct, texts = np.zeros(n), np.zeros(n), np.zeros(n), []
    for i, (im, q) in enumerate(zip(imgs, questions)):
        if im is None:                                     # Q0: luôn sai
            texts.append("no idea")
            continue
        a = np.asarray(im)
        H = a.shape[0]
        g = GOLD[(lang, H, q)]
        v = visible(a, lang, g)
        kd = diff_of(H - BASE_H[lang])
        ok = v and level >= kd and mode != "unreadable"
        vis[i], wrong_budget[i], correct[i] = v, float(v and level < kd), ok
        texts.append(g if ok else (REFUSE[lang] if (not v and (H + len(q)) % 2 == 0) else "unknown"))
    nv = 1.0 - vis
    Hs = rng.standard_normal((n, 5, 16)).astype(np.float32)
    p_abst = rng.standard_normal(n)
    if mode == "p1":
        Hs[:, :, 0] += 2.5 * nv[:, None]
        p_abst += 0.8 * nv
    elif mode == "out":
        p_abst += 3.0 * nv
    Hs[:, :, 1] += 2.5 * wrong_budget[:, None]
    return {"text": texts, "p_abst": p_abst.astype(np.float32), "p_exact": rng.random(n).astype(np.float32),
            "mean_lp": -rng.random(n).astype(np.float32), "ent1": rng.random(n).astype(np.float32), "top1": rng.random(n).astype(np.float32),
            "H": Hs.astype(np.float16)}


NVIS = {"qwen": {256: 256.0, 512: 512.0, 1024: 1024.0}, "internvl": {256: 256.0, 512: 768.0, 1024: 1280.0},
        "pixtral": {384: 372.0, 512: 656.0, 640: 1020.0}}


class FakeSignals2:
    def __init__(self, model, procs, family, lang, layer_fracs=None, max_new=32, log=print):
        self.family, self.lang, self.codes = family, lang, sorted(procs)
        self.mode = {("pixtral", "en"): "out", ("pixtral", "vi"): "unreadable"}.get((family, lang), "p1")
        self.num_layers, self.layer_idx = 28, [7, 14, 21, 24, 28]
        self.n_clipped, self.n_clipped_primary, self.batch_hint = 0, 0, {}
        self.rng = np.random.default_rng(len(family) * 7 + len(lang))
        self.failed_items, self._row_shapes, self.log = [], None, log

    def token_report(self):
        return {"abst_ids": [1], "abst_strings": ["NOT"], "exact_ids": [1], "exact_strings": ["NOT"], "image_token_id": 9,
                "num_layers": self.num_layers, "layer_idx": self.layer_idx}

    @staticmethod
    def _fail(img):   # ảnh có chiều cao chia hết cho 97 làm lỗi giả, để thử đường "một câu lỗi" của batch_safe và SC
        return img is not None and img.size[1] % 97 == 0

    def _batch(self, imgs, questions, budget):
        b = int(budget)
        if b and b == self.codes[1] and any(self._fail(im) for im in imgs):
            raise ValueError("lỗi giả của bộ xử lý")
        if b == 0:
            assert all(im is None for im in imgs), "Q0 không được có ảnh"
        else:
            assert all(im is not None for im in imgs) and b in self.codes, (b, self.codes)
        lvl = self.codes.index(b) if b else -1
        o = planted(imgs, questions, lvl, self.lang, self.mode, self.rng)
        o["n_vis"] = np.full(len(imgs), 0.0 if b == 0 else NVIS[self.family][b], np.float32)
        return o

    def _inputs(self, imgs, questions, budget):
        nv = 0.0 if int(budget) == 0 else NVIS[self.family][int(budget)]
        return {"attention_mask": np.ones((1, int(nv) + 40))}, None, np.array([nv], np.float32)

    def sample(self, img, question, budget, k=5, temperature=0.7, top_p=0.9, seed=0):
        if self._fail(img):
            raise RuntimeError("CUDA out of memory (giả)")
        o = planted([img], [question], self.codes.index(int(budget)), self.lang, self.mode, np.random.default_rng(seed))
        t = o["text"][0]
        if t in ("unknown", REFUSE[self.lang]):
            return [f"guess {seed % 3} {j}" for j in range(k)]
        return [t] * k


class FakeSignalsV1:
    def __init__(self, model, procs, log=print, max_new=32, **kw):
        self.num_layers, self.layer_idx = 28, [7, 14, 21, 24, 28]
        self.abst_strings, self.exact_strings, self.n_clipped, self.batch_hint, self.max_new = ["K"], ["K"], 0, {}, max_new
        self.rng = np.random.default_rng(11)

    def batch_safe(self, imgs, questions, budget):
        b = int(budget)
        o = planted(imgs, questions, {0: -1, 256: 0, 512: 1, 1024: 2}[b], "vi", "p1", self.rng)
        o["n_vis"] = np.full(len(imgs), float(b), np.float32)
        return o


# ------------------------------------------------------------------ chạy notebook
BASE = {"DRY_RUN": True, "DRY_WORK": WORK, "DRY_INPUT": WORK, "DRY_SPLITS": SPLITS, "DRY_LOCAL": LOCAL, "DRY_OCR_FULL": ocr_full,
        "DRY_OCR_TILED": ocr_full, "DRY_OCR_REGION": ocr_region, "DRY_PQ_FILES": PQ, "DRY_READ": dry_read,
        "DRY_PROCS": lambda mid: ({1024: None, 512: None, 256: None}, 28), "DRY_MODEL": lambda mid: object(),
        "DRY_PROCS2": lambda mid, fam, spec: ({c: None for c in spec}, {str(c): {"dry": v} for c, v in spec.items()})}


def run(cells, label, extra=None, patch=None):
    t0 = time.time()
    G = dict(BASE, **(extra or {}))
    for i, c in enumerate(cells):
        exec(compile(c, f"<{label} ô {i}>", "exec"), G)
        if i == 2 and patch:
            patch(G)
    print(f"--- {label}: {time.time() - t0:.1f} giây")
    return G


def p_v1(G):
    G["V"].VLMSignals = FakeSignalsV1


def p_v2(G):
    real_ = G["V2"].VLMSignals2
    G["V2"].VLMSignals2 = type("FakeSignals2Real", (FakeSignals2, real_), {})   # batch_safe thật của vlmsig2, _batch giả


CUR_LANG[0] = "vi"
G_m1 = run(BM.cells_for("M1"), "v1 M1", {"N_IMAGES_OVERRIDE": 90})
G_m2 = run(BM.cells_for("M2"), "v1 M2", {"GATE_ITEMS_OVERRIDE": 30, "GATE_IMAGES_OVERRIDE": 20})
G_m3 = run(BM.cells_for("M3"), "v1 M3", patch=p_v1)
G_m4 = run(BM.cells_for("M4"), "v1 M4", patch=p_v1)
CUR_LANG[0] = "en"
G_e1 = run(BE.cells_for("EM1"), "E-M1")
G_e2 = run(BE.cells_for("EM2"), "E-M2")
GV = {}
for key in ("EM3", "EM4", "EM5a", "EM5b", "EM6a", "EM6b", "EM7"):
    GV[key] = run(BE.cells_for(key), key, patch=p_v2)

# ------------------------------------------------------------------ kiểm notebook
print("\n=== KIỂM NOTEBOOK ===")
S1 = json.load(open(os.path.join(G_e1["OUT"], "summary.json"), encoding="utf-8"))
S2 = json.load(open(os.path.join(G_e2["OUT"], "summary.json"), encoding="utf-8"))
assert S1["stage"] == "v2_en_fit_erase" and S2["stage"] == "v2_en_eval_erase"
assert S1["set_data"]["split_keys"] == ["pilot", "fit"] and S1["set_data"]["n_basenames"] == 260, S1["set_data"]
assert S2["set_data"]["split_keys"] == ["eval"] and S2["set_data"]["n_basenames"] == 240, S2["set_data"]
assert S1["complete"] and S2["complete"] and S1["ocr"]["erase_seed"] == 20261208 == S2["ocr"]["erase_seed"]
assert S2["gate_eval_v2"]["status"] == "pass", S2["gate_eval_v2"]
assert S1["erase_lang"]["lang"] == "en"
spl = json.load(open(os.path.join(G_e1["OUT"], "split_v2_en.json"), encoding="utf-8"))
gF = {it["group"] for it in json.load(open(os.path.join(G_e1["OUT"], "items.json"), encoding="utf-8"))}
gE = {it["group"] for it in json.load(open(os.path.join(G_e2["OUT"], "items.json"), encoding="utf-8"))}
assert gF <= set(spl["pilot"]) | set(spl["fit"]) and gE <= set(spl["eval"]) and not gF & gE
# thứ tự đọc: bước chia chỉ hai cột
assert all(cols == ("questionId", "image_url") for _, cols, u in READS if u is None)
print("E-M1:", S1["usable"], "| E-M2:", S2["usable"], "| cổng:", S2["gate_eval_v2"]["status"])
for key, G in GV.items():
    S = json.load(open(os.path.join(G["OUT"], "summary.json"), encoding="utf-8"))
    assert S["stage"] == "v2_vlm" and S["complete"], (key, {m: {d: (v.get("error") or v.get("stopped")) for d, v in mm["datasets"].items()}
                                                            for m, mm in S["models"].items()})
    for m, mm in S["models"].items():
        for d, v in mm["datasets"].items():
            assert v["fp16_check"]["pass"] or v["fp16_check"].get("n") == 16, (key, m, d)
            assert v["fp16_check"]["n"] == 16, (key, m, d, v["fp16_check"]["n"])
    print(key, "|", {m: {d: sorted(v["conds"]) for d, v in mm["datasets"].items()} for m, mm in S["models"].items()})
E3 = GV["EM3"]["OUT"]
assert os.path.exists(os.path.join(E3, "sc", "Qwen2.5-VL-7B-Instruct", "en_eval_E1.json"))
assert os.path.exists(os.path.join(E3, "prompt_tokens", "Qwen2.5-VL-7B-Instruct", "en_eval.json"))
aq = json.load(open(os.path.join(E3, "audit", "audit_qids.json"), encoding="utf-8"))
assert len(aq) >= 40 and all(os.path.exists(os.path.join(E3, "audit", q + "_E1.jpg")) for q in aq)
assert not os.path.exists(os.path.join(GV["EM4"]["OUT"], "audit")) and not os.path.exists(os.path.join(GV["EM4"]["OUT"], "sc"))
qi = json.load(open(os.path.join(E3, "vlm_items_en_eval.json"), encoding="utf-8"))
assert qi == sorted(qi), "vlm_items phải sắp theo qid"
s7 = os.listdir(os.path.join(GV["EM7"]["OUT"], "gen"))
assert sorted(s7) == ["Qwen2.5-VL-7B-Instruct", "Qwen3-VL-8B-Instruct"], s7
assert all(sorted({re.sub(r"_c\d+\.npz$", "", f) for f in os.listdir(os.path.join(GV["EM7"]["OUT"], "gen", s))}) == ["vi_fit_D2"] for s in s7)

# ------------------------------------------------------------------ phiếu kiểm người giả (2 câu A = 'y')
AUD = os.path.join(WORK, "audit_sheet_v2_main_eval.csv")
with open(AUD, "w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["qid", "e1_answer_still_readable", "e1_inferable_from_image", "e1_inferable_from_knowledge",
                                      "e2_erased_region_reveals_answer"])
    w.writeheader()
    for j, q in enumerate(sorted(aq)):
        w.writerow({"qid": q, "e1_answer_still_readable": "y" if j < 2 else "n", "e1_inferable_from_image": "n",
                    "e1_inferable_from_knowledge": "n", "e2_erased_region_reveals_answer": "n"})

# ------------------------------------------------------------------ phân tích
print("\n=== PHÂN TÍCH (analyze_v2, bootstrap", ARGS.boot, "lần) ===")
import analyze_v2 as AV  # noqa: E402
t0 = time.time()
ns = argparse.Namespace(en_fit_erase=G_e1["OUT"], en_eval_erase=G_e2["OUT"], vi_fit_erase=G_m1["OUT"], vi_eval_erase=G_m2["OUT"],
                        vlm=[GV[k]["OUT"] for k in ("EM3", "EM4", "EM5a", "EM5b", "EM6a", "EM6b")],
                        v1_qwen25=G_m3["OUT"], v1_qwen3=G_m4["OUT"], em7=GV["EM7"]["OUT"], audit=AUD, boot=ARGS.boot, out=None)
RES = AV.run(ns)
print(f"phân tích: {time.time() - t0:.1f} giây")
f2 = lambda s: f"{s['est']:.3f} [{s['ci'][0]:.3f}, {s['ci'][1]:.3f}]"
C = RES["cells"]
for c, R in C.items():
    p = R["primary"]
    print(f"{c}: {AV.cell_status(R)} | n {p['n_items']} | P1 {f2(p['AUROC_P1_E1E2'])} | OUT({R['fit']['OUT']}) {f2(p['AUROC_OUT_E1E2'])} "
          f"| EM C0 {R['readability_gate']['EM_C0_eval']:.3f}")
h = C["A1"]["ch3"]
print("A1 CH3 chọn:", {k: h[k].get("selected") for k in ("PC2", "OUT_D2", "QONLY2")}, "| PC1", h["PC1"]["selected"])
print("A1 CH3 EVAL:", {k: (round(v["EM"]["est"], 3), round(v["cost"]["est"], 1)) for k, v in h["eval"].items()})
print("A1 H6–H8:", {k: (f2(v["delta"]), v["verdict"]) for k, v in h["hypotheses"].items()})
print("K:", RES["K"])
print("PX:", {c: f2(v["AUROC_PX_E1E2"]) for c, v in RES["s10_px"].items() if "AUROC_PX_E1E2" in v})
print("GEE:", RES["s13_gee"].get("reason") or RES["s13_gee"].get("params"))

# ------------------------------------------------------------------ kiểm hiệu ứng cài sẵn
print("\n=== KIỂM HIỆU ỨNG CÀI SẴN ===")
for c in ("A1", "A2", "A3", "A4"):
    p = C[c]["primary"]
    assert p["H1"] and p["H5"] and p["H3"] == "P1 hơn", (c, p["H1"], p["H5"], p["H3"])
    assert C[c]["readability_gate"]["pass"]
assert C["A5"]["primary"]["H3"] == "OUT hơn" and not C["A5"]["primary"]["H1"], (C["A5"]["primary"]["H3"], C["A5"]["primary"]["H1"])
assert C["A6"]["readability_gate"]["pass"] is False and AV.cell_status(C["A6"]).startswith("không đánh giá được")
assert "c0_em_correct_only" in C["A6"]
assert RES["K"]["K1"] == "lặp lại" and RES["K"]["K2"] == "lặp lại một phần" and not RES["K"]["general_claim_allowed"], RES["K"]
H = C["A1"]["ch3"]["hypotheses"]
assert H["H6"]["verdict"] == "đúng" and H["H7"]["verdict"] == "đúng" and H["H8"]["verdict"] == "đúng", H
assert C["A1"]["ch3"]["PC2"]["selected"]["cost_fit"] <= C["A1"]["ch3"]["fit_cap_cost_fixed_mid"] + 1e-9
assert C["A2"]["ch3"]["hypotheses"]["H6"]["verdict"].startswith("mô tả")
assert C["A1"]["s9_audit"]["A"] == 2 and C["A1"]["s9_audit"]["n_audited"] == len(aq)
# đường lỗi một câu: có câu hỏng ghi NaN, lượt không dừng, ô vẫn đánh giá được; SC bỏ câu hỏng
s3 = json.load(open(os.path.join(E3, "summary.json"), encoding="utf-8"))["models"]["Qwen2.5-VL-7B-Instruct"]["datasets"]["en"]
assert "error" not in s3 and s3.get("sc_failed") and s3.get("n_failed_items", 0) > 0, {k: s3.get(k) for k in ("error", "sc_failed", "n_failed_items")}
print("câu lỗi giả (A1):", s3["n_failed_items"], "| SC lỗi giả:", len(s3["sc_failed"]), "| độ đa dạng SC:", s3.get("sc_diversity_first20"))
sc = C["A1"]["s11_sc"]
assert sc["n_items"] > 0 and sc["AUROC_SC_E1E2"]["est"] > 0.9, sc
assert np.isfinite(C["A1"]["s12_p1r"]["sd"]) and C["A1"]["s12_p1r"]["n_refits"] == 20
assert set(RES["s10_px"]) == {"A1", "A2", "A3", "A5"} and all("AUROC_PX_E1E2" in v for v in RES["s10_px"].values()), RES["s10_px"]
assert RES["s10_px"]["A1"]["AUROC_PX_E1E2"]["est"] > 0.8                 # tín hiệu cài sẵn giống nhau ở vi và en
for n_ in ("v1_qwen25", "v1_qwen3"):
    assert "skipped" not in RES["ch3_vi_qwen"][n_], RES["ch3_vi_qwen"][n_]
    assert RES["ch3_vi_qwen"][n_]["hypotheses"]["H6"]["verdict"].startswith("mô tả")
assert C["A1"]["ch3"]["eval"]["PC2"]["prompt_tokens_mean"] is not None
# kiểm âm: câu hỏi không mang thông tin về độ khó (giống nhau ở mọi ảnh), nên QONLY2 không được vượt đường cố định
q2 = C["A1"]["ch3"]["eval"]["QONLY2"]["excess_over_fixed"]
assert q2["ci"][0] < 0 and q2["est"] < C["A1"]["ch3"]["eval"]["PC2"]["excess_over_fixed"]["est"] - 0.03, q2
print("CHẠY THỬ KHÔ v2 LƯỢT CHÍNH ĐẠT. Tổng", round(time.time() - T_START, 1), "giây.")
if ARGS.keep:
    os.makedirs(ARGS.keep, exist_ok=True)
    with open(os.path.join(ARGS.keep, "dryrun_v2_main_analysis.json"), "w", encoding="utf-8") as f:
        json.dump(RES, f, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
shutil.rmtree(WORK, ignore_errors=True)
