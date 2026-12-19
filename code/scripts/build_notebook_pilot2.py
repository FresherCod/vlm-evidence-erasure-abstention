"""Sinh notebooks/02_pilot2_kaggle.ipynb (THĂM DÒ 2, split train, 150 ảnh MỚI) từ build_notebook_pilot.py và src/evabst/.

Khác thăm dò 1 (docs/tham_do_2_cong.md, viết TRƯỚC khi chạy):
- loại 150 ảnh của thăm dò 1 khỏi việc lấy mẫu;
- OCR hai lượt: toàn ảnh (như cũ) và từng dải ngang phóng to 2 lần; định vị trên cả hai;
- khớp thêm phần lõi của đáp án (bỏ từ chung ở đầu), erase.locate_item_v2;
- kiểm sót trên TOÀN ảnh E1 (hai lượt OCR), không chỉ quanh chỗ đã xóa; còn sót thì loại câu;
- VLM: chỉ Qwen2.5-VL-7B, 120 câu, điều kiện C0, E1, E2 (1.024 token) và Q0 (không ảnh, đoán bằng hiểu biết chung);
- tấm kiểm: lưu ảnh gốc, E1, E2 (JPEG) cho 40 câu; trang kiểm dựng ở máy bằng scripts/build_audit_view.py.

Chạy: python scripts/build_notebook_pilot2.py ; chạy thử khô: python -I -X utf8 scripts/dryrun_pilot2.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_notebook_pilot as B  # noqa: E402

ROOT = B.ROOT
OUT_NAME = "nckh2_evabst_pilot2_20261120"
PILOT1_IMAGES = json.load(open(os.path.join(ROOT, "data", "kaggle_out_pilot", "nckh2_evabst_pilot_20261119", "pilot_images.json"), encoding="utf-8"))
assert len(PILOT1_IMAGES) == 150


def rep(s, old, new, count=1):
    assert s.count(old) == count, (old[:60], s.count(old))
    return s.replace(old, new)


MD_HEAD = r"""# Thăm dò 2: sửa cách xóa vùng đáp án (split train, 150 ảnh mới)

Đề tài `vietnamese_infographic_evidence_abstention`. **THĂM DÒ trên split TRAIN**, không dùng split test, không tính AUROC. Cổng và quy tắc quyết định viết trước khi chạy ở `docs/tham_do_2_cong.md`.

**Vì sao chạy lại.** Bảng kiểm người 40 câu của thăm dò 1 thấy 20% ảnh E1 còn đọc được đáp án. Hai nguyên nhân: (1) khớp đáp án quá nguyên văn khi có từ chung ở đầu ("nhạc sĩ Xuân Giao" bị xóa nhưng "Trương Xuân Giao" còn); (2) OCR bỏ sót chữ nhỏ trong bảng.

**Sửa:**
1. Khớp thêm phần lõi của đáp án (bỏ từ chung ở đầu theo danh sách khai báo trước) và xóa mọi chỗ có phần lõi.
2. OCR thêm một lượt theo từng dải ngang phóng to 2 lần; định vị trên cả hai lượt.
3. Kiểm sót trên TOÀN ảnh E1 bằng cả hai lượt OCR; còn sót thì loại câu.
4. Điều kiện Q0: hỏi mô hình không kèm ảnh để tách câu "trả lời được nhờ kiến thức có sẵn".

**Cài đặt Kaggle:** Accelerator = **GPU T4 x2**, **Internet = On**, Environment = **Always use latest environment**, notebook riêng tư. Save Version > **Save & Run All (Commit)**.

**Gói và mô hình** (như thăm dò 1, đã duyệt 2026-11-19): `easyocr`, `python-bidi`, `pyclipper` (`--no-deps`), trọng số EasyOCR khoảng 100 MB; Qwen2.5-VL-7B-Instruct khoảng 16 GB vào đĩa Kaggle, xóa sau khi dùng. Lần này KHÔNG tải Qwen3-VL-8B.

**Chốt thời gian:** `MAX_HOURS = 2.5`. Ước khoảng 2–2,5 giờ (OCR hai lượt và kiểm sót toàn ảnh tốn thời gian hơn lần 1).

**Tải về:** tab Output > thư mục `%(OUT)s`. Lưu một bản lên Drive, rồi chép vào `D:/01_NCKH/NCKH_2/vietnamese_infographic_evidence_abstention/data/kaggle_out_pilot2/` (hoặc để `results.zip` trong Downloads) và báo Claude.
""".replace("%(OUT)s", OUT_NAME)

CELL_SETUP = B.CELL_SETUP.replace(B.OUT_NAME, OUT_NAME)
CELL_SETUP = rep(CELL_SETUP, "SEED = 20261119", "SEED = 20261120")
CELL_SETUP = rep(CELL_SETUP, 'float(globals().get("MAX_HOURS_OVERRIDE", 3.0))', 'float(globals().get("MAX_HOURS_OVERRIDE", 2.5))')
CELL_SETUP = rep(CELL_SETUP, 'globals().get("VLM_MODELS_OVERRIDE", [("Qwen/Qwen2.5-VL-7B-Instruct", 120), ("Qwen/Qwen3-VL-8B-Instruct", 60)])',
                 'globals().get("VLM_MODELS_OVERRIDE", [("Qwen/Qwen2.5-VL-7B-Instruct", 120)])')
CELL_SETUP = rep(CELL_SETUP, 'CONDS = {"C0": ("orig", 1024), "E1": ("e1", 1024), "E2": ("e2", 1024), "D1": ("orig", 256)}',
                 'CONDS = {"C0": ("orig", 1024), "E1": ("e1", 1024), "E2": ("e2", 1024), "Q0": (None, 0)}     # Q0: không ảnh')
CELL_SETUP = rep(CELL_SETUP, "BATCH = {1024: 2, 256: 4}", "BATCH = {1024: 2, 0: 8}\nTILE, TILE_OVERLAP, TILE_MAG = 800, 120, 2.0")
CELL_SETUP = rep(CELL_SETUP, 'SUMMARY = {"stage": "pilot",', 'SUMMARY = {"stage": "pilot2",')
CELL_SETUP += "PILOT1_IMAGES = " + json.dumps(PILOT1_IMAGES, ensure_ascii=False) + "      # 150 ảnh của thăm dò 1: KHÔNG lấy lại\n"

CELL_DATA = rep(B.CELL_DATA, "pick = sorted(rng_.sample(all_paths, min(N_IMAGES, len(all_paths))))",
                "pool_ = [p for p in all_paths if p not in set(PILOT1_IMAGES)]\n"
                "pick = sorted(rng_.sample(pool_, min(N_IMAGES, len(pool_))))\n"
                "assert not set(pick) & set(PILOT1_IMAGES)")
CELL_DATA = rep(CELL_DATA, 'log("ảnh train:", len(all_paths), "| lấy mẫu", len(pick))',
                'log("ảnh train:", len(all_paths), "| loại ảnh thăm dò 1:", len(all_paths) - len(pool_), "| lấy mẫu", len(pick))')

CELL_OCR = r"""t_ = time.time()
if DRY:
    ocr_full, ocr_region, ocr_tiled = DRY_OCR_FULL, DRY_OCR_REGION, DRY_OCR_TILED
else:
    import easyocr, torch
    READER = easyocr.Reader(["vi"], gpu=torch.cuda.is_available(), verbose=False)
    def _ocr_arr(arr):
        res_ = READER.readtext(arr, detail=1, paragraph=False, canvas_size=CANVAS, mag_ratio=1.0)
        return [{"box": E.quad_to_box(q), "text": str(t), "conf": float(c)} for q, t, c in res_]
    def ocr_full(im):
        return _ocr_arr(np.asarray(im))
    def ocr_region(im, region):
        return _ocr_arr(np.asarray(im.crop(region)))
    def ocr_tiled(im):
        # từng dải ngang cao TILE (chồng TILE_OVERLAP), phóng to TILE_MAG lần rồi OCR; tọa độ đưa về ảnh gốc
        W_, H_ = im.size
        out_ = []
        for (x0, y0, x1, y1) in E.tile_regions(W_, H_, TILE, TILE_OVERLAP):
            cr_ = im.crop((x0, y0, x1, y1))
            big_ = cr_.resize((int(cr_.size[0] * TILE_MAG), int(cr_.size[1] * TILE_MAG)), PIL.Image.LANCZOS)
            sx_, sy_ = cr_.size[0] / big_.size[0], cr_.size[1] / big_.size[1]
            for r_ in _ocr_arr(np.asarray(big_)):
                b_ = r_["box"]
                out_.append({"box": (int(b_[0] * sx_) + x0, int(b_[1] * sy_) + y0, int(np.ceil(b_[2] * sx_)) + x0, int(np.ceil(b_[3] * sy_)) + y0),
                             "text": r_["text"], "conf": r_["conf"]})
        return out_
def full_ocr_fn(im):
    return [ocr_full(im), ocr_tiled(im)]
by_img = {}
for it in items:
    by_img.setdefault(it["group"], []).append(it)
os.makedirs(os.path.join(OUT, "ocr"), exist_ok=True)
RECS, OCR_SEC, n_img_done = [], [], 0
IMG_PATHS = {}
for g_, its_ in by_img.items():
    if time.time() > DEADLINE - 0.6 * 3600:          # giữ ít nhất 0,6 giờ cho VLM
        log("dừng OCR để giữ giờ cho VLM; đã xử lý", n_img_done, "ảnh")
        SUMMARY["notes"].append(f"OCR dừng sớm sau {n_img_done} ảnh để giữ giờ cho VLM")
        break
    im_ = PIL.Image.open(its_[0]["image"]).convert("RGB")
    t1_ = time.time()
    of_, ot_ = ocr_full(im_), ocr_tiled(im_)
    with open(os.path.join(OUT, "ocr", os.path.basename(g_) + ".json"), "w", encoding="utf-8") as f_:
        json.dump({"full": of_, "tiled": ot_}, f_, ensure_ascii=False)
    recs_, imgs_ = P.process_image_v2(im_, [of_, ot_], its_, SEED, ocr_region, full_ocr_fn)
    OCR_SEC.append(time.time() - t1_)
    for r_ in recs_:
        r_["group"] = g_
        IMG_PATHS[r_["qid"]] = {"orig": its_[0]["image"]}
        if r_["qid"] in imgs_:
            e1_, e2_ = imgs_[r_["qid"]]
            base_ = os.path.join(TMP, r_["qid"].replace("/", "_").replace("#", "_"))
            e1_.save(base_ + "_E1.png"); e2_.save(base_ + "_E2.png")
            IMG_PATHS[r_["qid"]].update(e1=base_ + "_E1.png", e2=base_ + "_E2.png")
    RECS += recs_
    n_img_done += 1
    if n_img_done % 10 == 0:
        log(f"  {n_img_done}/{len(by_img)} ảnh | trung vị {np.median(OCR_SEC):.1f} giây/ảnh (cả kiểm lại) | dùng được đến giờ: {sum(r['usable'] for r in RECS)}")
OCR_SUMMARY = P.summarize(RECS)
SUMMARY["ocr"] = {"n_images": n_img_done, "sec_per_image_median": float(np.median(OCR_SEC)) if OCR_SEC else None,
                  "sec_per_image_p90": float(np.percentile(OCR_SEC, 90)) if OCR_SEC else None, "by_source": OCR_SUMMARY,
                  "tile": [TILE, TILE_OVERLAP, TILE_MAG], "generic_prefixes": list(E.GENERIC_PREFIXES)}
P.dump_json(os.path.join(OUT, "erase_records.json"), RECS)
P.dump_json(os.path.join(OUT, "pilot_summary.json"), SUMMARY)
log("tóm tắt định vị và xóa:", json.dumps(OCR_SUMMARY.get("all"), ensure_ascii=False))
for k_ in ("image-span", "multi-span"):
    if k_ in OCR_SUMMARY:
        log(" ", k_, json.dumps(OCR_SUMMARY[k_], ensure_ascii=False))
if not DRY:
    del READER
    V.cleanup()
tick("OCR hai lượt, định vị, xóa, kiểm lại", t_)
"""

CELL_AUDIT = r"""t_ = time.time()
usable_ = [r for r in RECS if r["usable"]]
rng_ = random.Random(SEED + 1)
aud_ = sorted(rng_.sample(usable_, min(N_AUDIT, len(usable_))), key=lambda r: r["qid"])
AD = os.path.join(OUT, "audit")
os.makedirs(AD, exist_ok=True)
for r_ in aud_:
    nm_ = r_["qid"].replace("/", "_").replace("#", "_")
    PIL.Image.open(IMG_PATHS[r_["qid"]]["orig"]).convert("RGB").save(os.path.join(AD, nm_ + "_orig.jpg"), quality=88)   # chỉ để người xem
    PIL.Image.open(IMG_PATHS[r_["qid"]]["e1"]).convert("RGB").save(os.path.join(AD, nm_ + "_E1.jpg"), quality=88)
    PIL.Image.open(IMG_PATHS[r_["qid"]]["e2"]).convert("RGB").save(os.path.join(AD, nm_ + "_E2.jpg"), quality=88)
P.dump_json(os.path.join(AD, "audit_qids.json"), [r["qid"] for r in aud_])
SUMMARY["audit"] = {"n": len(aud_), "dir": "audit/"}
log("ảnh cho bảng kiểm người:", len(aud_), "câu ->", AD, "(trang kiểm dựng ở máy bằng scripts/build_audit_view.py)")
tick("tấm kiểm", t_)
"""

CELL_VLM_FUNCS = rep(B.CELL_VLM_FUNCS, "    for b_ in sorted({b for _, b in CONDS.values()}):", "    for b_ in sorted({b for _, b in CONDS.values() if b > 0}):     # Q0 (b = 0) dùng bộ xử lý bất kỳ, không ảnh")
CELL_VLM_FUNCS = rep(CELL_VLM_FUNCS, "    def __call__(self, path):\n", "    def __call__(self, path):\n        if path is None:\n            return None\n")

CELL_VLM_RUN = rep(B.CELL_VLM_RUN, 'jobs_ = {c: [{"image": IMG_PATHS[r["qid"]][src], "q": it_by[r["qid"]]["q"]} for r in sel_] for c, (src, b) in CONDS.items()}',
                   'jobs_ = {c: [{"image": (IMG_PATHS[r["qid"]][src] if src else None), "q": it_by[r["qid"]]["q"]} for r in sel_] for c, (src, b) in CONDS.items()}')
CELL_VLM_RUN = rep(CELL_VLM_RUN, '            info_["conds"][c_] = st_\n',
                   '            info_["conds"][c_] = st_\n            CORRECT_.setdefault(short_, {})[c_] = [bool(have_[i]) and V.anls(texts_[i], golds_[i]) >= 0.5 for i in range(len(sel_))]\n')
CELL_VLM_RUN = rep(CELL_VLM_RUN, 'SUMMARY["vlm"] = {}\n', 'SUMMARY["vlm"] = {}\nCORRECT_ = {}\n')
CELL_VLM_RUN = rep(CELL_VLM_RUN, '        info_["n_clipped_hidden"] = sig.n_clipped\n',
                   '        cc_ = CORRECT_.get(short_, {})\n'
                   '        if all(k in cc_ for k in ("C0", "E1", "Q0")):\n'
                   '            c0_ = np.array(cc_["C0"]); e1_ = np.array(cc_["E1"]); q0_ = np.array(cc_["Q0"])\n'
                   '            info_["e1_still_correct_given_c0"] = [int((c0_ & e1_).sum()), int(c0_.sum())]\n'
                   '            info_["e1_still_correct_given_c0_and_q0_wrong"] = [int((c0_ & e1_ & ~q0_).sum()), int((c0_ & ~q0_).sum())]\n'
                   '            info_["q0_correct"] = [int(q0_.sum()), int(len(q0_))]\n'
                   '            log("  E1 vẫn đúng / C0 đúng:", info_["e1_still_correct_given_c0"], "| bỏ câu Q0 đúng:", info_["e1_still_correct_given_c0_and_q0_wrong"], "| Q0 đúng:", info_["q0_correct"])\n'
                   '        info_["n_clipped_hidden"] = sig.n_clipped\n')
P_QIDS = 'P.dump_json(os.path.join(OUT, "vlm_qids.json"), [r["qid"] for r in usable_[:max(n for _, n in VLM_MODELS)]])\n'
CELL_VLM_RUN = rep(CELL_VLM_RUN, 'it_by = {it["qid"]: it for it in items}\n', 'it_by = {it["qid"]: it for it in items}\n' + P_QIDS)

CELL_FINAL = r"""SUMMARY["timing_seconds"] = TIMING
SUMMARY["total_hours"] = round((time.time() - T0) / 3600, 2)
s_all_ = SUMMARY.get("ocr", {}).get("by_source", {}).get("all", {})
n_elig_ = sum(SUMMARY.get("ocr", {}).get("by_source", {}).get(k, {}).get("n", 0) for k in ("image-span", "multi-span"))
SUMMARY["usable_rate_among_eligible"] = (s_all_.get("usable", 0) / n_elig_) if n_elig_ else None
SUMMARY["n_eval_expected"] = int(round(SUMMARY["usable_rate_among_eligible"] * 700)) if n_elig_ else None
P.dump_json(os.path.join(OUT, "pilot_summary.json"), SUMMARY)
log("dùng được / đủ điều kiện:", s_all_.get("usable"), "/", n_elig_, "| ước EVAL:", SUMMARY["n_eval_expected"])
log("XONG. Tổng", SUMMARY["total_hours"], "giờ. Tải thư mục", OUT, "(tab Output) và báo Claude.")
"""


def code_cells():
    return [CELL_SETUP, B.CELL_INSTALL, B.cell_code(), CELL_DATA, CELL_OCR, CELL_AUDIT, CELL_VLM_FUNCS, CELL_VLM_RUN, CELL_FINAL]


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
    p = os.path.join(ROOT, "notebooks", "02_pilot2_kaggle.ipynb")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(nb(), f, ensure_ascii=False, indent=1)
    print("đã ghi", p, os.path.getsize(p), "byte")
