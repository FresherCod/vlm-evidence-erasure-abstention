"""Sinh bốn notebook Kaggle của LƯỢT CHÍNH theo docs/protocol_v1.md:

- M1 `notebooks/M1_fit_erase.ipynb`:  OCR + xóa bản 3 + kiểm lại trên 450 ảnh FIT (split train, loại 450 ảnh thăm dò), hạt giống 20261201.
- M2 `notebooks/M2_eval_erase.ipynb`: như M1 trên TOÀN BỘ ảnh split test đơn ảnh, hạt giống 20261203. CHỈ CHẠY SAU KHI KHÓA PROTOCOL.
- M3 `notebooks/M3_vlm_qwen25vl7b.ipynb`: Qwen2.5-VL-7B trên FIT (C0, E1, E2, D1, Q0) và EVAL (C0, E1, E2, D1, D2, Q0); ảnh cho kiểm người EVAL.
- M4 `notebooks/M4_vlm_qwen3vl8b.ipynb`: Qwen3-VL-8B, như M3 (không có ảnh kiểm người).

M3/M4 đọc đầu ra của M1 và M2 (gắn vào notebook bằng Add Input > Notebook Output), dựng lại ảnh E1/E2 từ ảnh gốc và tọa độ hộp,
và kiểm từng ảnh dựng lại trùng mã băm điểm ảnh đã lưu ở M1/M2.

Chạy: python -I -X utf8 scripts/build_notebook_main.py ; chạy thử khô: python -I -X utf8 scripts/dryrun_main.py
Notebook là bản SINH RA: sửa ở đây rồi sinh lại.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_notebook_pilot as B  # noqa: E402
import build_notebook_pilot2 as B2  # noqa: E402

ROOT = B.ROOT
PILOT_IMAGES = []
for d, n in (("kaggle_out_pilot/nckh2_evabst_pilot_20261119", 150), ("kaggle_out_pilot2/nckh2_evabst_pilot2_20261120", 150),
             ("kaggle_out_pilot3/nckh2_evabst_pilot3_20261120", 150)):
    lst = json.load(open(os.path.join(ROOT, "data", d, "pilot_images.json"), encoding="utf-8"))
    assert len(lst) == n
    PILOT_IMAGES += lst
assert len(set(PILOT_IMAGES)) == 450

FIT_OUT = "nckh2_evabst_main_fit_erase"
EVAL_OUT = "nckh2_evabst_main_eval_erase"
MODELS = {"M3": ("Qwen/Qwen2.5-VL-7B-Instruct", "nckh2_evabst_main_vlm_qwen25vl7b", True),
          "M4": ("Qwen/Qwen3-VL-8B-Instruct", "nckh2_evabst_main_vlm_qwen3vl8b", False)}


def sub(s, **kw):
    for k, v in kw.items():
        key = "@@" + k + "@@"
        assert key in s, key
        s = s.replace(key, str(v))
    assert "@@" not in s, s[s.find("@@") - 40:s.find("@@") + 40]
    return s


# ------------------------------------------------------------------ chung
CELL_SETUP = r"""import os, sys, json, time, shutil, subprocess, platform, random, glob, hashlib
import numpy as np
T0 = time.time()
DRY = bool(globals().get("DRY_RUN", False))
STAGE = "@@STAGE@@"
MAX_HOURS = float(globals().get("MAX_HOURS_OVERRIDE", @@HOURS@@))
DEADLINE = T0 + MAX_HOURS * 3600
WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath(globals().get("DRY_WORK", "dry_work"))
INPUT = "/kaggle/input" if os.path.isdir("/kaggle/input") else os.path.abspath(globals().get("DRY_INPUT", WORK))
OUT = os.path.join(WORK, "@@OUT@@")
TMP = "/tmp/evabst_main" if os.path.isdir("/kaggle/working") else os.path.join(WORK, "tmp_main_" + STAGE)
for d_ in (OUT, TMP):
    os.makedirs(d_, exist_ok=True)
_LOGF = open(os.path.join(OUT, "run_stdout.txt"), "a", encoding="utf-8")
def log(*a):
    s_ = " ".join(str(x) for x in a)
    print(s_, flush=True)
    _LOGF.write(s_ + "\n"); _LOGF.flush()
def hours_left():
    return (DEADLINE - time.time()) / 3600.0
TIMING = {}
def tick(name, t_):
    TIMING[name] = round(time.time() - t_, 1)
    log(f"[thời gian] {name}: {TIMING[name] / 60:.1f} phút | còn {hours_left():.2f} giờ")
SUMMARY = {"stage": STAGE, "protocol": "docs/protocol_v1.md", "dry_run": DRY, "max_hours": MAX_HOURS, "notes": []}
REPO = "duytranus/ViInfographicVQA"       # giấy phép dữ liệu CHƯA rõ: không phát hành lại ảnh
log("bắt đầu", time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), "| STAGE =", STAGE, "| DRY_RUN =", DRY, "| OUT =", OUT)
"""

CELL_HF = r"""# đọc tệp split và tải ảnh từ Hugging Face (dùng chung cho M1–M4)
if not DRY:
    from huggingface_hub import hf_hub_download, list_repo_files
    HF_FILES = list_repo_files(REPO, repo_type="dataset")
    _BY_NAME = {}
    for f_ in HF_FILES:
        _BY_NAME.setdefault(os.path.basename(f_), []).append(f_)
def read_split(name):
    if DRY:
        return DRY_SPLITS[name]
    assert name in HF_FILES, f"không thấy {name} trong kho dữ liệu"
    txt_ = open(hf_hub_download(REPO, name, repo_type="dataset"), encoding="utf-8").read()
    try:
        rows_ = json.loads(txt_)
    except Exception:
        rows_ = [json.loads(l_) for l_ in txt_.splitlines() if l_.strip()]
    if isinstance(rows_, dict):
        rows_ = next(v for v in rows_.values() if isinstance(v, list))
    return rows_
def fetch_images(paths):
    if DRY:
        return {p: DRY_LOCAL[p] for p in paths if p in DRY_LOCAL}
    from concurrent.futures import ThreadPoolExecutor
    def resolve(p):
        for c_ in (p, p.lstrip("./"), p.lstrip("/")):
            if c_ in HF_FILES:
                return c_
        h_ = _BY_NAME.get(os.path.basename(p), [])
        return h_[0] if len(h_) == 1 else None
    def fetch(p):
        rp_ = resolve(p)
        if rp_ is None:
            return p, None
        for k_ in range(5):
            try:
                return p, hf_hub_download(REPO, rp_, repo_type="dataset")
            except Exception:
                time.sleep(2 * (k_ + 1))
        return p, None
    with ThreadPoolExecutor(max_workers=4) as ex_:
        return {p: lp for p, lp in ex_.map(fetch, sorted(paths)) if lp}
def px_sha(im):
    # mã băm điểm ảnh RGB (không phụ thuộc cách nén tệp): để M3/M4 kiểm ảnh dựng lại trùng ảnh M1/M2
    a_ = np.ascontiguousarray(np.asarray(im.convert("RGB")))
    return hashlib.sha256(str(a_.shape).encode() + a_.tobytes()).hexdigest()
"""

CELL_INSTALL = B.CELL_INSTALL.replace('"easyocr", "python-bidi"', '"easyocr==1.7.2", "python-bidi"')
assert CELL_INSTALL.count('"easyocr==1.7.2"') == 1
CELL_INSTALL = CELL_INSTALL.replace('log("môi trường:", ENV)',
                                    'import PIL\nENV["pillow"] = PIL.__version__\n'
                                    'if not DRY:\n    assert ENV["easyocr"] == "1.7.2", "EasyOCR phải là 1.7.2 (protocol v1 mục 3)"\n'
                                    'log("môi trường:", ENV)')
assert 'ENV["pillow"]' in CELL_INSTALL


# ------------------------------------------------------------------ M1/M2: OCR + xóa
CELL_DATA_ERASE = r"""t_ = time.time()
import PIL.Image
from collections import Counter
SPLIT_FILE = "@@SPLIT@@"
SEED = @@SEED@@
N_IMAGES = @@NIMG@@                       # None = mọi ảnh của split
EXCLUDE = set(@@EXCLUDE@@)                 # ảnh thăm dò (chỉ với FIT)
rows = read_split(SPLIT_FILE)
log("đọc", len(rows), "hàng từ", SPLIT_FILE, "| khóa:", list(rows[0]))
q_key = next(k for k in ("question", "query", "q") if k in rows[0])
a_key = next(k for k in ("answer", "answers", "gt_answer", "ground_truth") if k in rows[0])
p_key = next(k for k in ("image_path", "image_paths", "images_paths", "image", "images") if k in rows[0])
def path_of(ex):
    v_ = ex[p_key]
    return v_[0] if isinstance(v_, (list, tuple)) else v_
def golds_of(a):
    if isinstance(a, dict) and "text" in a:
        a = a["text"]
    return [str(x) for x in a] if isinstance(a, (list, tuple)) else [str(a)]
all_paths = sorted({path_of(ex) for ex in rows})
pool_ = [p for p in all_paths if p not in EXCLUDE]
if N_IMAGES is None:
    pick = list(pool_)
else:
    pick = sorted(random.Random(SEED).sample(pool_, N_IMAGES))      # protocol v1 mục 2
assert not set(pick) & EXCLUDE
if EXCLUDE and not DRY:
    assert len(all_paths) - len(pool_) == 450, f"chỉ loại được {len(all_paths) - len(pool_)}/450 ảnh thăm dò: kiểm định dạng đường dẫn"
local = fetch_images(pick)
pickset = set(pick)
items, seen = [], set()
for i, ex in enumerate(rows):
    p = path_of(ex)
    if p not in pickset or p not in local:
        continue
    qid = str(ex.get("question_id", i))
    if qid in seen:
        qid = f"{qid}#{i}"
    seen.add(qid)
    items.append({"qid": qid, "group": p, "image": local[p], "q": str(ex[q_key]), "golds": golds_of(ex[a_key]),
                  "answer_source": str(ex.get("answer_source", "")), "image_type": str(ex.get("image_type", ""))})
items.sort(key=lambda it: (it["group"], it["qid"]))
src_count = dict(Counter(it["answer_source"] for it in items))
log(f"ảnh: {len(all_paths)} | loại thăm dò: {len(all_paths) - len(pool_)} | chọn {len(pick)} | tải được {len(local)} | câu: {len(items)} | {src_count}")
SUMMARY["data"] = {"repo": REPO, "file": SPLIT_FILE, "seed": SEED, "n_rows": len(rows), "n_images_split": len(all_paths),
                   "n_excluded": len(all_paths) - len(pool_), "n_images_picked": len(pick), "n_images_loaded": len(local),
                   "n_items": len(items), "answer_source": src_count}
SUMMARY["missing_images"] = sorted(set(pick) - set(local))
P.dump_json(os.path.join(OUT, "images.json"), pick)
P.dump_json(os.path.join(OUT, "items.json"), [{k: v for k, v in it.items() if k != "image"} for it in items])
tick("dữ liệu", t_)
"""

CELL_OCR_ERASE = r"""t_ = time.time()
TILE, TILE_OVERLAP, TILE_MAG, CANVAS = 800, 120, 2.0, 3200
if DRY:
    ocr_full, ocr_tiled, ocr_region_abs = DRY_OCR_FULL, DRY_OCR_TILED, DRY_OCR_REGION
else:
    import easyocr, torch
    READER = easyocr.Reader(["vi"], gpu=torch.cuda.is_available(), verbose=False)
    def _ocr_arr(arr):
        res_ = READER.readtext(arr, detail=1, paragraph=False, canvas_size=CANVAS, mag_ratio=1.0)
        return [{"box": E.quad_to_box(q), "text": str(t), "conf": float(c)} for q, t, c in res_]
    def ocr_full(im):
        return _ocr_arr(np.asarray(im))
    def ocr_region_abs(im, region):
        return [dict(r_, box=(r_["box"][0] + region[0], r_["box"][1] + region[1], r_["box"][2] + region[0], r_["box"][3] + region[1]))
                for r_ in _ocr_arr(np.asarray(im.crop(region)))]
    def ocr_tiled(im):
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
RECS, OCR_SEC, n_img_done, COMPLETE = [], [], 0, True
for g_, its_ in by_img.items():
    if time.time() > DEADLINE - 0.25 * 3600:
        COMPLETE = False
        log("HẾT GIỜ: dừng sau", n_img_done, "ảnh")
        SUMMARY["notes"].append(f"OCR dừng sớm sau {n_img_done}/{len(by_img)} ảnh")
        break
    im_ = PIL.Image.open(its_[0]["image"]).convert("RGB")
    t1_ = time.time()
    of_, ot_ = ocr_full(im_), ocr_tiled(im_)
    with open(os.path.join(OUT, "ocr", os.path.basename(g_) + ".json"), "w", encoding="utf-8") as f_:
        json.dump({"full": of_, "tiled": ot_}, f_, ensure_ascii=False)
    recs_, imgs_ = P.process_image_v3(im_, [of_, ot_], its_, SEED, ocr_region_abs, full_ocr_fn)
    OCR_SEC.append(time.time() - t1_)
    for r_ in recs_:
        r_["group"] = g_
        r_["orig_sha"] = px_sha(im_)
        if r_["qid"] in imgs_:
            e1_, e2_ = imgs_[r_["qid"]]
            r_["e1_sha"], r_["e2_sha"] = px_sha(e1_), px_sha(e2_)
    RECS += recs_
    n_img_done += 1
    if n_img_done % 10 == 0:
        log(f"  {n_img_done}/{len(by_img)} ảnh | trung vị {np.median(OCR_SEC):.1f} giây/ảnh | dùng được đến giờ: {sum(r['usable'] for r in RECS)}")
        P.dump_json(os.path.join(OUT, "erase_records.partial.json"), RECS)
SUMMARY["ocr"] = {"n_images": n_img_done, "n_images_total": len(by_img), "complete": COMPLETE,
                  "sec_per_image_median": float(np.median(OCR_SEC)) if OCR_SEC else None,
                  "sec_per_image_p90": float(np.percentile(OCR_SEC, 90)) if OCR_SEC else None,
                  "by_source": P.summarize(RECS), "tile": [TILE, TILE_OVERLAP, TILE_MAG],
                  "v3_params": {k: getattr(E, k) for k in ("SUBBOX_WIDEN_CHARS", "SUBBOX_WIDEN_H", "MERGE_FRAC", "HOST_H_TOL", "HOST_AREA_RANGE",
                                "HOST_MIN_CONF", "HOST_MIN_ALNUM", "AREA_RATIO_RANGE", "FORBID_PAD_H", "SAME_LINE_FRAC", "FORBID_GAP_H",
                                "OVERLAP_TEXT_FRAC")}}
P.dump_json(os.path.join(OUT, "erase_records.json"), RECS)
if os.path.exists(os.path.join(OUT, "erase_records.partial.json")):
    os.remove(os.path.join(OUT, "erase_records.partial.json"))
if not DRY:
    del READER
    V.cleanup()
tick("OCR hai lượt, định vị, xóa bản 3, kiểm lại", t_)
"""

CELL_FINAL_ERASE = r"""us_ = [r for r in RECS if r["usable"]]
n_us_img_ = len({r["group"] for r in us_})
SUMMARY["usable"] = {"n_items": len(us_), "n_images": n_us_img_,
                     "by_source": {k: sum(1 for r in us_ if r["answer_source"] == k) for k in ("image-span", "multi-span")}}
if STAGE == "eval_erase":
    G_ITEMS_, G_IMGS_ = int(globals().get("GATE_ITEMS_OVERRIDE", 150)), int(globals().get("GATE_IMAGES_OVERRIDE", 60))   # ghi đè chỉ dùng khi chạy thử khô
    SUMMARY["gate_eval"] = {"rule": f">= {G_ITEMS_} câu dùng được trên >= {G_IMGS_} ảnh (protocol v1 mục 2: 150 và 60)",
                            "pass": bool(len(us_) >= G_ITEMS_ and n_us_img_ >= G_IMGS_ and SUMMARY["ocr"]["complete"]
                                         and not SUMMARY["missing_images"])}
    log("CỔNG EVAL:", SUMMARY["gate_eval"])
SUMMARY["complete"] = bool(SUMMARY["ocr"]["complete"] and not SUMMARY["missing_images"])
SUMMARY["timing_seconds"] = TIMING
SUMMARY["total_hours"] = round((time.time() - T0) / 3600, 2)
P.dump_json(os.path.join(OUT, "summary.json"), SUMMARY)
log("dùng được:", len(us_), "câu trên", n_us_img_, "ảnh | tóm tắt:", json.dumps(SUMMARY["ocr"]["by_source"].get("all"), ensure_ascii=False))
log("XONG. Tổng", SUMMARY["total_hours"], "giờ. Đầu ra:", OUT)
"""

# ------------------------------------------------------------------ M3/M4: VLM
CELL_VLM_INPUTS = r"""t_ = time.time()
import PIL.Image
MODEL_ID = "@@MODEL@@"
DO_AUDIT = @@AUDIT@@
SHORT = MODEL_ID.split("/")[-1]
def find_out(name, stage):
    # deviation D1 (2026-11-23): tìm theo trường "stage" trong summary.json, không theo tên thư mục (Kaggle có thể gắn đầu vào ở đường dẫn khác)
    cand_ = []
    for h_ in sorted(glob.glob(os.path.join(INPUT, "**", "summary.json"), recursive=True)):
        try:
            st_ = json.load(open(h_, encoding="utf-8")).get("stage")
        except Exception:
            continue
        if st_ == stage and os.path.exists(os.path.join(os.path.dirname(h_), "erase_records.json")):
            cand_.append(os.path.dirname(h_))
    if len(cand_) != 1:
        lst_ = []
        for root_, dirs_, files_ in os.walk(INPUT):
            if root_[len(INPUT):].count(os.sep) <= 4:
                lst_.append(root_ + " | " + ", ".join(sorted(files_)[:8]))
        log("NỘI DUNG " + INPUT + ":\n" + "\n".join(lst_[:120]))
    assert len(cand_) == 1, (f"tìm thấy {len(cand_)} đầu ra có stage = {stage} (cần đúng 1) trong {INPUT}: gắn notebook tạo ra {name} "
                             "bằng Add Input > Notebooks; xem danh sách thư mục ở trên")
    return cand_[0]
SETS = {}
for set_, name_, stage_ in (("fit", "@@FITOUT@@", "fit_erase"), ("eval", "@@EVALOUT@@", "eval_erase")):
    d_ = find_out(name_, stage_)
    S_ = json.load(open(os.path.join(d_, "summary.json"), encoding="utf-8"))
    for m_ in ("erase", "pipeline", "vlmsig"):
        got_ = open(os.path.join(d_, "code", m_ + ".py"), encoding="utf-8").read()
        assert got_ == SRCS[m_], f"mã {m_}.py của {name_} khác mã nhúng ở notebook này (protocol v1 mục 11)"
    recs_ = json.load(open(os.path.join(d_, "erase_records.json"), encoding="utf-8"))
    its_ = {it["qid"]: it for it in json.load(open(os.path.join(d_, "items.json"), encoding="utf-8"))}
    us_ = sorted([r for r in recs_ if r["usable"]], key=lambda r: (r["group"], r["qid"]))
    SETS[set_] = {"dir": d_, "summary": S_, "recs": us_, "items": its_}
    log(f"{set_}: {d_} | dùng được {len(us_)} | OCR đủ: {S_['ocr']['complete']}")
assert SETS["eval"]["summary"]["complete"], "M2 chưa xử lý hết ảnh test hoặc có ảnh tải hỏng: không chạy (protocol v1 mục 2)"
assert SETS["fit"]["summary"]["complete"], "M1 chưa xử lý hết 450 ảnh FIT hoặc có ảnh tải hỏng: không chạy (protocol v1 mục 10)"
_fi = set(json.load(open(os.path.join(SETS["fit"]["dir"], "images.json"), encoding="utf-8")))
_ei = set(json.load(open(os.path.join(SETS["eval"]["dir"], "images.json"), encoding="utf-8")))
assert not _fi & _ei, f"FIT và EVAL chung {len(_fi & _ei)} ảnh"
for set_ in SETS:
    pv_ = SETS[set_]["summary"].get("env", {}).get("pillow")
    if pv_ != ENV.get("pillow"):
        log(f"CHÚ Ý: Pillow ở {set_} là {pv_}, ở đây là {ENV.get('pillow')}: nếu mã băm ảnh gốc lệch, xem protocol v1 mục 10")
assert SETS["eval"]["summary"]["gate_eval"]["pass"], "cổng EVAL không đạt: dừng, ghi deviation (protocol v1 mục 2)"
SUMMARY["inputs"] = {k: {"dir": v["dir"], "n_usable": len(v["recs"])} for k, v in SETS.items()}
# dựng lại ảnh E1/E2 và kiểm mã băm điểm ảnh
IMG = {}
for set_, S in SETS.items():
    loc_ = fetch_images({r["group"] for r in S["recs"]})
    bad_ = []
    for r in S["recs"]:
        im_ = PIL.Image.open(loc_[r["group"]]).convert("RGB")
        if px_sha(im_) != r["orig_sha"]:
            bad_.append((r["qid"], "orig"))
            continue
        e1_ = E.erase_boxes(im_, [tuple(b) for b in r["answer_boxes"]])
        e2_ = E.erase_boxes(im_, [tuple(b) for b in r["control_boxes"]])
        if px_sha(e1_) != r["e1_sha"] or px_sha(e2_) != r["e2_sha"]:
            bad_.append((r["qid"], "E1/E2"))
            continue
        base_ = os.path.join(TMP, set_ + "_" + r["qid"].replace("/", "_").replace("#", "_"))
        e1_.save(base_ + "_E1.png"); e2_.save(base_ + "_E2.png")
        IMG[(set_, r["qid"])] = {"orig": loc_[r["group"]], "e1": base_ + "_E1.png", "e2": base_ + "_E2.png"}
    assert not bad_, f"{set_}: {len(bad_)} ảnh dựng lại KHÔNG trùng mã băm, ví dụ {bad_[:3]}"
    P.dump_json(os.path.join(OUT, f"vlm_items_{set_}.json"), [r["qid"] for r in S["recs"]])
    log(f"{set_}: dựng lại và kiểm mã băm {len(S['recs'])} câu: đạt")
tick("đầu vào và dựng lại ảnh", t_)
"""

CELL_VLM_SETUP = r"""EVAL_CONDS = {"C0": ("orig", 1024), "E1": ("e1", 1024), "E2": ("e2", 1024), "D1": ("orig", 256), "D2": ("orig", 512), "Q0": (None, 0)}
FIT_CONDS = {k: v for k, v in EVAL_CONDS.items() if k != "D2"}
CONDS = EVAL_CONDS                      # make_procs đọc tập ngân sách từ đây
BATCH = {1024: 2, 512: 3, 256: 4, 0: 8}
V.MAX_NEW = 32                          # protocol v1 mục 4: đặt cứng, không đọc biến môi trường
def decide_dtype_v1(model, sig, jobs16):
    # protocol v1 mục 4: so fp16 với bf16 trên 16 câu C0; Spearman(mean_lp) < 0,99 hoặc không hữu hạn -> DỪNG
    if DRY:
        return {"chosen": "dry"}
    import torch
    ims_ = [get_image(j["image"]) for j in jobs16]
    qs_ = [j["q"] for j in jobs16]
    def run_():
        out_ = [sig.batch_safe(ims_[i:i + 2], qs_[i:i + 2], 1024) for i in range(0, len(ims_), 2)]
        return {"text": [t for o in out_ for t in o["text"]], "mean_lp": np.concatenate([o["mean_lp"] for o in out_]),
                "H": np.concatenate([o["H"] for o in out_])[:, 2, :].astype(np.float32)}
    ref_ = run_()
    cast_params(model, torch.float16)
    new_ = run_()
    fin_ = bool(np.isfinite(new_["mean_lp"]).all() and np.isfinite(new_["H"]).all())
    rho_ = V.spearman(new_["mean_lp"], ref_["mean_lp"]) if fin_ else float("nan")
    rel_ = float(np.median(np.linalg.norm(new_["H"] - ref_["H"], axis=-1) / np.maximum(np.linalg.norm(ref_["H"], axis=-1), 1e-6))) if fin_ else float("nan")
    info_ = {"reference": "bfloat16", "finite": fin_, "spearman_mean_lp": rho_, "median_rel_l2_h75": rel_,
             "text_agreement": float(np.mean([a == b for a, b in zip(new_["text"], ref_["text"])]))}
    if not (fin_ and rho_ >= 0.99):
        info_["chosen"] = "bfloat16_reload"          # protocol v1 mục 4: nạp lại mô hình ở bf16 và chạy toàn bộ ở bf16
        return info_
    info_["chosen"] = "float16"
    return info_
"""

CELL_VLM_RUN_MAIN = r"""t_ = time.time()
SUMMARY["model"] = {"id": MODEL_ID}
jobs = {}
for set_, conds_ in (("eval", EVAL_CONDS), ("fit", FIT_CONDS)):
    S = SETS[set_]
    jobs[set_] = {c: [{"image": (IMG[(set_, r["qid"])][src] if src else None), "q": S["items"][r["qid"]]["q"]} for r in S["recs"]]
                  for c, (src, b) in conds_.items()}
info_ = SUMMARY["model"]
log(f"== {SHORT}: nạp mô hình")
model = load_vlm(MODEL_ID)
procs, unit_ = make_procs(MODEL_ID)
sig = V.VLMSignals(model, procs, max_new=32, log=log)
assert sig.max_new == 32
info_.update(unit=unit_, num_layers=sig.num_layers, layer_idx=sig.layer_idx, abst_strings=sig.abst_strings, exact_strings=sig.exact_strings,
             load_minutes=round((time.time() - t_) / 60, 1), max_new=sig.max_new)
for c_, (src, b) in EVAL_CONDS.items():
    o_ = sig.batch_safe([get_image(j["image"]) for j in jobs["eval"][c_][:2]], [j["q"] for j in jobs["eval"][c_][:2]], b)
    assert o_["H"].shape[1] == len(V.LAYER_FRACS), f"hình dạng H sai: {o_['H'].shape}"
    assert all(np.isfinite(o_[k]).all() for k in ("p_abst", "mean_lp", "ent1")), "giá trị không hữu hạn ở chạy thử"
    log(f"  chạy thử {c_}: n_vis {o_['n_vis'].tolist()}")
info_["dtype"] = decide_dtype_v1(model, sig, jobs["eval"]["C0"][:16])
log("  kiểm dtype:", info_["dtype"])
if info_["dtype"]["chosen"] == "bfloat16_reload":
    log("  fp16 KHÔNG đạt: nạp lại mô hình ở bf16 (protocol v1 mục 4)")
    del sig, model
    V.cleanup()
    model = load_vlm(MODEL_ID)
    sig = V.VLMSignals(model, procs, max_new=32, log=log)
info_["conds"] = {}
for set_, conds_ in (("eval", EVAL_CONDS), ("fit", FIT_CONDS)):          # EVAL trước: hết giờ thì thiếu FIT, không thiếu EVAL
    S = SETS[set_]
    for c_, (src, b) in conds_.items():
        prefix_ = os.path.join(OUT, "gen", SHORT, f"{set_}_{c_}")
        st_ = V.run_condition(sig, jobs[set_][c_], get_image, prefix_, b, BATCH[b], chunk=32, deadline=DEADLINE - 0.1 * 3600, log=log)
        d_ = V.load_chunks(prefix_, len(jobs[set_][c_]))
        st_["n_nonfinite_rows"] = V.nonfinite_rows(d_) if d_ is not None else None
        info_["conds"][f"{set_}_{c_}"] = st_
        log(f"  {set_} {c_}: {st_['n_done']}/{st_['n_total']} | {st_.get('sec_per_prompt') or 0:.2f} giây/câu")
        P.dump_json(os.path.join(OUT, "summary.json"), SUMMARY)
info_["n_clipped_hidden"] = sig.n_clipped
info_["gpu_peak_gib"] = gpu_peaks()
tick(f"VLM {SHORT}", t_)
"""

CELL_AUDIT_MAIN = r"""# protocol v1 mục 8.9: ảnh cho kiểm người trên EVAL (chỉ mô hình chính). Trang kiểm KHÔNG hiện đầu ra mô hình.
if DO_AUDIT:
    t_ = time.time()
    S = SETS["eval"]
    qids_ = [r["qid"] for r in S["recs"]]
    d_ = V.load_chunks(os.path.join(OUT, "gen", SHORT, "eval_E1"), len(qids_))
    assert d_ is not None and d_["have"].all(), "E1 trên EVAL chưa đủ: không dựng được mẫu kiểm"
    em_e1_ = [q for i, q in enumerate(qids_) if E.em_correct(d_["text"][i], S["items"][q]["golds"], S["items"][q]["answer_source"])]
    rng_ = random.Random(20261204)
    rand_ = rng_.sample(sorted(qids_), min(40, len(qids_)))
    aud_ = sorted(set(rand_) | set(em_e1_))
    rng_.shuffle(aud_)
    AD = os.path.join(OUT, "audit")
    os.makedirs(AD, exist_ok=True)
    for q in aud_:
        nm_ = q.replace("/", "_").replace("#", "_")
        p_ = IMG[("eval", q)]
        PIL.Image.open(p_["orig"]).convert("RGB").save(os.path.join(AD, nm_ + "_orig.jpg"), quality=88)
        PIL.Image.open(p_["e1"]).convert("RGB").save(os.path.join(AD, nm_ + "_E1.jpg"), quality=88)
        PIL.Image.open(p_["e2"]).convert("RGB").save(os.path.join(AD, nm_ + "_E2.jpg"), quality=88)
    P.dump_json(os.path.join(AD, "audit_qids.json"), aud_)
    P.dump_json(os.path.join(AD, "audit_groups_PRIVATE.json"), {"random": sorted(rand_), "e1_em_correct": sorted(em_e1_)})   # KHÔNG mở trước khi kiểm xong
    # bản chép bản ghi EVAL để scripts/build_audit_view.py dựng trang
    P.dump_json(os.path.join(OUT, "erase_records.json"), S["recs"])
    P.dump_json(os.path.join(OUT, "pilot_items.json"), [S["items"][q] for q in qids_])
    SUMMARY["audit"] = {"n": len(aud_), "n_random": len(rand_), "n_e1_em_correct": len(em_e1_)}
    log("ảnh kiểm người EVAL:", SUMMARY["audit"])
    tick("ảnh kiểm người", t_)
"""

CELL_FINAL_VLM = r"""for n_ in ("sig", "model", "procs"):
    globals().pop(n_, None)
V.cleanup()
if not DRY:
    purge_cache(MODEL_ID)
SUMMARY["timing_seconds"] = TIMING
SUMMARY["total_hours"] = round((time.time() - T0) / 3600, 2)
P.dump_json(os.path.join(OUT, "summary.json"), SUMMARY)
log("XONG. Tổng", SUMMARY["total_hours"], "giờ. Đầu ra:", OUT)
"""

MD = {
    "M1": """# M1: xóa vùng trên tập FIT (split train), lượt chính

Đề tài `vietnamese_infographic_evidence_abstention`, theo `docs/protocol_v1.md`.
- 450 ảnh train, đã loại 450 ảnh của ba lượt thăm dò; hạt giống 20261201.
- OCR hai lượt, xóa bản 3 (R0–R5), kiểm lại. Không chạy VLM.

**Cài đặt Kaggle:**
- GPU T4 x2.
- Internet On.
- Always use latest environment.
- Notebook riêng tư.
- Save & Run All (Commit). Ước khoảng 3–3,5 giờ; chốt 6 giờ.

**Đầu ra:** `nckh2_evabst_main_fit_erase/`. Đầu ra này sẽ gắn vào M3 và M4.
""",
    "M2": """# M2: xóa vùng trên tập EVAL (split test), lượt chính

**CHỈ CHẠY SAU KHI PROTOCOL V1 ĐÃ KHÓA** (`docs/protocol_v1.md` mục 14).

- Toàn bộ ảnh của split test đơn ảnh; hạt giống 20261203.
- Cổng: ít nhất 150 câu dùng được trên ít nhất 60 ảnh.

**Cài đặt Kaggle:** như M1. Ước khoảng 1,5 giờ; chốt 4 giờ.

**Đầu ra:** `nckh2_evabst_main_eval_erase/`.
""",
    "M3": """# M3: Qwen2.5-VL-7B trên FIT và EVAL (mô hình chính), lượt chính

Theo `docs/protocol_v1.md`.

**Trước khi chạy:** bấm **Add Input > Notebooks** và gắn đầu ra của M1 và M2.

**Điều kiện:**
- EVAL: C0, E1, E2, D1, D2, Q0.
- FIT: C0, E1, E2, D1, Q0.

Notebook lưu ảnh cho kiểm người EVAL vào thư mục `audit/`.

**Cài đặt Kaggle:** như M1. Ước khoảng 2–2,5 giờ; chốt 5 giờ.

**Đầu ra:** `nckh2_evabst_main_vlm_qwen25vl7b/`.
""",
    "M4": """# M4: Qwen3-VL-8B trên FIT và EVAL (mô hình lặp lại), lượt chính

Theo `docs/protocol_v1.md`. Gắn đầu ra M1 và M2 như ở M3.

**Cài đặt Kaggle:** như M1. Ước khoảng 2,5 giờ; chốt 5 giờ.

**Đầu ra:** `nckh2_evabst_main_vlm_qwen3vl8b/`.
""",
}


def cells_for(key):
    if key in ("M1", "M2"):
        fit = key == "M1"
        setup = sub(CELL_SETUP, STAGE="fit_erase" if fit else "eval_erase", HOURS="6.0" if fit else "4.0", OUT=FIT_OUT if fit else EVAL_OUT)
        data = sub(CELL_DATA_ERASE, SPLIT="data/single_train.json" if fit else "data/single_test.json", SEED=20261201 if fit else 20261203,
                   NIMG="int(globals().get('N_IMAGES_OVERRIDE', 450))" if fit else "None",
                   EXCLUDE=json.dumps(PILOT_IMAGES if fit else [], ensure_ascii=False))
        return [setup, CELL_INSTALL, B.cell_code(), CELL_HF, data, CELL_OCR_ERASE, CELL_FINAL_ERASE]
    if key in D2_CELLS:                     # deviation D2: notebook M3/M4 đã khóa + MỘT ô chèn sau ô CELL_VLM_SETUP
        base = cells_for(key[:2])
        return base[:7] + [D2_CELLS[key]] + base[7:]
    mid, out, audit = MODELS[key]
    setup = sub(CELL_SETUP, STAGE="vlm", HOURS="5.0", OUT=out)
    inputs = sub(CELL_VLM_INPUTS, MODEL=mid, AUDIT=str(audit), FITOUT=FIT_OUT, EVALOUT=EVAL_OUT)
    return [setup, CELL_INSTALL, B.cell_code(), CELL_HF, B2.CELL_VLM_FUNCS, inputs, CELL_VLM_SETUP, CELL_VLM_RUN_MAIN, CELL_AUDIT_MAIN, CELL_FINAL_VLM]


# ------------------------------------------------------------------ deviation D2 (2026-11-23)
# Kiểm fp16 không đạt ở cả hai mô hình -> bf16 (protocol mục 4) chạy rất chậm trên T4; M3 đủ EVAL nhưng thiếu FIT, M4 gần như chưa có gì.
# M3b: Qwen2.5-VL-7B, CHỈ FIT (C0, E1, E2, D1), bf16 như EVAL của M3; bỏ FIT Q0 (không dùng trong phân tích); không làm lại ảnh kiểm.
#      Ghép EVAL của M3 với FIT của M3b ở máy bằng scripts/merge_vlm_outputs.py.
# M4b: Qwen3-VL-8B, fp16 dù kiểm fp16 không đạt (vẫn đo và ghi kết quả kiểm); chạy lại từ đầu EVAL và FIT (bỏ FIT Q0). Chỉ là lặp lại.
# Mỗi ô viết trên 3 dòng, không thụt lề, để gõ được nguyên văn vào trình soạn của Kaggle.
D2_CELLS = {
    "M3b": ('FIT_CONDS = {k: v for k, v in EVAL_CONDS.items() if k not in ("D2", "Q0")}; DO_AUDIT = False; _rc = V.run_condition\n'
            'V.run_condition = lambda sig, jobs, get_image, prefix, *a, **k: ({"complete": False, "n_done": 0, "n_total": len(jobs), "skipped": "D2: EVAL đã có ở M3"} if os.path.basename(prefix).startswith("eval_") else _rc(sig, jobs, get_image, prefix, *a, **k))\n'
            'decide_dtype_v1 = lambda model, sig, jobs16: {"chosen": "bfloat16", "reason": "deviation D2: bf16 cho khớp EVAL của M3"}\n'
            'MAX_HOURS = 10.0; DEADLINE = T0 + MAX_HOURS * 3600; SUMMARY["deviation"] = "D2: M3b chỉ FIT, bf16, bỏ FIT Q0"\n'),
    "M4b": ('FIT_CONDS = {k: v for k, v in EVAL_CONDS.items() if k not in ("D2", "Q0")}; _decide_orig = decide_dtype_v1\n'
            'decide_dtype_v1 = lambda model, sig, jobs16: (lambda r: dict(r, check_chosen=r["chosen"], chosen="float16_forced"))(_decide_orig(model, sig, jobs16))\n'
            'MAX_HOURS = 6.0; DEADLINE = T0 + MAX_HOURS * 3600; SUMMARY["deviation"] = "D2: M4b Qwen3 fp16 dù kiểm fp16 không đạt"\n'),
}
MD["M3b"] = MD["M3"].replace("# M3:", "# M3b (deviation D2):") + "\n**D2:** chỉ chạy FIT (C0, E1, E2, D1) ở bf16; chốt 10 giờ. Ô chèn sau ô thiết lập VLM.\n"
MD["M4b"] = MD["M4"].replace("# M4:", "# M4b (deviation D2):") + "\n**D2:** Qwen3-VL-8B ở fp16 dù kiểm fp16 không đạt; bỏ FIT Q0; chốt 6 giờ.\n"

NAMES = {"M1": "M1_fit_erase", "M2": "M2_eval_erase", "M3": "M3_vlm_qwen25vl7b", "M4": "M4_vlm_qwen3vl8b",
         "M3b": "M3b_vlm_qwen25vl7b_fit_bf16", "M4b": "M4b_vlm_qwen3vl8b_fp16"}


def nb(key):
    cells = [("markdown", MD[key])] + [("code", c) for c in cells_for(key)]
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
    for key in NAMES:
        for c in cells_for(key):
            ast.parse(c)
        p = os.path.join(ROOT, "notebooks", NAMES[key] + ".ipynb")
        with open(p, "w", encoding="utf-8") as f:
            json.dump(nb(key), f, ensure_ascii=False, indent=1)
        print("đã ghi", p, os.path.getsize(p), "byte")
