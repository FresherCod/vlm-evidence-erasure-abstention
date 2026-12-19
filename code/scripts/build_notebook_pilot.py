"""Sinh notebooks/01_pilot_kaggle.ipynb (THĂM DÒ, split train) từ nguồn trong file này và src/evabst/{erase,pipeline,vlmsig}.py.

Chạy: python scripts/build_notebook_pilot.py
Notebook là bản SINH RA: sửa ở đây rồi sinh lại, không sửa tay tệp .ipynb.
Chạy thử khô cục bộ (dữ liệu, OCR và VLM giả; không cần GPU hay mạng): python scripts/dryrun_pilot.py
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, "src", "evabst")
MODS = {m: open(os.path.join(SRC, m + ".py"), encoding="utf-8").read() for m in ("erase", "pipeline", "vlmsig")}
for m, s in MODS.items():
    assert "'''" not in s, f"{m}.py không được chứa ''' (nhúng trong chuỗi thô)"

OUT_NAME = "nckh2_evabst_pilot_20261119"

MD_HEAD = r"""# Thăm dò (pilot): xóa vùng đáp án trên infographic tiếng Việt và tín hiệu "nên từ chối" của VLM

Đề tài `vietnamese_infographic_evidence_abstention`, đề cương 0.2 (`docs/de_cuong.md`). **Đây là THĂM DÒ trên split TRAIN**: không có giả thuyết nào được kiểm ở đây, không dùng split test. Kết quả chỉ dùng để quyết khả thi và viết protocol v1.

**Notebook đo 6 thứ:**
1. OCR tiếng Việt (EasyOCR) định vị được bao nhiêu đáp án (câu `image-span` và `multi-span`), theo kiểu khớp (đúng nguyên văn, bỏ khoảng trắng, bỏ dấu).
2. Xóa có sạch không: OCR lại vùng đã xóa ở E1 (đáp án không còn) và E2 (đáp án còn nguyên).
3. Tỷ lệ câu dùng được (định vị được, đối chứng đặt trên vùng chữ, kiểm lại đạt).
4. Kiểm số học fp16 trên T4 cho từng mô hình (so với bf16 trên 16 câu); nếu không đạt thì giữ bf16.
5. Tốc độ (giây/câu) của Qwen2.5-VL-7B (120 câu) và Qwen3-VL-8B (60 câu) ở 4 điều kiện: C0 ảnh gốc 1.024 token, E1 xóa đáp án 1.024, E2 xóa vùng đối chứng 1.024, D1 ảnh gốc 256. Tỷ lệ từ chối và ANLS chỉ để mô tả.
6. Hai mô hình Qwen2.5-7B-Instruct và Qwen2.5-VL-7B-Instruct có cùng số lớp và cỡ trạng thái ẩn không (điều kiện cho phần chuyển giao probe).

Notebook KHÔNG tính AUROC hay so sánh probe với đầu ra ở đây (để không chọn thiết kế theo kết quả).

**Cài đặt Kaggle (cột phải):** Accelerator = **GPU T4 x2**, **Internet = On**, Environment = **Always use latest environment**, notebook riêng tư. Save Version > **Save & Run All (Commit)**.

**Gói cài thêm** (chủ dự án duyệt trước khi chạy): `easyocr` (PyPI, cài `--no-deps` để không đổi torch), `python-bidi`, `pyclipper`. EasyOCR tự tải trọng số phát hiện chữ CRAFT và bộ nhận dạng chữ Latin (có tiếng Việt) từ GitHub của JaidedAI, cỡ khoảng 100 MB. Mô hình VLM tải từ Hugging Face vào đĩa của Kaggle (không về máy bạn): Qwen2.5-VL-7B-Instruct và Qwen3-VL-8B-Instruct, mỗi mô hình khoảng 16–18 GB, xóa khỏi đĩa sau khi dùng.

**Chốt thời gian:** `MAX_HOURS = 3` (ô đầu). Hết giờ thì không mở bước mới, vẫn ghi tóm tắt. Thứ tự ưu tiên: OCR và xóa vùng, rồi Qwen2.5-VL-7B, rồi Qwen3-VL-8B.

**Tải về sau khi chạy:** tab Output > tải thư mục `%(OUT)s` (vài chục MB: tóm tắt, kết quả OCR, trạng thái ẩn, thư mục `audit/` để bạn kiểm). Lưu một bản lên Google Drive (thư mục dự án) và đặt vào `D:/01_NCKH/NCKH_2/vietnamese_infographic_evidence_abstention/data/kaggle_out_pilot/`. Gửi cho Claude: `pilot_summary.json` và `run_stdout.txt`.

**Việc của bạn sau khi tải:** mở `audit/index.html`, điền `audit/audit_sheet.csv` (y/n cho 40 câu) theo hướng dẫn trong trang.
""" % {"OUT": OUT_NAME}

CELL_SETUP = r"""import os, sys, json, time, shutil, subprocess, platform, random, glob
import numpy as np
T0 = time.time()
DRY = bool(globals().get("DRY_RUN", False))
MAX_HOURS = float(globals().get("MAX_HOURS_OVERRIDE", 3.0))
DEADLINE = T0 + MAX_HOURS * 3600
WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath(globals().get("DRY_WORK", "dry_work"))
OUT = os.path.join(WORK, "%(OUT)s")
TMP = "/tmp/evabst_imgs" if os.path.isdir("/kaggle/working") else os.path.join(WORK, "tmp_imgs")   # ảnh E1/E2 (PNG, không nén mất dữ liệu); KHÔNG nằm trong output
for d_ in (OUT, TMP):
    os.makedirs(d_, exist_ok=True)
SEED = 20261119
N_IMAGES = int(globals().get("N_IMAGES_OVERRIDE", 150))          # ảnh train lấy mẫu cho thăm dò
VLM_MODELS = globals().get("VLM_MODELS_OVERRIDE", [("Qwen/Qwen2.5-VL-7B-Instruct", 120), ("Qwen/Qwen3-VL-8B-Instruct", 60)])
CONDS = {"C0": ("orig", 1024), "E1": ("e1", 1024), "E2": ("e2", 1024), "D1": ("orig", 256)}
BATCH = {1024: 2, 256: 4}
N_AUDIT = 40
CANVAS = 3200                 # cạnh dài tối đa EasyOCR xử lý (infographic cao trung vị khoảng 2.600 điểm ảnh)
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
SUMMARY = {"stage": "pilot", "split": "train", "seed": SEED, "dry_run": DRY, "max_hours": MAX_HOURS, "notes": []}
log("bắt đầu", time.strftime("%%Y-%%m-%%d %%H:%%M:%%S UTC", time.gmtime()), "| DRY_RUN =", DRY, "| OUT =", OUT)
""" % {"OUT": OUT_NAME}

CELL_INSTALL = r"""t_ = time.time()
ENV = {"python": platform.python_version()}
if not DRY:
    r_ = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "easyocr", "python-bidi", "pyclipper"], capture_output=True, text=True)
    log("pip easyocr:", r_.returncode, r_.stderr[-800:])
    miss_ = []
    for m_ in ("cv2", "skimage", "shapely", "yaml", "scipy"):
        try:
            __import__(m_)
        except Exception:
            miss_.append(m_)
    if miss_:
        pk_ = {"cv2": "opencv-python-headless", "skimage": "scikit-image", "shapely": "shapely", "yaml": "pyyaml", "scipy": "scipy"}
        r2_ = subprocess.run([sys.executable, "-m", "pip", "install", "-q"] + [pk_[m] for m in miss_], capture_output=True, text=True)
        log("cài thêm", miss_, r2_.returncode, r2_.stderr[-500:])
    import torch, transformers, easyocr
    from importlib.metadata import version as _v
    ENV.update(torch=torch.__version__, cuda=torch.version.cuda, transformers=transformers.__version__, easyocr=_v("easyocr"),
               accelerate=_v("accelerate"), gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
    assert torch.cuda.device_count() >= 1, "không thấy GPU: đặt Accelerator = GPU T4 x2 rồi chạy lại"
log("môi trường:", ENV)
SUMMARY["env"] = ENV
tick("cài đặt", t_)
"""


def cell_code():
    parts = ["CODE_DIR = os.path.join(WORK, 'evabst_code')\nos.makedirs(CODE_DIR, exist_ok=True)\nSRCS = {}\n"]
    for m, s in MODS.items():
        parts.append(f"SRCS['{m}'] = r'''" + s + "'''\n")
    parts.append(r"""for m_, s_ in SRCS.items():
    for d_ in (CODE_DIR, os.path.join(OUT, "code")):
        os.makedirs(d_, exist_ok=True)
        with open(os.path.join(d_, m_ + ".py"), "w", encoding="utf-8") as f_:
            f_.write(s_)
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)
import importlib
import erase as E, pipeline as P, vlmsig as V
for mod_ in (E, P, V):
    importlib.reload(mod_)
log("đã nạp erase, pipeline, vlmsig | prompt:", repr(V.PROMPT[:70]), "| MAX_NEW =", V.MAX_NEW)
""")
    return "".join(parts)


CELL_DATA = r"""t_ = time.time()
import PIL.Image
from collections import Counter
REPO = "duytranus/ViInfographicVQA"       # giấy phép dữ liệu CHƯA rõ: không phát hành lại ảnh
if DRY:
    rows, local = DRY_ROWS, DRY_LOCAL      # do scripts/dryrun_pilot.py cung cấp
    TRAIN_FILE = "dry"
else:
    from huggingface_hub import hf_hub_download, list_repo_files
    files = list_repo_files(REPO, repo_type="dataset")
    data_files = [f for f in files if f.startswith("data/") and f.endswith(".json")]
    log("tệp dữ liệu:", data_files)
    TRAIN_FILE = "data/single_train.json" if "data/single_train.json" in files else next((f for f in data_files if "single" in f and "train" in f), None)
    assert TRAIN_FILE, "không thấy tệp train đơn-ảnh; xem danh sách tệp ở trên"
    p_ = hf_hub_download(REPO, TRAIN_FILE, repo_type="dataset")
    txt_ = open(p_, encoding="utf-8").read()
    try:
        rows = json.loads(txt_)
    except Exception:
        rows = [json.loads(l_) for l_ in txt_.splitlines() if l_.strip()]
    if isinstance(rows, dict):
        rows = next(v for v in rows.values() if isinstance(v, list))
log("đọc", len(rows), "hàng từ", TRAIN_FILE, "| khóa:", list(rows[0]))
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
rng_ = random.Random(SEED)
pick = sorted(rng_.sample(all_paths, min(N_IMAGES, len(all_paths))))
log("ảnh train:", len(all_paths), "| lấy mẫu", len(pick))
if not DRY:
    from concurrent.futures import ThreadPoolExecutor
    by_name = {}
    for f_ in files:
        by_name.setdefault(os.path.basename(f_), []).append(f_)
    def resolve(p):
        for c_ in (p, p.lstrip("./"), p.lstrip("/")):
            if c_ in files:
                return c_
        h_ = by_name.get(os.path.basename(p), [])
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
        local = {p: lp for p, lp in ex_.map(fetch, pick) if lp}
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
log(f"câu của {len(local)}/{len(pick)} ảnh tải được: {len(items)} | answer_source: {src_count}")
SUMMARY["data"] = {"repo": REPO, "file": TRAIN_FILE, "n_rows": len(rows), "n_train_images": len(all_paths), "n_images_sampled": len(pick),
                   "n_images_loaded": len(local), "n_items": len(items), "answer_source": src_count}
P.dump_json(os.path.join(OUT, "pilot_images.json"), pick)          # lượt chính sẽ LOẠI các ảnh này khỏi tập FIT
P.dump_json(os.path.join(OUT, "pilot_items.json"), [{k: v for k, v in it.items() if k != "image"} for it in items])
tick("dữ liệu", t_)
"""

CELL_CONFIG = r"""t_ = time.time()
def cfg_of(mid):
    if DRY:
        return DRY_CONFIGS[mid]
    from huggingface_hub import hf_hub_download
    return json.load(open(hf_hub_download(mid, "config.json"), encoding="utf-8"))
def text_dims(c):
    tc_ = c.get("text_config") or c
    return {"hidden_size": tc_.get("hidden_size", c.get("hidden_size")), "num_hidden_layers": tc_.get("num_hidden_layers", c.get("num_hidden_layers")),
            "vocab_size": tc_.get("vocab_size", c.get("vocab_size")), "model_type": c.get("model_type")}
try:
    a_ = text_dims(cfg_of("Qwen/Qwen2.5-7B-Instruct"))
    b_ = text_dims(cfg_of("Qwen/Qwen2.5-VL-7B-Instruct"))
    same_ = a_["hidden_size"] == b_["hidden_size"] and a_["num_hidden_layers"] == b_["num_hidden_layers"]
    SUMMARY["transfer_config_check"] = {"text_llm": a_, "vlm": b_, "same_hidden_and_layers": bool(same_)}
    log("chuyển giao chữ -> ảnh:", SUMMARY["transfer_config_check"])
except Exception as e_:
    SUMMARY["transfer_config_check"] = {"error": repr(e_)[:200]}
    log("không đọc được config:", repr(e_)[:200])
tick("kiểm config chuyển giao", t_)
"""

CELL_OCR = r"""t_ = time.time()
if DRY:
    ocr_full, ocr_region = DRY_OCR_FULL, DRY_OCR_REGION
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
by_img = {}
for it in items:
    by_img.setdefault(it["group"], []).append(it)
os.makedirs(os.path.join(OUT, "ocr"), exist_ok=True)
RECS, OCR_SEC, n_img_done = [], [], 0
IMG_PATHS = {}           # qid -> {"orig": đường dẫn, "e1": png, "e2": png}
for g_, its_ in by_img.items():
    if time.time() > DEADLINE - 2.0 * 3600:         # giữ ít nhất 2 giờ cho phần VLM
        log("dừng OCR để giữ giờ cho VLM; đã xử lý", n_img_done, "ảnh")
        SUMMARY["notes"].append(f"OCR dừng sớm sau {n_img_done} ảnh để giữ giờ cho VLM")
        break
    im_ = PIL.Image.open(its_[0]["image"]).convert("RGB")
    t1_ = time.time()
    oc_ = ocr_full(im_)
    OCR_SEC.append(time.time() - t1_)
    with open(os.path.join(OUT, "ocr", os.path.basename(g_) + ".json"), "w", encoding="utf-8") as f_:
        json.dump(oc_, f_, ensure_ascii=False)
    recs_, imgs_ = P.process_image(im_, oc_, its_, SEED, ocr_region)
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
        log(f"  OCR {n_img_done}/{len(by_img)} ảnh | trung vị {np.median(OCR_SEC):.1f} giây/ảnh | dùng được đến giờ: {sum(r['usable'] for r in RECS)}")
OCR_SUMMARY = P.summarize(RECS)
SUMMARY["ocr"] = {"n_images": n_img_done, "sec_per_image_median": float(np.median(OCR_SEC)) if OCR_SEC else None,
                  "sec_per_image_p90": float(np.percentile(OCR_SEC, 90)) if OCR_SEC else None, "by_source": OCR_SUMMARY}
P.dump_json(os.path.join(OUT, "erase_records.json"), RECS)
log("tóm tắt định vị và xóa:", json.dumps(OCR_SUMMARY.get("all"), ensure_ascii=False))
for k_ in ("image-span", "multi-span"):
    if k_ in OCR_SUMMARY:
        log(" ", k_, json.dumps(OCR_SUMMARY[k_], ensure_ascii=False))
if not DRY:
    del READER                 # giải phóng bộ nhớ GPU của EasyOCR trước khi nạp VLM
    V.cleanup()
tick("OCR, định vị, xóa, kiểm lại", t_)
"""

CELL_AUDIT = r"""t_ = time.time()
usable_ = [r for r in RECS if r["usable"]]
rng_ = random.Random(SEED + 1)
aud_ = sorted(rng_.sample(usable_, min(N_AUDIT, len(usable_))), key=lambda r: r["qid"])
AD = os.path.join(OUT, "audit")
os.makedirs(AD, exist_ok=True)
it_by = {it["qid"]: it for it in items}
entries_ = []
for r_ in aud_:
    it_ = it_by[r_["qid"]]
    orig_ = PIL.Image.open(IMG_PATHS[r_["qid"]]["orig"]).convert("RGB")
    e1_ = PIL.Image.open(IMG_PATHS[r_["qid"]]["e1"]).convert("RGB")
    e2_ = PIL.Image.open(IMG_PATHS[r_["qid"]]["e2"]).convert("RGB")
    nm_ = r_["qid"].replace("/", "_").replace("#", "_")
    P.audit_panel(orig_, e1_, e2_, r_["answer_boxes"], r_["control_boxes"]).save(os.path.join(AD, nm_ + "_panel.jpg"), quality=90)
    e1_.save(os.path.join(AD, nm_ + "_E1.jpg"), quality=85)          # JPEG chỉ để người xem; mô hình dùng PNG
    e2_.save(os.path.join(AD, nm_ + "_E2.jpg"), quality=85)
    entries_.append({"qid": r_["qid"], "question": it_["q"], "gold": it_["golds"][0], "panel": nm_ + "_panel.jpg", "e1_full": nm_ + "_E1.jpg", "e2_full": nm_ + "_E2.jpg"})
P.write_audit(AD, entries_)
SUMMARY["audit"] = {"n": len(entries_), "dir": "audit/"}
log("tấm kiểm cho người:", len(entries_), "câu ->", AD)
tick("tấm kiểm", t_)
"""

CELL_VLM_FUNCS = r"""def unit_of(proc):
    ip_ = proc.image_processor
    return int(getattr(ip_, "patch_size", 14)) * int(getattr(ip_, "merge_size", 2))

def applied_max_pixels(proc):
    ip_ = proc.image_processor
    sz_ = getattr(ip_, "size", None)
    for g_ in (lambda: sz_.longest_edge, lambda: sz_["longest_edge"], lambda: ip_.max_pixels):
        try:
            v_ = g_()
            if v_:
                return int(v_)
        except Exception:
            continue
    return None

def make_procs(mid):
    if DRY:
        return DRY_PROCS(mid)
    from transformers import AutoProcessor
    u_ = unit_of(AutoProcessor.from_pretrained(mid))
    procs_ = {}
    for b_ in sorted({b for _, b in CONDS.values()}):
        p_ = AutoProcessor.from_pretrained(mid, max_pixels=V.pixels_for_budget(b_, u_))
        got_ = applied_max_pixels(p_)
        assert got_ == V.pixels_for_budget(b_, u_), f"max_pixels không được áp dụng: muốn {V.pixels_for_budget(b_, u_)}, bộ xử lý báo {got_}"
        procs_[b_] = p_
    return procs_, u_

def load_vlm(mid):
    if DRY:
        return DRY_MODEL(mid)
    import torch
    from transformers import AutoModelForImageTextToText
    n_ = torch.cuda.device_count()
    mm_ = {i: "14GiB" for i in range(n_)}
    try:
        m_ = AutoModelForImageTextToText.from_pretrained(mid, dtype=torch.bfloat16, device_map="auto", max_memory=mm_)
    except TypeError:
        m_ = AutoModelForImageTextToText.from_pretrained(mid, torch_dtype=torch.bfloat16, device_map="auto", max_memory=mm_)
    return m_.eval()

def cast_params(model, dtype):
    # chỉ ép THAM SỐ; buffer (inv_freq của RoPE) giữ nguyên, như các lượt Kaggle của evidence_ablation
    for p_ in model.parameters():
        p_.data = p_.data.to(dtype)

class ImageCache:
    def __init__(self, size=16):
        from collections import OrderedDict
        self.size, self.c = size, OrderedDict()
    def __call__(self, path):
        if path in self.c:
            self.c.move_to_end(path)
            return self.c[path]
        im_ = PIL.Image.open(path).convert("RGB")
        self.c[path] = im_
        if len(self.c) > self.size:
            self.c.popitem(last=False)
        return im_
get_image = ImageCache()

def decide_dtype(model, sig, jobs16):
    # chạy 16 câu C0 ở bf16, ép tham số sang fp16, chạy lại; giữ fp16 nếu: hữu hạn, Spearman(mean_lp) >= 0,95,
    # trung vị sai khác L2 tương đối của H lớp 0,75 <= 0,05, và >= 80% câu trả lời trùng văn bản. Không đạt thì về bf16.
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
    info_ = {"reference": "bfloat16"}
    try:
        cast_params(model, torch.float16)
        new_ = run_()
        fin_ = bool(np.isfinite(new_["mean_lp"]).all() and np.isfinite(new_["H"]).all())
        rho_ = V.spearman(new_["mean_lp"], ref_["mean_lp"]) if fin_ else float("nan")
        rel_ = float(np.median(np.linalg.norm(new_["H"] - ref_["H"], axis=-1) / np.maximum(np.linalg.norm(ref_["H"], axis=-1), 1e-6))) if fin_ else float("nan")
        agree_ = float(np.mean([a == b for a, b in zip(new_["text"], ref_["text"])]))
        info_.update(finite=fin_, spearman_mean_lp=rho_, median_rel_l2_h75=rel_, text_agreement=agree_)
        if fin_ and rho_ >= 0.95 and rel_ <= 0.05 and agree_ >= 0.8:
            info_["chosen"] = "float16"
            return info_
        info_["reason"] = "không đạt kiểm"
    except Exception as e_:
        info_["reason"] = "lỗi khi ép kiểu: " + repr(e_)[:150]
    cast_params(model, torch.bfloat16)
    info_["chosen"] = "bfloat16"
    return info_

def gpu_peaks():
    if DRY:
        return {}
    import torch
    return {f"gpu{i}": round(torch.cuda.max_memory_allocated(i) / 2**30, 2) for i in range(torch.cuda.device_count())}

def purge_cache(mid):
    shutil.rmtree(os.path.expanduser("~/.cache/huggingface/hub/models--" + mid.replace("/", "--")), ignore_errors=True)
"""

CELL_VLM_RUN = r"""usable_ = [r for r in RECS if r["usable"]]
usable_.sort(key=lambda r: (r["group"], r["qid"]))
it_by = {it["qid"]: it for it in items}
SUMMARY["vlm"] = {}
for mi_, (mid, n_items_) in enumerate(VLM_MODELS):
    short_ = mid.split("/")[-1]
    need_h_ = 0.6 if mi_ == 0 else 0.75
    if hours_left() < need_h_:
        log(f"== {short_}: còn {hours_left():.2f} giờ < {need_h_}, bỏ qua")
        SUMMARY["vlm"][short_] = {"skipped": "hết giờ"}
        continue
    t_ = time.time()
    sel_ = usable_[:n_items_]
    jobs_ = {c: [{"image": IMG_PATHS[r["qid"]][src], "q": it_by[r["qid"]]["q"]} for r in sel_] for c, (src, b) in CONDS.items()}
    info_ = {"n_items": len(sel_)}
    try:
        log(f"== {short_}: nạp mô hình")
        model = load_vlm(mid)
        procs, unit_ = make_procs(mid)
        sig = V.VLMSignals(model, procs, log=log)
        info_.update(unit=unit_, num_layers=sig.num_layers, layer_idx=sig.layer_idx, abst_strings=sig.abst_strings, exact_strings=sig.exact_strings,
                     load_minutes=round((time.time() - t_) / 60, 1))
        # chạy thử nhỏ: 2 câu mỗi điều kiện, kiểm hình dạng và giá trị hữu hạn trước khi chạy nhiều
        for c_, (src, b) in CONDS.items():
            o_ = sig.batch_safe([get_image(j["image"]) for j in jobs_[c_][:2]], [j["q"] for j in jobs_[c_][:2]], b)
            assert o_["H"].shape[:2] == (min(2, len(sel_)), len(V.LAYER_FRACS)), f"hình dạng H sai: {o_['H'].shape}"
            assert all(np.isfinite(o_[k]).all() for k in ("p_abst", "mean_lp", "ent1")), "giá trị không hữu hạn ở chạy thử"
            log(f"  chạy thử {c_}: {o_['text']} | n_vis {o_['n_vis'].tolist()}")
        info_["dtype"] = decide_dtype(model, sig, jobs_["C0"][:16])
        log("  kiểm dtype:", info_["dtype"])
        info_["conds"] = {}
        for c_, (src, b) in CONDS.items():
            prefix_ = os.path.join(OUT, "gen", short_, c_)
            st_ = V.run_condition(sig, jobs_[c_], get_image, prefix_, b, BATCH[b], chunk=32, deadline=DEADLINE - 0.15 * 3600, log=log)
            d_ = V.load_chunks(prefix_, len(jobs_[c_]))
            have_ = d_["have"] if d_ is not None else np.zeros(len(sel_), bool)
            texts_ = d_["text"] if d_ is not None else [""] * len(sel_)
            golds_ = [it_by[r["qid"]]["golds"] for r in sel_]
            st_.update(n_vis_mean=float(np.nanmean(d_["n_vis"][have_])) if have_.any() else None,
                       refusal_rate=float(np.mean([V.is_refusal(texts_[i]) for i in np.where(have_)[0]])) if have_.any() else None,
                       anls_mean=float(np.mean([V.anls(texts_[i], golds_[i]) for i in np.where(have_)[0]])) if have_.any() else None,
                       n_nonfinite_rows=V.nonfinite_rows(d_) if d_ is not None else None)
            info_["conds"][c_] = st_
            log(f"  {c_}: {st_['n_done']}/{st_['n_total']} | {st_.get('sec_per_prompt') or 0:.2f} giây/câu | từ chối {st_['refusal_rate']} | ANLS {st_['anls_mean']}")
        info_["n_clipped_hidden"] = sig.n_clipped
        info_["gpu_peak_gib"] = gpu_peaks()
    except Exception as e_:
        import traceback
        info_["error"] = repr(e_)[:400]
        log("  LỖI:", traceback.format_exc()[-1500:])
    finally:
        for n_ in ("sig", "model", "procs"):
            globals().pop(n_, None)
        V.cleanup()
        if not DRY:
            purge_cache(mid)
    info_["minutes"] = round((time.time() - t_) / 60, 1)
    SUMMARY["vlm"][short_] = info_
    P.dump_json(os.path.join(OUT, "pilot_summary.json"), SUMMARY)
    tick(f"VLM {short_}", t_)
"""

CELL_FINAL = r"""# ước lượng giờ cho lượt chính, theo tốc độ đo được (mỗi mô hình riêng)
n_elig_test_ = 359 + 341                    # câu image-span + multi-span ở split test (bài 01, results/test_items.json)
s_all_ = SUMMARY.get("ocr", {}).get("by_source", {}).get("all", {})
n_elig_pilot_ = sum(SUMMARY.get("ocr", {}).get("by_source", {}).get(k, {}).get("n", 0) for k in ("image-span", "multi-span"))
use_rate_ = (s_all_.get("usable", 0) / n_elig_pilot_) if n_elig_pilot_ else None
n_eval_ = int(round(use_rate_ * n_elig_test_)) if use_rate_ is not None else None
EST = {"usable_rate_among_eligible": use_rate_, "n_eval_expected": n_eval_, "n_fit_assumed": 1000,
       "eval_conds": ["C0", "E1", "E2", "D1", "D2(512, tốc độ lấy trung bình C0 và D1)"], "fit_conds": ["C0", "E1", "D1"], "per_model_hours": {}}
for short_, info_ in SUMMARY.get("vlm", {}).items():
    sp_ = {c: (info_.get("conds", {}).get(c, {}) or {}).get("sec_per_prompt") for c in CONDS}
    if n_eval_ and all(sp_.get(c) for c in CONDS):
        sp_["D2"] = (sp_["C0"] + sp_["D1"]) / 2.0
        EST["per_model_hours"][short_] = round(P.estimate_hours(sp_, n_eval_, 1000, ("C0", "E1", "E2", "D1", "D2"), ("C0", "E1", "D1")), 2)
SUMMARY["main_run_estimate"] = EST
SUMMARY["timing_seconds"] = TIMING
SUMMARY["total_hours"] = round((time.time() - T0) / 3600, 2)
P.dump_json(os.path.join(OUT, "pilot_summary.json"), SUMMARY)
log("ƯỚC LƯỢNG lượt chính:", json.dumps(EST, ensure_ascii=False))
log("XONG. Tổng", SUMMARY["total_hours"], "giờ. Tải thư mục", OUT, "(tab Output). Gửi Claude: pilot_summary.json và run_stdout.txt; điền audit/audit_sheet.csv.")
"""


def nb():
    cells = [("markdown", MD_HEAD), ("code", CELL_SETUP), ("code", CELL_INSTALL), ("code", cell_code()), ("code", CELL_DATA),
             ("code", CELL_CONFIG), ("code", CELL_OCR), ("code", CELL_AUDIT), ("code", CELL_VLM_FUNCS), ("code", CELL_VLM_RUN), ("code", CELL_FINAL)]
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


def code_cells():
    return [c for t, c in [("code", CELL_SETUP), ("code", CELL_INSTALL), ("code", cell_code()), ("code", CELL_DATA), ("code", CELL_CONFIG),
                           ("code", CELL_OCR), ("code", CELL_AUDIT), ("code", CELL_VLM_FUNCS), ("code", CELL_VLM_RUN), ("code", CELL_FINAL)]]


if __name__ == "__main__":
    import ast
    for c in code_cells():
        ast.parse(c)
    os.makedirs(os.path.join(ROOT, "notebooks"), exist_ok=True)
    p = os.path.join(ROOT, "notebooks", "01_pilot_kaggle.ipynb")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(nb(), f, ensure_ascii=False, indent=1)
    print("đã ghi", p, os.path.getsize(p), "byte")
