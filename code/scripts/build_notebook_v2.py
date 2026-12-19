"""Sinh notebook Kaggle của protocol v2 (docs/protocol_v2.md, khóa bước 1 ngày 2026-12-08).

Hiện có:
- T `notebooks/T_pilot_en.ipynb`: thăm dò tiếng Anh (mục 10), CHỈ ảnh PILOT của InfographicVQA validation.
  T1 chia + OCR/xóa luật tiếng Anh; T2 Qwen2.5-VL-7B fp16 (C0, E1, E2, Q0); T3 InternVL3-8B-hf và Idefics3-8B trên 16 câu;
  ảnh cho kiểm người 40 câu; cổng G3 (G1, G2 chấm ở máy sau kiểm người).
Các notebook E-M1…E-M7 viết sau bước khóa 2.

KHÔNG chạy T trước khi chủ dự án xác nhận điều khoản RRC (protocol v2 mục 2.1, mục 16).

Chạy: python -I -X utf8 scripts/build_notebook_v2.py ; chạy thử khô: python -I -X utf8 scripts/dryrun_v2_T.py
Notebook là bản SINH RA: sửa ở đây rồi sinh lại.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_notebook_main as BM  # noqa: E402
import build_notebook_pilot2 as B2  # noqa: E402

ROOT = BM.ROOT
SRC = os.path.join(ROOT, "src", "evabst")
MODS = {m: open(os.path.join(SRC, m + ".py"), encoding="utf-8").read() for m in ("erase", "pipeline", "vlmsig", "erase_lang", "vlmsig2")}
for m, s in MODS.items():
    assert "'''" not in s, f"{m}.py không được chứa ''' (nhúng trong chuỗi thô)"

sub = BM.sub
T_OUT = "nckh2_evabst_v2_T_pilot_en"

# ------------------------------------------------------------------ chung
CELL_SETUP = BM.CELL_SETUP
CELL_SETUP = CELL_SETUP.replace('"protocol": "docs/protocol_v1.md"', '"protocol": "docs/protocol_v2.md"')
CELL_SETUP = CELL_SETUP.replace('REPO = "duytranus/ViInfographicVQA"       # giấy phép dữ liệu CHƯA rõ: không phát hành lại ảnh',
                                'REPO_EN = "lmms-lab/DocVQA"; CONFIG_EN = "InfographicVQA"; SPLIT_EN = "validation"   # protocol v2 mục 2.1; không phát hành lại ảnh')
assert 'REPO_EN = "lmms-lab/DocVQA"' in CELL_SETUP and "protocol_v2.md" in CELL_SETUP
CELL_SETUP = CELL_SETUP.replace('TMP = "/tmp/evabst_main"', 'TMP = "/tmp/evabst_v2"')

CELL_INSTALL = BM.CELL_INSTALL.replace('(protocol v1 mục 3)', '(protocol v2 mục 2.3)')
CELL_INSTALL = CELL_INSTALL.replace('log("môi trường:", ENV)',
                                    'if not DRY:\n    ENV["pyarrow"] = _v("pyarrow"); ENV["huggingface_hub"] = _v("huggingface_hub")\n'
                                    'log("môi trường:", ENV)', 1)
assert 'ENV["pyarrow"]' in CELL_INSTALL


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
import erase as E, pipeline as P, vlmsig as V, erase_lang as L, vlmsig2 as V2
for mod_ in (E, P, V, L, V2):
    importlib.reload(mod_)
L.set_lang("en")                       # protocol v2 mục 2.3: luật tách, từ chung đầu cụm, từ dừng tiếng Anh (cả xóa lẫn EM)
assert L.get_lang() == "en" and E._SPLIT_PARTS.pattern == L.SPLIT_EN.pattern
SUMMARY["erase_lang"] = L.config_snapshot("en")
SUMMARY["code_sha256"] = {m_: hashlib.sha256(s_.encode("utf-8")).hexdigest() for m_, s_ in SRCS.items()}
V.MAX_NEW = 32
log("đã nạp erase, pipeline, vlmsig, erase_lang, vlmsig2 | ngôn ngữ xóa:", L.get_lang(), "| prompt en:", repr(V2.PROMPT_EN[:60]))
""")
    return "".join(parts)


# ------------------------------------------------------------------ T1: chia và dữ liệu PILOT
CELL_SPLIT = r"""t_ = time.time()
import PIL.Image, io
SPLIT_SEED = 20261208                    # protocol v2 mục 2.1
N_PILOT, N_FIT = 60, 200                 # EVAL = phần còn lại (240 nếu đủ 500 ảnh)
def px_sha(im):
    # mã băm điểm ảnh RGB, như v1 (để lượt sau kiểm ảnh dựng lại)
    a_ = np.ascontiguousarray(np.asarray(im.convert("RGB")))
    return hashlib.sha256(str(a_.shape).encode() + a_.tobytes()).hexdigest()
# chỉ đọc cột questionId và image_url của MỌI dòng (protocol v2 mục 2.1, thứ tự đọc dữ liệu)
if DRY:
    PQ_FILES = DRY_PQ_FILES
    def read_cols(path, cols, urls=None):
        return DRY_READ(path, cols, urls)
else:
    from huggingface_hub import hf_hub_download, list_repo_files
    import pyarrow.parquet as pq
    _files = list_repo_files(REPO_EN, repo_type="dataset")
    PQ_FILES = sorted(f for f in _files if f.startswith(CONFIG_EN + "/") and os.path.basename(f).startswith(SPLIT_EN) and f.endswith(".parquet"))
    log("tệp parquet", CONFIG_EN, SPLIT_EN, ":", PQ_FILES)
    assert PQ_FILES, f"không thấy tệp parquet {CONFIG_EN}/{SPLIT_EN}* trong {REPO_EN}"
    _LOCAL_PQ = {}
    def read_cols(path, cols, urls=None):
        if path not in _LOCAL_PQ:
            _LOCAL_PQ[path] = hf_hub_download(REPO_EN, path, repo_type="dataset")
        flt_ = [("image_url", "in", sorted(urls))] if urls is not None else None
        tb_ = pq.read_table(_LOCAL_PQ[path], columns=list(cols), filters=flt_)
        return tb_.to_pylist()
id_rows = []
for f_ in PQ_FILES:
    rs_ = read_cols(f_, ["questionId", "image_url"])
    assert all(set(r) == {"questionId", "image_url"} for r in rs_), "đọc thừa cột ở bước chia"
    id_rows += rs_
def base_of(u):
    return os.path.basename(str(u).split("?")[0])
url_by_base = {}
for r_ in id_rows:
    url_by_base.setdefault(base_of(r_["image_url"]), set()).add(str(r_["image_url"]))
# Một tên tệp có thể ứng với nhiều image_url (ảnh khác nguồn, có thể là cùng một ảnh đăng lại). Protocol v2 mục 2.1 chia theo TÊN TỆP,
# nên mọi ảnh cùng tên rơi vào CÙNG một phần (không rò giữa các phần). Mỗi image_url vẫn là một ảnh riêng, có mã riêng img_id (thêm 2026-12-08
# sau lần chạy T đầu dừng ở bước chia; lúc đó chưa đọc đáp án nào).
clash_ = {b: sorted(u) for b, u in url_by_base.items() if len(u) > 1}
def img_id(u):
    b_ = base_of(u)
    if len(url_by_base[b_]) == 1:
        return b_
    root_, ext_ = os.path.splitext(b_)
    return f"{root_}__{hashlib.sha256(str(u).encode('utf-8')).hexdigest()[:8]}{ext_}"
names_sorted = sorted(url_by_base)
SPLIT_SHA = hashlib.sha256(("\n".join(names_sorted) + "\n").encode("utf-8")).hexdigest()
order_ = list(names_sorted)
random.Random(SPLIT_SEED).shuffle(order_)
SPLIT = {"pilot": order_[:N_PILOT], "fit": order_[N_PILOT:N_PILOT + N_FIT], "eval": order_[N_PILOT + N_FIT:]}
assert len(SPLIT["eval"]) > 0 and not (set(SPLIT["pilot"]) & set(SPLIT["fit"])) and not (set(SPLIT["fit"]) & set(SPLIT["eval"]))
SPLIT_IMAGES = {k: sorted(img_id(u) for b in v for u in url_by_base[b]) for k, v in SPLIT.items()}
SUMMARY["split"] = {"repo": REPO_EN, "config": CONFIG_EN, "split": SPLIT_EN, "files": PQ_FILES, "n_rows": len(id_rows),
                    "n_questionId_unique": len({str(r["questionId"]) for r in id_rows}), "n_images": len(names_sorted),
                    "sha256_sorted_basenames": SPLIT_SHA, "sha256_definition": "sha256(utf8('\\n'.join(sorted basenames) + '\\n'))",
                    "seed": SPLIT_SEED, "sizes": {k: len(v) for k, v in SPLIT.items()},
                    "n_image_urls": sum(len(u) for u in url_by_base.values()), "sizes_images": {k: len(v) for k, v in SPLIT_IMAGES.items()},
                    "basename_clashes": clash_}
P.dump_json(os.path.join(OUT, "split_v2_en.json"), {"sha256_sorted_basenames": SPLIT_SHA, "seed": SPLIT_SEED, **SPLIT,
                                                    "images": SPLIT_IMAGES, "basename_clashes": clash_})
log("chia:", json.dumps(SUMMARY["split"], ensure_ascii=False))
if len(names_sorted) != 500:
    SUMMARY["notes"].append(f"số ảnh validation là {len(names_sorted)}, không phải 500 (V1): EVAL = {len(SPLIT['eval'])} ảnh")
tick("T1 chia", t_)
"""

CELL_PILOT_DATA = r"""t_ = time.time()
from collections import Counter
TYPE_KEYS = ("image-span", "multi-span", "question-span", "non-extractive")
# Bản lmms-lab ghi loại Image-span của bài báo là "single span" (lần chạy T thứ hai, 2026-12-08: nhãn thô chỉ có single span,
# multi-span, question span, non-extractive; không có "image span"). Ánh xạ khai ở LOG và claims V15.
TYPE_ALIAS = {"single-span": "image-span"}
def norm_type(t):
    k_ = str(t).strip().lower().replace("_", "-").replace(" ", "-")
    return TYPE_ALIAS.get(k_, k_)
def source_of(types):
    # protocol v2 mục 2.1: cần image-span hoặc multi-span, không question-span, không non-extractive; có cả hai -> multi-span
    ts_ = {norm_type(t) for t in (types or [])}
    if not ts_ or ts_ & {"question-span", "non-extractive"}:
        return None
    if "multi-span" in ts_:
        return "multi-span"
    if "image-span" in ts_:
        return "image-span"
    return None
pilot_urls = {u for b in SPLIT["pilot"] for u in url_by_base[b]}
COLS = ["questionId", "question", "answers", "answer_type", "image", "image_url"]
prow = []
for f_ in PQ_FILES:
    prow += read_cols(f_, COLS, urls=pilot_urls)
assert all(base_of(r["image_url"]) in set(SPLIT["pilot"]) for r in prow), "đọc phải dòng ngoài PILOT"
IMG_DIR = os.path.join(TMP, "img_en")
os.makedirs(IMG_DIR, exist_ok=True)
local, bad_img = {}, []
for r_ in prow:
    b_ = img_id(r_["image_url"])
    if b_ in local or b_ in bad_img:
        continue
    im_d = r_["image"]
    try:
        raw_ = im_d["bytes"] if isinstance(im_d, dict) else im_d
        p_ = os.path.join(IMG_DIR, b_)
        with open(p_, "wb") as fh_:
            fh_.write(raw_)
        PIL.Image.open(p_).convert("RGB").size
        local[b_] = p_
    except Exception as e_:
        bad_img.append(b_)
        log("ảnh hỏng:", b_, repr(e_)[:120])
raw_types = Counter()
type_combo = Counter()
chk = {"n_rows": len(prow), "answer_type_empty": 0, "answers_empty": 0, "unknown_types": Counter()}
items = []
seen = set()
for i, r_ in enumerate(prow):
    types_ = list(r_.get("answer_type") or [])
    for t in types_:
        raw_types[str(t)] += 1
        if norm_type(t) not in TYPE_KEYS:
            chk["unknown_types"][str(t)] += 1
    type_combo["+".join(sorted(norm_type(t) for t in types_)) or "(rỗng)"] += 1
    if not types_:
        chk["answer_type_empty"] += 1
    golds_ = [str(a) for a in (r_.get("answers") or []) if str(a).strip()]
    if not golds_:
        chk["answers_empty"] += 1
    src_ = source_of(types_)
    b_ = img_id(r_["image_url"])
    if src_ is None or not golds_ or b_ not in local:
        continue
    qid = str(r_["questionId"])
    assert qid not in seen, f"questionId trùng: {qid}"
    seen.add(qid)
    items.append({"qid": qid, "group": b_, "image": local[b_], "q": str(r_["question"]), "golds": golds_,
                  "answer_source": src_, "answer_type_raw": [str(t) for t in types_]})
items.sort(key=lambda it: (it["group"], it["qid"]))
chk["unknown_types"] = dict(chk["unknown_types"])
assert not chk["unknown_types"], f"nhãn answer_type lạ: {chk['unknown_types']} (sửa TYPE_ALIAS, ghi LOG, rồi chạy lại)"
SUMMARY["pilot_data"] = {"n_images": len(SPLIT_IMAGES["pilot"]), "n_basenames": len(SPLIT["pilot"]), "n_images_loaded": len(local), "bad_images": bad_img, **chk,
                         "answer_type_raw": dict(raw_types), "answer_type_combos": dict(type_combo.most_common()),
                         "n_items_eligible": len(items), "by_source": dict(Counter(it["answer_source"] for it in items))}
P.dump_json(os.path.join(OUT, "items.json"), [{k: v for k, v in it.items() if k != "image"} for it in items])
P.dump_json(os.path.join(OUT, "pilot_items.json"), [{k: v for k, v in it.items() if k != "image"} for it in items])
log("PILOT:", json.dumps(SUMMARY["pilot_data"], ensure_ascii=False))
tick("T1 dữ liệu PILOT", t_)
"""

CELL_OCR_ERASE = BM.CELL_OCR_ERASE
for old, new in (
        ('READER = easyocr.Reader(["vi"], gpu=torch.cuda.is_available(), verbose=False)',
         'READER = easyocr.Reader(["en"], gpu=torch.cuda.is_available(), verbose=False)      # protocol v2 mục 2.3'),
        ('if time.time() > DEADLINE - 0.25 * 3600:', 'if time.time() > DEADLINE - 1.5 * 3600:           # giữ 1,5 giờ cho T2, T3'),
        ('            r_["e1_sha"], r_["e2_sha"] = px_sha(e1_), px_sha(e2_)\n',
         '            r_["e1_sha"], r_["e2_sha"] = px_sha(e1_), px_sha(e2_)\n'
         '            base_ = os.path.join(TMP, r_["qid"].replace("/", "_").replace("#", "_"))\n'
         '            e1_.save(base_ + "_E1.png"); e2_.save(base_ + "_E2.png")\n'
         '            IMG_PATHS[r_["qid"]] = {"orig": its_[0]["image"], "e1": base_ + "_E1.png", "e2": base_ + "_E2.png"}\n'),
        ('RECS, OCR_SEC, n_img_done, COMPLETE = [], [], 0, True\n', 'RECS, OCR_SEC, n_img_done, COMPLETE = [], [], 0, True\nIMG_PATHS = {}\nSEED = SEED_ERASE\n'),
        ('tick("OCR hai lượt, định vị, xóa bản 3, kiểm lại", t_)', 'SUMMARY["ocr"]["erase_seed"] = SEED\ntick("T1 OCR tiếng Anh, định vị, xóa bản 3, kiểm lại", t_)'),
):
    assert CELL_OCR_ERASE.count(old) == 1, old
    CELL_OCR_ERASE = CELL_OCR_ERASE.replace(old, new)
CELL_OCR_ERASE = "SEED_ERASE = 20261208                 # hạt giống đặt vùng đối chứng cho mọi tập tiếng Anh (= hạt giống chia)\n" + CELL_OCR_ERASE

CELL_USABLE = r"""us_ = [r for r in RECS if r["usable"]]
n_us_img_ = len({r["group"] for r in us_})
n_done_img_ = SUMMARY["ocr"]["n_images"]
rate_items_ = len(us_) / max(n_done_img_, 1)
rate_imgs_ = n_us_img_ / max(n_done_img_, 1)
N_EVAL_IMG = len(SPLIT_IMAGES["eval"])
SUMMARY["usable"] = {"n_items": len(us_), "n_images": n_us_img_, "n_images_processed": n_done_img_,
                     "by_source": {k: sum(1 for r in us_ if r["answer_source"] == k) for k in ("image-span", "multi-span")},
                     "rate_vs_eligible": len(us_) / max(len(RECS), 1)}
# protocol v2 mục 10, G3: ước EVAL theo tỷ lệ dùng được của PILOT (mỗi ảnh), nhân số ảnh EVAL
SUMMARY["gate_G3"] = {"est_eval_items": round(rate_items_ * N_EVAL_IMG, 1), "est_eval_images": round(rate_imgs_ * N_EVAL_IMG, 1),
                      "n_eval_images": N_EVAL_IMG, "rule": ">= 250 câu dùng được (protocol v2 mục 2.4, 10)",
                      "pass": bool(rate_items_ * N_EVAL_IMG >= 250)}
log("dùng được:", SUMMARY["usable"], "| G3:", SUMMARY["gate_G3"])
P.dump_json(os.path.join(OUT, "summary.json"), SUMMARY)
"""

CELL_AUDIT_T = r"""# protocol v2 mục 10: 40 câu PILOT cho kiểm người (cột A, B1, B2, C), rút ngẫu nhiên, hạt giống 20261213 (khai trong notebook trước khi chạy)
t_ = time.time()
usable_ = sorted([r for r in RECS if r["usable"]], key=lambda r: r["qid"])
aud_ = sorted(random.Random(20261213).sample(usable_, min(40, len(usable_))), key=lambda r: r["qid"])
AD = os.path.join(OUT, "audit")
os.makedirs(AD, exist_ok=True)
for r_ in aud_:
    nm_ = r_["qid"].replace("/", "_").replace("#", "_")
    p_ = IMG_PATHS[r_["qid"]]
    PIL.Image.open(p_["orig"]).convert("RGB").save(os.path.join(AD, nm_ + "_orig.jpg"), quality=88)   # chỉ để người xem, không phát hành
    PIL.Image.open(p_["e1"]).convert("RGB").save(os.path.join(AD, nm_ + "_E1.jpg"), quality=88)
    PIL.Image.open(p_["e2"]).convert("RGB").save(os.path.join(AD, nm_ + "_E2.jpg"), quality=88)
P.dump_json(os.path.join(AD, "audit_qids.json"), [r["qid"] for r in aud_])
SUMMARY["audit"] = {"n": len(aud_), "seed": 20261213, "dir": "audit/"}
log("ảnh kiểm người:", len(aud_), "câu -> dựng trang ở máy: python -I -X utf8 scripts/build_audit_view.py <thư mục đầu ra> <thư mục trang>")
tick("ảnh kiểm người", t_)
"""

# ------------------------------------------------------------------ VLM
CELL_VLM_FUNCS = B2.CELL_VLM_FUNCS + r"""
def make_procs_v2(mid, family, spec):
    # spec: mã ngân sách -> tham số họ (protocol v2 mục 4.2). Qwen: số token (max_pixels như mã v1);
    # InternVL: số ô tối đa (crop_to_patches, ô 448); Idefics3: N, longest_edge = N × 364.
    if DRY:
        return DRY_PROCS2(mid, family, spec)
    from transformers import AutoProcessor
    procs_, meta_ = {}, {}
    if family == "qwen":
        u_ = unit_of(AutoProcessor.from_pretrained(mid))
    for code_, val_ in spec.items():
        if family == "qwen":
            mp_ = V.pixels_for_budget(val_, u_)
            p_ = AutoProcessor.from_pretrained(mid, max_pixels=mp_)
            assert applied_max_pixels(p_) == mp_, f"max_pixels không được áp dụng: {applied_max_pixels(p_)} != {mp_}"
            meta_[code_] = {"max_pixels": mp_, "unit": u_}
        elif family == "internvl":
            p_ = AutoProcessor.from_pretrained(mid, crop_to_patches=True, min_patches=1, max_patches=int(val_))
            ip_ = p_.image_processor
            ip_.crop_to_patches, ip_.min_patches, ip_.max_patches = True, 1, int(val_)
            meta_[code_] = {"max_patches": int(ip_.max_patches), "crop_to_patches": bool(ip_.crop_to_patches),
                            "size": str(getattr(ip_, "size", None)), "class": type(ip_).__name__}
        elif family == "idefics3":
            le_ = int(val_) * 364
            p_ = AutoProcessor.from_pretrained(mid, size={"longest_edge": le_})
            ip_ = p_.image_processor
            ip_.size = {"longest_edge": le_}
            meta_[code_] = {"N": int(val_), "longest_edge": le_, "max_image_size": str(getattr(ip_, "max_image_size", None)),
                            "do_image_splitting": bool(getattr(ip_, "do_image_splitting", True)), "image_seq_len": getattr(p_, "image_seq_len", None),
                            "class": type(ip_).__name__}
        elif family == "gemma3":           # deviation V2-D1: val_ = số mảnh Pan & Scan tối đa; 0 = tắt (chỉ ảnh 896², 256 token)
            p_ = AutoProcessor.from_pretrained(mid)
            ip_ = p_.image_processor
            ip_.do_pan_and_scan = int(val_) > 0
            if int(val_) > 0:
                ip_.pan_and_scan_max_num_crops = int(val_)
                ip_.pan_and_scan_min_ratio_to_activate = 1.0
            meta_[code_] = {"max_crops": int(val_), "do_pan_and_scan": bool(getattr(ip_, "do_pan_and_scan", None)),
                            "pan_and_scan_max_num_crops": getattr(ip_, "pan_and_scan_max_num_crops", None),
                            "pan_and_scan_min_ratio_to_activate": getattr(ip_, "pan_and_scan_min_ratio_to_activate", None),
                            "pan_and_scan_min_crop_size": getattr(ip_, "pan_and_scan_min_crop_size", None),
                            "image_seq_length": getattr(p_, "image_seq_length", None), "class": type(ip_).__name__}
        elif family == "pixtral":          # deviation V2-D1, dự phòng thứ hai: val_ = longest_edge (điểm ảnh); patch 16
            p_ = AutoProcessor.from_pretrained(mid, size={"longest_edge": int(val_)})
            ip_ = p_.image_processor
            ip_.size = {"longest_edge": int(val_)}
            meta_[code_] = {"longest_edge": int(val_), "size": str(getattr(ip_, "size", None)),
                            "patch_size": getattr(p_, "patch_size", None), "class": type(ip_).__name__}
        else:
            raise ValueError(family)
        procs_[code_] = p_
    return procs_, meta_

def check_fp16(model, sig, jobs16, budget):
    # protocol v2 mục 4.5: 16 câu C0, bf16 rồi ép tham số sang fp16; dừng mô hình (ghi deviation) nếu
    # >1% hàng không hữu hạn, trùng văn bản < 0,75, EM lệch > 3/16, hoặc n_clipped > 0 ở lớp 0,75. Mô hình để ở fp16 sau hàm này.
    ims_ = [get_image(j["image"]) for j in jobs16]
    qs_ = [j["q"] for j in jobs16]
    def run_():
        c0_ = sig.n_clipped_primary
        out_ = [sig.batch_safe(ims_[i:i + 2], qs_[i:i + 2], budget) for i in range(0, len(ims_), 2)]
        d_ = {"text": [t for o in out_ for t in o["text"]], **{k: np.concatenate([o[k] for o in out_]) for k in V.ARR_KEYS}}
        return d_, sig.n_clipped_primary - c0_
    ref_, _ = run_()
    if not DRY:
        import torch
        cast_params(model, torch.float16)
    new_, clip_ = run_()
    fin_rows_ = np.array([all(np.isfinite(np.asarray(new_[k][i], dtype=np.float32)).all() for k in V.ARR_KEYS) for i in range(len(qs_))])
    em_ = lambda d: [E.em_correct(t, j["golds"], j["src"]) for t, j in zip(d["text"], jobs16)]
    em_ref_, em_new_ = em_(ref_), em_(new_)
    ok_ = fin_rows_.all()
    H_ref_ = ref_["H"][:, V.LAYER_FRACS.index(V.PRIMARY_FRAC), :].astype(np.float32)
    H_new_ = new_["H"][:, V.LAYER_FRACS.index(V.PRIMARY_FRAC), :].astype(np.float32)
    info_ = {"reference": "bfloat16", "n": len(qs_), "budget": budget,
             "frac_nonfinite_rows": float(1 - fin_rows_.mean()),
             "spearman_mean_lp": V.spearman(new_["mean_lp"], ref_["mean_lp"]) if ok_ else float("nan"),
             "text_agreement": float(np.mean([a == b for a, b in zip(new_["text"], ref_["text"])])),
             "median_rel_l2_h75": float(np.median(np.linalg.norm(H_new_ - H_ref_, axis=-1) / np.maximum(np.linalg.norm(H_ref_, axis=-1), 1e-6))) if ok_ else float("nan"),
             "em_bf16": int(sum(em_ref_)), "em_fp16": int(sum(em_new_)), "n_clipped_primary_fp16": int(clip_)}
    stop_ = []
    if info_["frac_nonfinite_rows"] > 0.01:
        stop_.append("không hữu hạn > 1%")
    if info_["text_agreement"] < 0.75:
        stop_.append("trùng văn bản < 0,75")
    if abs(info_["em_bf16"] - info_["em_fp16"]) > 3:
        stop_.append("EM lệch > 3/16")
    if info_["n_clipped_primary_fp16"] > 0:
        stop_.append("n_clipped > 0 ở lớp 0,75")
    info_["stop_conditions"] = stop_
    info_["pass"] = not stop_
    return info_

def describe_cond(d, jobs, refusal):
    # chỉ mô tả (protocol v2 mục 10: không tính AUROC trên thăm dò)
    if d is None:
        return None
    m_ = d["have"]
    txt_ = [t for t, h in zip(d["text"], m_) if h]
    js_ = [j for j, h in zip(jobs, m_) if h]
    return {"n": int(m_.sum()), "refusal_rate": float(np.mean([refusal(t) for t in txt_])) if txt_ else None,
            "em": float(np.mean([E.em_correct(t, j["golds"], j["src"]) for t, j in zip(txt_, js_)])) if txt_ else None,
            "anls": float(np.mean([V.anls(t, j["golds"]) for t, j in zip(txt_, js_)])) if txt_ else None,
            "n_vis_median": float(np.median(d["n_vis"][m_])) if m_.any() else None,
            "n_vis_min": float(d["n_vis"][m_].min()) if m_.any() else None, "n_vis_max": float(d["n_vis"][m_].max()) if m_.any() else None,
            "p_abst_median": float(np.median(d["p_abst"][m_])) if m_.any() else None,
            "n_nonfinite_rows": V.nonfinite_rows(d)}
"""

CELL_VLM_JOBS = r"""usable_ = sorted([r for r in RECS if r["usable"]], key=lambda r: r["qid"])
it_by = {it["qid"]: it for it in items}
def job(r, src):
    it_ = it_by[r["qid"]]
    return {"qid": r["qid"], "image": (IMG_PATHS[r["qid"]][src] if src else None), "q": it_["q"], "golds": it_["golds"], "src": it_["answer_source"]}
SUMMARY["vlm"] = {}
SUMMARY["vlm_order"] = "T2 Qwen2.5 trước, rồi T3 InternVL3, Idefics3"
P.dump_json(os.path.join(OUT, "vlm_items_pilot.json"), [r["qid"] for r in usable_])
"""

CELL_T2 = r"""# T2 (protocol v2 mục 10): Qwen2.5-VL-7B fp16 ở C0, E1, E2, Q0 trên mọi câu dùng được của PILOT; chỉ để bắt lỗi mã, kiểm cụm từ chối, đo tốc độ
t_ = time.time()
T2_MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
T2_CONDS = {"C0": ("orig", 1024), "E1": ("e1", 1024), "E2": ("e2", 1024), "Q0": (None, 0)}
T2_BATCH = {1024: 2, 0: 8}
sh_ = T2_MODEL.split("/")[-1]
info_ = SUMMARY["vlm"][sh_] = {"id": T2_MODEL, "family": "qwen", "lang": "en"}
try:
    model = load_vlm(T2_MODEL)
    procs, meta_ = make_procs_v2(T2_MODEL, "qwen", {256: 256, 512: 512, 1024: 1024})
    sig = V2.VLMSignals2(model, procs, "qwen", "en", max_new=32, log=log)
    info_.update(procs=meta_, tokens=sig.token_report(), load_minutes=round((time.time() - t_) / 60, 1))
    log("  token:", info_["tokens"])
    info_["fp16_check"] = check_fp16(model, sig, [job(r, "orig") for r in usable_[:16]], 1024)
    log("  kiểm fp16:", info_["fp16_check"])
    info_["conds"] = {}
    for c_, (src_, b_) in T2_CONDS.items():
        jobs_ = [job(r, src_) for r in usable_]
        prefix_ = os.path.join(OUT, "gen", sh_, f"pilot_{c_}")
        st_ = V.run_condition(sig, jobs_, get_image, prefix_, b_, T2_BATCH[b_], chunk=32, deadline=DEADLINE - 0.9 * 3600, log=log)
        st_["describe"] = describe_cond(V.load_chunks(prefix_, len(jobs_)), jobs_, V2.is_refusal_en)
        info_["conds"][c_] = st_
        log(f"  {c_}: {st_['n_done']}/{st_['n_total']} | {st_.get('sec_per_prompt') or 0:.2f} giây/câu | {st_['describe']}")
        P.dump_json(os.path.join(OUT, "summary.json"), SUMMARY)
    info_["n_clipped_hidden"], info_["n_clipped_primary"] = sig.n_clipped, sig.n_clipped_primary
    info_["gpu_peak_gib"] = gpu_peaks()
except Exception as e_:
    import traceback
    info_["error"] = traceback.format_exc()[-3000:]
    log("  LỖI T2:", info_["error"])
for n_ in ("sig", "model", "procs"):
    globals().pop(n_, None)
V.cleanup()
if not DRY:
    purge_cache(T2_MODEL)
P.dump_json(os.path.join(OUT, "summary.json"), SUMMARY)
tick("T2 Qwen2.5-VL-7B", t_)
"""

CELL_T3 = r"""# T3 (protocol v2 mục 10): InternVL3-8B-hf và Idefics3-8B trên 16 câu PILOT; đặt ngân sách, phân bố n_vis, trạng thái ẩn,
# token đầu cụm từ chối, fp16, tốc độ. Ba mức ngân sách CHỐT ở bước khóa 2 từ bảng n_vis ở đây.
T3_MODELS = globals().get("T3_MODELS_OVERRIDE") or [("OpenGVLab/InternVL3-8B-hf", "internvl", {256: 1, 512: 2, 1024: 4}, 1024),
                                                    ("HuggingFaceM4/Idefics3-8B-Llama3", "idefics3", {1: 1, 2: 2, 3: 3, 4: 4}, 4)]
T3_TARGETS = (256, 512, 1024)
T3_NAMES = globals().get("T3_NAMES", {})      # đường dẫn tải về -> tên ngắn (Gemma tải từ Kaggle Models)
T3_IDS = globals().get("T3_IDS", {})          # đường dẫn tải về -> mã mô hình ghi vào tóm tắt
T3_DISK_GB = globals().get("T3_DISK_GB", {})  # mô hình -> số GB đĩa trống tối thiểu trước khi tải
T3_LOCAL_DIRS = globals().get("T3_LOCAL_DIRS", set())   # thư mục tải về cần xóa sau khi dùng
jobs16_ = usable_[:16]
for mid_, fam_, spec_, high_ in T3_MODELS:
    if hours_left() < 0.4:
        SUMMARY["notes"].append(f"không đủ giờ cho {mid_}")
        log("  BỎ (hết giờ):", mid_)
        continue
    free_gb_ = shutil.disk_usage(os.path.expanduser("~")).free / 2**30
    if not DRY and free_gb_ < T3_DISK_GB.get(mid_, 0):
        SUMMARY["notes"].append(f"không đủ đĩa cho {mid_}: còn {free_gb_:.1f} GB, cần {T3_DISK_GB[mid_]} GB")
        log("  BỎ (thiếu đĩa):", mid_, round(free_gb_, 1), "GB")
        continue
    t_ = time.time()
    sh_ = T3_NAMES.get(mid_, mid_.split("/")[-1])
    info_ = SUMMARY["vlm"][sh_] = {"id": T3_IDS.get(mid_, mid_), "family": fam_, "lang": "en", "spec": {str(k): v for k, v in spec_.items()}, "high_code": high_}
    try:
        model = load_vlm(mid_)
        procs, meta_ = make_procs_v2(mid_, fam_, spec_)
        sig = V2.VLMSignals2(model, procs, fam_, "en", max_new=32, log=log)
        info_.update(procs={str(k): v for k, v in meta_.items()}, tokens=sig.token_report(), load_minutes=round((time.time() - t_) / 60, 1))
        log("  token:", info_["tokens"])
        info_["fp16_check"] = check_fp16(model, sig, [job(r, "orig") for r in jobs16_], high_)
        log("  kiểm fp16:", info_["fp16_check"])
        info_["conds"] = {}
        runs_ = [(f"C0_b{c}", "orig", c) for c in spec_] + [(f"E1_b{high_}", "e1", high_), (f"E2_b{high_}", "e2", high_), ("Q0", None, 0)]
        for name_, src_, b_ in runs_:
            jobs_ = [job(r, src_) for r in jobs16_]
            prefix_ = os.path.join(OUT, "gen", sh_, f"pilot16_{name_}")
            st_ = V.run_condition(sig, jobs_, get_image, prefix_, b_, 1 if b_ else 4, chunk=16, deadline=DEADLINE - 0.15 * 3600, log=log)
            d_ = V.load_chunks(prefix_, len(jobs_))
            st_["describe"] = describe_cond(d_, jobs_, V2.is_refusal_en)
            if d_ is not None and src_ is not None:
                st_["n_vis"] = d_["n_vis"][d_["have"]].tolist()
                if d_["have"].any():
                    st_["H_shape"] = list(d_["H"].shape)
                    st_["H_primary_absmax"] = float(np.abs(d_["H"][d_["have"], V.LAYER_FRACS.index(V.PRIMARY_FRAC)].astype(np.float32)).max())
            info_["conds"][name_] = st_
            log(f"  {sh_} {name_}: {st_['n_done']}/{st_['n_total']} | {st_.get('sec_per_prompt') or 0:.2f} giây/câu | n_vis trung vị {st_['describe'] and st_['describe']['n_vis_median']}")
            P.dump_json(os.path.join(OUT, "summary.json"), SUMMARY)
        # gợi ý ba mức: mã có n_vis trung vị gần mỗi mốc nhất (chỉ GỢI Ý; chốt ở bước khóa 2)
        med_ = {c: info_["conds"][f"C0_b{c}"]["describe"]["n_vis_median"] for c in spec_
                if info_["conds"][f"C0_b{c}"].get("describe") and info_["conds"][f"C0_b{c}"]["describe"]["n_vis_median"] is not None}
        info_["n_vis_median_by_code"] = {str(c): m for c, m in med_.items()}
        if fam_ in ("internvl", "gemma3"):   # ba mức CỐ ĐỊNH theo mã (InternVL: 1, 2, 4 ô; Gemma 3: 0, 2, 4 mảnh); chỉ đo n_vis
            info_["suggested_codes"] = {str(tg): (tg if tg in med_ else None) for tg in T3_TARGETS}
        else:                             # Idefics3: N có n_vis trung vị gần mỗi mốc nhất
            info_["suggested_codes"] = {str(tg): (min(med_, key=lambda c: abs(med_[c] - tg)) if med_ else None) for tg in T3_TARGETS}
        sg_ = [info_["suggested_codes"][str(tg)] for tg in T3_TARGETS]
        info_["suggested_distinct_increasing"] = bool(None not in sg_ and sg_ == sorted(set(sg_)) and len(set(sg_)) == 3)
        info_["n_clipped_hidden"], info_["n_clipped_primary"] = sig.n_clipped, sig.n_clipped_primary
        info_["gpu_peak_gib"] = gpu_peaks()
    except Exception as e_:
        import traceback
        info_["error"] = traceback.format_exc()[-3000:]
        log("  LỖI T3", sh_, ":", info_["error"])
    for n_ in ("sig", "model", "procs"):
        globals().pop(n_, None)
    V.cleanup()
    if not DRY:
        purge_cache(mid_)
        if mid_ in T3_LOCAL_DIRS:
            shutil.rmtree(mid_, ignore_errors=True)
    P.dump_json(os.path.join(OUT, "summary.json"), SUMMARY)
    tick(f"T3 {sh_}", t_)
"""

CELL_FINAL_T = r"""SUMMARY["gates"] = {"G1": "chấm ở máy sau kiểm người: A <= 6/40", "G2": "chấm ở máy sau kiểm người: C <= 2/40",
                    "G3": SUMMARY["gate_G3"]}
SUMMARY["complete"] = bool(SUMMARY["ocr"]["complete"] and not SUMMARY["pilot_data"]["bad_images"])
SUMMARY["timing_seconds"] = TIMING
SUMMARY["total_hours"] = round((time.time() - T0) / 3600, 2)
P.dump_json(os.path.join(OUT, "summary.json"), SUMMARY)
log("XONG. Tổng", SUMMARY["total_hours"], "giờ. Đầu ra:", OUT)
"""

MD_T = """# T: thăm dò tiếng Anh của protocol v2 (InfographicVQA validation, CHỈ ảnh PILOT)

Đề tài `vietnamese_infographic_evidence_abstention`, theo `docs/protocol_v2.md` mục 10 (khóa bước 1 ngày 2026-12-08).
**Đây là THĂM DÒ:** không kiểm giả thuyết nào, không tính AUROC.

**Điều kiện trước khi chạy:** chủ dự án đã mở rrc.cvc.uab.es/?ch=17, đọc điều khoản sử dụng InfographicVQA và xác nhận trong chat (protocol v2 mục 2.1).

**Notebook làm:**
- **T1 (chia):** đọc hai cột `questionId` và `image_url` của mọi dòng validation trong `lmms-lab/DocVQA` (cấu hình InfographicVQA).
  Chia theo tên tệp ảnh với hạt giống 20261208: PILOT 60, FIT 200, EVAL phần còn lại. Ghi SHA-256 của danh sách tên đã sắp.
- **T1 (dữ liệu):** chỉ đọc câu hỏi, đáp án, loại đáp án và ảnh của các dòng PILOT. Kiểm `answer_type` và `answers`.
- **T1 (xóa):** OCR EasyOCR 1.7.2 `en`, xóa bản 3 với luật tiếng Anh, kiểm lại.
- **T2:** Qwen2.5-VL-7B fp16 ở C0, E1, E2, Q0 trên mọi câu dùng được, kèm kiểm fp16 so với bf16 trên 16 câu.
- **T3:** InternVL3-8B-hf (tối đa 1, 2, 4 ô) và Idefics3-8B (longest_edge = N × 364, N = 1…4) trên 16 câu. Đo phân bố `n_vis` để chốt ngân sách ở bước khóa 2.
- Ảnh cho kiểm người 40 câu (thư mục `audit/`) và cổng G3.

**Cài đặt Kaggle:**
- GPU T4 x2.
- Internet On.
- Always use latest environment.
- Notebook riêng tư.
- Save & Run All (Commit). Ước khoảng 2 giờ; chốt 4 giờ.

**Tải về dữ liệu và mô hình (trên đĩa Kaggle, không về máy):**
- Parquet InfographicVQA validation: cỡ chưa đo, notebook ghi lại.
- Qwen2.5-VL-7B (~16 GB), InternVL3-8B-hf (~16 GB), Idefics3-8B-Llama3 (~17 GB). Mỗi mô hình xóa khỏi đĩa sau khi dùng.

**Đầu ra:** `nckh2_evabst_v2_T_pilot_en/`.
Tải về đặt ở `data/kaggle_out_v2/`. Gửi Claude `summary.json` và `run_stdout.txt`.
Ảnh trong `audit/` chỉ để bạn kiểm; không phát hành.
"""


def cells_T():
    setup = sub(CELL_SETUP, STAGE="v2_T_pilot_en", HOURS="4.0", OUT=T_OUT)
    return [setup, CELL_INSTALL, cell_code(), CELL_SPLIT, CELL_PILOT_DATA, CELL_OCR_ERASE, CELL_USABLE, CELL_AUDIT_T,
            CELL_VLM_FUNCS, CELL_VLM_JOBS, CELL_T2, CELL_T3, CELL_FINAL_T]


# ------------------------------------------------------------------ T3g: Gemma 3 4B thay Idefics3 (deviation V2-D1, 2026-12-08)
T3G_OUT = "nckh2_evabst_v2_T3g_gemma"
GEMMA_HANDLE = "google/gemma-3/transformers/gemma-3-4b-it"
CELL_T3G_PRE = r"""# deviation V2-D1 (docs/deviations_v2.md): Idefics3 trượt kiểm fp16 ở T lần 3; thay bằng Gemma 3 4B it, Pan & Scan.
# Tải từ Kaggle Models (chủ dự án đã bấm Request Access trên trang mô hình); không cần khóa Hugging Face.
t_ = time.time()
GEMMA_HANDLE = "{GEMMA_HANDLE}"
if DRY:
    GEMMA_DIR = "dry/gemma-3/transformers/gemma-3-4b-it/1"
else:
    # Phiên commit (không tương tác) không gắn được mô hình mới: phải gắn trước trong trình soạn (Add Input -> Models).
    # Tìm bản đã gắn dưới /kaggle/input trước; không thấy mới thử kagglehub.
    import glob as glob_
    cand_ = sorted(os.path.dirname(p_) for p_ in glob_.glob("/kaggle/input/**/config.json", recursive=True)
                   if "gemma-3-4b-it" in p_.lower() or "gemma-3/transformers/gemma-3-4b-it" in p_.lower())
    if cand_:
        GEMMA_DIR = cand_[-1]
    else:
        try:
            import kagglehub
            GEMMA_DIR = kagglehub.model_download(GEMMA_HANDLE)
        except Exception as e_:
            raise RuntimeError("Không thấy Gemma 3 dưới /kaggle/input và không tải được bằng kagglehub. Trong trình soạn notebook: "
                               "Add Input -> Models -> tìm 'gemma-3' (Google) -> Transformers -> gemma-3-4b-it -> Add, "
                               "rồi Save & Run All. Lỗi gốc: " + repr(e_)[:300])
SUMMARY["gemma_source"] = {"handle": GEMMA_HANDLE, "dir": str(GEMMA_DIR),
                           "files": sorted(os.listdir(GEMMA_DIR)) if os.path.isdir(GEMMA_DIR) else None}
log("Gemma 3:", SUMMARY["gemma_source"])
# Gemma: mã ngân sách -> số mảnh Pan & Scan tối đa (0 = tắt): mức thấp / giữa / cao.
# Pixtral-12B (dự phòng thứ hai, Apache 2.0, HF Hub, 25,4 GB): mã = longest_edge; chọn ba mã có n_vis trung vị gần 256/512/1024.
PIXTRAL_ID = "mistral-community/pixtral-12b"
T3_MODELS_OVERRIDE = [(GEMMA_DIR, "gemma3", {256: 0, 512: 2, 1024: 4}, 1024),
                      (PIXTRAL_ID, "pixtral", {384: 384, 512: 512, 640: 640, 768: 768, 896: 896}, 768)]
T3_NAMES = {GEMMA_DIR: "gemma-3-4b-it"}
T3_IDS = {GEMMA_DIR: "kaggle:" + GEMMA_HANDLE}
T3_DISK_GB = {PIXTRAL_ID: 30}
T3_LOCAL_DIRS = {GEMMA_DIR} if str(GEMMA_DIR).startswith(os.path.expanduser("~")) else set()
SUMMARY["vlm_order"] = "T3g: Gemma 3 4B it, rồi Pixtral-12B (16 câu PILOT mỗi mô hình)"
SUMMARY["selection_rule"] = ("deviation V2-D1: dùng Gemma 3 4B nếu đạt kiểm fp16 (mục 4.5) và EM C0 ở mức cao >= 0,15 trên 16 câu PILOT; "
                             "không thì Pixtral-12B nếu đạt cả hai; không thì bỏ ô A5/A6. Chốt ở bước khóa 2.")
tick("T3g tải Gemma 3", t_)
""".replace("{GEMMA_HANDLE}", GEMMA_HANDLE)

CELL_FINAL_T3G = r"""SUMMARY["complete"] = bool(SUMMARY["ocr"]["complete"] and not SUMMARY["pilot_data"]["bad_images"])
SUMMARY["timing_seconds"] = TIMING
SUMMARY["total_hours"] = round((time.time() - T0) / 3600, 2)
P.dump_json(os.path.join(OUT, "summary.json"), SUMMARY)
log("XONG. Tổng", SUMMARY["total_hours"], "giờ. Đầu ra:", OUT)
"""

MD_T3G = """# T3g: thăm dò Gemma 3 4B thay Idefics3 (protocol v2, deviation V2-D1)

Đề tài `vietnamese_infographic_evidence_abstention`. Idefics3-8B trượt kiểm fp16 ở T lần 3 (trùng văn bản 0,44 < 0,75).
Chủ dự án chọn thay bằng Gemma 3 4B (2026-12-08), theo thứ tự dự phòng ở protocol v2 mục 4.4. **Đây là THĂM DÒ:** không kiểm giả thuyết.

**Trước khi chạy:** mở https://www.kaggle.com/models/google/gemma-3, bấm **Request Access**, đọc và chấp nhận giấy phép Gemma
bằng đúng tài khoản Kaggle sẽ chạy notebook này. Rồi **gắn mô hình vào notebook**: trong trình soạn, Add Input → Models → tìm `gemma-3` (Google) → Transformers → `gemma-3-4b-it` → Add (phiên Save & Run All không tự gắn được mô hình mới). Notebook tìm Gemma ngay sau bước cài đặt: thiếu thì dừng ở phút đầu.

**Notebook làm:**
- Lặp lại T1 như notebook T (cùng hạt giống): chia, dữ liệu PILOT, OCR và xóa bản 3, tìm câu dùng được.
- Tải Gemma 3 4B it từ Kaggle Models (`google/gemma-3/transformers/gemma-3-4b-it`).
- Trên 16 câu PILOT dùng được đầu tiên: kiểm fp16 so với bf16 (mục 4.5), C0 ở ba mức (tắt Pan & Scan; tối đa 2 mảnh; tối đa 4 mảnh), E1, E2 ở mức cao, Q0. Đo `n_vis`.
- Rồi Pixtral-12B (`mistral-community/pixtral-12b`, Apache 2.0, tải từ Hugging Face Hub, 25,4 GB), dự phòng thứ hai: như trên, C0 ở longest_edge 384/512/640/768/896.
- Quy tắc chọn (ghi trước khi chạy): Gemma nếu đạt kiểm fp16 và EM C0 mức cao ≥ 0,15; không thì Pixtral nếu đạt cả hai; không thì bỏ ô A5/A6.
- Không chạy lại Qwen2.5 và InternVL3, không dựng lại ảnh kiểm người.

**Cài đặt Kaggle:** GPU T4 x2; Internet On; Always use latest environment; riêng tư; Save & Run All (Commit). Ước khoảng 1,5–2 giờ (OCR chiếm phần lớn); chốt 4 giờ.

**Đầu ra:** `nckh2_evabst_v2_T3g_gemma/`. Tải `results.zip` về Downloads rồi báo Claude.
"""


def cells_T3g():
    setup = sub(CELL_SETUP, STAGE="v2_T3g_gemma", HOURS="4.0", OUT=T3G_OUT)
    # CELL_T3G_PRE đứng ngay sau nạp mã: thiếu quyền Gemma thì dừng ở phút đầu, không đợi 48 phút OCR (lần chạy 2026-12-08 hỏng vì thế).
    return [setup, CELL_INSTALL, cell_code(), CELL_T3G_PRE, CELL_SPLIT, CELL_PILOT_DATA, CELL_OCR_ERASE, CELL_USABLE,
            CELL_VLM_FUNCS, CELL_VLM_JOBS, CELL_T3, CELL_FINAL_T3G]


NOTEBOOKS = {"T": ("T_pilot_en", MD_T, cells_T), "T3g": ("T3g_gemma_en", MD_T3G, cells_T3g)}


def nb(key):
    _, md, fn = NOTEBOOKS[key]
    cells = [("markdown", md)] + [("code", c) for c in fn()]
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
    for key, (name, _, fn) in NOTEBOOKS.items():
        for c in fn():
            ast.parse(c)
        p = os.path.join(ROOT, "notebooks", name + ".ipynb")
        with open(p, "w", encoding="utf-8") as f:
            json.dump(nb(key), f, ensure_ascii=False, indent=1)
        print("đã ghi", p, os.path.getsize(p), "byte")
        # bản một ô (cho trình soạn Script của Kaggle) và dòng khởi chạy nén có kiểm băm
        import base64
        import hashlib
        import zlib
        src = "".join(f"# ---------------- ô {i} ----------------\n{c}\n" for i, c in enumerate(fn()))
        ast.parse(src)
        p1 = os.path.join(ROOT, "notebooks", name + "_onecell.py")
        with open(p1, "w", encoding="utf-8", newline="\n") as f:
            f.write(src)
        sha = hashlib.sha256(src.encode("utf-8")).hexdigest()
        z = base64.b64encode(zlib.compress(src.encode("utf-8"), 9)).decode()
        with open(os.path.join(ROOT, "notebooks", name + "_launcher.txt"), "w", encoding="ascii", newline="\n") as f:
            f.write('import base64,zlib,hashlib;_s=zlib.decompress(base64.b64decode("' + z + '"));assert hashlib.sha256(_s).hexdigest()=="'
                    + sha + '";exec(compile(_s.decode("utf-8"),"' + name + '_onecell.py","exec"))')
        print("đã ghi", p1, "SHA-256", sha)
