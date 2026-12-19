"""Sinh các notebook Kaggle của LƯỢT CHÍNH protocol v2 (docs/protocol_v2.md mục 12), viết 2026-12-09 TRƯỚC bước khóa 2.

KHÔNG chạy notebook nào ở đây trước khi chủ dự án khóa bước 2 (protocol v2 mục 2.1: không đọc đáp án FIT/EVAL tiếng Anh trước khóa 2).

- E-M1  `notebooks/EM1_en_fit_erase`:  OCR + xóa bản 3 (luật tiếng Anh) trên FIT (en) = PILOT + FIT = 260 tên tệp (mục 2.1: PILOT gộp vào FIT sau khóa 2).
- E-M2  `notebooks/EM2_en_eval_erase`: như E-M1 trên EVAL (en), 240 tên tệp; cổng mục 2.4.
- E-M3  `notebooks/EM3_qwen25_en`:     Qwen2.5-VL-7B, en: FIT 5 điều kiện, EVAL 6 điều kiện, SC (mục 6), ảnh kiểm người EVAL (mục 8.9). Ô A1.
- E-M4  `notebooks/EM4_qwen3_en`:      Qwen3-VL-8B, en. Ô A2.
- E-M5a `notebooks/EM5a_internvl3_en`: InternVL3-8B-hf, en. Ô A3.
- E-M5b `notebooks/EM5b_internvl3_vi`: InternVL3-8B-hf, vi (ảnh và tọa độ v1). Ô A4.
- E-M6a `notebooks/EM6a_pixtral_en`:   Pixtral-12B (deviation V2-D1), en. Ô A5.
- E-M6b `notebooks/EM6b_pixtral_vi`:   Pixtral-12B, vi. Ô A6.
- E-M7  `notebooks/EM7_qwen_vi_d2`:    Qwen2.5-VL-7B và Qwen3-VL-8B, vi, chỉ D2 trên FIT (mô tả PC2 cho vi).
Mục 12 ghi E-M5, E-M6 là "en + vi" trong một lượt; ở đây tách thành hai lượt mỗi mô hình (a: en, b: vi) để mỗi lượt dưới 12 giờ
của một phiên Kaggle. Cấu hình hai nửa giống hệt nhau; kiểm fp16 vốn đã làm riêng cho từng bộ dữ liệu (mục 4.5).

Đầu vào gắn bằng Add Input > Notebooks: E-M3…E-M6a cần đầu ra E-M1, E-M2; E-M5b, E-M6b, E-M7 cần đầu ra M1, M2 của v1
(nckh2_evabst_main_fit_erase, nckh2_evabst_main_eval_erase). Notebook tìm đầu vào theo trường "stage" trong summary.json.

Chạy: python -I -X utf8 scripts/build_notebook_v2_main.py ; chạy thử khô (kèm phân tích): python -I -X utf8 scripts/dryrun_v2_main.py
Notebook là bản SINH RA: sửa ở đây rồi sinh lại.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_notebook_main as BM  # noqa: E402
import build_notebook_v2 as BV  # noqa: E402

ROOT = BM.ROOT
sub = BM.sub
SPLIT_SHA_LOCKED = "06745bf851d3aa52e46c8863103df2b78774b7b7bb5c36182f6d4a739647c51a"   # thăm dò T lần 2 và 3 (mục 13)

STAGE_EN = {"fit": "v2_en_fit_erase", "eval": "v2_en_eval_erase"}
STAGE_VI = {"fit": "fit_erase", "eval": "eval_erase"}                                      # đầu ra M1, M2 của v1
OUT_EN = {"fit": "nckh2_evabst_v2_EM1_en_fit_erase", "eval": "nckh2_evabst_v2_EM2_en_eval_erase"}

# ------------------------------------------------------------------ E-M1, E-M2: OCR + xóa tiếng Anh
CELL_SPLIT_CHECK = r"""# mục 2.1 và 13: danh sách tên tệp phải trùng danh sách đã băm ở thăm dò T (khóa 2)
SPLIT_SHA_LOCKED = "@@SHA@@"
SUMMARY["split_sha_locked"] = SPLIT_SHA_LOCKED
if not DRY:
    assert SPLIT_SHA == SPLIT_SHA_LOCKED, f"mã băm danh sách ảnh {SPLIT_SHA} khác bản khóa {SPLIT_SHA_LOCKED}: DỪNG"
SET_NAME = "@@SETNAME@@"
SET_KEYS = @@SETKEYS@@                  # E-M1: PILOT gộp vào FIT (mục 2.1); E-M2: EVAL
"""

# dữ liệu của tập: đúng logic CELL_PILOT_DATA của notebook T (đã chạy), đổi phạm vi từ PILOT sang SET_KEYS, ghi thêm image_url
CELL_SET_DATA = BV.CELL_PILOT_DATA
for old, new in (
        ('pilot_urls = {u for b in SPLIT["pilot"] for u in url_by_base[b]}',
         'set_bases_ = [b for k_ in SET_KEYS for b in SPLIT[k_]]\npilot_urls = {u for b in set_bases_ for u in url_by_base[b]}'),
        ('assert all(base_of(r["image_url"]) in set(SPLIT["pilot"]) for r in prow), "đọc phải dòng ngoài PILOT"',
         'assert all(base_of(r["image_url"]) in set(set_bases_) for r in prow), "đọc phải dòng ngoài tập " + SET_NAME'),
        ('"answer_source": src_, "answer_type_raw": [str(t) for t in types_]})',
         '"answer_source": src_, "answer_type_raw": [str(t) for t in types_], "image_url": str(r_["image_url"])})'),
        ('SUMMARY["pilot_data"] = {"n_images": len(SPLIT_IMAGES["pilot"]), "n_basenames": len(SPLIT["pilot"]),',
         'SUMMARY["set_data"] = {"set": SET_NAME, "split_keys": SET_KEYS, "n_images": sum(len(SPLIT_IMAGES[k_]) for k_ in SET_KEYS), "n_basenames": len(set_bases_),'),
        ('P.dump_json(os.path.join(OUT, "pilot_items.json"), [{k: v for k, v in it.items() if k != "image"} for it in items])\n', ''),
        ('log("PILOT:", json.dumps(SUMMARY["pilot_data"], ensure_ascii=False))\ntick("T1 dữ liệu PILOT", t_)',
         'P.dump_json(os.path.join(OUT, "image_urls.json"), {img_id(r_["image_url"]): str(r_["image_url"]) for r_ in prow})\n'
         'P.dump_json(os.path.join(OUT, "images.json"), sorted(local))\n'
         'log(SET_NAME, ":", json.dumps(SUMMARY["set_data"], ensure_ascii=False))\ntick("dữ liệu " + SET_NAME, t_)'),
):
    assert CELL_SET_DATA.count(old) == 1, old
    CELL_SET_DATA = CELL_SET_DATA.replace(old, new)

# OCR + xóa: ô của v1 (đã chạy ở M1, M2), đổi ngôn ngữ OCR và hạt giống như notebook T
CELL_OCR_ERASE_EN = BM.CELL_OCR_ERASE
for old, new in (
        ('READER = easyocr.Reader(["vi"], gpu=torch.cuda.is_available(), verbose=False)',
         'READER = easyocr.Reader(["en"], gpu=torch.cuda.is_available(), verbose=False)      # protocol v2 mục 2.3'),
        ('RECS, OCR_SEC, n_img_done, COMPLETE = [], [], 0, True\n', 'RECS, OCR_SEC, n_img_done, COMPLETE = [], [], 0, True\nSEED = SEED_ERASE\n'),
        ('tick("OCR hai lượt, định vị, xóa bản 3, kiểm lại", t_)', 'SUMMARY["ocr"]["erase_seed"] = SEED\ntick("OCR tiếng Anh, định vị, xóa bản 3, kiểm lại", t_)'),
):
    assert CELL_OCR_ERASE_EN.count(old) == 1, old
    CELL_OCR_ERASE_EN = CELL_OCR_ERASE_EN.replace(old, new)
CELL_OCR_ERASE_EN = ("SEED_ERASE = 20261208                 # hạt giống vùng đối chứng cho mọi tập tiếng Anh (= hạt giống chia), như thăm dò T\n"
                     + CELL_OCR_ERASE_EN)

CELL_FINAL_ERASE_EN = r"""us_ = [r for r in RECS if r["usable"]]
n_us_img_ = len({r["group"] for r in us_})
SUMMARY["usable"] = {"n_items": len(us_), "n_images": n_us_img_,
                     "by_source": {k: sum(1 for r in us_ if r["answer_source"] == k) for k in ("image-span", "multi-span")}}
SUMMARY["complete"] = bool(SUMMARY["ocr"]["complete"] and not SUMMARY["set_data"]["bad_images"])
if SET_NAME == "eval":
    # protocol v2 mục 2.4: >= 250 câu trên >= 100 ảnh: đạt; 150–249 câu: chạy được nhưng phải ghi deviation "giảm lực kiểm định"
    # trước khi chạy VLM trên EVAL (notebook VLM đòi ALLOW_REDUCED_POWER = True); < 150 câu: dừng, thiết kế lại.
    # Đủ 250 câu mà dưới 100 ảnh: xếp vào "reduced" (cách đọc ghi ở bước khóa 2).
    st_ = "pass" if (len(us_) >= 250 and n_us_img_ >= 100) else ("reduced" if len(us_) >= 150 else "fail")
    SUMMARY["gate_eval_v2"] = {"status": st_, "n_items": len(us_), "n_images": n_us_img_, "complete": SUMMARY["complete"],
                               "rule": "protocol v2 mục 2.4: >= 250 câu trên >= 100 ảnh; 150–249 giảm lực (deviation); < 150 dừng"}
    log("CỔNG EVAL (en):", SUMMARY["gate_eval_v2"])
SUMMARY["timing_seconds"] = TIMING
SUMMARY["total_hours"] = round((time.time() - T0) / 3600, 2)
P.dump_json(os.path.join(OUT, "summary.json"), SUMMARY)
log("dùng được:", len(us_), "câu trên", n_us_img_, "ảnh | tóm tắt:", json.dumps(SUMMARY["ocr"]["by_source"].get("all"), ensure_ascii=False))
log("XONG. Tổng", SUMMARY["total_hours"], "giờ. Đầu ra:", OUT)
"""


def cells_erase(set_name):
    setup = sub(BV.CELL_SETUP, STAGE=STAGE_EN[set_name], HOURS="6.0", OUT=OUT_EN[set_name])
    chk = sub(CELL_SPLIT_CHECK, SHA=SPLIT_SHA_LOCKED, SETNAME=set_name,
              SETKEYS=json.dumps(["pilot", "fit"] if set_name == "fit" else ["eval"]))
    return [setup, BV.CELL_INSTALL, BV.cell_code(), BV.CELL_SPLIT, chk, CELL_SET_DATA, CELL_OCR_ERASE_EN, CELL_FINAL_ERASE_EN]


# ------------------------------------------------------------------ VLM
CELL_PXSHA = r"""import PIL.Image
def px_sha(im):
    # mã băm điểm ảnh RGB, như v1 và thăm dò T
    a_ = np.ascontiguousarray(np.asarray(im.convert("RGB")))
    return hashlib.sha256(str(a_.shape).encode() + a_.tobytes()).hexdigest()
class StopModel(Exception):
    pass
"""

CELL_VLM_CONFIG = r"""REPO = "duytranus/ViInfographicVQA"       # ảnh tiếng Việt (v1); giấy phép dữ liệu CHƯA rõ: không phát hành lại ảnh
MODELS = json.loads(@@MODELS@@)
NEED_SETS = sorted({(ds_, set_) for m_ in MODELS for ds_ in m_["runs"] for set_ in ("fit", "eval")
                    if any(s_ == set_ for s_, _ in m_["runs"][ds_]) or set_ == "fit"})      # FIT luôn cần (kiểm fp16 trên FIT)
DATASETS = sorted({ds_ for ds_, _ in NEED_SETS})
ALLOW_REDUCED_POWER = bool(globals().get("ALLOW_REDUCED_POWER", False))   # chỉ đặt True sau khi đã ghi deviation (mục 2.4)
SUMMARY["models_config"] = MODELS
SUMMARY["need_sets"] = [list(x) for x in NEED_SETS]
log("cấu hình:", json.dumps(MODELS, ensure_ascii=False))
"""

CELL_EN_READER = r"""# ảnh InfographicVQA: đọc lại từ parquet, CHỈ hai cột image và image_url của các ảnh cần
if DRY:
    PQ_FILES = DRY_PQ_FILES
    def read_cols(path, cols, urls=None):
        return DRY_READ(path, cols, urls)
else:
    from huggingface_hub import hf_hub_download, list_repo_files
    import pyarrow.parquet as pq
    _files = list_repo_files(REPO_EN, repo_type="dataset")
    PQ_FILES = sorted(f for f in _files if f.startswith(CONFIG_EN + "/") and os.path.basename(f).startswith(SPLIT_EN) and f.endswith(".parquet"))
    assert PQ_FILES, f"không thấy tệp parquet {CONFIG_EN}/{SPLIT_EN}* trong {REPO_EN}"
    _LOCAL_PQ = {}
    def read_cols(path, cols, urls=None):
        if path not in _LOCAL_PQ:
            _LOCAL_PQ[path] = hf_hub_download(REPO_EN, path, repo_type="dataset")
        flt_ = [("image_url", "in", sorted(urls))] if urls is not None else None
        return pq.read_table(_LOCAL_PQ[path], columns=list(cols), filters=flt_).to_pylist()
def fetch_en_images(url_of):
    # url_of: img_id -> image_url (image_urls.json của E-M1/E-M2). Trả img_id -> đường dẫn cục bộ.
    by_url_ = {u: i for i, u in url_of.items()}
    assert len(by_url_) == len(url_of), "hai img_id chung một image_url"
    d_ = os.path.join(TMP, "img_en")
    os.makedirs(d_, exist_ok=True)
    local_ = {}
    for f_ in PQ_FILES:
        for r_ in read_cols(f_, ["image", "image_url"], urls=set(by_url_)):
            i_ = by_url_[str(r_["image_url"])]
            if i_ in local_:
                continue
            raw_ = r_["image"]["bytes"] if isinstance(r_["image"], dict) else r_["image"]
            p_ = os.path.join(d_, i_)
            with open(p_, "wb") as fh_:
                fh_.write(raw_)
            local_[i_] = p_
    return local_
"""

CELL_VLM_INPUTS_V2 = r"""t_ = time.time()
import PIL.Image
import hashlib
import numpy as np
STAGES = {("en", "fit"): "@@STEN_FIT@@", ("en", "eval"): "@@STEN_EVAL@@", ("vi", "fit"): "@@STVI_FIT@@", ("vi", "eval"): "@@STVI_EVAL@@"}
CHECK_MODS = {"en": ("erase", "pipeline", "erase_lang"), "vi": ("erase", "pipeline")}   # chỉ mã dùng để xóa phải trùng; mã VLM chỉ ghi băm (vi: mã v1)
def find_stage(stage):
    cand_ = []
    for h_ in sorted(glob.glob(os.path.join(INPUT, "**", "summary.json"), recursive=True)):
        try:
            st_ = json.load(open(h_, encoding="utf-8")).get("stage")
        except Exception:
            continue
        if st_ == stage and os.path.exists(os.path.join(os.path.dirname(h_), "erase_records.json")):
            cand_.append(os.path.dirname(h_))
    if len(cand_) != 1:
        lst_ = [r_ + " | " + ", ".join(sorted(f_)[:8]) for r_, _, f_ in os.walk(INPUT) if r_[len(INPUT):].count(os.sep) <= 4]
        log("NỘI DUNG " + INPUT + ":\n" + "\n".join(lst_[:120]))
    assert len(cand_) == 1, f"tìm thấy {len(cand_)} đầu ra có stage = {stage} (cần đúng 1): gắn notebook tạo ra nó bằng Add Input > Notebooks"
    return cand_[0]
SETS = {}
for (ds_, set_) in NEED_SETS:
    d_ = find_stage(STAGES[(ds_, set_)])
    S_ = json.load(open(os.path.join(d_, "summary.json"), encoding="utf-8"))
    for m_ in CHECK_MODS[ds_]:
        got_ = open(os.path.join(d_, "code", m_ + ".py"), encoding="utf-8").read()
        assert got_ == SRCS[m_], f"mã {m_}.py của {STAGES[(ds_, set_)]} khác mã nhúng ở notebook này (protocol v2 mục 13)"
    SUMMARY.setdefault("input_code_sha256", {})[f"{ds_}_{set_}"] = {os.path.basename(f_)[:-3]: hashlib.sha256(open(f_, "rb").read()).hexdigest()
                                                                    for f_ in sorted(glob.glob(os.path.join(d_, "code", "*.py")))}
    recs_ = json.load(open(os.path.join(d_, "erase_records.json"), encoding="utf-8"))
    its_ = {it["qid"]: it for it in json.load(open(os.path.join(d_, "items.json"), encoding="utf-8"))}
    us_ = sorted([r for r in recs_ if r["usable"]], key=lambda r: r["qid"])          # protocol v2 mục 4.5, 6: sắp theo qid
    assert S_.get("complete", S_.get("ocr", {}).get("complete")), f"{STAGES[(ds_, set_)]}: OCR chưa xong hết ảnh hoặc có ảnh hỏng"
    urls_ = json.load(open(os.path.join(d_, "image_urls.json"), encoding="utf-8")) if ds_ == "en" else None
    SETS[(ds_, set_)] = {"dir": d_, "summary": S_, "recs": us_, "items": its_, "urls": urls_}
    log(f"{ds_} {set_}: {d_} | dùng được {len(us_)}")
for ds_ in DATASETS:
    if (ds_, "eval") in SETS:
        S_ = SETS[(ds_, "eval")]["summary"]
        if ds_ == "en":
            g_ = S_["gate_eval_v2"]
            assert g_["status"] == "pass" or (g_["status"] == "reduced" and ALLOW_REDUCED_POWER), \
                f"cổng EVAL (en) = {g_}: dừng (protocol v2 mục 2.4); 'reduced' cần ghi deviation rồi đặt ALLOW_REDUCED_POWER = True"
        else:
            assert S_["gate_eval"]["pass"], "cổng EVAL (vi) của v1 không đạt"
        fi_ = {r["group"] for r in SETS[(ds_, "fit")]["recs"]}
        ei_ = {r["group"] for r in SETS[(ds_, "eval")]["recs"]}
        assert not fi_ & ei_, f"{ds_}: FIT và EVAL chung {len(fi_ & ei_)} ảnh"
SUMMARY["inputs"] = {f"{k[0]}_{k[1]}": {"dir": v["dir"], "n_usable": len(v["recs"])} for k, v in SETS.items()}
# ảnh E1/E2: dựng lại từ ảnh gốc và tọa độ, kiểm mã băm điểm ảnh MỘT lần, rồi dựng lại khi cần (không lưu PNG: đỡ đĩa)
ERASE_SPEC, IMG = {}, {}
for (ds_, set_), S in SETS.items():
    if ds_ == "en":
        loc_ = fetch_en_images({g: S["urls"][g] for g in {r["group"] for r in S["recs"]}})
    else:
        loc_ = fetch_images({r["group"] for r in S["recs"]})
    bad_ = []
    for r in S["recs"]:
        if r["group"] not in loc_:
            bad_.append((r["qid"], "thiếu ảnh"))
            continue
        im_ = PIL.Image.open(loc_[r["group"]]).convert("RGB")
        if px_sha(im_) != r["orig_sha"]:
            bad_.append((r["qid"], "orig"))
            continue
        ab_, cb_ = [tuple(b) for b in r["answer_boxes"]], [tuple(b) for b in r["control_boxes"]]
        if px_sha(E.erase_boxes(im_, ab_)) != r["e1_sha"] or px_sha(E.erase_boxes(im_, cb_)) != r["e2_sha"]:
            bad_.append((r["qid"], "E1/E2"))
            continue
        k1_, k2_ = f"erase::{ds_}::{set_}::{r['qid']}::E1", f"erase::{ds_}::{set_}::{r['qid']}::E2"
        ERASE_SPEC[k1_], ERASE_SPEC[k2_] = (loc_[r["group"]], ab_), (loc_[r["group"]], cb_)
        IMG[(ds_, set_, r["qid"])] = {"orig": loc_[r["group"]], "e1": k1_, "e2": k2_}
    assert not bad_, f"{ds_} {set_}: {len(bad_)} ảnh dựng lại KHÔNG trùng mã băm, ví dụ {bad_[:3]}"
    P.dump_json(os.path.join(OUT, f"vlm_items_{ds_}_{set_}.json"), [r["qid"] for r in S["recs"]])
    log(f"{ds_} {set_}: dựng lại và kiểm mã băm {len(S['recs'])} câu: đạt")
class ImageCacheV2:
    # như ImageCache của v1, thêm khóa "erase::…": dựng E1/E2 từ ảnh gốc và tọa độ đã kiểm băm
    def __init__(self, size=16):
        from collections import OrderedDict
        self.size, self.c = size, OrderedDict()
    def __call__(self, key):
        if key is None:
            return None
        if key in self.c:
            self.c.move_to_end(key)
            return self.c[key]
        if key in ERASE_SPEC:
            o_, bx_ = ERASE_SPEC[key]
            im_ = E.erase_boxes(PIL.Image.open(o_).convert("RGB"), bx_)
        else:
            im_ = PIL.Image.open(key).convert("RGB")
        self.c[key] = im_
        if len(self.c) > self.size:
            self.c.popitem(last=False)
        return im_
get_image = ImageCacheV2()
tick("đầu vào và kiểm ảnh dựng lại", t_)
"""

CELL_VLM_RUN_V2 = r"""V.MAX_NEW = 32                            # protocol v2 mục 4.5: đặt cứng
BATCH_BY_LEVEL = @@BATCH@@
DATA_CONDS = ("C0", "E1", "E2", "D1", "D2", "Q0")
def conds_for(m_):
    lo_, mi_, hi_ = m_["codes"]
    return {"C0": ("orig", hi_), "E1": ("e1", hi_), "E2": ("e2", hi_), "D1": ("orig", lo_), "D2": ("orig", mi_), "Q0": (None, 0)}
def level_of(m_, b_):
    return "q0" if b_ == 0 else ("low", "mid", "high")[list(m_["codes"]).index(b_)]
def jobs_for(ds_, set_, src_):
    S = SETS[(ds_, set_)]
    return [{"qid": r["qid"], "image": (IMG[(ds_, set_, r["qid"])][src_] if src_ else None), "q": S["items"][r["qid"]]["q"],
             "golds": S["items"][r["qid"]]["golds"], "src": S["items"][r["qid"]]["answer_source"]} for r in S["recs"]]
def prompt_len(sig_, img_, q_, b_):
    inp_, _, nv_ = sig_._inputs([img_], [q_], b_)
    return [int(np.asarray(inp_["attention_mask"]).sum()), float(nv_[0])]
def step_audit(m_, sh_, ds_, sig, CONDS_, info_):
    # mục 8.9 (chỉ ô A1): ảnh kiểm người EVAL, 40 câu ngẫu nhiên (hạt giống 20261212) + mọi câu vẫn EM-đúng ở E1. Trang KHÔNG hiện đầu ra mô hình.
    if m_.get("audit") and ds_ == "en":
        S = SETS[("en", "eval")]
        qids_ = [r["qid"] for r in S["recs"]]
        d_ = V.load_chunks(os.path.join(OUT, "gen", sh_, "en_eval_E1"), len(qids_))
        assert d_ is not None and d_["have"].all(), "E1 trên EVAL chưa đủ: không dựng được mẫu kiểm"
        em_e1_ = [q for i, q in enumerate(qids_) if E.em_correct(d_["text"][i], S["items"][q]["golds"], S["items"][q]["answer_source"])]
        rng_ = random.Random(20261212)
        rand_ = rng_.sample(sorted(qids_), min(40, len(qids_)))
        aud_ = sorted(set(rand_) | set(em_e1_))
        rng_.shuffle(aud_)
        AD = os.path.join(OUT, "audit")
        os.makedirs(AD, exist_ok=True)
        for q in aud_:
            nm_ = q.replace("/", "_").replace("#", "_")
            p_ = IMG[("en", "eval", q)]
            get_image(p_["orig"]).save(os.path.join(AD, nm_ + "_orig.jpg"), quality=88)
            get_image(p_["e1"]).save(os.path.join(AD, nm_ + "_E1.jpg"), quality=88)
            get_image(p_["e2"]).save(os.path.join(AD, nm_ + "_E2.jpg"), quality=88)
        P.dump_json(os.path.join(AD, "audit_qids.json"), aud_)
        P.dump_json(os.path.join(AD, "audit_groups_PRIVATE.json"), {"random": sorted(rand_), "e1_em_correct": sorted(em_e1_)})  # KHÔNG mở trước khi kiểm xong
        P.dump_json(os.path.join(OUT, "erase_records.json"), S["recs"])           # cho scripts/build_audit_view.py
        P.dump_json(os.path.join(OUT, "pilot_items.json"), [S["items"][q] for q in qids_])
        info_["audit"] = {"n": len(aud_), "n_random": len(rand_), "n_e1_em_correct": len(em_e1_), "seed": 20261212}
        log("  ảnh kiểm người EVAL:", info_["audit"])

def step_sc(m_, sh_, ds_, sig, CONDS_, info_):
    # mục 6 (chỉ ô A1): SC, k = 5 mẫu trong MỘT lần gọi, nhiệt độ 0,7, top-p 0,9, hạt giống 20261210 + chỉ số câu trong EVAL sắp theo qid
    if m_.get("sc") and ds_ == "en":
        for c_ in ("C0", "E1", "E2"):
            src_, b_ = CONDS_[c_]
            p_ = os.path.join(OUT, "sc", sh_, f"en_eval_{c_}.json")
            os.makedirs(os.path.dirname(p_), exist_ok=True)
            done_ = json.load(open(p_, encoding="utf-8")) if os.path.exists(p_) else {}
            jobs_ = jobs_for("en", "eval", src_)
            t1_ = time.time()
            for i_, j_ in enumerate(jobs_):
                if j_["qid"] in done_:
                    continue
                if time.time() > DEADLINE - 0.2 * 3600:
                    SUMMARY["notes"].append(f"SC {c_} dừng sớm ở câu {i_}/{len(jobs_)} vì hết giờ")
                    break
                try:
                    tx_ = sig.sample(get_image(j_["image"]), j_["q"], b_, k=5, temperature=0.7, top_p=0.9, seed=20261210 + i_)
                except Exception as e_:   # một câu lỗi (vd. hết bộ nhớ vì k bản sao) không làm dừng SC: câu đó thiếu SC
                    V.cleanup()
                    fails_ = info_.setdefault("sc_failed", [])
                    fails_.append({"cond": c_, "qid": j_["qid"], "msg": f"{type(e_).__name__}: {str(e_)[:160]}"})
                    log(f"  SC {c_} câu {i_} lỗi: {fails_[-1]['msg']}")
                    if len(fails_) > 25:
                        raise RuntimeError("SC: quá 25 câu lỗi, bỏ phần SC còn lại")
                    continue
                done_[j_["qid"]] = {"i": i_, "seed": 20261210 + i_, "texts": tx_}
                n_new_ = sum(1 for v_ in done_.values() if "texts" in v_)
                if n_new_ == 10:
                    log(f"  SC {c_}: 10 câu đầu {time.time() - t1_:.1f} giây")
                if n_new_ == 20:   # kiểm k mẫu có khác nhau không (lỗi cấu hình lấy mẫu làm 5 mẫu giống hệt)
                    div_ = float(np.mean([len(set(v_["texts"])) > 1 for v_ in done_.values()]))
                    info_.setdefault("sc_diversity_first20", {})[c_] = div_
                    log(f"  SC {c_}: tỷ lệ câu có ít nhất 2 mẫu khác nhau trong 20 câu đầu = {div_:.2f}")
                    if div_ == 0:
                        SUMMARY["notes"].append(f"CẢNH BÁO SC {c_}: 20 câu đầu đều có 5 mẫu giống hệt; kiểm cấu hình lấy mẫu")
                if len(done_) % 50 == 0:
                    P.dump_json(p_, done_)
            P.dump_json(p_, done_)
            info_.setdefault("sc", {})[c_] = {"n_done": len(done_), "n_total": len(jobs_), "seconds": round(time.time() - t1_, 1)}
            log(f"  SC {c_}: {len(done_)}/{len(jobs_)}")

def step_prompt_tokens(m_, sh_, ds_, sig, CONDS_, info_):
    # mục 9.1: tổng token prompt (ảnh + chữ) để báo kèm chi phí; chỉ EVAL, D1/D2/C0; không ảnh hưởng phân tích chính
    if (ds_, "eval") in SETS and any(s_ == "eval" for s_, _ in m_["runs"][ds_]):
        pt_ = {}
        for c_ in ("D1", "D2", "C0"):
            src_, b_ = CONDS_[c_]
            if time.time() > DEADLINE - 0.1 * 3600:
                SUMMARY["notes"].append(f"token prompt {ds_} {c_}: bỏ vì hết giờ")
                break
            pt_[c_] = {j["qid"]: prompt_len(sig, get_image(j["image"]), j["q"], b_) for j in jobs_for(ds_, "eval", src_)}
        os.makedirs(os.path.join(OUT, "prompt_tokens", sh_), exist_ok=True)
        P.dump_json(os.path.join(OUT, "prompt_tokens", sh_, f"{ds_}_eval.json"), pt_)
        info_["prompt_tokens"] = {c_: len(v_) for c_, v_ in pt_.items()}

SUMMARY["models"] = {}
for m_ in MODELS:
    mid_, fam_ = m_["id"], m_["family"]
    sh_ = m_.get("short") or mid_.split("/")[-1]
    info_m_ = SUMMARY["models"][sh_] = {"id": mid_, "family": fam_, "codes": m_["codes"], "datasets": {}}
    CONDS_ = conds_for(m_)
    hi_ = m_["codes"][2]
    for ds_ in m_["runs"]:
        t_ = time.time()
        info_ = info_m_["datasets"][ds_] = {"lang": ds_, "runs": m_["runs"][ds_]}
        free_gb_ = shutil.disk_usage(os.path.expanduser("~")).free / 2**30
        if not DRY and free_gb_ < m_.get("disk_gb", 0):
            info_["stopped"] = f"thiếu đĩa: còn {free_gb_:.1f} GB, cần {m_['disk_gb']} GB"
            log("  BỎ:", sh_, ds_, info_["stopped"])
            continue
        try:
            L.set_lang(ds_)                      # EM và luật tách theo ngôn ngữ (mục 2.3, 5)
            model = load_vlm(mid_)
            procs, meta_ = make_procs_v2(mid_, fam_, {int(k): v for k, v in m_["spec"].items()})
            sig = V2.VLMSignals2(model, procs, fam_, ds_, max_new=32, log=log)
            info_.update(procs={str(k): v for k, v in meta_.items()}, tokens=sig.token_report(), load_minutes=round((time.time() - t_) / 60, 1))
            log(f"== {sh_} [{ds_}] token:", info_["tokens"])
            # mục 4.5: kiểm fp16 trên 16 câu C0 đầu tiên của FIT (sắp theo qid), ở mức cao; không đạt thì dừng mô hình này cho bộ dữ liệu này
            info_["fp16_check"] = check_fp16(model, sig, jobs_for(ds_, "fit", "orig")[:16], hi_)
            log("  kiểm fp16:", info_["fp16_check"])
            if not info_["fp16_check"]["pass"]:
                info_["stopped"] = "kiểm fp16 không đạt (mục 4.5): dừng, ghi deviation, quyết lại"
                raise StopModel(info_["stopped"])
            for c_ in DATA_CONDS:                # chạy thử 2 câu mỗi điều kiện
                src_, b_ = CONDS_[c_]
                j2_ = jobs_for(ds_, "eval" if (ds_, "eval") in SETS else "fit", src_)[:2]
                o_ = sig.batch_safe([get_image(j["image"]) for j in j2_], [j["q"] for j in j2_], b_)
                assert o_["H"].shape[1] == len(V.LAYER_FRACS), f"hình dạng H sai: {o_['H'].shape}"
                assert all(np.isfinite(o_[k]).all() for k in ("p_abst", "mean_lp", "ent1")), "giá trị không hữu hạn ở chạy thử"
            info_["conds"] = {}
            for set_, cl_ in m_["runs"][ds_]:     # EVAL trước FIT (như v1): hết giờ thì thiếu FIT, không thiếu EVAL
                for c_ in cl_:
                    src_, b_ = CONDS_[c_]
                    jobs_ = jobs_for(ds_, set_, src_)
                    prefix_ = os.path.join(OUT, "gen", sh_, f"{ds_}_{set_}_{c_}")
                    st_ = V.run_condition(sig, jobs_, get_image, prefix_, b_, BATCH_BY_LEVEL[level_of(m_, b_)], chunk=32,
                                          deadline=DEADLINE - 0.3 * 3600, log=log)
                    d_ = V.load_chunks(prefix_, len(jobs_))
                    st_["budget_code"] = b_
                    st_["describe"] = describe_cond(d_, jobs_, V2.LANG_CFG[ds_]["refusal"])
                    info_["conds"][f"{set_}_{c_}"] = st_
                    log(f"  {sh_} {ds_} {set_} {c_}: {st_['n_done']}/{st_['n_total']} | {st_.get('sec_per_prompt') or 0:.2f} giây/câu | {st_['describe']}")
                    P.dump_json(os.path.join(OUT, "summary.json"), SUMMARY)
            info_["complete"] = all(v["complete"] for v in info_["conds"].values())
            info_["n_clipped_hidden"], info_["n_clipped_primary"] = sig.n_clipped, sig.n_clipped_primary
            info_["n_failed_items"], info_["failed_items"] = len(sig.failed_items), sig.failed_items[:50]
            info_["gpu_peak_gib"] = gpu_peaks()
            # bước phụ sau lượt chính: mỗi bước có try riêng, hỏng thì ghi <bước>_error, không làm mất hay vô hiệu dữ liệu đã chạy
            for nm_, fn_ in (("audit", step_audit), ("sc", step_sc), ("prompt_tokens", step_prompt_tokens)):
                try:
                    fn_(m_, sh_, ds_, sig, CONDS_, info_)
                except Exception as e_:
                    import traceback
                    info_[nm_ + "_error"] = traceback.format_exc()[-2000:]
                    log("  LỖI bước phụ", nm_, sh_, ds_, ":", info_[nm_ + "_error"])
        except StopModel as e_:
            log("  DỪNG", sh_, ds_, ":", str(e_))
        except Exception as e_:
            import traceback
            info_["error"] = traceback.format_exc()[-3000:]
            log("  LỖI", sh_, ds_, ":", info_["error"])
        finally:
            for n_ in ("sig", "model", "procs"):
                globals().pop(n_, None)
            V.cleanup()
            L.set_lang("en")
            P.dump_json(os.path.join(OUT, "summary.json"), SUMMARY)
            tick(f"{sh_} [{ds_}]", t_)
    if not DRY:
        purge_cache(mid_)
"""

CELL_FINAL_VLM_V2 = r"""SUMMARY["complete"] = bool(all(d_.get("complete") for m_ in SUMMARY["models"].values() for d_ in m_["datasets"].values()))
SUMMARY["timing_seconds"] = TIMING
SUMMARY["total_hours"] = round((time.time() - T0) / 3600, 2)
P.dump_json(os.path.join(OUT, "summary.json"), SUMMARY)
log("XONG. Tổng", SUMMARY["total_hours"], "giờ. Đủ:", SUMMARY["complete"], "| Đầu ra:", OUT)
"""

# ------------------------------------------------------------------ cấu hình từng lượt
FIT5 = ["C0", "E1", "E2", "D1", "D2"]
EVAL6 = ["C0", "E1", "E2", "D1", "D2", "Q0"]
QWEN25 = {"id": "Qwen/Qwen2.5-VL-7B-Instruct", "family": "qwen", "spec": {256: 256, 512: 512, 1024: 1024}, "codes": [256, 512, 1024]}
QWEN3 = {"id": "Qwen/Qwen3-VL-8B-Instruct", "family": "qwen", "spec": {256: 256, 512: 512, 1024: 1024}, "codes": [256, 512, 1024]}
INTERNVL = {"id": "OpenGVLab/InternVL3-8B-hf", "family": "internvl", "spec": {256: 1, 512: 2, 1024: 4}, "codes": [256, 512, 1024]}
PIXTRAL = {"id": "mistral-community/pixtral-12b", "family": "pixtral", "spec": {384: 384, 512: 512, 640: 640}, "codes": [384, 512, 640],
           "disk_gb": 30}
BOTH = [["eval", EVAL6], ["fit", FIT5]]
BATCH = {"qwen": {"high": 2, "mid": 3, "low": 4, "q0": 8}, "internvl": {"high": 2, "mid": 3, "low": 4, "q0": 8},
         "pixtral": {"high": 1, "mid": 2, "low": 2, "q0": 8}}

RUNS = {
    "EM3": ("EM3_qwen25_en", "nckh2_evabst_v2_EM3_qwen25_en", "9.0", [dict(QWEN25, runs={"en": BOTH}, sc=True, audit=True)], "qwen"),
    "EM4": ("EM4_qwen3_en", "nckh2_evabst_v2_EM4_qwen3_en", "8.0", [dict(QWEN3, runs={"en": BOTH})], "qwen"),
    "EM5a": ("EM5a_internvl3_en", "nckh2_evabst_v2_EM5a_internvl3_en", "10.0", [dict(INTERNVL, runs={"en": BOTH})], "internvl"),
    "EM5b": ("EM5b_internvl3_vi", "nckh2_evabst_v2_EM5b_internvl3_vi", "8.0", [dict(INTERNVL, runs={"vi": BOTH})], "internvl"),
    "EM6a": ("EM6a_pixtral_en", "nckh2_evabst_v2_EM6a_pixtral_en", "11.0", [dict(PIXTRAL, runs={"en": BOTH})], "pixtral"),
    "EM6b": ("EM6b_pixtral_vi", "nckh2_evabst_v2_EM6b_pixtral_vi", "10.0", [dict(PIXTRAL, runs={"vi": BOTH})], "pixtral"),
    "EM7": ("EM7_qwen_vi_d2", "nckh2_evabst_v2_EM7_qwen_vi_d2", "4.0",
            [dict(QWEN25, runs={"vi": [["fit", ["D2"]]]}), dict(QWEN3, runs={"vi": [["fit", ["D2"]]]})], "qwen"),
}


def cells_vlm(key):
    _, out, hours, models, fam = RUNS[key]
    setup = sub(BV.CELL_SETUP, STAGE="v2_vlm", HOURS=hours, OUT=out)
    langs = {ds for m in models for ds in m["runs"]}
    models_js = json.dumps([{**m, "spec": {str(k): v for k, v in m["spec"].items()}} for m in models], ensure_ascii=False)
    cfg = sub(CELL_VLM_CONFIG, MODELS=repr(models_js))
    inputs = sub(CELL_VLM_INPUTS_V2, STEN_FIT=STAGE_EN["fit"], STEN_EVAL=STAGE_EN["eval"], STVI_FIT=STAGE_VI["fit"], STVI_EVAL=STAGE_VI["eval"])
    run = sub(CELL_VLM_RUN_V2, BATCH=json.dumps(BATCH[fam]))
    cells = [setup, BV.CELL_INSTALL, BV.cell_code(), cfg]
    cells.append(CELL_PXSHA)
    if "vi" in langs:
        cells.append(BM.CELL_HF)                 # fetch_images cho ảnh v1 (định nghĩa lại px_sha y hệt)
    if "en" in langs:
        cells.append(CELL_EN_READER)
    cells += [BV.CELL_VLM_FUNCS, inputs, run, CELL_FINAL_VLM_V2]
    return cells


MD_COMMON = """
**Cài đặt Kaggle:** GPU T4 x2; Internet On; Always use latest environment; notebook riêng tư; Save & Run All (Commit).
Đầu ra tải về đặt ở `data/kaggle_out_v2/`; gửi Claude `summary.json` và `run_stdout.txt`. Không phát hành lại ảnh.
"""
MD = {
    "EM1": "# E-M1: OCR và xóa trên FIT (en), protocol v2\n\n**CHỈ CHẠY SAU BƯỚC KHÓA 2.** FIT = 60 tên tệp PILOT + 200 tên tệp FIT "
           "(mục 2.1). Đọc câu hỏi, đáp án, ảnh của các dòng FIT. OCR EasyOCR 1.7.2 `en`, xóa bản 3 luật tiếng Anh, hạt giống 20261208. "
           "Ước 3 giờ; chốt 6 giờ.\n" + MD_COMMON,
    "EM2": "# E-M2: OCR và xóa trên EVAL (en), protocol v2\n\n**CHỈ CHẠY SAU BƯỚC KHÓA 2.** 240 tên tệp EVAL. Cổng mục 2.4: "
           ">= 250 câu dùng được trên >= 100 ảnh. Ước 3 giờ; chốt 6 giờ.\n" + MD_COMMON,
}
for k, (name, out, hours, models, _) in RUNS.items():
    desc = "; ".join(f"{m['id']} ({', '.join(m['runs'])})" for m in models)
    need = "E-M1 và E-M2 (v2)" if any("en" in m["runs"] for m in models) else "M1 và M2 của v1 (nckh2_evabst_main_fit_erase, nckh2_evabst_main_eval_erase)"
    MD[k] = (f"# {k.replace('EM', 'E-M')}: {desc}, protocol v2\n\n**CHỈ CHẠY SAU BƯỚC KHÓA 2.** Trước khi chạy: Add Input > Notebooks, gắn đầu ra "
             f"{need}. fp16 sau kiểm fp16 trên 16 câu FIT (mục 4.5). Chốt {hours} giờ.\n" + MD_COMMON)

NAMES = {"EM1": "EM1_en_fit_erase", "EM2": "EM2_en_eval_erase", **{k: v[0] for k, v in RUNS.items()}}


def cells_for(key):
    if key == "EM1":
        return cells_erase("fit")
    if key == "EM2":
        return cells_erase("eval")
    return cells_vlm(key)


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
    import base64
    import hashlib
    import zlib
    shas = {}
    for key, name in NAMES.items():
        cells = cells_for(key)
        for c in cells:
            ast.parse(c)
        p = os.path.join(ROOT, "notebooks", name + ".ipynb")
        with open(p, "w", encoding="utf-8") as f:
            json.dump(nb(key), f, ensure_ascii=False, indent=1)
        src = "".join(f"# ---------------- ô {i} ----------------\n{c}\n" for i, c in enumerate(cells))
        ast.parse(src)
        p1 = os.path.join(ROOT, "notebooks", name + "_onecell.py")
        with open(p1, "w", encoding="utf-8", newline="\n") as f:
            f.write(src)
        sha = hashlib.sha256(src.encode("utf-8")).hexdigest()
        z = base64.b64encode(zlib.compress(src.encode("utf-8"), 9)).decode()
        with open(os.path.join(ROOT, "notebooks", name + "_launcher.txt"), "w", encoding="ascii", newline="\n") as f:
            f.write('import base64,zlib,hashlib;_s=zlib.decompress(base64.b64decode("' + z + '"));assert hashlib.sha256(_s).hexdigest()=="'
                    + sha + '";exec(compile(_s.decode("utf-8"),"' + name + '_onecell.py","exec"))')
        shas[name] = sha
        print("đã ghi", p, "| onecell SHA-256", sha)
    with open(os.path.join(ROOT, "notebooks", "v2_main_onecell_sha256.json"), "w", encoding="utf-8") as f:
        json.dump(shas, f, indent=1)
