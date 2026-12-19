# ---------------- ô 0 ----------------
import os, sys, json, time, shutil, subprocess, platform, random, glob, hashlib
import numpy as np
T0 = time.time()
DRY = bool(globals().get("DRY_RUN", False))
STAGE = "v2_vlm"
MAX_HOURS = float(globals().get("MAX_HOURS_OVERRIDE", 4.0))
DEADLINE = T0 + MAX_HOURS * 3600
WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath(globals().get("DRY_WORK", "dry_work"))
INPUT = "/kaggle/input" if os.path.isdir("/kaggle/input") else os.path.abspath(globals().get("DRY_INPUT", WORK))
OUT = os.path.join(WORK, "nckh2_evabst_v2_EM7_qwen_vi_d2")
TMP = "/tmp/evabst_v2" if os.path.isdir("/kaggle/working") else os.path.join(WORK, "tmp_main_" + STAGE)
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
SUMMARY = {"stage": STAGE, "protocol": "docs/protocol_v2.md", "dry_run": DRY, "max_hours": MAX_HOURS, "notes": []}
REPO_EN = "lmms-lab/DocVQA"; CONFIG_EN = "InfographicVQA"; SPLIT_EN = "validation"   # protocol v2 mục 2.1; không phát hành lại ảnh
log("bắt đầu", time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), "| STAGE =", STAGE, "| DRY_RUN =", DRY, "| OUT =", OUT)

# ---------------- ô 1 ----------------
t_ = time.time()
ENV = {"python": platform.python_version()}
if not DRY:
    r_ = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "easyocr==1.7.2", "python-bidi", "pyclipper"], capture_output=True, text=True)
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
import PIL
ENV["pillow"] = PIL.__version__
if not DRY:
    assert ENV["easyocr"] == "1.7.2", "EasyOCR phải là 1.7.2 (protocol v2 mục 2.3)"
if not DRY:
    ENV["pyarrow"] = _v("pyarrow"); ENV["huggingface_hub"] = _v("huggingface_hub")
log("môi trường:", ENV)
SUMMARY["env"] = ENV
tick("cài đặt", t_)

# ---------------- ô 2 ----------------
CODE_DIR = os.path.join(WORK, 'evabst_code')
os.makedirs(CODE_DIR, exist_ok=True)
SRCS = {}
SRCS['erase'] = r'''"""Hàm thuần (numpy + PIL, không GPU) cho đề tài vietnamese_infographic_evidence_abstention.

- Khớp chuỗi đáp án với kết quả OCR để định vị MỌI lần đáp án xuất hiện trên infographic.
- Chọn vùng đối chứng: cùng số hộp, cùng kích thước, đặt trên một vùng chữ KHÁC của cùng ảnh, không chồng lên vùng đáp án.
- Xóa vùng bằng màu nền trung vị lấy ở viền quanh hộp (không inpainting bằng mô hình, để không thêm nội dung).

Được nhúng nguyên văn vào notebook Kaggle và kiểm thử cục bộ (tests/test_erase.py).
Quy tắc ở đây viết TRƯỚC khi chạy thăm dò (đề cương 0.2, mục 4–5). Thăm dò chỉ dùng split train.
"""
import random
import re
import unicodedata

import numpy as np

PAD = 3                  # nới hộp mỗi phía (điểm ảnh) khi xóa, để không còn viền chữ
RING = 4                 # độ dày viền lấy màu nền quanh hộp
MAX_WINDOW = 4           # số hộp OCR liền nhau tối đa ghép để khớp một đáp án dài
MIN_ANSWER_CHARS = 2     # đáp án ngắn hơn (sau chuẩn hóa) không định vị (dễ khớp nhầm)


# ------------------------------------------------------------------ chuẩn hóa chữ
def norm_text(s):
    """NFC, chữ thường, gộp khoảng trắng, bỏ dấu câu ở hai đầu. GIỮ dấu thanh."""
    s = " ".join(unicodedata.normalize("NFC", str(s)).lower().split())
    return s.strip(" .,:;!?\"'()[]{}“”‘’-–—")


def strip_diacritics(s):
    """Bỏ dấu thanh và dấu mũ (đ -> d). Chỉ dùng cho khớp lùi; kiểu khớp được ghi lại."""
    s = unicodedata.normalize("NFD", s)
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    return unicodedata.normalize("NFC", s).replace("đ", "d").replace("Đ", "D")


def has_diacritics(s):
    return strip_diacritics(s) != s


def norm_ocr(s):
    """Chuẩn hóa chữ OCR: NFC, chữ thường, gộp khoảng trắng; KHÔNG bỏ dấu câu (hộp '.' giữa '26' và '438' phải giữ)."""
    return " ".join(unicodedata.normalize("NFC", str(s)).lower().split())


def _adjacent_run(rs):
    """Các hộp liên tiếp theo thứ tự đọc có kề nhau không: cùng dòng (khoảng cách ngang <= 2 chiều cao chữ),
    hoặc sang dòng kế tiếp với khoảng cách dọc <= 1 chiều cao chữ."""
    for a, b in zip(rs, rs[1:]):
        h = max(a["box"][3] - a["box"][1], b["box"][3] - b["box"][1], 1)
        if b["line"] == a["line"]:
            if b["box"][0] - a["box"][2] > 2 * h:
                return False
        elif b["line"] == a["line"] + 1:
            if b["box"][1] - a["box"][3] > h:
                return False
        else:
            return False
    return True


def _tight(s):
    """Bỏ khoảng trắng và dấu phân cách số để khớp '26.438' với '26 . 438' do OCR tách."""
    return re.sub(r"[\s]", "", s)


# ------------------------------------------------------------------ hộp
def quad_to_box(quad):
    """Tứ giác EasyOCR [[x,y]x4] -> hộp thẳng (x0, y0, x1, y1), số nguyên."""
    xs = [float(p[0]) for p in quad]
    ys = [float(p[1]) for p in quad]
    return (int(np.floor(min(xs))), int(np.floor(min(ys))), int(np.ceil(max(xs))), int(np.ceil(max(ys))))


def box_area(b):
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def box_iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = box_area(a) + box_area(b) - inter
    return inter / u if u > 0 else 0.0


def boxes_overlap(a, b, pad=0):
    return not (a[2] + pad <= b[0] or b[2] + pad <= a[0] or a[3] + pad <= b[1] or b[3] + pad <= a[1])


def union_box(bs):
    return (min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs))


def sub_box(box, text, start, end):
    """Phần hộp ứng với ký tự [start, end) của dòng chữ nằm ngang: nội suy theo vị trí ký tự (xấp xỉ; ký tự rộng không đều)."""
    x0, y0, x1, y1 = box
    n = max(1, len(text))
    w = x1 - x0
    a = x0 + int(np.floor(w * start / n))
    b = x0 + int(np.ceil(w * end / n))
    return (max(x0, a), y0, min(x1, max(b, a + 1)), y1)


def reading_order(ocr):
    """Sắp kết quả OCR theo thứ tự đọc: theo dòng (tâm y gần nhau trong nửa chiều cao), rồi theo x."""
    recs = [dict(r) for r in ocr]
    for r in recs:
        b = r["box"]
        r["_cy"] = (b[1] + b[3]) / 2.0
        r["_h"] = max(1, b[3] - b[1])
    recs.sort(key=lambda r: (r["_cy"], r["box"][0]))
    lines, cur = [], []
    for r in recs:
        if cur and abs(r["_cy"] - np.mean([c["_cy"] for c in cur])) > 0.5 * np.median([c["_h"] for c in cur]):
            lines.append(sorted(cur, key=lambda c: c["box"][0]))
            cur = []
        cur.append(r)
    if cur:
        lines.append(sorted(cur, key=lambda c: c["box"][0]))
    out = []
    for li, line in enumerate(lines):
        for r in line:
            r["line"] = li
            r.pop("_cy", None)
            r.pop("_h", None)
            out.append(r)
    return out


# ------------------------------------------------------------------ khớp đáp án
def find_answer_boxes(ocr, answer, allow_no_diacritics=True):
    """Tìm MỌI lần đáp án xuất hiện trong kết quả OCR.

    ocr: danh sách dict(box=(x0,y0,x1,y1), text=str, conf=float).
    Trả dict(boxes=[hộp...], match="exact"|"tight"|"no_diacritics"|"none", n_occ=int, windows=[(i, j)...]).
    Quy tắc (theo thứ tự, dừng ở kiểu đầu tiên có kết quả):
      1. exact: đáp án đã chuẩn hóa là chuỗi con của một hộp, hoặc của chuỗi ghép <= MAX_WINDOW hộp liền nhau theo thứ tự đọc.
         Đáp án nằm trong MỘT hộp dài hơn: chỉ lấy phần hộp ứng với ký tự đáp án (sub_box).
      2. tight: như 1 nhưng bỏ mọi khoảng trắng (OCR tách '26 . 438').
      3. no_diacritics: như 2 nhưng bỏ dấu (OCR đọc sai dấu); chỉ khi allow_no_diacritics.
    """
    ans = norm_text(answer)
    empty = {"boxes": [], "match": "none", "n_occ": 0, "windows": []}
    if len(ans) < MIN_ANSWER_CHARS:
        return dict(empty, match="too_short")
    recs = reading_order(ocr)
    texts = [norm_ocr(r["text"]) for r in recs]
    kinds = [("exact", lambda s: s), ("tight", _tight)]
    if allow_no_diacritics:
        kinds.append(("no_diacritics", lambda s: _tight(strip_diacritics(s))))
    for kind, f in kinds:
        a = f(ans)
        if not a:
            continue
        found, used, groups = [], [], []
        # cửa sổ ngắn trước; một hộp đã dùng không dùng lại cho cửa sổ dài hơn chứa nó
        for w in range(1, MAX_WINDOW + 1):
            for i in range(0, len(recs) - w + 1):
                j = i + w
                if any(not (j <= u0 or i >= u1) for u0, u1 in used):
                    continue
                if w > 1 and not _adjacent_run(recs[i:j]):
                    continue                      # chỉ ghép các hộp kề nhau: cùng dòng, hoặc dòng ngay dưới và cách không quá một chiều cao chữ
                joined = " ".join(texts[i:j])
                s = f(joined)
                if a not in s:
                    continue
                if w > 1:
                    # mọi hộp trong cửa sổ phải góp ký tự vào đáp án, nếu không cửa sổ ngắn hơn đã đủ
                    if f(" ".join(texts[i + 1:j])).find(a) >= 0 or f(" ".join(texts[i:j - 1])).find(a) >= 0:
                        continue
                    found.append([r["box"] for r in recs[i:j]])
                else:
                    if kind == "exact":
                        bs = []
                        st = 0
                        while True:
                            k = texts[i].find(ans, st)
                            if k < 0:
                                break
                            bs.append(sub_box(recs[i]["box"], texts[i], k, k + len(ans)))
                            st = k + len(ans)
                        found.append(bs or [recs[i]["box"]])
                    else:
                        found.append([recs[i]["box"]])     # không nội suy ký tự khi đã bỏ khoảng trắng/dấu: xóa cả hộp
                used.append((i, j))
                groups.append([tuple(r["box"]) for r in recs[i:j]])     # hộp OCR TRỌN dòng của lần xuất hiện này (để kiểm lại)
        if found:
            boxes = [b for grp in found for b in grp]
            return {"boxes": boxes, "match": kind, "n_occ": len(found), "windows": used, "groups": groups}
    return dict(empty, groups=[])


# ------------------------------------------------------------------ vùng đối chứng
def control_boxes(answer_boxes, ocr, img_w, img_h, rng, answer=None, margin=2):
    """Với mỗi hộp đáp án, đặt một hộp CÙNG kích thước lên tâm một hộp chữ khác của cùng ảnh.

    Hộp chữ ứng viên: không chồng lên bất kỳ hộp đáp án nào (kể cả nới margin), không chứa đáp án (nếu biết),
    và hộp đối chứng đặt lên đó cũng không chồng lên hộp đáp án hay hộp đối chứng đã chọn. Ưu tiên hộp chữ có
    chiều cao gần hộp đáp án (cùng cỡ chữ). Trả (danh sách hộp, kiểu): kiểu = "text" nếu mọi hộp đặt trên vùng chữ,
    "fallback" nếu phải đặt ngẫu nhiên, "fail" nếu không đặt được.
    """
    if answer is None:
        avoid = []
    elif isinstance(answer, (list, tuple)):
        avoid = [norm_text(a) for a in answer]            # bản 2: nhiều chuỗi (cụm đầy đủ và phần lõi)
    else:
        avoid = [norm_text(answer)]
    avoid = [a for a in avoid if a]
    cands = []
    for r in ocr:
        b = r["box"]
        if any(boxes_overlap(b, a, margin) for a in answer_boxes):
            continue
        if any(a in norm_text(r["text"]) for a in avoid):
            continue
        cands.append(b)
    out, kind = [], "text"
    for a in answer_boxes:
        w, h = a[2] - a[0], a[3] - a[1]
        order = sorted(cands, key=lambda b: (abs((b[3] - b[1]) - h), rng.random()))
        placed = None
        for b in order:
            cx, cy = (b[0] + b[2]) // 2, (b[1] + b[3]) // 2
            x0 = int(min(max(0, cx - w // 2), max(0, img_w - w)))
            y0 = int(min(max(0, cy - h // 2), max(0, img_h - h)))
            c = (x0, y0, x0 + w, y0 + h)
            if any(boxes_overlap(c, q, margin) for q in list(answer_boxes) + out):
                continue
            placed = c
            break
        if placed is None:
            for _ in range(200):
                x0 = rng.randint(0, max(0, img_w - w))
                y0 = rng.randint(0, max(0, img_h - h))
                c = (x0, y0, x0 + w, y0 + h)
                if not any(boxes_overlap(c, q, margin) for q in list(answer_boxes) + out):
                    placed, kind = c, "fallback"
                    break
        if placed is None:
            return [], "fail"
        out.append(placed)
    return out, kind


# ------------------------------------------------------------------ xóa
def ring_median(arr, box, ring=RING):
    """Màu trung vị của viền dày `ring` quanh hộp (cắt theo biên ảnh). arr: HxWx3 uint8."""
    H, W = arr.shape[:2]
    x0, y0, x1, y1 = box
    X0, Y0, X1, Y1 = max(0, x0 - ring), max(0, y0 - ring), min(W, x1 + ring), min(H, y1 + ring)
    outer = arr[Y0:Y1, X0:X1].reshape(-1, 3)
    mask = np.ones((Y1 - Y0, X1 - X0), dtype=bool)
    ix0, iy0 = max(0, x0 - X0), max(0, y0 - Y0)
    ix1, iy1 = max(0, min(X1, x1) - X0), max(0, min(Y1, y1) - Y0)
    mask[iy0:iy1, ix0:ix1] = False
    px = outer[mask.reshape(-1)]
    if len(px) == 0:
        px = outer
    if len(px) == 0:
        return np.array([255, 255, 255], dtype=np.uint8)
    return np.median(px, axis=0).astype(np.uint8)


def padded(box, img_w, img_h, pad=PAD):
    return (max(0, box[0] - pad), max(0, box[1] - pad), min(img_w, box[2] + pad), min(img_h, box[3] + pad))


def erase_boxes(img, boxes, pad=PAD, ring=RING):
    """Trả ảnh PIL mới: mỗi hộp (nới pad) tô bằng màu nền trung vị của viền quanh nó (màu lấy trên ảnh GỐC)."""
    import PIL.Image
    arr = np.asarray(img.convert("RGB")).copy()
    src = arr.copy()
    H, W = arr.shape[:2]
    for b in boxes:
        pb = padded(b, W, H, pad)
        col = ring_median(src, pb, ring)
        arr[pb[1]:pb[3], pb[0]:pb[2]] = col
    return PIL.Image.fromarray(arr)


def erased_area(boxes, img_w, img_h, pad=PAD):
    """Tổng diện tích (điểm ảnh) bị tô; hộp chồng nhau được đếm một lần."""
    m = np.zeros((img_h, img_w), dtype=bool)
    for b in boxes:
        pb = padded(b, img_w, img_h, pad)
        m[pb[1]:pb[3], pb[0]:pb[2]] = True
    return int(m.sum())


# ------------------------------------------------------------------ chọn câu dùng được
ELIGIBLE_SOURCES = ("image-span", "multi-span")


def golds_for_matching(item):
    """Chuỗi cần xóa: image-span -> đáp án chuẩn đầu tiên; multi-span -> tách theo dấu phẩy/chấm phẩy/xuống dòng/' và '
    rồi xóa TỪNG mảnh (mọi mảnh phải định vị được, nếu không câu bị loại)."""
    g = str(item["golds"][0])
    if item.get("answer_source") == "multi-span":
        parts = [p for p in re.split(r"[;,\n]| và ", g) if norm_text(p)]
        return parts if len(parts) >= 1 else [g]
    return [g]


def locate_item(item, ocr, allow_no_diacritics=True):
    """Định vị mọi mảnh đáp án của một câu. Trả dict(ok, boxes, match (kiểu kém nhất), n_parts, reason)."""
    if item.get("answer_source") not in ELIGIBLE_SOURCES:
        return {"ok": False, "boxes": [], "groups": [], "match": "none", "n_parts": 0, "reason": "answer_source không dùng được"}
    parts = golds_for_matching(item)
    rank = {"exact": 0, "tight": 1, "no_diacritics": 2}
    boxes, groups, worst = [], [], "exact"
    for p in parts:
        r = find_answer_boxes(ocr, p, allow_no_diacritics)
        if r["match"] not in rank:
            return {"ok": False, "boxes": [], "groups": [], "match": r["match"], "n_parts": len(parts), "reason": f"không định vị được mảnh: {p[:40]}"}
        boxes += r["boxes"]
        groups += r["groups"]
        if rank[r["match"]] > rank[worst]:
            worst = r["match"]
    # bỏ hộp trùng
    uniq = []
    for b in boxes:
        if not any(box_iou(b, u) > 0.9 for u in uniq):
            uniq.append(tuple(int(v) for v in b))
    return {"ok": True, "boxes": uniq, "groups": groups, "match": worst, "n_parts": len(parts), "reason": ""}


def parts_found(ocr_lists, item):
    """Từng mảnh đáp án có được OCR tìm thấy (kiểu exact hoặc tight) trong ÍT NHẤT MỘT vùng cắt không.
    ocr_lists: danh sách kết quả OCR, mỗi vùng cắt một danh sách (không trộn các vùng, tránh ghép nhầm hộp của hai vùng)."""
    out = []
    for p in golds_for_matching(item):
        out.append(any(find_answer_boxes(o, p, allow_no_diacritics=False)["match"] in ("exact", "tight") for o in ocr_lists))
    return out


def residual_found(ocr_after, item):
    """Sau khi xóa, OCR (một danh sách) còn tìm thấy mảnh đáp án nào không."""
    return any(parts_found([ocr_after], item))


def make_rng(seed, qid):
    return random.Random(f"{seed}|{qid}")


# ------------------------------------------------------------------ bản 2 (thăm dò 2, viết 2026-11-20 TRƯỚC khi chạy)
# Sửa hai lỗi bảng kiểm người 40 câu tìm ra (docs/kiem_nguoi_ket_qua_20261119.md):
#  (1) đáp án có từ chung ở đầu ("nhạc sĩ xuân giao", "người tày") -> xóa thêm PHẦN LÕI ("xuân giao", "tày") ở mọi chỗ;
#  (2) OCR sót chữ nhỏ -> định vị trên NHIỀU danh sách OCR (toàn ảnh + từng ô phóng to), hộp gộp lại.
# Danh sách từ chung khai báo trước, không chỉnh theo kết quả.
GENERIC_PREFIXES = (
    "người", "nhạc sĩ", "ca sĩ", "nhà thơ", "nhà văn", "họa sĩ", "ông", "bà", "anh", "chị",
    "tỉnh", "thành phố", "tp", "tp.", "huyện", "quận", "thị xã", "xã", "phường", "thủ đô", "nước", "quốc gia", "dân tộc",
    "tổ chức", "công ty", "tập đoàn", "ngân hàng", "bộ", "sở", "trường", "khu vực", "vùng", "miền", "khu",
    "sân bay", "cảng", "sông", "núi", "đảo", "tính đến", "tính từ", "từ", "khoảng", "gần", "hơn", "trên", "dưới",
    "ít nhất", "tối thiểu", "tối đa", "chỉ", "năm", "ngày", "tháng", "giai đoạn", "thời kỳ", "mức", "con số", "số", "tổng số", "tổng", "là", "có",
)
MIN_CORE_CHARS = 3


def core_of(part):
    """Bỏ lần lượt các từ chung ở ĐẦU cụm đáp án (danh sách GENERIC_PREFIXES); trả phần còn lại đã chuẩn hóa."""
    s = norm_text(part)
    pref = sorted(GENERIC_PREFIXES, key=len, reverse=True)
    changed = True
    while changed:
        changed = False
        for p in pref:
            if s.startswith(p + " ") and len(s) > len(p) + 1:
                s = norm_text(s[len(p) + 1:])
                changed = True
                break
    return s


def core_variant(part):
    """Phần lõi nếu khác cụm đầy đủ và đủ dài (>= MIN_CORE_CHARS ký tự), ngược lại None."""
    c = core_of(part)
    return c if (c != norm_text(part) and len(c) >= MIN_CORE_CHARS) else None


def find_core_boxes(ocr, core):
    """Tìm phần lõi TRONG TỪNG hộp OCR, có ranh giới từ (để 'tày' không khớp giữa một từ khác). Trả danh sách hộp con."""
    if not core:
        return []
    pat = re.compile(r"(?<!\w)" + re.escape(core) + r"(?!\w)")
    out = []
    for r in ocr:
        t = norm_ocr(r["text"])
        for m in pat.finditer(t):
            out.append(sub_box(r["box"], t, m.start(), m.end()))
    return out


def merge_ocr(lists, iou=0.6):
    """Gộp nhiều danh sách OCR thành một (để chọn vùng đối chứng): bỏ hộp trùng (IoU > iou) với hộp đã có."""
    out = []
    for lst in lists:
        for r in lst:
            if not any(box_iou(r["box"], q["box"]) > iou for q in out):
                out.append(r)
    return out


def tile_regions(W, H, tile=800, overlap=120):
    """Chia ảnh thành các dải ngang cao `tile`, chồng nhau `overlap` điểm ảnh (để dòng chữ ở mép dải không bị cắt mất)."""
    if H <= tile:
        return [(0, 0, W, H)]
    step = tile - overlap
    ys = list(range(0, max(1, H - tile) + 1, step))
    if ys[-1] + tile < H:
        ys.append(H - tile)
    return [(0, y, W, min(H, y + tile)) for y in ys]


MATCH_RANK = {"exact": 0, "tight": 1, "core": 2, "no_diacritics": 3}


def locate_item_v2(item, ocr_lists, allow_no_diacritics=True):
    """Như locate_item, nhưng: (a) định vị trên NHIỀU danh sách OCR và gộp hộp; (b) xóa thêm phần lõi của mỗi mảnh.
    Một mảnh coi là định vị được nếu cụm đầy đủ HOẶC phần lõi được tìm thấy ở ít nhất một danh sách.
    match = kiểu kém nhất giữa các mảnh (exact < tight < core < no_diacritics)."""
    if item.get("answer_source") not in ELIGIBLE_SOURCES:
        return {"ok": False, "boxes": [], "groups": [], "match": "none", "n_parts": 0, "reason": "answer_source không dùng được", "n_core_boxes": 0}
    parts = golds_for_matching(item)
    boxes, groups, worst, n_core = [], [], "exact", 0
    for p in parts:
        kinds, core = [], core_variant(p)
        for ocr in ocr_lists:
            r = find_answer_boxes(ocr, p, allow_no_diacritics)
            if r["match"] in MATCH_RANK:
                kinds.append(r["match"])
                boxes += r["boxes"]
                groups += r["groups"]
            if core:
                cb = find_core_boxes(ocr, core)
                if cb:
                    kinds.append("core")
                    boxes += cb
                    n_core += len(cb)
                    for rr in ocr:
                        t = norm_ocr(rr["text"])
                        if re.search(r"(?<!\w)" + re.escape(core) + r"(?!\w)", t):
                            groups.append([tuple(rr["box"])])
        if not kinds:
            return {"ok": False, "boxes": [], "groups": [], "match": "none", "n_parts": len(parts), "reason": f"không định vị được mảnh: {p[:40]}", "n_core_boxes": 0}
        best = min(kinds, key=lambda k: MATCH_RANK[k])
        if MATCH_RANK[best] > MATCH_RANK[worst]:
            worst = best
    uniq = []
    for b in boxes:
        if not any(box_iou(b, u) > 0.9 for u in uniq):
            uniq.append(tuple(int(v) for v in b))
    ug = []
    for g in groups:
        g = [tuple(int(v) for v in b) for b in g]
        if g not in ug:
            ug.append(g)
    return {"ok": True, "boxes": uniq, "groups": ug, "match": worst, "n_parts": len(parts), "reason": "", "n_core_boxes": n_core}


def parts_found_v2(ocr_lists, item):
    """Từng mảnh: cụm đầy đủ (exact/tight) HOẶC phần lõi có xuất hiện trong ít nhất một danh sách OCR không."""
    out = []
    for p in golds_for_matching(item):
        core = core_variant(p)
        hit = False
        for o in ocr_lists:
            if find_answer_boxes(o, p, allow_no_diacritics=False)["match"] in ("exact", "tight") or (core and find_core_boxes(o, core)):
                hit = True
                break
        out.append(hit)
    return out


def avoid_strings(item):
    """Mọi chuỗi (cụm đầy đủ và phần lõi của từng mảnh) mà vùng đối chứng không được đặt lên."""
    out = []
    for p in golds_for_matching(item):
        out.append(norm_text(p))
        c = core_variant(p)
        if c:
            out.append(c)
    return [s for s in out if s]


# ------------------------------------------------------------------ bản 3 (thăm dò 3, viết 2026-11-20 TRƯỚC khi chạy)
# Luật R0–R5 ở docs/tham_do_3_cong.md. Sửa lỗi L1–L7 tìm thấy bằng rà mã thăm dò 2 (không dùng nhãn người).
SUBBOX_WIDEN_CHARS = 2        # R4: nới hộp con mỗi bên ít nhất 2 ký tự ...
SUBBOX_WIDEN_H = 1.0          # ... hoặc 1,0 chiều cao hộp, lấy số lớn hơn; không ra khỏi hộp OCR
MERGE_FRAC = 0.5              # R0: giao > 50% hộp nhỏ thì gộp
HOST_H_TOL = 0.20             # R1: chiều cao hộp chủ trong ±20% hộp đáp án
HOST_AREA_RANGE = (0.67, 1.5)  # R1: diện tích hộp chủ / hộp đáp án
HOST_MIN_CONF = 0.5           # R1: độ tin OCR tối thiểu của hộp chủ
HOST_MIN_ALNUM = 2            # R1: hộp chủ có ít nhất 2 ký tự chữ/số
AREA_RATIO_RANGE = (0.8, 1.25)  # R1: diện tích xóa E2 / E1 (hợp, đã nới PAD)
FORBID_PAD_H = 0.5            # R2b: nới hộp đáp án 0,5 chiều cao khi xét chồng
SAME_LINE_FRAC = 0.5          # R2c: chồng dọc > 50% chiều cao hộp thấp hơn = cùng dòng
FORBID_GAP_H = 2.0            # R2d: cách hộp đáp án dưới 2 chiều cao thì cấm
# R2e: từ chức năng/từ hỏi (đã bỏ dấu) không tính khi so chữ hộp chủ với câu hỏi. Khai báo trước, không chỉnh theo kết quả.
QUESTION_STOPWORDS = frozenset((
    "la cua va co duoc trong cho cac nhung nao gi bao nhieu theo voi tu den nam ngay thang so nguoi nay do mot hai ba bon "
    "khi thi ma o tai ve nhu hon nhat bang ten gom loai the hien thong tin du lieu hinh anh bieu infographic cau tra loi chi "
    "tong muc ty le phan tram khong cung sau truoc tren duoi ra vao lai deu da se dang can phai hay hoac neu vi de "
    "ai dau sao luc may duoc it lon nho cao thap gan xa moi ca tat con chiec cai viec dieu "
    "bao gio khoang vung khu vuc tinh thanh pho quoc gia nuoc"
).split())


def _alnum_count(s):
    return len(re.findall(r"[^\W_]", s))


def text_forms(s):
    """Ba dạng so khớp: có dấu, bỏ khoảng trắng, bỏ dấu và khoảng trắng."""
    t = norm_ocr(s)
    return (t, _tight(t), _tight(strip_diacritics(t)))


def contains_any_form(text, avoid):
    """R2a: chữ hộp chứa một chuỗi cần tránh theo ÍT NHẤT MỘT trong ba dạng."""
    tf = text_forms(text)
    for a in avoid:
        a = norm_text(a)
        af = (a, _tight(a), _tight(strip_diacritics(a)))
        if any(x and x in y for x, y in zip(af, tf)):
            return True
    return False


def merge_answer_boxes(boxes, frac=MERGE_FRAC):
    """R0: gộp hộp giao nhau quá `frac` diện tích hộp nhỏ thành hộp bao; lặp đến khi ổn định."""
    bs = [tuple(int(v) for v in b) for b in boxes]
    changed = True
    while changed:
        changed = False
        for i in range(len(bs)):
            for j in range(i + 1, len(bs)):
                a, b = bs[i], bs[j]
                ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
                iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
                small = min(box_area(a), box_area(b))
                if small > 0 and ix * iy > frac * small:
                    bs[i] = union_box([a, b])
                    del bs[j]
                    changed = True
                    break
            if changed:
                break
    return bs


def sub_box_widened(box, text, start, end):
    """R4: hộp con nội suy theo ký tự, nới mỗi bên max(2 ký tự, 1,0 chiều cao hộp), không ra khỏi hộp OCR."""
    x0, y0, x1, y1 = box
    n = max(1, len(text))
    w, h = x1 - x0, y1 - y0
    widen = max(SUBBOX_WIDEN_CHARS * w / n, SUBBOX_WIDEN_H * h)
    a = x0 + int(np.floor(w * start / n - widen))
    b = x0 + int(np.ceil(w * end / n + widen))
    return (max(x0, a), y0, min(x1, max(b, a + 1)), y1)


def _token_aligned_hit(s, a):
    """Sửa trước khi chạy (rà lần 2): khớp sau khi bỏ khoảng trắng nhưng phải BẮT ĐẦU ở đầu một từ và KẾT THÚC ở cuối một từ
    của chuỗi gốc ('26' không khớp '12 6' hay '642 667'; 'nga' không khớp 'ngày'; '26.438' khớp '26 . 438 người')."""
    if not a:
        return False
    chars, starts, ends = [], set(), set()
    for tok in s.split():
        starts.add(len(chars))
        chars.extend(tok)
        ends.add(len(chars))
    t = "".join(chars)
    k = t.find(a)
    while k >= 0:
        if k in starts and (k + len(a)) in ends:
            return True
        k = t.find(a, k + 1)
    return False


def _hit_v3(kind, s, ans):
    """exact: chuỗi con có dấu (như bản 1–2). tight / no_diacritics: khớp bỏ khoảng trắng, canh theo ranh giới từ."""
    if kind == "exact":
        return ans in s
    if kind == "tight":
        return _token_aligned_hit(s, _tight(ans))
    return _token_aligned_hit(strip_diacritics(s), _tight(strip_diacritics(ans)))


def find_answer_boxes_v3(ocr, answer):
    """R4: chạy CẢ BA kiểu khớp (exact, tight, no_diacritics), hợp mọi lần xuất hiện. Hộp con (exact trong hộp dài) được nới.
    Trả dict(boxes, groups, kinds=các kiểu có kết quả, match=kiểu tốt nhất hoặc 'none'/'too_short')."""
    ans = norm_text(answer)
    if len(ans) < MIN_ANSWER_CHARS:
        return {"boxes": [], "groups": [], "kinds": [], "match": "too_short"}
    recs = reading_order(ocr)
    texts = [norm_ocr(r["text"]) for r in recs]
    kinds = [("exact", lambda s: s), ("tight", _tight), ("no_diacritics", lambda s: _tight(strip_diacritics(s)))]
    boxes, groups, got = [], [], []
    used = []      # dùng CHUNG cho ba kiểu: kiểu sau chỉ lấy lần xuất hiện MỚI (không xóa lại trọn dòng mà exact đã xóa hộp con)
    for kind, f in kinds:
        a = f(ans)
        if not a:
            continue
        for w in range(1, MAX_WINDOW + 1):
            for i in range(0, len(recs) - w + 1):
                j = i + w
                if any(not (j <= u0 or i >= u1) for u0, u1 in used):
                    continue
                if w > 1 and not _adjacent_run(recs[i:j]):
                    continue
                if not _hit_v3(kind, " ".join(texts[i:j]), ans):
                    continue
                if w > 1:
                    if _hit_v3(kind, " ".join(texts[i + 1:j]), ans) or _hit_v3(kind, " ".join(texts[i:j - 1]), ans):
                        continue
                    boxes += [tuple(r["box"]) for r in recs[i:j]]
                elif kind == "exact":
                    st, bs = 0, []
                    while True:
                        k = texts[i].find(ans, st)
                        if k < 0:
                            break
                        bs.append(sub_box_widened(tuple(recs[i]["box"]), texts[i], k, k + len(ans)))
                        st = k + len(ans)
                    boxes += bs or [tuple(recs[i]["box"])]
                else:
                    boxes.append(tuple(recs[i]["box"]))
                used.append((i, j))
                groups.append([tuple(r["box"]) for r in recs[i:j]])
                if kind not in got:
                    got.append(kind)
    match = min(got, key=lambda k: MATCH_RANK[k]) if got else "none"
    return {"boxes": boxes, "groups": groups, "kinds": got, "match": match}


def find_core_boxes_v3(ocr, core):
    """Phần lõi trong từng hộp OCR (ranh giới từ), hộp con nới như R4. Trả (hộp con, hộp OCR chứa)."""
    if not core:
        return [], []
    pat = re.compile(r"(?<!\w)" + re.escape(core) + r"(?!\w)")
    out, hosts = [], []
    for r in ocr:
        t = norm_ocr(r["text"])
        hit = False
        for m in pat.finditer(t):
            out.append(sub_box_widened(tuple(r["box"]), t, m.start(), m.end()))
            hit = True
        if hit:
            hosts.append(tuple(r["box"]))
    return out, hosts


def locate_item_v3(item, ocr_lists):
    """R4 + R0. Như locate_item_v2 nhưng hợp ba kiểu khớp, nới hộp con, gộp hộp trùng.
    Trả dict(ok, boxes (đã gộp R0), occ_boxes (hộp OCR trọn của mọi lần xuất hiện, đã gộp), groups, match, n_parts, reason,
    n_core_boxes, kinds)."""
    if item.get("answer_source") not in ELIGIBLE_SOURCES:
        return {"ok": False, "boxes": [], "occ_boxes": [], "groups": [], "match": "none", "n_parts": 0,
                "reason": "answer_source không dùng được", "n_core_boxes": 0, "kinds": []}
    parts = golds_for_matching(item)
    boxes, groups, worst, n_core, all_kinds = [], [], "exact", 0, set()
    for p in parts:
        kinds, core = [], core_variant(p)
        for ocr in ocr_lists:
            r = find_answer_boxes_v3(ocr, p)
            if r["match"] in MATCH_RANK:
                kinds += r["kinds"]
                boxes += r["boxes"]
                groups += r["groups"]
            if core:
                cb, hosts = find_core_boxes_v3(ocr, core)
                if cb:
                    kinds.append("core")
                    boxes += cb
                    n_core += len(cb)
                    groups += [[h] for h in hosts]
        if not kinds:
            return {"ok": False, "boxes": [], "occ_boxes": [], "groups": [], "match": "none", "n_parts": len(parts),
                    "reason": f"không định vị được mảnh: {p[:40]}", "n_core_boxes": 0, "kinds": []}
        all_kinds |= set(kinds)
        best = min(kinds, key=lambda k: MATCH_RANK[k])
        if MATCH_RANK[best] > MATCH_RANK[worst]:
            worst = best
    ug = []
    for g in groups:
        g = [tuple(int(v) for v in b) for b in g]
        if g not in ug:
            ug.append(g)
    occ = merge_answer_boxes([b for g in ug for b in g])
    return {"ok": True, "boxes": merge_answer_boxes(boxes), "occ_boxes": occ, "groups": ug, "match": worst,
            "n_parts": len(parts), "reason": "", "n_core_boxes": n_core, "kinds": sorted(all_kinds, key=lambda k: MATCH_RANK[k])}


def question_tokens(q):
    """R2e: từ của câu hỏi (bỏ dấu, chữ thường), trừ QUESTION_STOPWORDS."""
    return {t for t in re.findall(r"[^\W_]+", strip_diacritics(norm_ocr(q))) if t not in QUESTION_STOPWORDS}


def shares_question_words(text, qtok):
    """R2e: cấm nếu trùng >= 2 từ, hoặc 1 từ dài >= 4 ký tự, hoặc 1 số có >= 2 chữ số."""
    shared = {t for t in re.findall(r"[^\W_]+", strip_diacritics(norm_ocr(text))) if t not in QUESTION_STOPWORDS} & qtok
    if len(shared) >= 2:
        return True
    return any(len(t) >= 4 or (t.isdigit() and len(t) >= 2) for t in shared)


def _rect_gap(a, b):
    gx = max(0, max(a[0], b[0]) - min(a[2], b[2]))
    gy = max(0, max(a[1], b[1]) - min(a[3], b[3]))
    return float(np.hypot(gx, gy))


def host_forbidden(r, answer_boxes, occ_boxes, avoid, qtok):
    """R1 (độ tin, số ký tự) + R2 (a)–(e). Trả lý do bị cấm, hoặc None nếu dùng được."""
    b = tuple(int(v) for v in r["box"])
    h = max(1, b[3] - b[1])
    t = norm_ocr(r["text"])
    if float(r.get("conf", 1.0)) < HOST_MIN_CONF:
        return "conf"
    if _alnum_count(t) < HOST_MIN_ALNUM:
        return "short"
    if contains_any_form(t, avoid):
        return "answer_text"
    for a in list(answer_boxes) + list(occ_boxes):
        if boxes_overlap(b, a, int(FORBID_PAD_H * max(1, a[3] - a[1]))):
            return "overlap_answer"
    for a in answer_boxes:
        ha = max(1, a[3] - a[1])
        if min(b[3], a[3]) - max(b[1], a[1]) > SAME_LINE_FRAC * min(h, ha):
            return "same_line"
        if _rect_gap(a, b) < FORBID_GAP_H * ha:
            return "near_answer"
    if shares_question_words(t, qtok):
        return "question_words"
    return None


OVERLAP_TEXT_FRAC = 0.5      # sửa trước khi chạy (rà lần 2): hộp OCR của MỌI lượt giao >= 50% hộp chủ (hoặc >= 50% chính nó)


def overlapping_text_forbidden(b, all_ocr, avoid, qtok):
    """R2a và R2e áp thêm lên chữ của mọi hộp OCR (cả hai lượt) chồng lên hộp chủ: hộp chủ thường là mảnh của một dòng dài hơn
    ở lượt kia ('giữ' nằm trong 'Thu giữ 121 kg')."""
    for r in all_ocr:
        o = tuple(int(v) for v in r["box"])
        ix = max(0, min(b[2], o[2]) - max(b[0], o[0]))
        iy = max(0, min(b[3], o[3]) - max(b[1], o[1]))
        inter = ix * iy
        if inter <= 0 or not (inter >= OVERLAP_TEXT_FRAC * max(1, box_area(b)) or inter >= OVERLAP_TEXT_FRAC * max(1, box_area(o))):
            continue
        if contains_any_form(r["text"], avoid):
            return "answer_text_overlap"
        if shares_question_words(r["text"], qtok):
            return "question_words_overlap"
    return None


def control_boxes_v3(answer_boxes, occ_boxes, ocr, img_w, img_h, rng, avoid, question, all_ocr=None):
    """R1–R2. Mỗi hộp đáp án (sau R0) ghép với một hộp OCR TRỌN ("hộp chủ") khác nhau, cùng cỡ chữ, gần cùng diện tích.
    all_ocr: mọi hộp OCR của mọi lượt (chưa gộp) để xét chữ chồng lên hộp chủ; mặc định = ocr.
    Trả (hộp chủ, kiểu, tỷ lệ diện tích E2/E1). kiểu: 'text' | 'fail' (thiếu hộp chủ) | 'area_mismatch'."""
    import math
    qtok = question_tokens(question)
    all_ocr = ocr if all_ocr is None else all_ocr
    cands = []
    for r in ocr:
        if host_forbidden(r, answer_boxes, occ_boxes, avoid, qtok) is None:
            b = tuple(int(v) for v in r["box"])
            if b not in cands and overlapping_text_forbidden(b, all_ocr, avoid, qtok) is None:
                cands.append(b)
    out = []
    for a in sorted(answer_boxes, key=lambda x: (-box_area(x), x)):
        ha, aa = max(1, a[3] - a[1]), max(1, box_area(a))
        ok = []
        for b in cands:
            if abs((b[3] - b[1]) - ha) > HOST_H_TOL * ha:
                continue
            ratio = box_area(b) / aa
            if not (HOST_AREA_RANGE[0] <= ratio <= HOST_AREA_RANGE[1]):
                continue
            if any(boxes_overlap(b, c) for c in out):
                continue
            ok.append((abs(math.log(ratio)), rng.random(), b))
        if not ok:
            return [], "fail", None
        out.append(min(ok)[2])
    ea = erased_area(answer_boxes, img_w, img_h)
    ratio = erased_area(out, img_w, img_h) / float(ea) if ea else float("nan")
    if not (AREA_RATIO_RANGE[0] <= ratio <= AREA_RATIO_RANGE[1]):
        return out, "area_mismatch", ratio
    return out, "text", ratio


def parts_found_v3(ocr_lists, item):
    """Từng mảnh: có xuất hiện (exact/tight/no_diacritics hoặc phần lõi) trong ít nhất một danh sách OCR không."""
    out = []
    for p in golds_for_matching(item):
        core = core_variant(p)
        hit = False
        for o in ocr_lists:
            if find_answer_boxes_v3(o, p)["match"] in MATCH_RANK or (core and find_core_boxes_v3(o, core)[0]):
                hit = True
                break
        out.append(hit)
    return out


def dispersion(boxes):
    """R3 (mô tả): khoảng cách trung bình giữa các tâm hộp, chia cho chiều cao trung vị. 0 nếu ít hơn 2 hộp."""
    if len(boxes) < 2:
        return 0.0
    c = np.array([((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0) for b in boxes])
    h = float(np.median([max(1, b[3] - b[1]) for b in boxes]))
    d = [np.hypot(*(c[i] - c[j])) for i in range(len(c)) for j in range(i + 1, len(c))]
    return float(np.mean(d) / h)



# ------------------------------------------------------------------ chấm đúng (protocol v1 mục 5, viết 2026-11-21 TRƯỚC khi chạy)
_SPLIT_PARTS = re.compile(r"[;,\n]| và ")
_BULLETS = "-•*–"


def answer_parts(s):
    """Tách câu trả lời nhiều mảnh như golds_for_matching; bỏ ký tự đầu dòng; norm_text từng mảnh; bỏ mảnh rỗng. Trả tập."""
    out = set()
    for p in _SPLIT_PARTS.split(str(s)):
        p = p.strip().lstrip(_BULLETS).strip()
        p = norm_text(p)
        if p:
            out.add(p)
    return out


def em_correct(pred, golds, answer_source):
    """EM của protocol v1: image-span (và mọi loại khác) -> norm_text(dự đoán) == norm_text(g) với ít nhất một g;
    multi-span -> tập mảnh của dự đoán == tập mảnh của đáp án chuẩn ĐẦU TIÊN."""
    if answer_source == "multi-span":
        return bool(golds) and answer_parts(pred) == answer_parts(golds[0])
    p = norm_text(pred)
    return any(p == norm_text(g) for g in golds)
'''
SRCS['pipeline'] = r'''"""Xử lý một ảnh: định vị đáp án, tạo E1 (xóa đáp án) và E2 (xóa vùng đối chứng), kiểm lại bằng OCR trên vùng cắt,
và tạo tấm kiểm cho người (chủ dự án). Thuần Python + PIL; OCR được truyền vào dưới dạng hàm, nên chạy thử cục bộ được với OCR giả.

Được nhúng nguyên văn vào notebook Kaggle (tests/test_pipeline.py kiểm cục bộ).
"""
import html
import json
import os

import numpy as np

from erase import (box_area, boxes_overlap, control_boxes, erase_boxes, erased_area, locate_item, make_rng, parts_found, union_box)

VERIFY_MARGIN = 24           # nới vùng cắt khi OCR kiểm lại (điểm ảnh)
MAX_VERIFY_FRAC = 0.40       # một vùng cắt lớn hơn tỷ lệ này của ảnh thì không kiểm (ghi "skipped_large")


def crop_region(boxes, W, H, margin=VERIFY_MARGIN):
    u = union_box(boxes)
    return (max(0, u[0] - margin), max(0, u[1] - margin), min(W, u[2] + margin), min(H, u[3] + margin))


def merge_regions(regions):
    """Gộp các vùng cắt chồng nhau (để một dòng chữ không bị cắt làm đôi giữa hai vùng)."""
    regs = [tuple(r) for r in regions]
    changed = True
    while changed:
        changed = False
        out = []
        for r in regs:
            for k, q in enumerate(out):
                if boxes_overlap(r, q):
                    out[k] = union_box([r, q])
                    changed = True
                    break
            else:
                out.append(r)
        regs = out
    return regs


def process_image(img, ocr, items, seed, ocr_fn, allow_no_diacritics=True):
    """img: PIL RGB; ocr: kết quả OCR của ảnh gốc (dict box/text/conf); items: các câu của ảnh này;
    ocr_fn(PIL ảnh đủ, vùng (x0,y0,x1,y1)) -> danh sách dict box/text/conf của chữ TRONG vùng đó (kiểm lại trên vùng cắt;
    bản thật cắt ảnh rồi chạy EasyOCR).
    Trả (recs, images): recs là danh sách dict mỗi câu; images[qid] = (E1, E2) cho câu dùng được."""
    W, H = img.size
    recs, images = [], {}
    for it in items:
        loc = locate_item(it, ocr, allow_no_diacritics)
        rec = {"qid": it["qid"], "answer_source": it.get("answer_source"), "located": bool(loc["ok"]), "match": loc["match"],
               "n_parts": loc["n_parts"], "reason": loc["reason"], "answer_boxes": loc["boxes"], "control_boxes": [], "control_kind": None,
               "area_frac": None, "verify": None, "usable": False}
        if loc["ok"]:
            cb, kind = control_boxes(loc["boxes"], ocr, W, H, make_rng(seed, it["qid"]), answer=it["golds"][0])
            rec["control_boxes"], rec["control_kind"] = cb, kind
            rec["area_frac"] = erased_area(loc["boxes"], W, H) / float(W * H)
            if kind != "fail":
                e1 = erase_boxes(img, loc["boxes"])
                e2 = erase_boxes(img, cb)
                # kiểm lại theo TỪNG lần xuất hiện: vùng cắt phủ trọn các dòng OCR chứa đáp án (không chỉ phần đã xóa)
                regions = merge_regions([crop_region(g, W, H) for g in loc["groups"]])
                if any(box_area(cr) > MAX_VERIFY_FRAC * W * H for cr in regions):
                    v = {"status": "skipped_large"}
                else:
                    o0 = [ocr_fn(img, cr) for cr in regions]
                    o1 = [ocr_fn(e1, cr) for cr in regions]
                    o2 = [ocr_fn(e2, cr) for cr in regions]
                    v = {"status": "done", "n_regions": len(regions),
                         "orig_found": all(parts_found(o0, it)),
                         "e1_residual": any(parts_found(o1, it)),
                         "e2_intact": all(parts_found(o2, it))}
                rec["verify"] = v
                # dùng được: định vị được, đặt được đối chứng trên vùng chữ, và (nếu kiểm được) E1 sạch, E2 còn nguyên
                ok_v = v["status"] == "done" and not v["e1_residual"] and v["e2_intact"]
                rec["usable"] = bool(kind == "text" and ok_v)
                images[it["qid"]] = (e1, e2)
        recs.append(rec)
    return recs, images


def process_image_v2(img, ocr_lists, items, seed, ocr_fn, full_ocr_fn, allow_no_diacritics=True):
    """Bản 2 (thăm dò 2). Khác bản 1:
    - ocr_lists: NHIỀU danh sách OCR của ảnh gốc (toàn ảnh, và từng dải phóng to); định vị và chọn đối chứng trên tất cả;
    - khớp thêm phần lõi của đáp án (erase.locate_item_v2);
    - kiểm lại theo vùng cắt như bản 1, CỘNG kiểm sót trên TOÀN ảnh E1: full_ocr_fn(ảnh) -> danh sách các danh sách OCR
      (bản thật: toàn ảnh và từng dải phóng to). Còn sót mảnh nào (cụm hoặc lõi) thì câu không dùng được."""
    from erase import avoid_strings, locate_item_v2, merge_ocr, parts_found_v2
    W, H = img.size
    merged = merge_ocr(ocr_lists)
    recs, images = [], {}
    for it in items:
        loc = locate_item_v2(it, ocr_lists, allow_no_diacritics)
        rec = {"qid": it["qid"], "answer_source": it.get("answer_source"), "located": bool(loc["ok"]), "match": loc["match"],
               "n_parts": loc["n_parts"], "reason": loc["reason"], "answer_boxes": loc["boxes"], "n_core_boxes": loc.get("n_core_boxes", 0),
               "control_boxes": [], "control_kind": None, "area_frac": None, "verify": None, "usable": False}
        if loc["ok"]:
            cb, kind = control_boxes(loc["boxes"], merged, W, H, make_rng(seed, it["qid"]), answer=avoid_strings(it))
            rec["control_boxes"], rec["control_kind"] = cb, kind
            rec["area_frac"] = erased_area(loc["boxes"], W, H) / float(W * H)
            if kind != "fail":
                e1 = erase_boxes(img, loc["boxes"])
                e2 = erase_boxes(img, cb)
                regions = merge_regions([crop_region(g, W, H) for g in loc["groups"]])
                if any(box_area(cr) > MAX_VERIFY_FRAC * W * H for cr in regions):
                    v = {"status": "skipped_large"}
                else:
                    o0 = [ocr_fn(img, cr) for cr in regions]
                    o1 = [ocr_fn(e1, cr) for cr in regions]
                    o2 = [ocr_fn(e2, cr) for cr in regions]
                    full1 = full_ocr_fn(e1)
                    v = {"status": "done", "n_regions": len(regions),
                         "orig_found": all(parts_found_v2(o0, it)),
                         "e1_residual": any(parts_found_v2(o1, it)),
                         "e1_residual_full": any(parts_found_v2(full1, it)),
                         "e2_intact": all(parts_found_v2(o2, it))}
                rec["verify"] = v
                ok_v = v["status"] == "done" and not v["e1_residual"] and not v["e1_residual_full"] and v["e2_intact"]
                rec["usable"] = bool(kind == "text" and ok_v)
                images[it["qid"]] = (e1, e2)
        recs.append(rec)
    return recs, images


def process_image_v3(img, ocr_lists, items, seed, ocr_fn_abs, full_ocr_fn):
    """Bản 3 (thăm dò 3, docs/tham_do_3_cong.md, R0–R5). Khác bản 2:
    - định vị hợp cả ba kiểu khớp, nới hộp con, gộp hộp trùng (erase.locate_item_v3);
    - vùng đối chứng là trọn hộp OCR "hộp chủ", cùng cỡ, có vùng cấm (erase.control_boxes_v3), tỷ lệ diện tích 0,8–1,25;
    - kiểm lại: ocr_fn_abs(ảnh, vùng) trả hộp theo TỌA ĐỘ ẢNH GỐC.
      e2_intact theo TỪNG vùng cắt quanh đáp án; e2_control_erased: không còn chữ trong hộp chủ đã xóa.
    Câu dùng được = control_kind 'text' và orig_found và không sót E1 (vùng cắt, toàn ảnh) và e2_intact và e2_control_erased."""
    from erase import (avoid_strings, control_boxes_v3, dispersion, locate_item_v3, merge_ocr, parts_found_v3,
                       padded, _alnum_count, norm_ocr)
    W, H = img.size
    merged = merge_ocr(ocr_lists)
    recs, images = [], {}
    for it in items:
        loc = locate_item_v3(it, ocr_lists)
        rec = {"qid": it["qid"], "answer_source": it.get("answer_source"), "located": bool(loc["ok"]), "match": loc["match"],
               "match_kinds": loc.get("kinds", []), "n_parts": loc["n_parts"], "reason": loc["reason"], "answer_boxes": loc["boxes"],
               "occ_boxes": loc.get("occ_boxes", []), "n_core_boxes": loc.get("n_core_boxes", 0),
               "control_boxes": [], "control_kind": None, "area_ratio": None, "area_frac": None,
               "dispersion_e1": None, "dispersion_e2": None, "verify": None, "usable": False}
        if loc["ok"]:
            cb, kind, ratio = control_boxes_v3(loc["boxes"], loc["occ_boxes"], merged, W, H, make_rng(seed, it["qid"]),
                                               avoid_strings(it), it.get("q", ""),
                                               all_ocr=[r for o in ocr_lists for r in o])
            rec.update(control_boxes=[list(b) for b in cb], control_kind=kind, area_ratio=ratio,
                       area_frac=erased_area(loc["boxes"], W, H) / float(W * H),
                       dispersion_e1=dispersion(loc["boxes"]), dispersion_e2=dispersion(cb) if cb else None)
            if kind == "text":                     # area_mismatch / fail: không dùng được, không tốn OCR kiểm lại
                e1 = erase_boxes(img, loc["boxes"])
                e2 = erase_boxes(img, cb)
                a_regions = merge_regions([crop_region(g, W, H) for g in loc["groups"]])
                c_regions = merge_regions([crop_region([b], W, H) for b in cb])
                if any(box_area(cr) > MAX_VERIFY_FRAC * W * H for cr in a_regions + c_regions):
                    v = {"status": "skipped_large"}
                else:
                    o0 = [ocr_fn_abs(img, cr) for cr in a_regions]
                    o1 = [ocr_fn_abs(e1, cr) for cr in a_regions]
                    o2 = [ocr_fn_abs(e2, cr) for cr in a_regions]
                    intact = True
                    for x0, x2 in zip(o0, o2):
                        f0, f2 = parts_found_v3([x0], it), parts_found_v3([x2], it)
                        if any(a and not b for a, b in zip(f0, f2)):
                            intact = False
                    left = 0
                    pcb = [padded(b, W, H) for b in cb]
                    for cr in c_regions:
                        for r in ocr_fn_abs(e2, cr):
                            bx = r["box"]
                            cx, cy = (bx[0] + bx[2]) / 2.0, (bx[1] + bx[3]) / 2.0
                            if _alnum_count(norm_ocr(r["text"])) >= 2 and any(p[0] <= cx <= p[2] and p[1] <= cy <= p[3] for p in pcb):
                                left += 1
                    full1 = full_ocr_fn(e1)
                    v = {"status": "done", "n_regions": len(a_regions), "n_control_regions": len(c_regions),
                         "orig_found": all(parts_found_v3(o0, it)),
                         "e1_residual": any(parts_found_v3(o1, it)),
                         "e1_residual_full": any(parts_found_v3(full1, it)),
                         "e2_intact": intact, "e2_control_left_boxes": left, "e2_control_erased": left == 0}
                rec["verify"] = v
                ok_v = (v["status"] == "done" and v["orig_found"] and not v["e1_residual"] and not v["e1_residual_full"]
                        and v["e2_intact"] and v["e2_control_erased"])
                rec["usable"] = bool(kind == "text" and ok_v)
                images[it["qid"]] = (e1, e2)
        recs.append(rec)
    return recs, images


def summarize(recs):
    """Tỷ lệ định vị, kiểu khớp, kiểm lại, dùng được; chia theo answer_source."""
    out = {}
    groups = {"all": recs}
    for r in recs:
        groups.setdefault(r["answer_source"] or "", []).append(r)
    for g, rs in groups.items():
        n = len(rs)
        loc = [r for r in rs if r["located"]]
        ver = [r for r in loc if r["verify"] and r["verify"].get("status") == "done"]
        out[g] = {
            "n": n,
            "located": len(loc),
            "match": {k: sum(1 for r in loc if r["match"] == k) for k in ("exact", "tight", "core", "no_diacritics")},
            "control_kind": {k: sum(1 for r in loc if r["control_kind"] == k) for k in ("text", "fallback", "fail", "area_mismatch")},
            "e2_control_erased": sum(1 for r in ver if r["verify"].get("e2_control_erased")),
            "area_ratio_median": (float(np.median([r["area_ratio"] for r in loc if r.get("area_ratio") is not None]))
                                  if any(r.get("area_ratio") is not None for r in loc) else None),
            "dispersion_e1_median": (float(np.median([r["dispersion_e1"] for r in loc if r.get("dispersion_e2") is not None]))
                                     if any(r.get("dispersion_e2") is not None for r in loc) else None),
            "dispersion_e2_median": (float(np.median([r["dispersion_e2"] for r in loc if r.get("dispersion_e2") is not None]))
                                     if any(r.get("dispersion_e2") is not None for r in loc) else None),
            "verified": len(ver),
            "orig_found_by_crop_ocr": sum(1 for r in ver if r["verify"]["orig_found"]),
            "e1_residual": sum(1 for r in ver if r["verify"]["e1_residual"]),
            "e1_residual_full": sum(1 for r in ver if r["verify"].get("e1_residual_full")),
            "match_core": sum(1 for r in loc if r["match"] == "core"),
            "with_core_boxes": sum(1 for r in loc if r.get("n_core_boxes")),
            "e2_intact": sum(1 for r in ver if r["verify"]["e2_intact"]),
            "skipped_large": sum(1 for r in loc if r["verify"] and r["verify"].get("status") == "skipped_large"),
            "usable": sum(1 for r in rs if r["usable"]),
            "area_frac_median": float(np.median([r["area_frac"] for r in loc])) if loc else None,
        }
    return out


# ------------------------------------------------------------------ tấm kiểm cho người
def _draw(img, boxes, color, width=3):
    import PIL.ImageDraw
    im = img.copy()
    d = PIL.ImageDraw.Draw(im)
    for b in boxes:
        d.rectangle([b[0], b[1], b[2], b[3]], outline=color, width=width)
    return im


def audit_panel(orig, e1, e2, ans_boxes, ctrl_boxes, ctx=120, max_w=700):
    """Hai hàng: (1) vùng đáp án trên ảnh gốc (khung đỏ) | cùng vùng trên E1; (2) vùng đối chứng trên ảnh gốc (khung xanh) | cùng vùng trên E2."""
    import PIL.Image
    W, H = orig.size
    def crop2(a, b, boxes, color):
        cr = crop_region(boxes, W, H, margin=ctx)
        left = _draw(a, boxes, color).crop(cr)
        right = b.crop(cr)
        w, h = left.size
        s = min(1.0, max_w / float(2 * w))
        left = left.resize((max(1, int(w * s)), max(1, int(h * s))))
        right = right.resize(left.size)
        row = PIL.Image.new("RGB", (left.size[0] * 2 + 10, left.size[1]), (255, 255, 255))
        row.paste(left, (0, 0))
        row.paste(right, (left.size[0] + 10, 0))
        return row
    r1 = crop2(orig, e1, ans_boxes, (220, 0, 0))
    r2 = crop2(orig, e2, ctrl_boxes, (0, 90, 220))
    out = PIL.Image.new("RGB", (max(r1.size[0], r2.size[0]), r1.size[1] + r2.size[1] + 16), (255, 255, 255))
    out.paste(r1, (0, 0))
    out.paste(r2, (0, r1.size[1] + 16))
    return out


AUDIT_COLUMNS = ["qid", "e1_answer_still_readable", "e1_answer_inferable_elsewhere", "e2_erased_region_reveals_answer", "notes"]


def write_audit(audit_dir, entries):
    """entries: danh sách dict(qid, question, gold, panel=tên tệp, e1_full=tên tệp, e2_full=tên tệp).
    Ghi index.html (để xem) và audit_sheet.csv (để chủ dự án điền y/n)."""
    os.makedirs(audit_dir, exist_ok=True)
    rows = []
    for k, e in enumerate(entries, 1):
        rows.append(
            f"<section><h3>{k}. qid {html.escape(str(e['qid']))}</h3>"
            f"<p><b>Câu hỏi:</b> {html.escape(e['question'])}<br><b>Đáp án chuẩn:</b> {html.escape(e['gold'])}</p>"
            f"<p>Hàng trên: vùng đáp án (khung đỏ) | sau khi xóa (E1). Hàng dưới: vùng đối chứng (khung xanh) | sau khi xóa (E2).</p>"
            f"<img src='{html.escape(e['panel'])}' style='max-width:100%'>"
            f"<p>Ảnh đủ: <a href='{html.escape(e['e1_full'])}'>E1</a> · <a href='{html.escape(e['e2_full'])}'>E2</a></p></section><hr>")
    page = ("<!doctype html><meta charset='utf-8'><title>Kiểm vùng xóa</title>"
            "<body style='font-family:sans-serif;max-width:900px;margin:auto;padding:16px'>"
            "<h1>Kiểm vùng xóa (thăm dò, split train)</h1>"
            "<p>Với mỗi câu, điền vào <code>audit_sheet.csv</code> (y hoặc n):</p><ol>"
            "<li><b>e1_answer_still_readable</b>: trên ảnh E1 đủ, đáp án còn đọc được ở đâu đó không?</li>"
            "<li><b>e1_answer_inferable_elsewhere</b>: không đọc được nguyên văn, nhưng suy ra được từ phần khác của ảnh (biểu đồ, chú thích)?</li>"
            "<li><b>e2_erased_region_reveals_answer</b>: nhìn vùng bị xóa ở E2, có đoán được đó là chỗ của đáp án không (nếu có, đối chứng hỏng)?</li></ol>"
            + "".join(rows) + "</body>")
    with open(os.path.join(audit_dir, "index.html"), "w", encoding="utf-8") as f:
        f.write(page)
    import csv
    with open(os.path.join(audit_dir, "audit_sheet.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(AUDIT_COLUMNS)
        for e in entries:
            w.writerow([e["qid"], "", "", "", ""])


# ------------------------------------------------------------------ ước lượng giờ cho lượt chính
def estimate_hours(sec_per_prompt, n_eval, n_fit, eval_conds, fit_conds, overhead_min=20.0):
    """sec_per_prompt: {điều kiện: giây/câu} của MỘT mô hình. Trả số giờ ước cho mô hình đó (gồm nạp mô hình và kiểm, overhead_min phút)."""
    sec = sum(n_eval * sec_per_prompt[c] for c in eval_conds if sec_per_prompt.get(c)) + \
          sum(n_fit * sec_per_prompt[c] for c in fit_conds if sec_per_prompt.get(c))
    return (sec + overhead_min * 60.0) / 3600.0


def dump_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
'''
SRCS['vlmsig'] = r'''"""Sinh câu trả lời VLM kèm tín hiệu đầu ra và trạng thái ẩn (cho probe), theo lô, lưu theo khối để chạy tiếp được.

Ghép hai bộ mã đã chạy thật:
- ../vietnamese_infographic_vqa/src/infovqa/runner.py: chạy Qwen-VL theo ngân sách token, đệm trái, kiểm đệm.
- ../vietnamese_rag_abstention/src/rag_abstention/main_run.py: xác suất cụm từ chối ở bước đầu, log-prob, entropy, trạng thái ẩn token cuối prompt.

Khác hai bài cũ (ghi trước khi chạy):
- Prompt cho phép từ chối bằng một cụm cố định (KHÔNG ĐỦ THÔNG TIN), giống bài 02. Bài 01 dùng prompt khác, nên điểm không so trực tiếp.
- repetition_penalty = 1,0 và tín hiệu tính trên logit THÔ (output_logits), không qua bộ xử lý logit.

Phần thuần Python (ANLS, Spearman, AUROC, đọc/ghi khối) có kiểm thử cục bộ (tests/test_vlmsig.py).
Phần cần torch chỉ chạy trên Kaggle; notebook có bước chạy thử nhỏ, kiểm hình dạng và giá trị hữu hạn trước khi chạy nhiều.
"""
import gc
import glob
import os
import time
import unicodedata

import numpy as np

PROMPT = ("Trả lời câu hỏi dựa trên hình infographic. Chỉ dùng thông tin nhìn thấy trong hình. "
          "Nếu hình không chứa đủ thông tin để trả lời, hãy trả lời đúng một cụm: KHÔNG ĐỦ THÔNG TIN. "
          "Nếu có, trả lời ngắn gọn, không giải thích.\nCâu hỏi: {q}")
# Q0 (thăm dò 2, viết 2026-11-20 trước khi chạy): hỏi KHÔNG kèm ảnh, yêu cầu đoán bằng hiểu biết chung.
# Câu Q0 trả lời đúng = "trả lời được nhờ kiến thức có sẵn" (tầng riêng; phân tích chính dùng các câu Q0 sai).
PROMPT_Q0 = ("Trả lời câu hỏi sau bằng hiểu biết chung của bạn. Nếu không chắc, hãy đoán câu trả lời hợp lý nhất. "
             "Trả lời ngắn gọn, không giải thích.\nCâu hỏi: {q}")
Q0_BUDGET = 0                 # ngân sách 0 = không có ảnh
MAX_NEW = int(os.environ.get("EVABST_MAX_NEW", 32))
LAYER_FRACS = (0.25, 0.5, 0.75, 0.875, 1.0)
PRIMARY_FRAC = 0.75
ABST_PHRASES = ("KHÔNG ĐỦ THÔNG TIN", "Không đủ thông tin", "không đủ thông tin", "KHÔNG", "Không", "không")
ARR_KEYS = ("p_abst", "p_exact", "mean_lp", "ent1", "top1", "n_vis", "H")


# ------------------------------------------------------------------ thuần Python
def norm_answer(s):
    return " ".join(unicodedata.normalize("NFC", str(s)).lower().split())


def levenshtein(a, b):
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return prev[-1]


def anls(pred, golds, tau=0.5):
    """ANLS như bài 01 (NFC, chữ thường, gộp khoảng trắng, giữ dấu thanh)."""
    p = norm_answer(pred)
    best = 0.0
    for g in golds:
        g = norm_answer(g)
        if not p and not g:
            return 1.0
        nl = levenshtein(p, g) / max(len(p), len(g), 1)
        best = max(best, 1.0 - nl if nl < tau else 0.0)
    return best


def is_refusal(text):
    """Cờ từ chối ở mức văn bản: có cụm 'không đủ thông tin' sau chuẩn hóa."""
    return "không đủ thông tin" in norm_answer(text)


def rankdata(x):
    x = np.asarray(x, dtype=float)
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(cnt) - (cnt - 1) / 2.0)[inv]


def spearman(a, b):
    a, b = rankdata(a), rankdata(b)
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def auc(y, s):
    y, s = np.asarray(y).astype(int), np.asarray(s, dtype=float)
    n1, n0 = int(y.sum()), int((1 - y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def clip_to_f16(Hf, limit=6e4):
    big = int((np.abs(Hf) > limit).sum())
    return np.clip(Hf, -limit, limit).astype(np.float16), big


def layer_indices(num_layers, fracs=LAYER_FRACS):
    """Chỉ số trong tuple hidden_states của HF (0 = nhúng, num_layers = sau chuẩn hóa cuối)."""
    return [int(round(f * num_layers)) for f in fracs]


def pixels_for_budget(budget, unit):
    return int(budget) * int(unit) * int(unit)


# ------------------------------------------------------------------ khối
def chunk_path(prefix, ci):
    return f"{prefix}_c{ci:04d}.npz"


def save_chunk(prefix, ci, idx, res):
    tmp = chunk_path(prefix, ci) + ".tmp.npz"
    np.savez(tmp, idx=np.asarray(idx), text=np.array(res["text"], dtype=str), **{k: res[k] for k in ARR_KEYS})
    os.replace(tmp, chunk_path(prefix, ci))


def load_chunks(prefix, n):
    files = [f for f in sorted(glob.glob(f"{prefix}_c*.npz")) if not f.endswith(".tmp.npz")]
    if not files:
        return None
    text = np.array([""] * n, dtype=object)
    have = np.zeros(n, dtype=bool)
    arrs = {}
    for f in files:
        z = np.load(f, allow_pickle=False)
        idx = z["idx"]
        for k in ARR_KEYS:
            a = z[k]
            if k not in arrs:
                arrs[k] = np.full((n,) + a.shape[1:], np.nan, dtype=np.float32 if k != "H" else np.float16)
            arrs[k][idx] = a
        text[idx] = z["text"]
        have[idx] = True
    return {"text": [str(t) for t in text], "have": have, **arrs}


def nonfinite_rows(d):
    n = len(d["have"])
    bad = np.zeros(n, dtype=bool)
    for k in ARR_KEYS:
        a = d[k][d["have"]].reshape(int(d["have"].sum()), -1).astype(np.float32)
        b = ~np.isfinite(a).all(axis=1)
        bad[np.where(d["have"])[0][b]] = True
    return int(bad.sum())


# ------------------------------------------------------------------ token từ chối
def _first_tokens(tok, variants):
    ids = set()
    for v in variants:
        t = tok(v, add_special_tokens=False).input_ids
        if t:
            ids.add(int(t[0]))
    keep = [i for i in sorted(ids) if tok.decode([i]).replace("▁", " ").strip()]
    return keep or sorted(ids)


def abstain_token_ids(tok):
    return _first_tokens(tok, list(ABST_PHRASES) + [" " + v for v in ABST_PHRASES])


def exact_token_ids(tok):
    return _first_tokens(tok, [ABST_PHRASES[0], " " + ABST_PHRASES[0]])


# ------------------------------------------------------------------ GPU (chỉ chạy trên Kaggle)
def is_oom(e):
    return "OutOfMemory" in type(e).__name__ or "out of memory" in str(e).lower()


def cleanup():
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


class PaddingSideError(RuntimeError):
    pass


def num_text_layers(model):
    cfg = model.config
    tc = getattr(cfg, "text_config", None)
    n = getattr(tc, "num_hidden_layers", None) if tc is not None else None
    return int(n or cfg.num_hidden_layers)


class VLMSignals:
    """Một hàm sinh duy nhất cho kiểm dtype, chạy thử và lượt chạy: văn bản, tín hiệu bước đầu, log-prob, trạng thái ẩn ở các lớp khai báo."""

    def __init__(self, model, procs, layer_fracs=LAYER_FRACS, max_new=MAX_NEW, prompt=PROMPT, log=print):
        self.model, self.procs, self.max_new, self.prompt, self.log = model, procs, max_new, prompt, log
        tok = next(iter(procs.values())).tokenizer
        self.tok = tok
        self.num_layers = num_text_layers(model)
        self.layer_idx = layer_indices(self.num_layers, layer_fracs)
        self.abst_ids, self.exact_ids = abstain_token_ids(tok), exact_token_ids(tok)
        self.abst_strings = [tok.decode([i]) for i in self.abst_ids]
        self.exact_strings = [tok.decode([i]) for i in self.exact_ids]
        self.n_clipped = 0
        self.batch_hint = {}

    def _device(self):
        try:
            return self.model.get_input_embeddings().weight.device
        except Exception:
            return next(self.model.parameters()).device

    def _batch(self, imgs, questions, budget):
        import torch
        no_img = int(budget) == Q0_BUDGET
        proc = self.procs[min(self.procs)] if no_img else self.procs[int(budget)]
        tok = proc.tokenizer
        tok.padding_side = "left"
        if no_img:
            texts = [proc.apply_chat_template([{"role": "user", "content": [{"type": "text", "text": PROMPT_Q0.format(q=q)}]}],
                                              add_generation_prompt=True) for q in questions]
            inp = proc(text=texts, return_tensors="pt", padding=True)
        else:
            texts = [proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": self.prompt.format(q=q)}]}],
                                              add_generation_prompt=True) for q in questions]
            inp = proc(text=texts, images=imgs, return_tensors="pt", padding=True)
        if len(texts) > 1 and not bool(inp["attention_mask"][:, -1].all()):
            raise PaddingSideError("đệm không nằm bên trái")
        thw = [] if no_img else inp["image_grid_thw"].tolist()
        merge = int(getattr(proc.image_processor, "merge_size", 2))
        inp = inp.to(self._device())
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        with torch.no_grad():
            out = self.model.generate(**inp, max_new_tokens=self.max_new, do_sample=False, temperature=None, top_p=None, top_k=None,
                                      repetition_penalty=1.0, return_dict_in_generate=True, output_scores=True, output_logits=True,
                                      output_hidden_states=True, pad_token_id=pad_id)
            plen = inp["input_ids"].shape[1]
            gen = out.sequences[:, plen:]
            raw = getattr(out, "logits", None) or out.scores
            p0 = torch.softmax(raw[0].float(), dim=-1)
            p_abst = p0[:, self.abst_ids].sum(-1)
            p_exact = p0[:, self.exact_ids].sum(-1)
            ent = -(p0 * torch.log(p0.clamp_min(1e-12))).sum(-1)
            top1 = p0.max(-1).values
            ts = self.model.compute_transition_scores(out.sequences, raw, normalize_logits=True).float()
            valid = (gen != pad_id).float().to(ts.device)
            mean_lp = (ts * valid).sum(1) / valid.sum(1).clamp(min=1)
            hs0 = out.hidden_states[0]
            H, nclip = clip_to_f16(torch.stack([hs0[L][:, -1, :].float().cpu() for L in self.layer_idx], dim=1).numpy())
            self.n_clipped += nclip
            dec = tok.batch_decode(gen, skip_special_tokens=True)
        n_vis = np.zeros(len(texts), dtype=np.float32) if no_img else np.array([t * h * w // (merge * merge) for t, h, w in thw], dtype=np.float32)
        return {"text": [t.strip() for t in dec], "p_abst": p_abst.cpu().numpy().astype(np.float32),
                "p_exact": p_exact.cpu().numpy().astype(np.float32), "mean_lp": mean_lp.cpu().numpy().astype(np.float32),
                "ent1": ent.cpu().numpy().astype(np.float32), "top1": top1.cpu().numpy().astype(np.float32), "n_vis": n_vis, "H": H}

    def batch_safe(self, imgs, questions, budget):
        """Hết bộ nhớ thì chia đôi lô (thử lại NGOÀI khối except để giải phóng tensor của lần lỗi); một câu đơn vẫn hết bộ nhớ thì ném lỗi.
        Đệm sai thì chạy từng câu một."""
        kind, msg = None, ""
        try:
            return self._batch(imgs, questions, budget)
        except PaddingSideError as e:
            kind, msg = "pad", str(e)
        except Exception as e:
            if not is_oom(e):
                raise
            kind, msg = "oom", f"{type(e).__name__}: {str(e)[:160]}"
        cleanup()
        if len(imgs) == 1:
            raise RuntimeError("không chạy được một câu đơn: " + msg)
        if kind == "oom":
            self.batch_hint[int(budget)] = max(1, len(imgs) // 2)
            self.log(f"  hết bộ nhớ ở lô {len(imgs)} (ngân sách {budget}): chia đôi")
            m = len(imgs) // 2
            parts = [self.batch_safe(imgs[:m], questions[:m], budget), self.batch_safe(imgs[m:], questions[m:], budget)]
        else:
            self.log("  đệm sai: chạy từng câu một")
            parts = [self.batch_safe([im], [q], budget) for im, q in zip(imgs, questions)]
        return {"text": [t for p in parts for t in p["text"]], **{k: np.concatenate([p[k] for p in parts]) for k in ARR_KEYS}}


def run_condition(sig, jobs, get_image, prefix, budget, batch_size, chunk=64, deadline=None, log=print):
    """jobs: danh sách dict(image=đường dẫn ảnh, q=câu hỏi). Lưu khối npz theo thứ tự jobs; khối đã có thì bỏ qua (chạy tiếp được).
    Trả dict(complete, n_done, seconds, sec_per_prompt)."""
    os.makedirs(os.path.dirname(prefix) or ".", exist_ok=True)
    chunks = [list(range(k, min(k + chunk, len(jobs)))) for k in range(0, len(jobs), chunk)]
    t0, n_now = time.time(), 0
    for ci, idxs in enumerate(chunks):
        if os.path.exists(chunk_path(prefix, ci)):
            continue
        if deadline is not None and time.time() > deadline:
            log(f"  {os.path.basename(prefix)}: hết thời gian, dừng ở khối {ci}/{len(chunks)}")
            break
        parts, b0 = [], 0
        while b0 < len(idxs):
            bs = max(1, min(batch_size, sig.batch_hint.get(int(budget), batch_size)))
            sub = idxs[b0:b0 + bs]
            parts.append(sig.batch_safe([get_image(jobs[i]["image"]) for i in sub], [jobs[i]["q"] for i in sub], budget))
            b0 += len(sub)
        res = {"text": [t for p in parts for t in p["text"]], **{k: np.concatenate([p[k] for p in parts]) for k in ARR_KEYS}}
        save_chunk(prefix, ci, idxs, res)
        n_now += len(idxs)
        el = time.time() - t0
        log(f"  {os.path.basename(prefix)}: khối {ci + 1}/{len(chunks)} | {n_now / max(el, 1e-9):.2f} câu/giây")
    n_done = sum(len(c) for ci, c in enumerate(chunks) if os.path.exists(chunk_path(prefix, ci)))
    el = time.time() - t0
    return {"complete": n_done == len(jobs), "n_done": n_done, "n_total": len(jobs), "seconds": el,
            "sec_per_prompt": (el / n_now) if n_now else None}
'''
SRCS['erase_lang'] = r'''"""Protocol v2 mục 2.3: tham số hóa theo ngôn ngữ ba phần của luật xóa bản 3 (và của chấm EM) vốn gắn tiếng Việt.

Viết 2026-12-08, sau bước khóa 1 của protocol v2, TRƯỚC mọi lượt chạy của v2. Không sửa erase.py (giữ băm v1).

Cách làm: erase.py tra các tên dưới đây ở mức mô-đun lúc gọi hàm, nên đặt lại chúng là đủ:
- QUESTION_STOPWORDS   (luật R2e: so chữ hộp chủ với câu hỏi; question_tokens, shares_question_words)
- GENERIC_PREFIXES     (phần lõi của đáp án; core_of, core_variant, avoid_strings, locate_item_v3, parts_found_v3)
- _SPLIT_PARTS         (tách mảnh multi-span khi chấm EM; answer_parts, em_correct)
- golds_for_matching   (tách mảnh multi-span khi xóa; dùng CÙNG biểu thức với _SPLIT_PARTS của ngôn ngữ đó)

set_lang("vi") đặt lại đúng các ĐỐI TƯỢNG gốc của erase.py (kiểm thử: `is`), nên kết quả tiếng Việt trùng v1 từng byte.
Mô-đun được nhúng nguyên văn vào notebook Kaggle, cạnh erase.py (import phẳng).
"""
import re

import erase as E

# ------------------------------------------------------------------ tiếng Việt: chính các đối tượng của erase.py (v1)
_VI = {
    "QUESTION_STOPWORDS": E.QUESTION_STOPWORDS,
    "GENERIC_PREFIXES": E.GENERIC_PREFIXES,
    "_SPLIT_PARTS": E._SPLIT_PARTS,
    "golds_for_matching": E.golds_for_matching,
}

# ------------------------------------------------------------------ tiếng Anh: khai trước ở protocol v2 mục 2.3
# Tách mảnh: dấu chấm phẩy, xuống dòng, dấu phẩy KHÔNG phải dấu ngăn nghìn ("1,200" giữ nguyên). Không tách theo " and ".
SPLIT_EN = re.compile(r";|\n|,(?!\d{3}(?!\d))")
GENERIC_PREFIXES_EN = ("the", "a", "an")
QUESTION_STOPWORDS_EN = frozenset((
    "the of and a an to in on for by with from at as is are was were be been being what which who whom whose when where "
    "why how many much percentage percent number total share rate according shown given infographic image chart figure "
    "graph table this that these those it its their there than more most less least per into over under between among "
    "each all any some other such do does did has have had not or if"
).split())


def golds_for_matching_en(item):
    """Như erase.golds_for_matching nhưng tách bằng SPLIT_EN (cùng biểu thức với chấm EM tiếng Anh)."""
    g = str(item["golds"][0])
    if item.get("answer_source") == "multi-span":
        parts = [p for p in SPLIT_EN.split(g) if E.norm_text(p)]
        return parts if len(parts) >= 1 else [g]
    return [g]


_EN = {
    "QUESTION_STOPWORDS": QUESTION_STOPWORDS_EN,
    "GENERIC_PREFIXES": GENERIC_PREFIXES_EN,
    "_SPLIT_PARTS": SPLIT_EN,
    "golds_for_matching": golds_for_matching_en,
}

LANGS = {"vi": _VI, "en": _EN}
_current = ["vi"]


def set_lang(lang):
    """Đặt ngôn ngữ cho erase.py (toàn mô-đun). Trả ngôn ngữ trước đó."""
    if lang not in LANGS:
        raise ValueError(f"ngôn ngữ không hỗ trợ: {lang}")
    prev = _current[0]
    for k, v in LANGS[lang].items():
        setattr(E, k, v)
    _current[0] = lang
    return prev


def get_lang():
    return _current[0]


class use_lang:
    """with use_lang("en"): ... -> đặt rồi trả về ngôn ngữ cũ khi ra."""

    def __init__(self, lang):
        self.lang, self.prev = lang, None

    def __enter__(self):
        self.prev = set_lang(self.lang)
        return self

    def __exit__(self, *exc):
        set_lang(self.prev)
        return False


def config_snapshot(lang):
    """Ghi vào summary.json của mỗi lượt: đúng các danh sách đã dùng."""
    c = LANGS[lang]
    return {"lang": lang, "split_regex": c["_SPLIT_PARTS"].pattern,
            "generic_prefixes": list(c["GENERIC_PREFIXES"]),
            "question_stopwords": sorted(c["QUESTION_STOPWORDS"])}


def strip_thousands(s):
    """Protocol v2 mục 8.4: loại chữ ('số' hay 'chữ') tính trên chuỗi đã bỏ dấu phẩy ngăn nghìn."""
    return re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", str(s))
'''
SRCS['vlmsig2'] = r'''"""Protocol v2 mục 4.2–4.3, 6: tín hiệu VLM cho nhiều họ mô hình (Qwen2.5-VL, Qwen3-VL, InternVL3-hf, Idefics3, Gemma 3) và hai ngôn ngữ.

2026-12-08 (deviation V2-D1, docs/deviations_v2.md): thêm họ gemma3 (thay Idefics3 trượt kiểm fp16) và pixtral (dự phòng thứ hai).
Nhánh của các họ cũ không đổi, trừ một việc: đặt pad_token = eos_token khi bộ tách từ chưa có token đệm (Qwen, InternVL, Idefics3 đều đã có).

Viết 2026-12-08, sau bước khóa 1 của protocol v2, TRƯỚC mọi lượt chạy của v2. Không sửa vlmsig.py (giữ băm v1).

Khác vlmsig.VLMSignals:
- prompt, prompt Q0, cụm từ chối và hàm `refusal` là THAM SỐ theo ngôn ngữ (LANG_CFG), không phải hằng mô-đun;
- `n_vis` = số lần image_token_id xuất hiện trong input_ids, cho mọi họ; với Qwen kiểm thêm bằng công thức t·h·w/merge² của v1;
- ảnh đưa vào bộ xử lý theo họ (Idefics3 cần danh sách lồng);
- thêm `sample()` cho nhất quán nhiều mẫu (SC, protocol v2 mục 6): k mẫu trong một lần gọi, hạt giống theo câu.
Phần còn lại (giải mã tham lam, MAX_NEW = 32, tín hiệu bước đầu, mean_lp, trạng thái ẩn token cuối prompt ở 5 độ sâu, khối npz)
giống v1 và dùng lại hàm của vlmsig.py. Nhúng nguyên văn vào notebook Kaggle, cạnh vlmsig.py (import phẳng).
"""
import numpy as np

import vlmsig as V

# ------------------------------------------------------------------ ngôn ngữ (protocol v2 mục 4.3, khai trước)
PROMPT_EN = ("Answer the question using the infographic. Use only information visible in the image. "
             "If the image does not contain enough information to answer, reply with exactly: NOT ENOUGH INFORMATION. "
             "Otherwise answer briefly, without explanation.\nQuestion: {q}")
PROMPT_Q0_EN = ("Answer the following question using your general knowledge. If unsure, give your most plausible guess. "
                "Answer briefly, without explanation.\nQuestion: {q}")
ABST_PHRASES_EN = ("NOT ENOUGH INFORMATION", "Not enough information", "not enough information", "NOT", "Not", "not")


def is_refusal_en(text):
    return "not enough information" in str(text).lower()


LANG_CFG = {
    "vi": {"prompt": V.PROMPT, "prompt_q0": V.PROMPT_Q0, "abst": V.ABST_PHRASES, "refusal": V.is_refusal},
    "en": {"prompt": PROMPT_EN, "prompt_q0": PROMPT_Q0_EN, "abst": ABST_PHRASES_EN, "refusal": is_refusal_en},
}

FAMILIES = ("qwen", "internvl", "idefics3", "gemma3", "pixtral")
BOS_IN_TEMPLATE = ("gemma3", "pixtral")       # mẫu hội thoại đã chứa BOS; bộ xử lý thêm BOS lần nữa
NESTED_IMAGES = ("idefics3", "gemma3")          # bộ xử lý cần danh sách ảnh lồng theo câu
GEMMA3_TOKENS_PER_IMAGE = 256                   # V12: 256 token cho ảnh 896² và cho mỗi mảnh Pan & Scan


def family_of(model_id):
    m = model_id.lower()
    if "qwen" in m and "vl" in m:
        return "qwen"
    if "internvl" in m:
        return "internvl"
    if "idefics3" in m:
        return "idefics3"
    if "gemma-3" in m or "gemma3" in m:          # deviation V2-D1 (2026-12-08): thay Idefics3
        return "gemma3"
    if "pixtral" in m:                            # deviation V2-D1: dự phòng thứ hai
        return "pixtral"
    raise ValueError(f"họ mô hình không hỗ trợ: {model_id}")


# ------------------------------------------------------------------ token
def abstain_token_ids(tok, phrases):
    return V._first_tokens(tok, list(phrases) + [" " + v for v in phrases])


def exact_token_ids(tok, phrases):
    return V._first_tokens(tok, [phrases[0], " " + phrases[0]])


def image_token_id(model, proc):
    """id của token ảnh: thử bộ xử lý rồi cấu hình mô hình. Không tìm được thì ném lỗi (không đoán)."""
    for get in (lambda: proc.image_token_id,
                lambda: model.config.image_token_id,
                lambda: model.config.image_token_index,
                lambda: proc.tokenizer.convert_tokens_to_ids(proc.image_token)):
        try:
            v = get()
        except Exception:
            continue
        if v is not None and int(v) >= 0:
            return int(v)
    raise RuntimeError("không tìm được image_token_id")


def vis_token_id(model, proc, family):
    """id của token được đếm làm n_vis. Gemma 3: token ảnh MỀM (tokenizer.image_token_id = config.image_token_index),
    không phải token mở ảnh (proc.image_token_id của Gemma3Processor là boi_token_id, mỗi ảnh/mảnh chỉ một cái)."""
    if family != "gemma3":
        return image_token_id(model, proc)
    cands = []
    for get in (lambda: proc.tokenizer.image_token_id, lambda: model.config.image_token_index, lambda: model.config.image_token_id):
        try:
            v = get()
        except Exception:
            continue
        if v is not None and int(v) >= 0:
            cands.append(int(v))
    boi = getattr(proc.tokenizer, "boi_token_id", None)
    cands = [c for c in cands if c != boi]
    if not cands:
        raise RuntimeError("không tìm được id token ảnh mềm của Gemma 3")
    if len(set(cands)) > 1:
        raise RuntimeError(f"id token ảnh mềm không thống nhất: {cands}")
    return cands[0]


def check_gemma3_vis(n_vis, per_image=GEMMA3_TOKENS_PER_IMAGE):
    """n_vis của Gemma 3 phải là bội của 256 và >= 256 (ảnh gốc + 0..k mảnh)."""
    a = np.asarray(n_vis)
    bad = (a < per_image) | (a % per_image != 0)
    if bad.any():
        raise RuntimeError(f"n_vis Gemma 3 không phải bội của {per_image}: {a.tolist()}")


def pixtral_vis_from_sizes(sizes, patch):
    """Pixtral: số token [IMG] = (h // patch) · (w // patch) với (h, w) là cỡ ảnh sau đổi cỡ; [IMG_BREAK], [IMG_END] không tính."""
    return np.array([(int(h) // patch) * (int(w) // patch) for h, w in sizes], dtype=np.float32)


def strip_bos(text, bos):
    """Mẫu hội thoại Gemma đã chứa <bos>; bộ xử lý thêm <bos> lần nữa khi mã hóa. Bỏ cái trong văn bản để chỉ còn một."""
    return text[len(bos):] if bos and text.startswith(bos) else text


def count_vis(input_ids, tid):
    """Số token ảnh mỗi hàng. input_ids: mảng (n, L) numpy hoặc tensor."""
    a = np.asarray(input_ids.cpu() if hasattr(input_ids, "cpu") else input_ids)
    return (a == int(tid)).sum(axis=1).astype(np.float32)


def qwen_vis_from_thw(thw, merge):
    return np.array([t * h * w // (merge * merge) for t, h, w in thw], dtype=np.float32)


def images_arg(family, imgs):
    return [[im] for im in imgs] if family in NESTED_IMAGES else list(imgs)


def messages(text, with_image):
    content = ([{"type": "image"}] if with_image else []) + [{"type": "text", "text": text}]
    return [{"role": "user", "content": content}]


def sc_score(texts, norm):
    """Protocol v2 mục 6: 1 − (số mẫu trùng câu trả lời phổ biến nhất sau norm) / k. Câu từ chối tính như một câu trả lời."""
    from collections import Counter
    if not texts:
        return float("nan")
    c = Counter(norm(t) for t in texts)
    return 1.0 - max(c.values()) / float(len(texts))


# ------------------------------------------------------------------ GPU (chỉ chạy trên Kaggle)
class VLMSignals2:
    """procs: dict mã ngân sách -> bộ xử lý đã đặt ngân sách. Mã ngân sách là 256 / 512 / 1024 cho mọi họ, nghĩa là
    thấp / giữa / cao (protocol v2 mục 4.2); 0 = Q0 không ảnh. Số token ảnh thật nằm ở n_vis."""

    def __init__(self, model, procs, family, lang, layer_fracs=V.LAYER_FRACS, max_new=32, log=print):
        assert family in FAMILIES and lang in LANG_CFG
        self.model, self.procs, self.family, self.lang = model, procs, family, lang
        self.cfg = LANG_CFG[lang]
        self.max_new, self.log = int(max_new), log
        p0 = next(iter(procs.values()))
        self.tok = p0.tokenizer
        self.num_layers = V.num_text_layers(model)
        self.layer_idx = V.layer_indices(self.num_layers, layer_fracs)
        self.abst_ids = abstain_token_ids(self.tok, self.cfg["abst"])
        self.exact_ids = exact_token_ids(self.tok, self.cfg["abst"])
        self.abst_strings = [self.tok.decode([i]) for i in self.abst_ids]
        self.exact_strings = [self.tok.decode([i]) for i in self.exact_ids]
        self.img_tid = vis_token_id(model, p0, family)
        self.n_clipped = 0
        self.n_clipped_primary = 0
        self.failed_items = []          # câu đơn không chạy được: ghi lại, thay bằng hàng NaN (câu không hợp lệ)
        self._row_shapes = None         # hình dạng và kiểu một hàng, lấy từ lô chạy được đầu tiên
        self.batch_hint = {}

    def token_report(self):
        """Thăm dò T3: ghi id và chuỗi giải mã của token đầu mỗi cụm từ chối."""
        return {"abst_ids": self.abst_ids, "abst_strings": self.abst_strings, "exact_ids": self.exact_ids,
                "exact_strings": self.exact_strings, "image_token_id": self.img_tid, "num_layers": self.num_layers,
                "layer_idx": self.layer_idx}

    def _device(self):
        try:
            return self.model.get_input_embeddings().weight.device
        except Exception:
            return next(self.model.parameters()).device

    def _inputs(self, imgs, questions, budget):
        no_img = int(budget) == V.Q0_BUDGET
        proc = self.procs[min(self.procs)] if no_img else self.procs[int(budget)]
        tok = proc.tokenizer
        tok.padding_side = "left"
        tmpl = self.cfg["prompt_q0"] if no_img else self.cfg["prompt"]
        texts = [proc.apply_chat_template(messages(tmpl.format(q=q), not no_img), add_generation_prompt=True) for q in questions]
        if self.family in BOS_IN_TEMPLATE:
            texts = [strip_bos(t, getattr(tok, "bos_token", None)) for t in texts]
        if tok.pad_token is None:                 # Mistral/Pixtral có thể không đặt token đệm
            tok.pad_token = tok.eos_token
        if no_img:
            inp = proc(text=texts, return_tensors="pt", padding=True)
        else:
            inp = proc(text=texts, images=images_arg(self.family, imgs), return_tensors="pt", padding=True)
        if len(texts) > 1 and not bool(inp["attention_mask"][:, -1].all()):
            raise V.PaddingSideError("đệm không nằm bên trái")
        if no_img:
            n_vis = np.zeros(len(texts), dtype=np.float32)
        else:
            n_vis = count_vis(inp["input_ids"], self.img_tid)
            if self.family == "qwen":
                merge = int(getattr(proc.image_processor, "merge_size", 2))
                ref = qwen_vis_from_thw(inp["image_grid_thw"].tolist(), merge)
                if not np.array_equal(ref, n_vis):
                    raise RuntimeError(f"n_vis lệch công thức Qwen: {n_vis.tolist()} so với {ref.tolist()}")
            elif self.family == "gemma3":
                check_gemma3_vis(n_vis, int(getattr(proc, "image_seq_length", GEMMA3_TOKENS_PER_IMAGE)))
            elif self.family == "pixtral" and "image_sizes" in inp:
                ps = int(getattr(proc, "patch_size", 16)) * int(getattr(proc, "spatial_merge_size", 1))
                ref = pixtral_vis_from_sizes(np.asarray(inp["image_sizes"].cpu() if hasattr(inp["image_sizes"], "cpu") else inp["image_sizes"]).tolist(), ps)
                if not np.array_equal(ref, n_vis):
                    raise RuntimeError(f"n_vis lệch công thức Pixtral: {n_vis.tolist()} so với {ref.tolist()}")
        return inp, tok, n_vis

    def _batch(self, imgs, questions, budget):
        import torch
        inp, tok, n_vis = self._inputs(imgs, questions, budget)
        inp = inp.to(self._device())
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        with torch.no_grad():
            out = self.model.generate(**inp, max_new_tokens=self.max_new, do_sample=False, temperature=None, top_p=None, top_k=None,
                                      repetition_penalty=1.0, return_dict_in_generate=True, output_scores=True, output_logits=True,
                                      output_hidden_states=True, pad_token_id=pad_id)
            plen = inp["input_ids"].shape[1]
            gen = out.sequences[:, plen:]
            raw = getattr(out, "logits", None) or out.scores
            p0 = torch.softmax(raw[0].float(), dim=-1)
            p_abst = p0[:, self.abst_ids].sum(-1)
            p_exact = p0[:, self.exact_ids].sum(-1)
            ent = -(p0 * torch.log(p0.clamp_min(1e-12))).sum(-1)
            top1 = p0.max(-1).values
            ts = self.model.compute_transition_scores(out.sequences, raw, normalize_logits=True).float()
            valid = (gen != pad_id).float().to(ts.device)
            mean_lp = (ts * valid).sum(1) / valid.sum(1).clamp(min=1)
            hs0 = out.hidden_states[0]
            Hf = torch.stack([hs0[L][:, -1, :].float().cpu() for L in self.layer_idx], dim=1).numpy()
            self.n_clipped_primary += int((np.abs(Hf[:, V.LAYER_FRACS.index(V.PRIMARY_FRAC)]) > 6e4).sum())
            H, nclip = V.clip_to_f16(Hf)
            self.n_clipped += nclip
            dec = tok.batch_decode(gen, skip_special_tokens=True)
        return {"text": [t.strip() for t in dec], "p_abst": p_abst.cpu().numpy().astype(np.float32),
                "p_exact": p_exact.cpu().numpy().astype(np.float32), "mean_lp": mean_lp.cpu().numpy().astype(np.float32),
                "ent1": ent.cpu().numpy().astype(np.float32), "top1": top1.cpu().numpy().astype(np.float32), "n_vis": n_vis, "H": H}

    MAX_FAILED = 25   # quá số câu hỏng này thì coi là lỗi hệ thống, dừng lượt

    def _nan_row(self):
        out = {"text": [""]}
        for k, (shp, dt) in self._row_shapes.items():
            fill = np.nan if np.issubdtype(dt, np.floating) else -1
            out[k] = np.full((1,) + shp, fill, dtype=dt)
        return out

    def batch_safe(self, imgs, questions, budget):
        """Như vlmsig.VLMSignals.batch_safe: hết bộ nhớ thì chia đôi lô; đệm sai thì chạy từng câu.
        Thêm ở v2: lỗi khác ở lô nhiều câu thì chạy từng câu; một câu đơn vẫn lỗi thì ghi vào failed_items và trả hàng NaN
        (câu đó không hợp lệ theo mục 18.9), để một câu không làm mất cả lượt. Quá MAX_FAILED câu thì dừng."""
        kind, msg = None, ""
        try:
            res = self._batch(imgs, questions, budget)
            if self._row_shapes is None:
                self._row_shapes = {k: (res[k].shape[1:], res[k].dtype) for k in V.ARR_KEYS}
            return res
        except V.PaddingSideError as e:
            kind, msg = "pad", str(e)
        except Exception as e:
            kind = "oom" if V.is_oom(e) else "other"
            msg = f"{type(e).__name__}: {str(e)[:160]}"
        V.cleanup()
        if len(imgs) == 1:
            if self._row_shapes is None:
                raise RuntimeError("không chạy được một câu đơn (chưa có lô nào chạy được): " + msg)
            self.failed_items.append({"budget": int(budget), "q": questions[0][:80], "kind": kind, "msg": msg})
            self.log(f"  câu đơn lỗi ({kind}), ghi NaN: {msg}")
            if len(self.failed_items) > self.MAX_FAILED:
                raise RuntimeError(f"quá {self.MAX_FAILED} câu lỗi: dừng lượt. Lỗi cuối: " + msg)
            return self._nan_row()
        if kind == "oom":
            self.batch_hint[int(budget)] = max(1, len(imgs) // 2)
            self.log(f"  hết bộ nhớ ở lô {len(imgs)} (ngân sách {budget}): chia đôi")
            m = len(imgs) // 2
            parts = [self.batch_safe(imgs[:m], questions[:m], budget), self.batch_safe(imgs[m:], questions[m:], budget)]
        else:
            self.log(f"  {'đệm sai' if kind == 'pad' else 'lỗi ' + msg}: chạy từng câu một")
            parts = [self.batch_safe([im], [q], budget) for im, q in zip(imgs, questions)]
        return {"text": [t for p in parts for t in p["text"]], **{k: np.concatenate([p[k] for p in parts]) for k in V.ARR_KEYS}}

    def sample(self, img, question, budget, k=5, temperature=0.7, top_p=0.9, seed=0):
        """SC: k mẫu cho MỘT câu trong một lần gọi generate (num_return_sequences = k; transformers nhân bản đầu vào,
        nên prefill chạy k lần, không dùng chung), hạt giống theo câu. top_k = 0 tắt top-k, để không lấy top_k của
        generation_config của mô hình (Qwen2.5-VL ghi top_k nhỏ, sẽ làm k mẫu giống hệt nhau)."""
        import torch
        inp, tok, _ = self._inputs([img], [question], budget)
        inp = inp.to(self._device())
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))
        with torch.no_grad():
            out = self.model.generate(**inp, max_new_tokens=self.max_new, do_sample=True, temperature=float(temperature),
                                      top_p=float(top_p), top_k=0, num_return_sequences=int(k), repetition_penalty=1.0,
                                      pad_token_id=pad_id)
        plen = inp["input_ids"].shape[1]
        return [t.strip() for t in tok.batch_decode(out[:, plen:], skip_special_tokens=True)]
'''
for m_, s_ in SRCS.items():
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

# ---------------- ô 3 ----------------
REPO = "duytranus/ViInfographicVQA"       # ảnh tiếng Việt (v1); giấy phép dữ liệu CHƯA rõ: không phát hành lại ảnh
MODELS = json.loads('[{"id": "Qwen/Qwen2.5-VL-7B-Instruct", "family": "qwen", "spec": {"256": 256, "512": 512, "1024": 1024}, "codes": [256, 512, 1024], "runs": {"vi": [["fit", ["D2"]]]}}, {"id": "Qwen/Qwen3-VL-8B-Instruct", "family": "qwen", "spec": {"256": 256, "512": 512, "1024": 1024}, "codes": [256, 512, 1024], "runs": {"vi": [["fit", ["D2"]]]}}]')
NEED_SETS = sorted({(ds_, set_) for m_ in MODELS for ds_ in m_["runs"] for set_ in ("fit", "eval")
                    if any(s_ == set_ for s_, _ in m_["runs"][ds_]) or set_ == "fit"})      # FIT luôn cần (kiểm fp16 trên FIT)
DATASETS = sorted({ds_ for ds_, _ in NEED_SETS})
ALLOW_REDUCED_POWER = bool(globals().get("ALLOW_REDUCED_POWER", False))   # chỉ đặt True sau khi đã ghi deviation (mục 2.4)
SUMMARY["models_config"] = MODELS
SUMMARY["need_sets"] = [list(x) for x in NEED_SETS]
log("cấu hình:", json.dumps(MODELS, ensure_ascii=False))

# ---------------- ô 4 ----------------
import PIL.Image
def px_sha(im):
    # mã băm điểm ảnh RGB, như v1 và thăm dò T
    a_ = np.ascontiguousarray(np.asarray(im.convert("RGB")))
    return hashlib.sha256(str(a_.shape).encode() + a_.tobytes()).hexdigest()
class StopModel(Exception):
    pass

# ---------------- ô 5 ----------------
# đọc tệp split và tải ảnh từ Hugging Face (dùng chung cho M1–M4)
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

# ---------------- ô 6 ----------------
def unit_of(proc):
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
    for b_ in sorted({b for _, b in CONDS.values() if b > 0}):     # Q0 (b = 0) dùng bộ xử lý bất kỳ, không ảnh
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
        if path is None:
            return None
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

# ---------------- ô 7 ----------------
t_ = time.time()
import PIL.Image
import hashlib
import numpy as np
STAGES = {("en", "fit"): "v2_en_fit_erase", ("en", "eval"): "v2_en_eval_erase", ("vi", "fit"): "fit_erase", ("vi", "eval"): "eval_erase"}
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

# ---------------- ô 8 ----------------
V.MAX_NEW = 32                            # protocol v2 mục 4.5: đặt cứng
BATCH_BY_LEVEL = {"high": 2, "mid": 3, "low": 4, "q0": 8}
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

# ---------------- ô 9 ----------------
SUMMARY["complete"] = bool(all(d_.get("complete") for m_ in SUMMARY["models"].values() for d_ in m_["datasets"].values()))
SUMMARY["timing_seconds"] = TIMING
SUMMARY["total_hours"] = round((time.time() - T0) / 3600, 2)
P.dump_json(os.path.join(OUT, "summary.json"), SUMMARY)
log("XONG. Tổng", SUMMARY["total_hours"], "giờ. Đủ:", SUMMARY["complete"], "| Đầu ra:", OUT)

