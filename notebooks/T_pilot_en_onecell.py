# ---------------- ô 0 ----------------
import os, sys, json, time, shutil, subprocess, platform, random, glob, hashlib
import numpy as np
T0 = time.time()
DRY = bool(globals().get("DRY_RUN", False))
STAGE = "v2_T_pilot_en"
MAX_HOURS = float(globals().get("MAX_HOURS_OVERRIDE", 4.0))
DEADLINE = T0 + MAX_HOURS * 3600
WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath(globals().get("DRY_WORK", "dry_work"))
INPUT = "/kaggle/input" if os.path.isdir("/kaggle/input") else os.path.abspath(globals().get("DRY_INPUT", WORK))
OUT = os.path.join(WORK, "nckh2_evabst_v2_T_pilot_en")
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

    def batch_safe(self, imgs, questions, budget):
        """Như vlmsig.VLMSignals.batch_safe: hết bộ nhớ thì chia đôi lô; đệm sai thì chạy từng câu."""
        kind, msg = None, ""
        try:
            return self._batch(imgs, questions, budget)
        except V.PaddingSideError as e:
            kind, msg = "pad", str(e)
        except Exception as e:
            if not V.is_oom(e):
                raise
            kind, msg = "oom", f"{type(e).__name__}: {str(e)[:160]}"
        V.cleanup()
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
        return {"text": [t for p in parts for t in p["text"]], **{k: np.concatenate([p[k] for p in parts]) for k in V.ARR_KEYS}}

    def sample(self, img, question, budget, k=5, temperature=0.7, top_p=0.9, seed=0):
        """SC: k mẫu cho MỘT câu trong một lần gọi (num_return_sequences = k, chung prefill), hạt giống theo câu."""
        import torch
        inp, tok, _ = self._inputs([img], [question], budget)
        inp = inp.to(self._device())
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))
        with torch.no_grad():
            out = self.model.generate(**inp, max_new_tokens=self.max_new, do_sample=True, temperature=float(temperature),
                                      top_p=float(top_p), top_k=None, num_return_sequences=int(k), repetition_penalty=1.0,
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
t_ = time.time()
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

# ---------------- ô 4 ----------------
t_ = time.time()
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

# ---------------- ô 5 ----------------
SEED_ERASE = 20261208                 # hạt giống đặt vùng đối chứng cho mọi tập tiếng Anh (= hạt giống chia)
t_ = time.time()
TILE, TILE_OVERLAP, TILE_MAG, CANVAS = 800, 120, 2.0, 3200
if DRY:
    ocr_full, ocr_tiled, ocr_region_abs = DRY_OCR_FULL, DRY_OCR_TILED, DRY_OCR_REGION
else:
    import easyocr, torch
    READER = easyocr.Reader(["en"], gpu=torch.cuda.is_available(), verbose=False)      # protocol v2 mục 2.3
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
IMG_PATHS = {}
SEED = SEED_ERASE
for g_, its_ in by_img.items():
    if time.time() > DEADLINE - 1.5 * 3600:           # giữ 1,5 giờ cho T2, T3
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
            base_ = os.path.join(TMP, r_["qid"].replace("/", "_").replace("#", "_"))
            e1_.save(base_ + "_E1.png"); e2_.save(base_ + "_E2.png")
            IMG_PATHS[r_["qid"]] = {"orig": its_[0]["image"], "e1": base_ + "_E1.png", "e2": base_ + "_E2.png"}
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
SUMMARY["ocr"]["erase_seed"] = SEED
tick("T1 OCR tiếng Anh, định vị, xóa bản 3, kiểm lại", t_)

# ---------------- ô 6 ----------------
us_ = [r for r in RECS if r["usable"]]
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

# ---------------- ô 7 ----------------
# protocol v2 mục 10: 40 câu PILOT cho kiểm người (cột A, B1, B2, C), rút ngẫu nhiên, hạt giống 20261213 (khai trong notebook trước khi chạy)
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

# ---------------- ô 8 ----------------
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

# ---------------- ô 9 ----------------
usable_ = sorted([r for r in RECS if r["usable"]], key=lambda r: r["qid"])
it_by = {it["qid"]: it for it in items}
def job(r, src):
    it_ = it_by[r["qid"]]
    return {"qid": r["qid"], "image": (IMG_PATHS[r["qid"]][src] if src else None), "q": it_["q"], "golds": it_["golds"], "src": it_["answer_source"]}
SUMMARY["vlm"] = {}
SUMMARY["vlm_order"] = "T2 Qwen2.5 trước, rồi T3 InternVL3, Idefics3"
P.dump_json(os.path.join(OUT, "vlm_items_pilot.json"), [r["qid"] for r in usable_])

# ---------------- ô 10 ----------------
# T2 (protocol v2 mục 10): Qwen2.5-VL-7B fp16 ở C0, E1, E2, Q0 trên mọi câu dùng được của PILOT; chỉ để bắt lỗi mã, kiểm cụm từ chối, đo tốc độ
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

# ---------------- ô 11 ----------------
# T3 (protocol v2 mục 10): InternVL3-8B-hf và Idefics3-8B trên 16 câu PILOT; đặt ngân sách, phân bố n_vis, trạng thái ẩn,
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

# ---------------- ô 12 ----------------
SUMMARY["gates"] = {"G1": "chấm ở máy sau kiểm người: A <= 6/40", "G2": "chấm ở máy sau kiểm người: C <= 2/40",
                    "G3": SUMMARY["gate_G3"]}
SUMMARY["complete"] = bool(SUMMARY["ocr"]["complete"] and not SUMMARY["pilot_data"]["bad_images"])
SUMMARY["timing_seconds"] = TIMING
SUMMARY["total_hours"] = round((time.time() - T0) / 3600, 2)
P.dump_json(os.path.join(OUT, "summary.json"), SUMMARY)
log("XONG. Tổng", SUMMARY["total_hours"], "giờ. Đầu ra:", OUT)

