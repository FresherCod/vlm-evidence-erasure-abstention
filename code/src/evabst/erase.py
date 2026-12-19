"""Hàm thuần (numpy + PIL, không GPU) cho đề tài vietnamese_infographic_evidence_abstention.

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
