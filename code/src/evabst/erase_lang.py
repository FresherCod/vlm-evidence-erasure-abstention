"""Protocol v2 mục 2.3: tham số hóa theo ngôn ngữ ba phần của luật xóa bản 3 (và của chấm EM) vốn gắn tiếng Việt.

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
