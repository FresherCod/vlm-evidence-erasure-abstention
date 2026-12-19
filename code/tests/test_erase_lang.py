"""Kiểm erase_lang (protocol v2 mục 2.3). Không cần GPU.

- lang="vi" phải dùng đúng các đối tượng của erase.py v1 (kiểm `is`), kể cả sau khi đã đổi qua "en" rồi đổi lại.
- Phát lại định vị đáp án (locate_item_v3) trên OCR đã lưu của M1/M2 v1, sau một vòng en -> vi: phải trùng từng câu.
- Luật tiếng Anh: tách mảnh, dấu phẩy ngăn nghìn, phần lõi, từ dừng.
"""
import json
import os
import sys

import pytest

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "src", "evabst"))
import erase as E  # noqa: E402
import erase_lang as L  # noqa: E402

ROOT = os.path.join(HERE, "..")
ORIG = {k: getattr(E, k) for k in ("QUESTION_STOPWORDS", "GENERIC_PREFIXES", "_SPLIT_PARTS", "golds_for_matching")}


@pytest.fixture(autouse=True)
def _reset():
    L.set_lang("vi")
    yield
    L.set_lang("vi")


def test_vi_is_identity_after_roundtrip():
    L.set_lang("en")
    assert E.QUESTION_STOPWORDS is not ORIG["QUESTION_STOPWORDS"]
    L.set_lang("vi")
    for k, v in ORIG.items():
        assert getattr(E, k) is v, k
    with L.use_lang("en"):
        assert L.get_lang() == "en"
    assert L.get_lang() == "vi" and E.golds_for_matching is ORIG["golds_for_matching"]


def test_unknown_lang():
    with pytest.raises(ValueError):
        L.set_lang("fr")


def test_en_split_and_thousands():
    it = {"golds": ["Spain, France; Italy\nGreece"], "answer_source": "multi-span"}
    with L.use_lang("en"):
        assert E.golds_for_matching(it) == ["Spain", " France", " Italy", "Greece"]
        assert E.answer_parts("Spain, France; Italy\nGreece") == {"spain", "france", "italy", "greece"}
        # dấu phẩy ngăn nghìn không tách
        assert E.answer_parts("1,200, 3,450") == {"1,200", "3,450"}
        assert E.golds_for_matching({"golds": ["12,345,678"], "answer_source": "multi-span"}) == ["12,345,678"]
        # " and " không tách
        assert E.answer_parts("Bosnia and Herzegovina") == {"bosnia and herzegovina"}
        assert E.em_correct("France, Spain", ["Spain, France"], "multi-span")
        assert not E.em_correct("France", ["Spain, France"], "multi-span")
        assert E.em_correct("1,200", ["1,200"], "image-span")
    # tiếng Việt vẫn tách " và " như v1
    assert E.answer_parts("Hà Nội và Huế") == {"hà nội", "huế"}


def test_en_core_and_stopwords():
    with L.use_lang("en"):
        assert E.core_variant("the United Kingdom") == "united kingdom"
        assert E.core_variant("United Kingdom") is None
        q = E.question_tokens("What percentage of the total respondents are from Asia?")
        assert q == {"respondents", "asia"}
        assert E.shares_question_words("Asia Pacific", q)          # "asia" dài 4 ký tự
        assert not E.shares_question_words("What is the rate", q)   # chỉ từ dừng
    # tiếng Việt: danh sách v1
    assert "infographic" in E.QUESTION_STOPWORDS and "respondents" not in E.QUESTION_STOPWORDS


def test_strip_thousands():
    assert L.strip_thousands("1,200,300 people") == "1200300 people"
    assert L.strip_thousands("a,b 12,34") == "a,b 12,34"


def test_config_snapshot():
    s = L.config_snapshot("en")
    assert s["split_regex"] == L.SPLIT_EN.pattern and s["generic_prefixes"] == ["the", "a", "an"]
    assert L.config_snapshot("vi")["split_regex"] == ORIG["_SPLIT_PARTS"].pattern


@pytest.mark.parametrize("stage", ["nckh2_evabst_main_fit_erase", "nckh2_evabst_main_eval_erase"])
def test_vi_replay_locate_matches_v1(stage):
    """Phát lại locate_item_v3 trên OCR đã lưu của lượt chính v1, sau một vòng en -> vi."""
    d = os.path.join(ROOT, "data", "kaggle_out_main", stage)
    if not os.path.isdir(d):
        pytest.skip("không có đầu ra v1 cục bộ")
    items = {it["qid"]: it for it in json.load(open(os.path.join(d, "items.json"), encoding="utf-8"))}
    recs = json.load(open(os.path.join(d, "erase_records.json"), encoding="utf-8"))
    L.set_lang("en")
    L.set_lang("vi")
    cache, n = {}, 0
    for r in recs:
        if r.get("answer_source") not in E.ELIGIBLE_SOURCES:
            continue
        g = os.path.basename(r["group"])
        if g not in cache:
            o = json.load(open(os.path.join(d, "ocr", g + ".json"), encoding="utf-8"))
            cache = {g: [o["full"], o["tiled"]]}
        loc = E.locate_item_v3(items[r["qid"]], cache[g])
        assert bool(loc["ok"]) == r["located"], r["qid"]
        assert [list(b) for b in loc["boxes"]] == r["answer_boxes"], r["qid"]
        assert loc["match"] == r["match"], r["qid"]
        n += 1
    assert n > 500
