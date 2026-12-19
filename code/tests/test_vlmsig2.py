"""Kiểm phần thuần Python của vlmsig2 (protocol v2 mục 4.2–4.3, 6). Phần GPU kiểm ở thăm dò T2/T3 trên Kaggle."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "evabst"))
import vlmsig as V  # noqa: E402
import vlmsig2 as V2  # noqa: E402


class FakeTok:
    """Tách từ giả: mỗi từ (theo khoảng trắng, giữ khoảng trắng đầu) là một token."""

    def __init__(self):
        self.vocab = {}

    def _id(self, s):
        return self.vocab.setdefault(s, len(self.vocab) + 1)

    def __call__(self, text, add_special_tokens=False):
        import re
        toks = re.findall(r"\s?\S+", text)
        return type("R", (), {"input_ids": [self._id(t) for t in toks]})()

    def decode(self, ids):
        inv = {v: k for k, v in self.vocab.items()}
        return "".join(inv[i] for i in ids)


def test_lang_cfg_vi_is_v1():
    c = V2.LANG_CFG["vi"]
    assert c["prompt"] is V.PROMPT and c["prompt_q0"] is V.PROMPT_Q0 and c["abst"] is V.ABST_PHRASES and c["refusal"] is V.is_refusal


def test_en_prompts_and_refusal():
    c = V2.LANG_CFG["en"]
    assert "NOT ENOUGH INFORMATION" in c["prompt"] and c["prompt"].endswith("Question: {q}")
    assert c["prompt_q0"].endswith("Question: {q}")
    assert V2.is_refusal_en("Not enough information.") and V2.is_refusal_en("NOT ENOUGH INFORMATION")
    assert not V2.is_refusal_en("42%") and not V2.is_refusal_en("information")
    assert not V.is_refusal("NOT ENOUGH INFORMATION")     # hàm v1 là tiếng Việt: lý do phải có is_refusal_en


def test_abstain_and_exact_ids_en():
    tok = FakeTok()
    a = V2.abstain_token_ids(tok, V2.ABST_PHRASES_EN)
    e = V2.exact_token_ids(tok, V2.ABST_PHRASES_EN)
    strs = {tok.decode([i]) for i in a}
    assert {"NOT", "Not", "not", " NOT", " Not", " not"} <= strs
    assert {tok.decode([i]) for i in e} == {"NOT", " NOT"}


def test_count_vis_and_qwen_formula():
    ids = np.array([[0, 7, 7, 7, 1], [7, 7, 2, 3, 7]])
    assert V2.count_vis(ids, 7).tolist() == [3.0, 3.0]
    assert V2.qwen_vis_from_thw([[1, 32, 32], [1, 16, 64]], 2).tolist() == [256.0, 256.0]


def test_family_and_images_arg():
    assert V2.family_of("Qwen/Qwen2.5-VL-7B-Instruct") == "qwen"
    assert V2.family_of("Qwen/Qwen3-VL-8B-Instruct") == "qwen"
    assert V2.family_of("OpenGVLab/InternVL3-8B-hf") == "internvl"
    assert V2.family_of("HuggingFaceM4/Idefics3-8B-Llama3") == "idefics3"
    with pytest.raises(ValueError):
        V2.family_of("llava-hf/llava-onevision-qwen2-7b-ov-hf")   # 2026-12-08: gemma3 nay được hỗ trợ (deviation V2-D1)
    assert V2.images_arg("idefics3", ["a", "b"]) == [["a"], ["b"]]
    assert V2.images_arg("qwen", ["a", "b"]) == ["a", "b"]


def test_messages():
    assert V2.messages("x", True)[0]["content"] == [{"type": "image"}, {"type": "text", "text": "x"}]
    assert V2.messages("x", False)[0]["content"] == [{"type": "text", "text": "x"}]


def test_sc_score():
    n = str.lower
    assert V2.sc_score(["A", "a", "a", "a", "a"], n) == 0.0
    assert V2.sc_score(["a", "b", "c", "d", "e"], n) == pytest.approx(0.8)
    assert V2.sc_score(["a", "a", "b", "b", "NOT ENOUGH INFORMATION"], n) == pytest.approx(0.6)
    assert np.isnan(V2.sc_score([], n))


def test_image_token_id_lookup():
    class P:
        image_token_id = 151655
    assert V2.image_token_id(object(), P()) == 151655

    class C:
        image_token_id = None
        image_token_index = 128257

    class M:
        config = C()
    assert V2.image_token_id(M(), object()) == 128257
    with pytest.raises(RuntimeError):
        V2.image_token_id(object(), object())


# ------------------------------------------------------------------ Gemma 3 (deviation V2-D1, 2026-12-08)
class _Tok:
    image_token_id = 262144
    boi_token_id = 255999
    bos_token = "<bos>"


class _Proc:
    tokenizer = _Tok()
    image_token_id = 255999          # Gemma3Processor: token MỞ ảnh, không phải token được đếm


class _Cfg:
    image_token_index = 262144


class _Model:
    config = _Cfg()


def test_family_gemma3_from_kaggle_path():
    assert V2.family_of("/kaggle/input/models/google/gemma-3/transformers/gemma-3-4b-it/1") == "gemma3"
    assert V2.family_of("google/gemma-3-4b-it") == "gemma3"


def test_gemma3_counts_soft_image_token_not_boi():
    assert V2.vis_token_id(_Model(), _Proc(), "gemma3") == 262144


def test_gemma3_token_id_disagreement_raises():
    class _C2:
        image_token_index = 1
    class _M2:
        config = _C2()
    with pytest.raises(RuntimeError):
        V2.vis_token_id(_M2(), _Proc(), "gemma3")


def test_check_gemma3_vis():
    V2.check_gemma3_vis(np.array([256, 768, 1280]))
    with pytest.raises(RuntimeError):
        V2.check_gemma3_vis(np.array([256, 257]))
    with pytest.raises(RuntimeError):
        V2.check_gemma3_vis(np.array([0]))


def test_strip_bos_only_leading():
    assert V2.strip_bos("<bos><start_of_turn>user", "<bos>") == "<start_of_turn>user"
    assert V2.strip_bos("<start_of_turn>user <bos>", "<bos>") == "<start_of_turn>user <bos>"
    assert V2.strip_bos("abc", None) == "abc"


def test_images_nested_for_gemma3():
    assert V2.images_arg("gemma3", ["a", "b"]) == [["a"], ["b"]]
    assert V2.images_arg("qwen", ["a", "b"]) == ["a", "b"]


# ------------------------------------------------------------------ Pixtral (dự phòng thứ hai, deviation V2-D1)
def test_family_pixtral():
    assert V2.family_of("mistral-community/pixtral-12b") == "pixtral"
    assert "pixtral" in V2.FAMILIES and "pixtral" in V2.BOS_IN_TEMPLATE


def test_pixtral_vis_formula_excludes_break_tokens():
    # ảnh đổi cỡ 768 x 320, patch 16: 48 hàng x 20 cột = 960 token [IMG]
    assert V2.pixtral_vis_from_sizes([[768, 320], [32, 48]], 16).tolist() == [960.0, 6.0]
