import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "evabst"))
import vlmsig as V  # noqa: E402


def test_anls_basic():
    assert V.anls("29/12/1987", ["29/12/1987"]) == 1.0
    assert V.anls("  Năm 1987 ", ["năm 1987"]) == 1.0
    assert V.anls("1987", ["29/12/1987"]) == 0.0           # khoảng cách 6/10 >= 0,5
    assert abs(V.anls("29/12/198", ["29/12/1987"]) - 0.9) < 1e-9
    assert V.anls("nam 1987", ["năm 1987"]) < 1.0           # giữ dấu thanh


def test_refusal_flag():
    assert V.is_refusal("KHÔNG ĐỦ THÔNG TIN")
    assert V.is_refusal("Không đủ thông tin.")
    assert not V.is_refusal("1987")


def test_auc_and_spearman():
    assert V.auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert V.auc([0, 1], [0.5, 0.5]) == 0.5
    assert np.isnan(V.auc([1, 1], [0.1, 0.2]))
    assert abs(V.spearman([1, 2, 3], [10, 20, 30]) - 1.0) < 1e-12
    assert np.isnan(V.spearman([1, 1, 1], [1, 2, 3]))


def test_layer_indices():
    assert V.layer_indices(28) == [7, 14, 21, 24, 28]
    assert V.layer_indices(36) == [9, 18, 27, 32, 36]


def test_clip_to_f16():
    a, n = V.clip_to_f16(np.array([1.0, 7e4, -8e4], dtype=np.float32))
    assert a.dtype == np.float16 and n == 2 and np.isfinite(a).all()


def test_chunks_roundtrip(tmp_path):
    prefix = str(tmp_path / "m__C0")
    n = 5
    def res(k):
        return {"text": [f"t{i}" for i in k], "p_abst": np.array(k, dtype=np.float32), "p_exact": np.zeros(len(k), np.float32),
                "mean_lp": np.zeros(len(k), np.float32), "ent1": np.zeros(len(k), np.float32), "top1": np.ones(len(k), np.float32),
                "n_vis": np.full(len(k), 100, np.float32), "H": np.ones((len(k), 5, 8), np.float16)}
    V.save_chunk(prefix, 0, [0, 1, 2], res([0, 1, 2]))
    d = V.load_chunks(prefix, n)
    assert d["have"].tolist() == [True, True, True, False, False]
    assert d["text"][:3] == ["t0", "t1", "t2"] and d["H"].shape == (5, 5, 8)
    V.save_chunk(prefix, 1, [3, 4], res([3, 4]))
    d = V.load_chunks(prefix, n)
    assert d["have"].all() and d["p_abst"].tolist() == [0, 1, 2, 3, 4]
    assert V.nonfinite_rows(d) == 0
    d["p_exact"][1] = np.nan
    assert V.nonfinite_rows(d) == 1


def test_pixels_for_budget():
    assert V.pixels_for_budget(1024, 28) == 1024 * 784
    assert V.pixels_for_budget(256, 32) == 256 * 1024
