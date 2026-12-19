"""Kiểm các mảnh thuần của scripts/analyze_v2.py (protocol v2 mục 7, 9): xếp hạng theo tỷ lệ, mô phỏng hai bậc, chọn điểm vận hành,
biên Pareto, đường cố định nội suy, quy tắc đếm K1/K2. Kiểm end-to-end có hiệu ứng cài sẵn ở scripts/dryrun_v2_main.py."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
import analyze_v2 as AV  # noqa: E402


def test_top_mask_count_ties_nan():
    s = np.array([0.5, 0.9, 0.9, np.nan, 0.1])
    m = AV.top_mask(s, 0.4)                       # k = floor(0,4·5 + 0,5) = 2
    assert m.tolist() == [False, True, True, False, False]
    m = AV.top_mask(s, 0.2)                       # hòa 0,9: câu đứng trước lên trước
    assert m.tolist() == [False, True, False, False, False]
    m = AV.top_mask(s, 1.0)                       # NaN xếp cuối nhưng vẫn lên khi r = 1
    assert m.all()
    assert not AV.top_mask(s, 0.0).any()
    assert AV.top_mask(np.zeros(10), 0.05).sum() == 1      # floor(0,5 + 0,5) = 1


def test_simulate_two_stage_conditional_rate():
    n = 10
    s1 = np.arange(n, dtype=float)                # câu 9, 8, 7, 6 lên giữa với r1 = 0,4
    s2 = np.array([0, 0, 0, 0, 0, 0, 1, 3, 2, 0], float)      # trong 4 câu đã lên, r2 = 0,5 -> 2 câu điểm bậc 2 cao nhất: 7, 8
    em = {"low": np.zeros(n), "mid": np.full(n, 0.5), "high": np.ones(n)}
    cost = {"low": np.full(n, 1.0), "mid": np.full(n, 2.0), "high": np.full(n, 4.0)}
    e, c, u1, u2 = AV.simulate(s1, s2, 0.4, 0.5, em, cost)
    assert np.where(u1)[0].tolist() == [6, 7, 8, 9]
    assert np.where(u2)[0].tolist() == [7, 8]
    assert e.tolist() == [0, 0, 0, 0, 0, 0, 0.5, 1, 1, 0.5]
    assert c.tolist() == [1, 1, 1, 1, 1, 1, 3, 7, 7, 3]
    e0, c0, u10, u20 = AV.simulate(s1, s2, 0.4, 0.0, em, cost)
    assert not u20.any() and c0.sum() == 10 + 4 * 2


def test_select_point_cap_and_ties():
    pts = [(0.1, 0.0, 0.70, 400.0), (0.2, 0.5, 0.80, 512.0), (0.3, 0.0, 0.80, 500.0), (0.15, 0.0, 0.80, 500.0), (0.5, 0.5, 0.95, 700.0)]
    assert AV.select_point(pts, 512.0) == (0.15, 0.0, 0.80, 500.0)          # EM cao nhất trong giới hạn; hòa: chi phí thấp, r1 thấp
    assert AV.select_point(pts, 300.0) is None
    assert AV.select_point(pts, 1e9)[2] == 0.95


def test_pareto():
    pts = [(0.1, 0, 0.5, 100.0), (0.2, 0, 0.6, 200.0), (0.3, 0, 0.55, 250.0), (0.4, 0, 0.6, 300.0), (0.5, 0, 0.9, 400.0)]
    assert [p[0] for p in AV.pareto(pts)] == [0.1, 0.2, 0.5]


def test_fixed_line_and_excess():
    n = 4
    em = {"low": np.array([0, 0, 1, 1.0]), "mid": np.array([1, 0, 1, 1.0]), "high": np.ones(n)}
    cost = {"low": np.full(n, 256.0), "mid": np.full(n, 512.0), "high": np.full(n, 1024.0)}
    ix = np.arange(n)
    xs, ys = AV.fixed_line(em, cost, ix)
    assert xs.tolist() == [256, 512, 1024] and ys.tolist() == [0.5, 0.75, 1.0]
    e, c = np.full(n, 0.9), np.full(n, 768.0)                               # nội suy tại 768: 0,875
    assert abs(AV.excess(e, c, em, cost, ix) - 0.025) < 1e-12
    e, c = np.full(n, 1.0), np.full(n, 2000.0)                              # vượt mức cao: kẹp ở EM mức cao
    assert AV.excess(e, c, em, cost, ix) == 0.0
    ix2 = np.array([0, 0, 1])                                               # bootstrap: đường tính lại trên câu đã rút
    xs2, ys2 = AV.fixed_line(em, cost, ix2)
    assert ys2.tolist() == [0.0, 2 / 3, 1.0]


def R(h3):
    return {"primary": {"H3": h3}}


def test_k1_k2_rules():
    k = AV.k1_k2({"A1": R("P1 hơn"), "A2": R("P1 hơn"), "A3": R("P1 hơn"), "A4": R("P1 hơn"), "A5": R("chưa kết luận"), "A6": R("P1 hơn")})
    assert k["K1"] == "lặp lại" and k["K2"] == "lặp lại" and k["general_claim_allowed"]
    k = AV.k1_k2({"A1": R("P1 hơn"), "A2": R("OUT hơn"), "A3": R("P1 hơn"), "A4": None, "A5": None, "A6": None})
    assert k["K1"] == "lặp lại một phần"                                     # có ô "OUT hơn"
    assert k["K2"] == "lặp lại một phần"                                     # A3 P1 hơn nhưng A5, A6 thiếu
    k = AV.k1_k2({"A1": R("P1 hơn"), "A2": R("chưa kết luận"), "A3": R("tương đương"), "A4": R("P1 hơn"),
                  "A5": {"not_evaluable": "cổng đọc được"}, "A6": R("P1 hơn")})
    assert k["K1"] == "không lặp lại"                                        # chỉ 1 ô "P1 hơn"
    assert k["K2"] == "lặp lại một phần"
    k = AV.k1_k2({"A1": R("OUT hơn"), "A2": R("P1 hơn"), "A3": R("OUT hơn"), "A4": R("P1 hơn"), "A5": R("P1 hơn"), "A6": R("P1 hơn")})
    assert k["K1"] == "không lặp lại" and k["K2"] == "không lặp lại"
    k = AV.k1_k2({"A1": None, "A2": R("P1 hơn"), "A3": {"not_evaluable": "kiểm fp16"}, "A4": R("P1 hơn"), "A5": R("P1 hơn"), "A6": None})
    assert k["K1"] == "không đánh giá được" and k["K2"] == "không đánh giá được"
    k = AV.k1_k2({"A1": R("P1 hơn"), "A2": R("P1 hơn"), "A3": R("chưa kết luận"), "A4": R("chưa kết luận"), "A5": R("tương đương"),
                  "A6": R("chưa kết luận")})
    assert k["K1"] == "lặp lại" and k["K2"] == "không lặp lại"              # không ô nào trong A3–A6 "P1 hơn"


def test_verdict_ci():
    assert AV.verdict_ci({"est": 0.1, "ci": [0.01, 0.2]}) == "đúng"
    assert AV.verdict_ci({"est": -0.1, "ci": [-0.2, -0.01]}) == "sai"
    assert AV.verdict_ci({"est": 0.1, "ci": [-0.01, 0.2]}) == "chưa kết luận"


def test_k1_one_evaluable_cell_is_not_failure():
    P = {"primary": {"H3": "P1 hơn"}}
    res = {"A1": P, "A2": {"not_evaluable": "cổng"}, "A3": None, "A4": P, "A5": P, "A6": P}
    k = AV.k1_k2(res)
    assert k["K1"].startswith("không đánh giá được")
    assert k["K2"] == "không đánh giá được"   # A3 thiếu


def test_k1_two_cells():
    P, O = {"primary": {"H3": "P1 hơn"}}, {"primary": {"H3": "tương đương"}}
    k = AV.k1_k2({"A1": P, "A2": P, "A3": None, "A4": None, "A5": None, "A6": None})
    assert k["K1"] == "lặp lại"
    k = AV.k1_k2({"A1": P, "A2": O, "A3": None, "A4": None, "A5": None, "A6": None})
    assert k["K1"] == "không lặp lại"


def test_cell_status_no_primary():
    assert AV.cell_status({"primary": {}}).startswith("không đánh giá được")
