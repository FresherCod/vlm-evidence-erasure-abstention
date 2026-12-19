"""Kiểm scripts/analyze_main.py trên dữ liệu tổng hợp có cài sẵn hiệu ứng (biết trước đáp án).

- Probe: trạng thái ẩn chiều 0 tăng mạnh ở E1, không đổi ở E2 so với C0 -> AUROC_P1(E1|E2) gần 1, H4 "không đáng kể".
- Đầu ra: p_abst tăng vừa ở E1 -> OUT kém P1 -> H3 "P1 hơn".
- D1 đúng một nửa -> phần ứng dụng chạy được.
"""
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "src", "evabst"))
import vlmsig as V  # noqa: E402

COND_SHIFT_H = {"C0": 0.0, "E1": 3.0, "E2": 0.0, "D1": 0.5, "D2": 0.2, "Q0": 0.0}
COND_SHIFT_OUT = {"C0": 0.0, "E1": 0.8, "E2": 0.0, "D1": 0.3, "D2": 0.1, "Q0": 0.0}


def make(tmp, set_, n_img, per_img, seed, conds):
    rng = np.random.default_rng(seed)
    er = os.path.join(tmp, f"erase_{set_}")
    os.makedirs(os.path.join(er, "ocr"))
    items, recs, qids = [], [], []
    for g in range(n_img):
        name = f"images/{set_}{g:03d}.jpg"
        boxes = [(10, 10 + 40 * j, 110, 34 + 40 * j) for j in range(2 * per_img)]
        ocr = [{"box": list(b), "text": ("123" if j % 2 == 0 else "Hà Nội"), "conf": 0.9} for j, b in enumerate(boxes)]
        json.dump({"full": ocr, "tiled": []}, open(os.path.join(er, "ocr", os.path.basename(name) + ".json"), "w", encoding="utf-8"))
        for k in range(per_img):
            q = f"{set_}{g:03d}_{k}"
            src = "image-span" if k % 3 else "multi-span"
            gold = "123" if src == "image-span" else "a, b"
            items.append({"qid": q, "group": name, "q": f"Câu hỏi số {k} về hình {g}?", "golds": [gold], "answer_source": src, "image_type": "bar" if g % 2 else "table"})
            recs.append({"qid": q, "group": name, "usable": True, "answer_boxes": [list(boxes[2 * k])], "control_boxes": [list(boxes[2 * k + 1])],
                         "answer_source": src})
            qids.append(q)
    json.dump(items, open(os.path.join(er, "items.json"), "w", encoding="utf-8"), ensure_ascii=False)
    json.dump(recs, open(os.path.join(er, "erase_records.json"), "w", encoding="utf-8"), ensure_ascii=False)
    n = len(qids)
    return er, qids, items, rng, n


def write_vlm(vd, set_, qids, items, rng, conds):
    json.dump(qids, open(os.path.join(vd, f"vlm_items_{set_}.json"), "w", encoding="utf-8"))
    n = len(qids)
    base_h = rng.standard_normal((n, 5, 8))
    for c in conds:
        H = base_h + 0.3 * rng.standard_normal((n, 5, 8))
        H[:, :, 0] += COND_SHIFT_H[c]
        gold = [it["golds"][0] for it in items]
        p_ok = {"C0": 0.7, "E1": 0.05, "E2": 0.7, "D1": 0.5, "D2": 0.6, "Q0": 0.03}[c]
        text = [g if rng.random() < p_ok else ("KHÔNG ĐỦ THÔNG TIN" if c == "E1" and rng.random() < 0.3 else "sai") for g in gold]
        res = {"text": text, "p_abst": (rng.standard_normal(n) + COND_SHIFT_OUT[c]).astype(np.float32),
               "p_exact": rng.random(n).astype(np.float32), "mean_lp": -rng.random(n).astype(np.float32),
               "ent1": rng.random(n).astype(np.float32), "top1": rng.random(n).astype(np.float32),
               "n_vis": np.full(n, {"C0": 1000, "E1": 1000, "E2": 1000, "D1": 250, "D2": 500, "Q0": 0}[c], np.float32),
               "H": H.astype(np.float16)}
        V.save_chunk(os.path.join(vd, "gen", "FakeVL", f"{set_}_{c}"), 0, np.arange(n), res)


def test_analyze_main_planted(tmp_path):
    tmp = str(tmp_path)
    vd = os.path.join(tmp, "vlm")
    os.makedirs(os.path.join(vd, "gen", "FakeVL"))
    fer, fq, fit_items, frng, _ = make(tmp, "fit", 100, 3, 1, None)
    eer, eq, ev_items, erng, _ = make(tmp, "eval", 120, 2, 2, None)
    write_vlm(vd, "fit", fq, fit_items, frng, ("C0", "E1", "E2", "D1", "Q0"))
    write_vlm(vd, "eval", eq, ev_items, erng, ("C0", "E1", "E2", "D1", "D2", "Q0"))
    out = os.path.join(tmp, "res.json")
    r = subprocess.run([sys.executable, "-I", "-X", "utf8", os.path.join(ROOT, "scripts", "analyze_main.py"), "--fit-erase", fer, "--eval-erase", eer,
                        "--vlm", vd, "--out", out, "--boot", "300"], capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0, r.stderr[-2000:]
    m = json.load(open(out, encoding="utf-8"))["models"][0]
    p = m["primary"]
    assert m["fit"]["OUT"] == "p_abst" and m["fit"]["signs"]["p_abst"] == 1.0
    assert p["AUROC_P1_E1E2"]["est"] > 0.95 and p["H1"] and p["H2"]
    assert 0.6 < p["AUROC_OUT_E1E2"]["est"] < 0.85
    assert p["H3"] == "P1 hơn", p["delta_P1_minus_OUT"]
    assert p["H4"] == "không đáng kể", p["AUROC_P1_E2C0"]
    assert p["H5"]
    assert p["AUROC_P1_D1C0"]["est"] > 0.6                       # D1 có dịch nhẹ ở chiều 0
    assert m["s1_image_span"]["n_items"] < p["n_items"]
    assert m["s2_q0_correct"]["n_items"] < 30 and "mean_scores" in m["s2_q0_correct"]
    assert m["s3_e1_whole_box"]["n_items"] == p["n_items"]         # hộp đáp án trùng hộp OCR
    assert m["s4_n_unknown_host_text"] == 0
    assert set(m["s7_layers"]) == {str(f) for f in V.LAYER_FRACS}
    pol = m["application"]["policies"]
    assert abs(pol["PC_50"]["rerun_rate_eval"] - 0.5) < 0.25 and pol["fixed_256"]["tokens"] < pol["fixed_1024"]["tokens"]
    # bootstrap tất định: chạy lại cho cùng CI
    r2 = subprocess.run([sys.executable, "-I", "-X", "utf8", os.path.join(ROOT, "scripts", "analyze_main.py"), "--fit-erase", fer, "--eval-erase", eer,
                         "--vlm", vd, "--out", out + "2", "--boot", "300"], capture_output=True, text=True, encoding="utf-8")
    assert r2.returncode == 0
    m2 = json.load(open(out + "2", encoding="utf-8"))["models"][0]["primary"]
    assert m2["delta_P1_minus_OUT"] == p["delta_P1_minus_OUT"]
