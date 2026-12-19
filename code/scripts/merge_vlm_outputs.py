"""Deviation D2: ghép EVAL của M3 (Qwen2.5-VL-7B, bf16) với FIT của M3b (cùng mô hình, bf16) thành một thư mục cho analyze_main.py.

Kiểm:
- cùng mô hình;
- cả hai đều bf16;
- danh sách câu (`vlm_items_*.json`) trùng từng phần tử;
- đủ mọi điều kiện cần cho phân tích.

Chỉ CHÉP tệp; không sửa tệp nguồn.

Chạy: python -I -X utf8 scripts/merge_vlm_outputs.py --eval-from <M3 out> --fit-from <M3b out> --out <thư mục ghép mới>
"""
import argparse
import glob
import hashlib
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src", "evabst"))
import vlmsig as V  # noqa: E402

EVAL_NEED = ("C0", "E1", "E2", "D1", "D2", "Q0")
FIT_NEED = ("C0", "E1", "E2", "D1")


def jload(p):
    return json.load(open(p, encoding="utf-8"))


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-from", required=True)
    ap.add_argument("--fit-from", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    assert not os.path.exists(a.out), f"{a.out} đã có: không ghi đè"
    Se, Sf = jload(os.path.join(a.eval_from, "summary.json")), jload(os.path.join(a.fit_from, "summary.json"))
    assert Se["model"]["id"] == Sf["model"]["id"], (Se["model"]["id"], Sf["model"]["id"])
    de, df = Se["model"]["dtype"]["chosen"], Sf["model"]["dtype"]["chosen"]
    assert de == "bfloat16_reload" and df == "bfloat16", (de, df)
    short = Se["model"]["id"].split("/")[-1]
    for s in ("eval", "fit"):
        assert jload(os.path.join(a.eval_from, f"vlm_items_{s}.json")) == jload(os.path.join(a.fit_from, f"vlm_items_{s}.json")), f"vlm_items_{s} khác nhau"
    n = {s: len(jload(os.path.join(a.eval_from, f"vlm_items_{s}.json"))) for s in ("eval", "fit")}
    for src, s, need in ((a.eval_from, "eval", EVAL_NEED), (a.fit_from, "fit", FIT_NEED)):
        for c in need:
            d = V.load_chunks(os.path.join(src, "gen", short, f"{s}_{c}"), n[s])
            assert d is not None and d["have"].all(), f"{src}: {s}_{c} chưa đủ"
    dst = os.path.join(a.out, "gen", short)
    os.makedirs(dst)
    copied = []
    for src, s, need in ((a.eval_from, "eval", EVAL_NEED), (a.fit_from, "fit", FIT_NEED)):
        for c in need:
            for f in sorted(glob.glob(os.path.join(src, "gen", short, f"{s}_{c}_c*.npz"))):
                if f.endswith(".tmp.npz"):
                    continue
                shutil.copy2(f, dst)
                copied.append({"from": os.path.relpath(f, src), "src": "M3" if src == a.eval_from else "M3b", "sha256": sha(f)})
    for s in ("eval", "fit"):
        shutil.copy2(os.path.join(a.eval_from, f"vlm_items_{s}.json"), a.out)
    prov = {"deviation": "D2 (docs/protocol_v1.md mục 13)", "model": Se["model"]["id"], "eval_from": os.path.abspath(a.eval_from),
            "fit_from": os.path.abspath(a.fit_from), "summary_sha256": {"M3": sha(os.path.join(a.eval_from, "summary.json")),
                                                                         "M3b": sha(os.path.join(a.fit_from, "summary.json"))},
            "dtype": {"eval": de, "fit": df}, "n_items": n, "files": copied}
    json.dump(prov, open(os.path.join(a.out, "merge_provenance.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump({"stage": "vlm_merged", "model": {"id": Se["model"]["id"], "dtype": {"chosen": "bfloat16"}}},
              open(os.path.join(a.out, "summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("ghép xong:", len(copied), "tệp ->", a.out)


if __name__ == "__main__":
    main()
