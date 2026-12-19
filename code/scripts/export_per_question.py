"""Export per-question detector scores and correctness labels for the public release.

Reuses the locked analysis code (scripts/analyze_v2.py, analyze_main.py) without changing it:
for every analysis cell it loads FIT/EVAL exactly as analyze_v2.analyze_cell does, fits the
detectors on FIT (AM.build_detectors), and writes one row per EVAL question with
  cell, dataset, model, qid, image file name, answer source, valid, primary (main population),
  and for each condition: EM, ANLS, refusal flag, P1 score, OUT score.
No question text, answer text, model output text, hidden state or image is written.

Self-check: recomputes AUROC(P1 | E1 vs E2) and AUROC(OUT | E1 vs E2) on the primary population
and asserts they equal the point estimates in results/analysis_v2_full_20261212.json.

Usage (same inputs as the 2026-12-12 run, docs/ket_qua_v2_vi_A4A6_20261212.md):
  python -I -X utf8 scripts/export_per_question.py --out release/data_derived/per_question_scores.csv
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import analyze_v2 as A2  # noqa: E402
import analyze_main as AM  # noqa: E402

D = lambda p: os.path.join(ROOT, p)
ERASE = {"en": (D("data/x1_em1_fit"), D("data/x2_em2_eval")),
         "vi": (D("data/kaggle_out_main/nckh2_evabst_main_fit_erase"), D("data/kaggle_out_main/nckh2_evabst_main_eval_erase"))}
V1 = {"v1_qwen25": D("data/kaggle_out_main/merged_qwen25vl7b_M3evalbf16_M3bfit"),
      "v1_qwen3": D("data/kaggle_out_main/m4b_qwen3_fp16/nckh2_evabst_main_vlm_qwen3vl8b")}
REF = D("results/analysis_v2_full_20261212.json")


def rows_for(cell, ds, short, T, S, prim, conds):
    pset = set(int(i) for i in prim)
    sc = {c: (S(T, "P1", c), S(T, "OUT", c)) for c in conds}
    for i, q in enumerate(T["qids"]):
        r = {"cell": cell, "dataset": ds, "model": short, "qid": q, "image": T["group"][i],
             "answer_source": T["src"][i], "valid": int(bool(T["valid"][i])), "primary": int(i in pset)}
        for c in conds:
            r[f"em_{c}"] = int(bool(T["em"][c][i]))
            r[f"anls_{c}"] = round(float(T["anls"][c][i]), 6)
            r[f"refusal_{c}"] = int(T["refusal"][c][i] > 0)
            r[f"p1_{c}"] = round(float(sc[c][0][i]), 6)
            r[f"out_{c}"] = round(float(sc[c][1][i]), 6)
        yield r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ref = json.load(open(REF, encoding="utf-8"))
    rows, checks = [], []
    for cell, (ds, short) in A2.CELLS.items():
        R = ref["cells"][cell]
        ent = A2.scan_v2([D(R["dir"])]).get((ds, short))
        F = A2.load_set({c: ent["src"][("fit", c)] for c in A2.FIT_CONDS}, ERASE[ds][0], ds)
        T = A2.load_set({c: ent["src"][("eval", c)] for c in A2.EVAL_CONDS}, ERASE[ds][1], ds)
        S, finfo = AM.build_detectors(F)
        assert finfo["OUT"] == R["fit"]["OUT"], (cell, finfo["OUT"], R["fit"]["OUT"])
        prim = np.where(T["valid"] & ~(T["anls"]["Q0"] >= 0.5))[0]
        for k, det in (("AUROC_P1_E1E2", "P1"), ("AUROC_OUT_E1E2", "OUT")):
            got = AM.auroc_xy(S(T, det, "E1")[prim], S(T, det, "E2")[prim])
            want = R["primary"][k]["est"]
            assert abs(got - want) < 1e-9, (cell, k, got, want)
            checks.append(f"{cell} {k} {got:.6f} == {want:.6f}")
        rows += list(rows_for(cell, ds, short, T, S, prim, A2.EVAL_CONDS))
        print(f"{cell}: {T['n']} questions, OUT = {finfo['OUT']}", flush=True)
    for name, d in V1.items():
        F, T, S, prim = A2.v1_ref(name, d, *ERASE["vi"])
        rows += list(rows_for(name, "vi", A2.V1_SHORT[name], T, S, prim, ("C0", "E1", "E2", "Q0")))
        print(f"{name}: {T['n']} questions", flush=True)
    cols = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, restval="")
        w.writeheader()
        w.writerows(rows)
    print("\n".join(checks))
    print(f"wrote {len(rows)} rows -> {a.out}")


if __name__ == "__main__":
    main()
