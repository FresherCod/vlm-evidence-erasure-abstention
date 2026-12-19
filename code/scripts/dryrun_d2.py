"""Chạy thử khô deviation D2: M3b (chỉ FIT, bf16), M4b (Qwen3 fp16 ép), ghép M3 + M3b, rồi analyze_main trên kết quả ghép.

Dùng lại dữ liệu tổng hợp và VLM giả của scripts/dryrun_main.py.
Trong chạy khô, M3 ghi dtype "dry"; script sửa trường này thành "bfloat16_reload" trên BẢN CHÉP chạy khô, để bước kiểm của merge chạy được.

Chạy: python -I -X utf8 scripts/dryrun_d2.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
KEEP = tempfile.mkdtemp(prefix="evabst_dryd2_")
sys.argv = [sys.argv[0], KEEP]
sys.path.insert(0, HERE)
import dryrun_main as DM  # noqa: E402  (chạy M1 -> M2 -> M3 khô, chép vào KEEP)

base = dict(DM.BASE)
base["DRY_LOCAL"] = {k: os.path.join(KEEP, "imgs", os.path.basename(v)) for k, v in DM.LOCAL.items()}
base["DRY_INPUT"] = KEEP


def run(key, work):
    G = dict(base, DRY_WORK=os.path.join(KEEP, work))
    for i, c in enumerate(DM.BM.cells_for(key)):
        exec(compile(c, f"<{key} ô {i}>", "exec"), G)
        if i == 2:
            G["V"].VLMSignals = DM.FakeSignals
    return G


G3b = run("M3b", "m3b_work")
G4b = run("M4b", "m4b_work")
S3b = json.load(open(os.path.join(G3b["OUT"], "summary.json"), encoding="utf-8"))
S4b = json.load(open(os.path.join(G4b["OUT"], "summary.json"), encoding="utf-8"))
c3 = S3b["model"]["conds"]
assert {k for k, v in c3.items() if not v.get("skipped")} == {"fit_C0", "fit_E1", "fit_E2", "fit_D1"}, c3
assert all(c3[k]["complete"] for k in ("fit_C0", "fit_E1", "fit_E2", "fit_D1")), c3
assert all(v.get("skipped") and v["n_done"] == 0 for k, v in c3.items() if k.startswith("eval_")), c3
assert not [f for f in os.listdir(os.path.join(G3b["OUT"], "gen", "Qwen2.5-VL-7B-Instruct")) if f.startswith("eval_")], "M3b không được ghi EVAL"
assert S3b["model"]["dtype"]["chosen"] == "bfloat16" and S3b["deviation"].startswith("D2") and "audit" not in S3b
c4 = S4b["model"]["conds"]
assert set(c4) == {f"eval_{c}" for c in ("C0", "E1", "E2", "D1", "D2", "Q0")} | {f"fit_{c}" for c in ("C0", "E1", "E2", "D1")}, c4
assert all(v["complete"] for v in c4.values()) and S4b["model"]["dtype"]["chosen"] == "float16_forced"
assert "check_chosen" in S4b["model"]["dtype"]
print("M3b, M4b khô: đạt")
m3 = os.path.join(KEEP, "nckh2_evabst_main_vlm_qwen25vl7b")
S3 = json.load(open(os.path.join(m3, "summary.json"), encoding="utf-8"))
S3["model"]["dtype"]["chosen"] = "bfloat16_reload"                     # chỉ trên bản chép khô
json.dump(S3, open(os.path.join(m3, "summary.json"), "w", encoding="utf-8"), ensure_ascii=False)
merged = os.path.join(KEEP, "merged_qwen25")
py = [sys.executable, "-I", "-X", "utf8"]
r = subprocess.run(py + [os.path.join(HERE, "merge_vlm_outputs.py"), "--eval-from", m3, "--fit-from", G3b["OUT"], "--out", merged],
                   capture_output=True, text=True, encoding="utf-8")
assert r.returncode == 0, r.stderr[-1500:]
print(r.stdout.strip())
r = subprocess.run(py + [os.path.join(HERE, "merge_vlm_outputs.py"), "--eval-from", m3, "--fit-from", G3b["OUT"], "--out", merged],
                   capture_output=True, text=True, encoding="utf-8")
assert r.returncode != 0 and "không ghi đè" in r.stderr, "merge phải từ chối ghi đè"
r = subprocess.run(py + [os.path.join(HERE, "analyze_main.py"), "--fit-erase", os.path.join(KEEP, "nckh2_evabst_main_fit_erase"),
                         "--eval-erase", os.path.join(KEEP, "nckh2_evabst_main_eval_erase"), "--vlm", merged, G4b["OUT"],
                         "--out", os.path.join(KEEP, "analysis.json"), "--boot", "200"], capture_output=True, text=True, encoding="utf-8")
assert r.returncode == 0, r.stderr[-2000:]
print(r.stdout.strip())
res = json.load(open(os.path.join(KEEP, "analysis.json"), encoding="utf-8"))
assert len(res["models"]) == 2 and res["models"][0]["model"] == "Qwen2.5-VL-7B-Instruct"
print("CHẠY THỬ KHÔ D2 ĐẠT.")
shutil.rmtree(KEEP, ignore_errors=True)
