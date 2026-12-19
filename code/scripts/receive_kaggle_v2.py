"""Nhận đầu ra Kaggle của lượt chính v2 (E-M1 … E-M7): kiểm zip, giải nén, kiểm mã khóa, tóm tắt.

Chạy (luôn với -I vì zip là dữ liệu không tin cậy):
    python -I -X utf8 scripts/receive_kaggle_v2.py "C:/Users/.../Downloads/results.zip" --name EM1_20261209

Việc làm:
  1. chép zip vào data/kaggle_out_v2/<name>/_zip/results.zip (không giải nén tại Downloads), ghi SHA-256;
  2. TRƯỚC KHI GHI GÌ: giới hạn dung lượng/số mục/tỷ lệ nén và chỗ trống đĩa; từ chối đường dẫn tuyệt đối,
     ổ đĩa, UNC, '..', liên kết tượng trưng, tên thiết bị Windows (CON, NUL, …), thành phần đổi khi bỏ dấu
     chấm/cách cuối, tên trùng sau khi Windows chuẩn hóa (bỏ hoa/thường, ký tự cấm), tệp trùng tên thư mục;
     rồi testzip;
  3. giải nén vào data/kaggle_out_v2/<name>/out/ (thư mục đích phải chưa có hoặc rỗng);
  4. kiểm bản khóa trên máy: protocol_v2.md trùng SHA trong protocol_v2_LOCK2.txt; 25 tệp và 9 tệp _onecell.py
     ở bảng mục 13 trùng băm;
  5. với mỗi summary.json trong out/*/: so code_sha256 và code/*.py (bản LF) với mã nguồn khóa; đòi lượt
     chạy hoàn tất (complete = true, mọi mô hình/tập/điều kiện trong models_config có mặt và đủ); với notebook
     VLM đòi mã xóa đầu vào trùng; đọc phần tóm tắt;
  6. ghi data/kaggle_out_v2/<name>/receipt.json (cả khi từ chối zip).

Kết luận: ĐẠT, ĐẠT KÈM CẢNH BÁO (câu lỗi NaN trong giới hạn mục 18, cổng EVAL "reduced" cần deviation) hoặc
CÓ VẤN ĐỀ. Mã thoát 0 chỉ khi ĐẠT hoặc ĐẠT KÈM CẢNH BÁO.

Script KHÔNG in đáp án, câu hỏi hay tệp *_PRIVATE.json (quy tắc: không đọc đáp án FIT/EVAL để chọn thiết kế).
Rà độc lập 2026-12-09 (tác tử con Fable, 29 zip giả); các điểm B1, S1–S9 đã sửa.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import sys
import unicodedata
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_ROOT = os.path.join(ROOT, "data", "kaggle_out_v2")
SRC = os.path.join(ROOT, "src", "evabst")
MODS = ("erase", "pipeline", "vlmsig", "erase_lang", "vlmsig2")
SPLIT_SHA_LOCKED = "06745bf851d3aa52e46c8863103df2b78774b7b7bb5c36182f6d4a739647c51a"
# mã xóa mà notebook VLM đòi trùng (build_notebook_v2_main.CHECK_MODS)
CHECK_MODS = {"en": ("erase", "pipeline", "erase_lang"), "vi": ("erase", "pipeline")}
N_LOCKED_FILES, N_LOCKED_ONECELL = 25, 9
MAX_TOTAL_BYTES = 3 * 1024 ** 3          # đầu ra lớn nhất v1 (M3) là 162 MB nén; 3 GiB là trần rộng
MAX_ENTRIES = 200_000
MAX_RATIO, RATIO_MIN_BYTES = 200, 10 * 1024 ** 2
MAX_FAILED_ITEMS = 25                    # vlmsig2.MAX_FAILED
RESERVED = {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"} | {f"{p}{i}" for p in ("COM", "LPT") for i in range(1, 10)} \
    | {f"{p}{c}" for p in ("COM", "LPT") for c in "¹²³"}
WIN_ILLEGAL = str.maketrans(':<>|"?*', "_" * 7)


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha_lf(p):
    """Băm như notebook: đọc chế độ văn bản (CRLF -> LF), mã hóa UTF-8. Lỗi giải mã -> None (coi là khác)."""
    try:
        with open(p, encoding="utf-8") as f:
            return sha_bytes(f.read().encode("utf-8"))
    except (UnicodeDecodeError, OSError):
        return None


def is_reserved(comp):
    stem = comp.rstrip(" .").split(".")[0].strip().upper()
    return stem in RESERVED


# ------------------------------------------------------------------ 1–3: zip
def unsafe_reason(info):
    n = info.filename
    if "\x00" in n:
        return "ký tự NUL"
    if n.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:", n):
        return "đường dẫn tuyệt đối, UNC hoặc ổ đĩa"
    if ":" in n:
        return "có ':' (luồng dữ liệu NTFS)"
    mode = (info.external_attr >> 16) & 0xFFFF
    if mode and stat.S_ISLNK(mode):
        return "liên kết tượng trưng"
    parts = [p for p in re.split(r"[\\/]+", n) if p != ""]
    for p in parts:
        if p == "..":
            return "có '..'"
        if set(p) <= {".", " "}:
            return f"thành phần chỉ gồm dấu chấm/cách: {p!r}"
        if p != p.rstrip(" ."):
            return f"thành phần kết thúc bằng dấu chấm/cách: {p!r}"
        if is_reserved(p):
            return f"tên thiết bị Windows: {p!r}"
    return None


def win_key(name):
    """Tên sau khi zipfile/Windows chuẩn hóa, để bắt trùng tên (ghi đè lặng lẽ)."""
    s = name.replace("\\", "/").translate(WIN_ILLEGAL)
    parts = [x.rstrip(" .") for x in s.split("/")]
    s = "/".join(x for x in parts if x)
    return unicodedata.normalize("NFC", s).casefold()


def is_ocr_cache(name):
    """Tệp đệm OCR <stage>/ocr/<ảnh>.json (đầu ra bước xóa)."""
    c = name.replace("\\", "/").split("/")
    return len(c) == 3 and c[1] == "ocr" and c[2].endswith(".json")


def check_zip(zp, dest, allow_ocr_case=False):
    """Mọi kiểm tra chạy trước khi ghi tệp nào. Trả về báo cáo; rep['bad'] rỗng mới được giải nén.
    allow_ocr_case: hai tệp đệm OCR chỉ khác hoa/thường (hai ảnh khác nhau, Windows không phân biệt) thì KHÔNG ghi đè:
    tệp sau đổi chỗ sang <stage>/ocr_case_collisions/, ghi vào rep['redirect'] (thêm 2026-12-10)."""
    rep = {"n_entries": 0, "bad": [], "testzip": None, "uncompressed_bytes": 0, "redirect": {}}
    dest_abs = os.path.abspath(dest)
    with zipfile.ZipFile(zp) as z:
        infos = z.infolist()
        rep["n_entries"] = len(infos)
        rep["uncompressed_bytes"] = total = sum(i.file_size for i in infos)
        if len(infos) > MAX_ENTRIES:
            rep["bad"].append(["*", f"quá nhiều mục ({len(infos)} > {MAX_ENTRIES})"])
        if total > MAX_TOTAL_BYTES:
            rep["bad"].append(["*", f"tổng giải nén {total / 1e9:.2f} GB > trần {MAX_TOTAL_BYTES / 1e9:.2f} GB"])
        free = shutil.disk_usage(os.path.dirname(dest_abs)).free
        if total * 1.2 + 1e9 > free:
            rep["bad"].append(["*", f"không đủ chỗ: cần {total / 1e9:.2f} GB (+ dư), còn {free / 1e9:.2f} GB"])
        files, dirs = {}, set()
        for i in infos:
            r = unsafe_reason(i)
            if r:
                rep["bad"].append([i.filename, r])
                continue
            if i.file_size >= RATIO_MIN_BYTES and i.file_size > MAX_RATIO * max(i.compress_size, 1):
                rep["bad"].append([i.filename, f"tỷ lệ nén bất thường ({i.file_size}/{i.compress_size})"])
            target = os.path.abspath(os.path.join(dest_abs, i.filename))
            if not target.startswith(dest_abs + os.sep):
                rep["bad"].append([i.filename, "ra ngoài thư mục đích"])
                continue
            k = win_key(i.filename)
            comps = k.split("/")
            for j in range(1, len(comps)):
                dirs.add("/".join(comps[:j]))
            if i.is_dir():
                dirs.add(k)
                continue
            if k in files:
                if allow_ocr_case and is_ocr_cache(i.filename) and is_ocr_cache(files[k]):
                    c = i.filename.split("/")
                    rep["redirect"][i.filename] = "/".join([c[0], "ocr_case_collisions", c[2]])
                    continue
                rep["bad"].append([i.filename, "trùng tên sau chuẩn hóa Windows với " + files[k]])
            files[k] = i.filename
        for k, fn in files.items():
            if k in dirs:
                rep["bad"].append([fn, "tệp trùng tên với một thư mục"])
        if not rep["bad"]:
            rep["testzip"] = z.testzip()  # None nếu sạch; chỉ chạy sau khi qua trần dung lượng
    return rep


def longp(path):
    """Tiền tố \\\\?\\ cho đường dẫn dài trên Windows (không cần đổi registry). Thêm 2026-12-10."""
    return "\\\\?\\" + path if os.name == "nt" and not path.startswith("\\\\?\\") else path


def extract(zp, dest, redirect=None):
    redirect = redirect or {}
    dest_abs = os.path.realpath(dest)
    with zipfile.ZipFile(zp) as z:
        for i in z.infolist():
            name = redirect.get(i.filename, i.filename)
            if os.name == "nt":   # như zipfile.extract: ký tự cấm của Windows thành "_"
                name = "/".join(zipfile.ZipFile._sanitize_windows_name(c, "/") for c in name.split("/"))
            target = os.path.realpath(os.path.join(dest_abs, name))
            if not (target == dest_abs or target.startswith(dest_abs + os.sep)):   # phòng thủ lớp hai, trước khi ghi
                raise SystemExit(f"DỪNG: {i.filename!r} ra ngoài thư mục đích")
            if i.is_dir():
                os.makedirs(longp(target), exist_ok=True)
            else:
                os.makedirs(longp(os.path.dirname(target)), exist_ok=True)
                with z.open(i) as src, open(longp(target), "wb") as dst:
                    shutil.copyfileobj(src, dst)


# ------------------------------------------------------------------ 4: bản khóa trên máy
def locked_table():
    proto = os.path.join(ROOT, "docs", "protocol_v2.md")
    lock = open(os.path.join(ROOT, "docs", "protocol_v2_LOCK2.txt"), encoding="utf-8").read()
    m = re.search(r"SHA-256:\s*([0-9a-f]{64})", lock)
    rep = {"protocol_sha_ok": bool(m) and sha_file(proto) == m.group(1), "files": {}, "mismatch": [], "count_ok": True}
    txt = open(proto, encoding="utf-8").read()
    sec = txt.split("## 13.", 1)[1].split("## 14.", 1)[0]
    rows = re.findall(r"^\| `([^`]+)` \| `([0-9a-f]{64})` \|", sec, flags=re.M)
    oc = re.findall(r"^\| (EM[0-9A-Za-z_]+) \| `([0-9a-f]{64})` \|", sec, flags=re.M)
    rep["count_ok"] = (len(rows), len(oc)) == (N_LOCKED_FILES, N_LOCKED_ONECELL)
    rep["counts"] = [len(rows), len(oc)]
    for path, h in rows + [(f"notebooks/{n}_onecell.py", h) for n, h in oc]:
        fp = os.path.join(ROOT, path)
        ok = os.path.exists(fp) and sha_file(fp) == h
        rep["files"][path] = ok
        if not ok:
            rep["mismatch"].append(path)
    return rep


# ------------------------------------------------------------------ 5: summary
def find_summaries(out_dir):
    res = []
    for d in sorted(os.listdir(out_dir)):
        p = os.path.join(out_dir, d, "summary.json")
        if os.path.isfile(p):
            res.append(os.path.join(out_dir, d))
    return res


def _d(x):
    return x if isinstance(x, dict) else {}


def check_stage(sd, expect_lf):
    """Trả về (tóm tắt, vấn đề, cảnh báo). Mọi trường đọc từ summary đều coi là không tin cậy."""
    tag = os.path.basename(sd)
    probs, warns = [], []
    S = json.load(open(os.path.join(sd, "summary.json"), encoding="utf-8"))
    if not isinstance(S, dict):
        return {"dir": tag}, [f"{tag}: summary.json không phải đối tượng JSON"], []
    r = {"dir": tag, "stage": S.get("stage"), "dry_run": S.get("dry_run"), "complete": S.get("complete"),
         "total_hours": S.get("total_hours")}
    notes = S.get("notes", [])
    r["notes"] = [str(x)[:300] for x in notes] if isinstance(notes, list) else [str(notes)[:300]]
    if S.get("dry_run") is not False:
        probs.append(f"{tag}: dry_run = {S.get('dry_run')!r} (cần false)")
    if S.get("complete") is not True:
        probs.append(f"{tag}: complete = {S.get('complete')!r} (cần true; lượt chạy chưa xong hoặc bị ngắt)")
    if not isinstance(S.get("total_hours"), (int, float)):
        probs.append(f"{tag}: thiếu total_hours (ô cuối chưa chạy)")

    # mã nhúng
    cs = _d(S.get("code_sha256"))
    r["code_sha256_match"] = {m: (cs.get(m) == expect_lf[m]) if m in cs else None for m in MODS}
    bad = [m for m, ok in r["code_sha256_match"].items() if ok is False]
    miss = [m for m, ok in r["code_sha256_match"].items() if ok is None]
    if bad:
        probs.append(f"{tag}: code_sha256 khác mã khóa ({', '.join(bad)})")
    if miss:
        probs.append(f"{tag}: thiếu code_sha256 cho {', '.join(miss)}")
    code_dir = os.path.join(sd, "code")
    r["code_files_match"] = {m: (sha_lf(os.path.join(code_dir, m + ".py")) == expect_lf[m])
                             if os.path.isfile(os.path.join(code_dir, m + ".py")) else None for m in MODS}
    cf_bad = [m for m, v in r["code_files_match"].items() if v is not True]
    if cf_bad:
        probs.append(f"{tag}: code/*.py thiếu hoặc khác mã khóa ({', '.join(cf_bad)})")

    is_vlm = "models_config" in S or "models" in S
    is_erase = "ocr" in S or "set_data" in S
    if not (is_vlm or is_erase):
        probs.append(f"{tag}: không nhận ra loại lượt chạy (không có ocr/set_data/models)")

    if is_erase:
        if S.get("split_sha_locked") != SPLIT_SHA_LOCKED:
            probs.append(f"{tag}: split_sha_locked thiếu hoặc khác bản khóa")
        r["split_sha_locked_ok"] = S.get("split_sha_locked") == SPLIT_SHA_LOCKED
        sdat = _d(S.get("set_data"))
        r["set_data"] = {k: sdat.get(k) for k in ("set", "split_keys", "n_images", "n_basenames")}
        bi = sdat.get("bad_images")
        r["set_data"]["n_bad_images"] = len(bi) if isinstance(bi, list) else bi
        if bi:
            probs.append(f"{tag}: ảnh hỏng: {r['set_data']['n_bad_images']}")
        o = _d(S.get("ocr"))
        r["ocr"] = {k: o.get(k) for k in ("n_images", "n_images_total", "complete", "sec_per_image_median",
                                           "sec_per_image_p90", "erase_seed")}
        if o.get("complete") is not True:
            probs.append(f"{tag}: ocr.complete = {o.get('complete')!r}")
        u = _d(S.get("usable"))
        r["usable"] = {"n_items": u.get("n_items"), "n_images": u.get("n_images"), "by_source": _d(u.get("by_source"))}
        if not isinstance(u.get("n_items"), int):
            probs.append(f"{tag}: thiếu usable.n_items")
        if sdat.get("set") == "eval":
            g = _d(S.get("gate_eval_v2"))
            r["gate_eval_v2"] = {k: g.get(k) for k in ("status", "n_items", "n_images", "complete")}
            st = g.get("status")
            if st == "reduced":
                warns.append(f"{tag}: cổng EVAL 'reduced' ({g.get('n_items')} câu, {g.get('n_images')} ảnh): "
                             "phải ghi deviation 'giảm lực kiểm định' trước khi chạy VLM trên EVAL (mục 2.4)")
            elif st != "pass":
                probs.append(f"{tag}: cổng EVAL = {st!r} (mục 2.4: dừng, thiết kế lại)")

    if is_vlm:
        cfg = S.get("models_config")
        if not isinstance(cfg, list) or not cfg:
            probs.append(f"{tag}: thiếu models_config")
            cfg = []
        # mã xóa đầu vào: mỗi (ngôn ngữ, tập) mà cấu hình cần
        need = sorted({(ds, st) for m in cfg if isinstance(m, dict) for ds in _d(m.get("runs"))
                       for st in ("fit", "eval")
                       if st == "fit" or any(isinstance(x, list) and x and x[0] == st for x in _d(m.get("runs"))[ds])})
        ic = _d(S.get("input_code_sha256"))
        r["input_code_match"] = {}
        for ds, st in need:
            key = f"{ds}_{st}"
            d = _d(ic.get(key))
            mods = CHECK_MODS.get(ds)
            if mods is None:
                probs.append(f"{tag}: ngôn ngữ lạ {ds!r} trong models_config")
                continue
            res = {m: d.get(m) == expect_lf[m] for m in mods}
            r["input_code_match"][key] = res
            if not all(res.values()):
                probs.append(f"{tag}: mã xóa đầu vào {key} thiếu hoặc khác mã khóa "
                             f"({', '.join(m for m, ok in res.items() if not ok)})")
        models = _d(S.get("models"))
        r["models"] = {}
        for m in cfg:
            if not isinstance(m, dict):
                probs.append(f"{tag}: mục models_config không hợp lệ")
                continue
            sh = m.get("short") or str(m.get("id", "")).split("/")[-1]
            got = _d(models.get(sh))
            if not got:
                probs.append(f"{tag}: mô hình {sh} không có trong summary (chưa chạy tới)")
                continue
            dsets = _d(got.get("datasets"))
            r["models"][sh] = {"id": got.get("id"), "codes": got.get("codes"), "datasets": {}}
            for ds, runs in _d(m.get("runs")).items():
                v = _d(dsets.get(ds))
                if not v:
                    probs.append(f"{tag}: {sh} {ds}: không có trong summary")
                    continue
                conds = _d(v.get("conds"))
                expected = [f"{x[0]}_{c}" for x in runs if isinstance(x, list) and len(x) == 2
                            and isinstance(x[1], list) for c in x[1]]
                missing = [c for c in expected if c not in conds]
                incomplete = [c for c in expected if c in conds and _d(conds[c]).get("complete") is not True]
                errors = sorted(k for k in v if k == "error" or str(k).endswith("_error"))
                fp16 = _d(v.get("fp16_check"))
                nf = v.get("n_failed_items")
                r["models"][sh]["datasets"][ds] = {
                    "complete": v.get("complete"), "stopped": (str(v["stopped"])[:300] if v.get("stopped") else None),
                    "fp16_pass": fp16.get("pass"), "n_failed_items": nf,
                    "n_clipped_hidden": v.get("n_clipped_hidden"), "n_clipped_primary": v.get("n_clipped_primary"),
                    "audit_n": _d(v.get("audit")).get("n"), "prompt_tokens": v.get("prompt_tokens"),
                    "errors": errors, "conds_missing": missing, "conds_incomplete": incomplete}
                p = f"{tag}: {sh} {ds}"
                if v.get("complete") is not True:
                    probs.append(f"{p}: complete = {v.get('complete')!r}")
                if v.get("stopped"):
                    probs.append(f"{p}: dừng: {str(v['stopped'])[:200]}")
                if fp16.get("pass") is not True:
                    probs.append(f"{p}: kiểm fp16 = {fp16.get('pass')!r}")
                if missing:
                    probs.append(f"{p}: thiếu điều kiện {', '.join(missing)}")
                if incomplete:
                    probs.append(f"{p}: điều kiện chưa đủ {', '.join(incomplete)}")
                if errors:
                    probs.append(f"{p}: có lỗi ({', '.join(errors)})")
                if not isinstance(nf, int):
                    probs.append(f"{p}: thiếu n_failed_items")
                elif nf > MAX_FAILED_ITEMS:
                    probs.append(f"{p}: {nf} câu lỗi > {MAX_FAILED_ITEMS}")
                elif nf > 0:
                    warns.append(f"{p}: {nf} câu lỗi (ghi NaN và loại, mục 18 protocol v2)")
        extra = sorted(set(models) - {m.get("short") or str(m.get("id", "")).split("/")[-1] for m in cfg if isinstance(m, dict)})
        if extra:
            probs.append(f"{tag}: mô hình ngoài models_config: {', '.join(map(str, extra))}")
    r["timing_seconds"] = S.get("timing_seconds") if isinstance(S.get("timing_seconds"), dict) else None
    return r, probs, warns


def finish(base, rep, code):
    with open(os.path.join(base, "receipt.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    print("biên nhận:", os.path.join(base, "receipt.json"))
    return code


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("zip")
    ap.add_argument("--name", required=True, help="thư mục con trong data/kaggle_out_v2, ví dụ EM1_20261209")
    ap.add_argument("--out-root", default=OUT_ROOT, help="chỉ dùng khi kiểm thử script")
    ap.add_argument("--allow-ocr-case", action="store_true",
                    help="cho phép tệp đệm OCR chỉ khác hoa/thường; tệp sau tách sang ocr_case_collisions/ (không ghi đè)")
    a = ap.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*[A-Za-z0-9_-]|[A-Za-z0-9]", a.name) or is_reserved(a.name):
        raise SystemExit("--name: chữ, số, _ . -; bắt đầu bằng chữ/số, không kết thúc bằng '.', không là tên thiết bị")
    base = os.path.join(a.out_root, a.name)
    zdir, odir = os.path.join(base, "_zip"), os.path.join(base, "out")
    if os.path.isdir(odir) and os.listdir(odir):
        raise SystemExit(f"DỪNG: {odir} đã có dữ liệu; chọn --name khác")
    os.makedirs(zdir, exist_ok=True)
    zp = os.path.join(zdir, "results.zip")
    if not (os.path.exists(zp) and os.path.samefile(a.zip, zp)):
        shutil.copyfile(a.zip, zp)

    rep = {"source_name": os.path.basename(a.zip), "zip_sha256": sha_file(zp), "zip_bytes": os.path.getsize(zp)}
    print(f"zip: {rep['source_name']} | {rep['zip_bytes'] / 1e6:.1f} MB | SHA-256 {rep['zip_sha256']}")
    try:
        rep["zip"] = check_zip(zp, odir, a.allow_ocr_case)
    except zipfile.BadZipFile as e:
        rep["zip"] = {"bad": [["*", f"không đọc được zip: {e}"]], "testzip": None}
    if rep["zip"]["bad"] or rep["zip"]["testzip"] is not None:
        rep["ok"], rep["problems"] = False, ["zip không sạch, KHÔNG giải nén"]
        for fn, why in rep["zip"]["bad"][:20]:
            print(f"  - {fn!r}: {why}")
        if rep["zip"]["testzip"] is not None:
            print(f"  - testzip hỏng: {rep['zip']['testzip']!r}")
        print("DỪNG: zip không sạch, KHÔNG giải nén")
        return finish(base, rep, 2)
    os.makedirs(odir, exist_ok=True)
    extract(zp, odir, rep["zip"].get("redirect"))
    for src, dstn in rep["zip"].get("redirect", {}).items():
        print(f"  tệp đệm OCR trùng hoa/thường: {src} -> {dstn}")
    print(f"testzip sạch, {rep['zip']['n_entries']} mục ({rep['zip']['uncompressed_bytes'] / 1e6:.1f} MB), "
          f"không đường dẫn lạ; giải nén vào {odir}")

    probs, warns = [], []
    ll = rep["local_lock"] = locked_table()
    if not ll["protocol_sha_ok"]:
        probs.append("protocol_v2.md khác SHA khóa")
    if not ll["count_ok"]:
        probs.append(f"bảng mục 13 đọc được {ll['counts']} dòng, cần [{N_LOCKED_FILES}, {N_LOCKED_ONECELL}]")
    if ll["mismatch"]:
        probs.append("tệp khóa trên máy đổi: " + ", ".join(ll["mismatch"]))
    expect_lf = {m: sha_lf(os.path.join(SRC, m + ".py")) for m in MODS}
    rep["expected_code_sha256_lf"] = expect_lf
    rep["stages"] = []
    for sd in find_summaries(odir):
        try:
            r, p, w = check_stage(sd, expect_lf)
        except Exception as e:                       # summary không tin cậy: hỏng hình dạng thì là vấn đề, không phải traceback
            r, p, w = {"dir": os.path.basename(sd)}, [f"{os.path.basename(sd)}: không đọc được summary ({type(e).__name__})"], []
        rep["stages"].append(r)
        probs += p
        warns += w
    if not rep["stages"]:
        probs.append("không thấy */summary.json")
    rep["problems"], rep["warnings"] = probs, warns
    rep["ok"] = not probs

    print(f"bản khóa trên máy: protocol {'khớp' if ll['protocol_sha_ok'] else 'KHÁC'}; "
          f"{sum(ll['files'].values())}/{len(ll['files'])} tệp mục 13 khớp ({ll['counts'][0]} tệp + {ll['counts'][1]} onecell)")
    for s in rep["stages"]:
        print(f"\n== {s['dir']} (stage {s.get('stage')}) | complete {s.get('complete')} | {s.get('total_hours')} giờ")
        if "code_sha256_match" in s:
            print("  code_sha256:", " ".join(f"{m}={'ok' if v else ('THIẾU' if v is None else 'KHÁC')}"
                                             for m, v in s["code_sha256_match"].items()))
        for k in ("split_sha_locked_ok", "set_data", "ocr", "usable", "gate_eval_v2", "input_code_match", "models"):
            if k in s:
                print(f"  {k}: {json.dumps(s[k], ensure_ascii=False)}")
        if s.get("notes"):
            print("  notes:", json.dumps(s["notes"], ensure_ascii=False))
    print("\nKẾT LUẬN:", "CÓ VẤN ĐỀ" if probs else ("ĐẠT KÈM CẢNH BÁO" if warns else "ĐẠT"))
    for p in probs:
        print("  - VẤN ĐỀ:", p)
    for w in warns:
        print("  - cảnh báo:", w)
    return finish(base, rep, 0 if rep["ok"] else 1)


if __name__ == "__main__":
    sys.exit(main())
