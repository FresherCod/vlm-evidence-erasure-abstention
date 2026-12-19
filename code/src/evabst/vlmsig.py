"""Sinh câu trả lời VLM kèm tín hiệu đầu ra và trạng thái ẩn (cho probe), theo lô, lưu theo khối để chạy tiếp được.

Ghép hai bộ mã đã chạy thật:
- ../vietnamese_infographic_vqa/src/infovqa/runner.py: chạy Qwen-VL theo ngân sách token, đệm trái, kiểm đệm.
- ../vietnamese_rag_abstention/src/rag_abstention/main_run.py: xác suất cụm từ chối ở bước đầu, log-prob, entropy, trạng thái ẩn token cuối prompt.

Khác hai bài cũ (ghi trước khi chạy):
- Prompt cho phép từ chối bằng một cụm cố định (KHÔNG ĐỦ THÔNG TIN), giống bài 02. Bài 01 dùng prompt khác, nên điểm không so trực tiếp.
- repetition_penalty = 1,0 và tín hiệu tính trên logit THÔ (output_logits), không qua bộ xử lý logit.

Phần thuần Python (ANLS, Spearman, AUROC, đọc/ghi khối) có kiểm thử cục bộ (tests/test_vlmsig.py).
Phần cần torch chỉ chạy trên Kaggle; notebook có bước chạy thử nhỏ, kiểm hình dạng và giá trị hữu hạn trước khi chạy nhiều.
"""
import gc
import glob
import os
import time
import unicodedata

import numpy as np

PROMPT = ("Trả lời câu hỏi dựa trên hình infographic. Chỉ dùng thông tin nhìn thấy trong hình. "
          "Nếu hình không chứa đủ thông tin để trả lời, hãy trả lời đúng một cụm: KHÔNG ĐỦ THÔNG TIN. "
          "Nếu có, trả lời ngắn gọn, không giải thích.\nCâu hỏi: {q}")
# Q0 (thăm dò 2, viết 2026-11-20 trước khi chạy): hỏi KHÔNG kèm ảnh, yêu cầu đoán bằng hiểu biết chung.
# Câu Q0 trả lời đúng = "trả lời được nhờ kiến thức có sẵn" (tầng riêng; phân tích chính dùng các câu Q0 sai).
PROMPT_Q0 = ("Trả lời câu hỏi sau bằng hiểu biết chung của bạn. Nếu không chắc, hãy đoán câu trả lời hợp lý nhất. "
             "Trả lời ngắn gọn, không giải thích.\nCâu hỏi: {q}")
Q0_BUDGET = 0                 # ngân sách 0 = không có ảnh
MAX_NEW = int(os.environ.get("EVABST_MAX_NEW", 32))
LAYER_FRACS = (0.25, 0.5, 0.75, 0.875, 1.0)
PRIMARY_FRAC = 0.75
ABST_PHRASES = ("KHÔNG ĐỦ THÔNG TIN", "Không đủ thông tin", "không đủ thông tin", "KHÔNG", "Không", "không")
ARR_KEYS = ("p_abst", "p_exact", "mean_lp", "ent1", "top1", "n_vis", "H")


# ------------------------------------------------------------------ thuần Python
def norm_answer(s):
    return " ".join(unicodedata.normalize("NFC", str(s)).lower().split())


def levenshtein(a, b):
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return prev[-1]


def anls(pred, golds, tau=0.5):
    """ANLS như bài 01 (NFC, chữ thường, gộp khoảng trắng, giữ dấu thanh)."""
    p = norm_answer(pred)
    best = 0.0
    for g in golds:
        g = norm_answer(g)
        if not p and not g:
            return 1.0
        nl = levenshtein(p, g) / max(len(p), len(g), 1)
        best = max(best, 1.0 - nl if nl < tau else 0.0)
    return best


def is_refusal(text):
    """Cờ từ chối ở mức văn bản: có cụm 'không đủ thông tin' sau chuẩn hóa."""
    return "không đủ thông tin" in norm_answer(text)


def rankdata(x):
    x = np.asarray(x, dtype=float)
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(cnt) - (cnt - 1) / 2.0)[inv]


def spearman(a, b):
    a, b = rankdata(a), rankdata(b)
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def auc(y, s):
    y, s = np.asarray(y).astype(int), np.asarray(s, dtype=float)
    n1, n0 = int(y.sum()), int((1 - y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def clip_to_f16(Hf, limit=6e4):
    big = int((np.abs(Hf) > limit).sum())
    return np.clip(Hf, -limit, limit).astype(np.float16), big


def layer_indices(num_layers, fracs=LAYER_FRACS):
    """Chỉ số trong tuple hidden_states của HF (0 = nhúng, num_layers = sau chuẩn hóa cuối)."""
    return [int(round(f * num_layers)) for f in fracs]


def pixels_for_budget(budget, unit):
    return int(budget) * int(unit) * int(unit)


# ------------------------------------------------------------------ khối
def chunk_path(prefix, ci):
    return f"{prefix}_c{ci:04d}.npz"


def save_chunk(prefix, ci, idx, res):
    tmp = chunk_path(prefix, ci) + ".tmp.npz"
    np.savez(tmp, idx=np.asarray(idx), text=np.array(res["text"], dtype=str), **{k: res[k] for k in ARR_KEYS})
    os.replace(tmp, chunk_path(prefix, ci))


def load_chunks(prefix, n):
    files = [f for f in sorted(glob.glob(f"{prefix}_c*.npz")) if not f.endswith(".tmp.npz")]
    if not files:
        return None
    text = np.array([""] * n, dtype=object)
    have = np.zeros(n, dtype=bool)
    arrs = {}
    for f in files:
        z = np.load(f, allow_pickle=False)
        idx = z["idx"]
        for k in ARR_KEYS:
            a = z[k]
            if k not in arrs:
                arrs[k] = np.full((n,) + a.shape[1:], np.nan, dtype=np.float32 if k != "H" else np.float16)
            arrs[k][idx] = a
        text[idx] = z["text"]
        have[idx] = True
    return {"text": [str(t) for t in text], "have": have, **arrs}


def nonfinite_rows(d):
    n = len(d["have"])
    bad = np.zeros(n, dtype=bool)
    for k in ARR_KEYS:
        a = d[k][d["have"]].reshape(int(d["have"].sum()), -1).astype(np.float32)
        b = ~np.isfinite(a).all(axis=1)
        bad[np.where(d["have"])[0][b]] = True
    return int(bad.sum())


# ------------------------------------------------------------------ token từ chối
def _first_tokens(tok, variants):
    ids = set()
    for v in variants:
        t = tok(v, add_special_tokens=False).input_ids
        if t:
            ids.add(int(t[0]))
    keep = [i for i in sorted(ids) if tok.decode([i]).replace("▁", " ").strip()]
    return keep or sorted(ids)


def abstain_token_ids(tok):
    return _first_tokens(tok, list(ABST_PHRASES) + [" " + v for v in ABST_PHRASES])


def exact_token_ids(tok):
    return _first_tokens(tok, [ABST_PHRASES[0], " " + ABST_PHRASES[0]])


# ------------------------------------------------------------------ GPU (chỉ chạy trên Kaggle)
def is_oom(e):
    return "OutOfMemory" in type(e).__name__ or "out of memory" in str(e).lower()


def cleanup():
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


class PaddingSideError(RuntimeError):
    pass


def num_text_layers(model):
    cfg = model.config
    tc = getattr(cfg, "text_config", None)
    n = getattr(tc, "num_hidden_layers", None) if tc is not None else None
    return int(n or cfg.num_hidden_layers)


class VLMSignals:
    """Một hàm sinh duy nhất cho kiểm dtype, chạy thử và lượt chạy: văn bản, tín hiệu bước đầu, log-prob, trạng thái ẩn ở các lớp khai báo."""

    def __init__(self, model, procs, layer_fracs=LAYER_FRACS, max_new=MAX_NEW, prompt=PROMPT, log=print):
        self.model, self.procs, self.max_new, self.prompt, self.log = model, procs, max_new, prompt, log
        tok = next(iter(procs.values())).tokenizer
        self.tok = tok
        self.num_layers = num_text_layers(model)
        self.layer_idx = layer_indices(self.num_layers, layer_fracs)
        self.abst_ids, self.exact_ids = abstain_token_ids(tok), exact_token_ids(tok)
        self.abst_strings = [tok.decode([i]) for i in self.abst_ids]
        self.exact_strings = [tok.decode([i]) for i in self.exact_ids]
        self.n_clipped = 0
        self.batch_hint = {}

    def _device(self):
        try:
            return self.model.get_input_embeddings().weight.device
        except Exception:
            return next(self.model.parameters()).device

    def _batch(self, imgs, questions, budget):
        import torch
        no_img = int(budget) == Q0_BUDGET
        proc = self.procs[min(self.procs)] if no_img else self.procs[int(budget)]
        tok = proc.tokenizer
        tok.padding_side = "left"
        if no_img:
            texts = [proc.apply_chat_template([{"role": "user", "content": [{"type": "text", "text": PROMPT_Q0.format(q=q)}]}],
                                              add_generation_prompt=True) for q in questions]
            inp = proc(text=texts, return_tensors="pt", padding=True)
        else:
            texts = [proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": self.prompt.format(q=q)}]}],
                                              add_generation_prompt=True) for q in questions]
            inp = proc(text=texts, images=imgs, return_tensors="pt", padding=True)
        if len(texts) > 1 and not bool(inp["attention_mask"][:, -1].all()):
            raise PaddingSideError("đệm không nằm bên trái")
        thw = [] if no_img else inp["image_grid_thw"].tolist()
        merge = int(getattr(proc.image_processor, "merge_size", 2))
        inp = inp.to(self._device())
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        with torch.no_grad():
            out = self.model.generate(**inp, max_new_tokens=self.max_new, do_sample=False, temperature=None, top_p=None, top_k=None,
                                      repetition_penalty=1.0, return_dict_in_generate=True, output_scores=True, output_logits=True,
                                      output_hidden_states=True, pad_token_id=pad_id)
            plen = inp["input_ids"].shape[1]
            gen = out.sequences[:, plen:]
            raw = getattr(out, "logits", None) or out.scores
            p0 = torch.softmax(raw[0].float(), dim=-1)
            p_abst = p0[:, self.abst_ids].sum(-1)
            p_exact = p0[:, self.exact_ids].sum(-1)
            ent = -(p0 * torch.log(p0.clamp_min(1e-12))).sum(-1)
            top1 = p0.max(-1).values
            ts = self.model.compute_transition_scores(out.sequences, raw, normalize_logits=True).float()
            valid = (gen != pad_id).float().to(ts.device)
            mean_lp = (ts * valid).sum(1) / valid.sum(1).clamp(min=1)
            hs0 = out.hidden_states[0]
            H, nclip = clip_to_f16(torch.stack([hs0[L][:, -1, :].float().cpu() for L in self.layer_idx], dim=1).numpy())
            self.n_clipped += nclip
            dec = tok.batch_decode(gen, skip_special_tokens=True)
        n_vis = np.zeros(len(texts), dtype=np.float32) if no_img else np.array([t * h * w // (merge * merge) for t, h, w in thw], dtype=np.float32)
        return {"text": [t.strip() for t in dec], "p_abst": p_abst.cpu().numpy().astype(np.float32),
                "p_exact": p_exact.cpu().numpy().astype(np.float32), "mean_lp": mean_lp.cpu().numpy().astype(np.float32),
                "ent1": ent.cpu().numpy().astype(np.float32), "top1": top1.cpu().numpy().astype(np.float32), "n_vis": n_vis, "H": H}

    def batch_safe(self, imgs, questions, budget):
        """Hết bộ nhớ thì chia đôi lô (thử lại NGOÀI khối except để giải phóng tensor của lần lỗi); một câu đơn vẫn hết bộ nhớ thì ném lỗi.
        Đệm sai thì chạy từng câu một."""
        kind, msg = None, ""
        try:
            return self._batch(imgs, questions, budget)
        except PaddingSideError as e:
            kind, msg = "pad", str(e)
        except Exception as e:
            if not is_oom(e):
                raise
            kind, msg = "oom", f"{type(e).__name__}: {str(e)[:160]}"
        cleanup()
        if len(imgs) == 1:
            raise RuntimeError("không chạy được một câu đơn: " + msg)
        if kind == "oom":
            self.batch_hint[int(budget)] = max(1, len(imgs) // 2)
            self.log(f"  hết bộ nhớ ở lô {len(imgs)} (ngân sách {budget}): chia đôi")
            m = len(imgs) // 2
            parts = [self.batch_safe(imgs[:m], questions[:m], budget), self.batch_safe(imgs[m:], questions[m:], budget)]
        else:
            self.log("  đệm sai: chạy từng câu một")
            parts = [self.batch_safe([im], [q], budget) for im, q in zip(imgs, questions)]
        return {"text": [t for p in parts for t in p["text"]], **{k: np.concatenate([p[k] for p in parts]) for k in ARR_KEYS}}


def run_condition(sig, jobs, get_image, prefix, budget, batch_size, chunk=64, deadline=None, log=print):
    """jobs: danh sách dict(image=đường dẫn ảnh, q=câu hỏi). Lưu khối npz theo thứ tự jobs; khối đã có thì bỏ qua (chạy tiếp được).
    Trả dict(complete, n_done, seconds, sec_per_prompt)."""
    os.makedirs(os.path.dirname(prefix) or ".", exist_ok=True)
    chunks = [list(range(k, min(k + chunk, len(jobs)))) for k in range(0, len(jobs), chunk)]
    t0, n_now = time.time(), 0
    for ci, idxs in enumerate(chunks):
        if os.path.exists(chunk_path(prefix, ci)):
            continue
        if deadline is not None and time.time() > deadline:
            log(f"  {os.path.basename(prefix)}: hết thời gian, dừng ở khối {ci}/{len(chunks)}")
            break
        parts, b0 = [], 0
        while b0 < len(idxs):
            bs = max(1, min(batch_size, sig.batch_hint.get(int(budget), batch_size)))
            sub = idxs[b0:b0 + bs]
            parts.append(sig.batch_safe([get_image(jobs[i]["image"]) for i in sub], [jobs[i]["q"] for i in sub], budget))
            b0 += len(sub)
        res = {"text": [t for p in parts for t in p["text"]], **{k: np.concatenate([p[k] for p in parts]) for k in ARR_KEYS}}
        save_chunk(prefix, ci, idxs, res)
        n_now += len(idxs)
        el = time.time() - t0
        log(f"  {os.path.basename(prefix)}: khối {ci + 1}/{len(chunks)} | {n_now / max(el, 1e-9):.2f} câu/giây")
    n_done = sum(len(c) for ci, c in enumerate(chunks) if os.path.exists(chunk_path(prefix, ci)))
    el = time.time() - t0
    return {"complete": n_done == len(jobs), "n_done": n_done, "n_total": len(jobs), "seconds": el,
            "sec_per_prompt": (el / n_now) if n_now else None}
