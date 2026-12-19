"""Protocol v2 mục 4.2–4.3, 6: tín hiệu VLM cho nhiều họ mô hình (Qwen2.5-VL, Qwen3-VL, InternVL3-hf, Idefics3, Gemma 3) và hai ngôn ngữ.

2026-12-08 (deviation V2-D1, docs/deviations_v2.md): thêm họ gemma3 (thay Idefics3 trượt kiểm fp16) và pixtral (dự phòng thứ hai).
Nhánh của các họ cũ không đổi, trừ một việc: đặt pad_token = eos_token khi bộ tách từ chưa có token đệm (Qwen, InternVL, Idefics3 đều đã có).

Viết 2026-12-08, sau bước khóa 1 của protocol v2, TRƯỚC mọi lượt chạy của v2. Không sửa vlmsig.py (giữ băm v1).

Khác vlmsig.VLMSignals:
- prompt, prompt Q0, cụm từ chối và hàm `refusal` là THAM SỐ theo ngôn ngữ (LANG_CFG), không phải hằng mô-đun;
- `n_vis` = số lần image_token_id xuất hiện trong input_ids, cho mọi họ; với Qwen kiểm thêm bằng công thức t·h·w/merge² của v1;
- ảnh đưa vào bộ xử lý theo họ (Idefics3 cần danh sách lồng);
- thêm `sample()` cho nhất quán nhiều mẫu (SC, protocol v2 mục 6): k mẫu trong một lần gọi, hạt giống theo câu.
Phần còn lại (giải mã tham lam, MAX_NEW = 32, tín hiệu bước đầu, mean_lp, trạng thái ẩn token cuối prompt ở 5 độ sâu, khối npz)
giống v1 và dùng lại hàm của vlmsig.py. Nhúng nguyên văn vào notebook Kaggle, cạnh vlmsig.py (import phẳng).
"""
import numpy as np

import vlmsig as V

# ------------------------------------------------------------------ ngôn ngữ (protocol v2 mục 4.3, khai trước)
PROMPT_EN = ("Answer the question using the infographic. Use only information visible in the image. "
             "If the image does not contain enough information to answer, reply with exactly: NOT ENOUGH INFORMATION. "
             "Otherwise answer briefly, without explanation.\nQuestion: {q}")
PROMPT_Q0_EN = ("Answer the following question using your general knowledge. If unsure, give your most plausible guess. "
                "Answer briefly, without explanation.\nQuestion: {q}")
ABST_PHRASES_EN = ("NOT ENOUGH INFORMATION", "Not enough information", "not enough information", "NOT", "Not", "not")


def is_refusal_en(text):
    return "not enough information" in str(text).lower()


LANG_CFG = {
    "vi": {"prompt": V.PROMPT, "prompt_q0": V.PROMPT_Q0, "abst": V.ABST_PHRASES, "refusal": V.is_refusal},
    "en": {"prompt": PROMPT_EN, "prompt_q0": PROMPT_Q0_EN, "abst": ABST_PHRASES_EN, "refusal": is_refusal_en},
}

FAMILIES = ("qwen", "internvl", "idefics3", "gemma3", "pixtral")
BOS_IN_TEMPLATE = ("gemma3", "pixtral")       # mẫu hội thoại đã chứa BOS; bộ xử lý thêm BOS lần nữa
NESTED_IMAGES = ("idefics3", "gemma3")          # bộ xử lý cần danh sách ảnh lồng theo câu
GEMMA3_TOKENS_PER_IMAGE = 256                   # V12: 256 token cho ảnh 896² và cho mỗi mảnh Pan & Scan


def family_of(model_id):
    m = model_id.lower()
    if "qwen" in m and "vl" in m:
        return "qwen"
    if "internvl" in m:
        return "internvl"
    if "idefics3" in m:
        return "idefics3"
    if "gemma-3" in m or "gemma3" in m:          # deviation V2-D1 (2026-12-08): thay Idefics3
        return "gemma3"
    if "pixtral" in m:                            # deviation V2-D1: dự phòng thứ hai
        return "pixtral"
    raise ValueError(f"họ mô hình không hỗ trợ: {model_id}")


# ------------------------------------------------------------------ token
def abstain_token_ids(tok, phrases):
    return V._first_tokens(tok, list(phrases) + [" " + v for v in phrases])


def exact_token_ids(tok, phrases):
    return V._first_tokens(tok, [phrases[0], " " + phrases[0]])


def image_token_id(model, proc):
    """id của token ảnh: thử bộ xử lý rồi cấu hình mô hình. Không tìm được thì ném lỗi (không đoán)."""
    for get in (lambda: proc.image_token_id,
                lambda: model.config.image_token_id,
                lambda: model.config.image_token_index,
                lambda: proc.tokenizer.convert_tokens_to_ids(proc.image_token)):
        try:
            v = get()
        except Exception:
            continue
        if v is not None and int(v) >= 0:
            return int(v)
    raise RuntimeError("không tìm được image_token_id")


def vis_token_id(model, proc, family):
    """id của token được đếm làm n_vis. Gemma 3: token ảnh MỀM (tokenizer.image_token_id = config.image_token_index),
    không phải token mở ảnh (proc.image_token_id của Gemma3Processor là boi_token_id, mỗi ảnh/mảnh chỉ một cái)."""
    if family != "gemma3":
        return image_token_id(model, proc)
    cands = []
    for get in (lambda: proc.tokenizer.image_token_id, lambda: model.config.image_token_index, lambda: model.config.image_token_id):
        try:
            v = get()
        except Exception:
            continue
        if v is not None and int(v) >= 0:
            cands.append(int(v))
    boi = getattr(proc.tokenizer, "boi_token_id", None)
    cands = [c for c in cands if c != boi]
    if not cands:
        raise RuntimeError("không tìm được id token ảnh mềm của Gemma 3")
    if len(set(cands)) > 1:
        raise RuntimeError(f"id token ảnh mềm không thống nhất: {cands}")
    return cands[0]


def check_gemma3_vis(n_vis, per_image=GEMMA3_TOKENS_PER_IMAGE):
    """n_vis của Gemma 3 phải là bội của 256 và >= 256 (ảnh gốc + 0..k mảnh)."""
    a = np.asarray(n_vis)
    bad = (a < per_image) | (a % per_image != 0)
    if bad.any():
        raise RuntimeError(f"n_vis Gemma 3 không phải bội của {per_image}: {a.tolist()}")


def pixtral_vis_from_sizes(sizes, patch):
    """Pixtral: số token [IMG] = (h // patch) · (w // patch) với (h, w) là cỡ ảnh sau đổi cỡ; [IMG_BREAK], [IMG_END] không tính."""
    return np.array([(int(h) // patch) * (int(w) // patch) for h, w in sizes], dtype=np.float32)


def strip_bos(text, bos):
    """Mẫu hội thoại Gemma đã chứa <bos>; bộ xử lý thêm <bos> lần nữa khi mã hóa. Bỏ cái trong văn bản để chỉ còn một."""
    return text[len(bos):] if bos and text.startswith(bos) else text


def count_vis(input_ids, tid):
    """Số token ảnh mỗi hàng. input_ids: mảng (n, L) numpy hoặc tensor."""
    a = np.asarray(input_ids.cpu() if hasattr(input_ids, "cpu") else input_ids)
    return (a == int(tid)).sum(axis=1).astype(np.float32)


def qwen_vis_from_thw(thw, merge):
    return np.array([t * h * w // (merge * merge) for t, h, w in thw], dtype=np.float32)


def images_arg(family, imgs):
    return [[im] for im in imgs] if family in NESTED_IMAGES else list(imgs)


def messages(text, with_image):
    content = ([{"type": "image"}] if with_image else []) + [{"type": "text", "text": text}]
    return [{"role": "user", "content": content}]


def sc_score(texts, norm):
    """Protocol v2 mục 6: 1 − (số mẫu trùng câu trả lời phổ biến nhất sau norm) / k. Câu từ chối tính như một câu trả lời."""
    from collections import Counter
    if not texts:
        return float("nan")
    c = Counter(norm(t) for t in texts)
    return 1.0 - max(c.values()) / float(len(texts))


# ------------------------------------------------------------------ GPU (chỉ chạy trên Kaggle)
class VLMSignals2:
    """procs: dict mã ngân sách -> bộ xử lý đã đặt ngân sách. Mã ngân sách là 256 / 512 / 1024 cho mọi họ, nghĩa là
    thấp / giữa / cao (protocol v2 mục 4.2); 0 = Q0 không ảnh. Số token ảnh thật nằm ở n_vis."""

    def __init__(self, model, procs, family, lang, layer_fracs=V.LAYER_FRACS, max_new=32, log=print):
        assert family in FAMILIES and lang in LANG_CFG
        self.model, self.procs, self.family, self.lang = model, procs, family, lang
        self.cfg = LANG_CFG[lang]
        self.max_new, self.log = int(max_new), log
        p0 = next(iter(procs.values()))
        self.tok = p0.tokenizer
        self.num_layers = V.num_text_layers(model)
        self.layer_idx = V.layer_indices(self.num_layers, layer_fracs)
        self.abst_ids = abstain_token_ids(self.tok, self.cfg["abst"])
        self.exact_ids = exact_token_ids(self.tok, self.cfg["abst"])
        self.abst_strings = [self.tok.decode([i]) for i in self.abst_ids]
        self.exact_strings = [self.tok.decode([i]) for i in self.exact_ids]
        self.img_tid = vis_token_id(model, p0, family)
        self.n_clipped = 0
        self.n_clipped_primary = 0
        self.failed_items = []          # câu đơn không chạy được: ghi lại, thay bằng hàng NaN (câu không hợp lệ)
        self._row_shapes = None         # hình dạng và kiểu một hàng, lấy từ lô chạy được đầu tiên
        self.batch_hint = {}

    def token_report(self):
        """Thăm dò T3: ghi id và chuỗi giải mã của token đầu mỗi cụm từ chối."""
        return {"abst_ids": self.abst_ids, "abst_strings": self.abst_strings, "exact_ids": self.exact_ids,
                "exact_strings": self.exact_strings, "image_token_id": self.img_tid, "num_layers": self.num_layers,
                "layer_idx": self.layer_idx}

    def _device(self):
        try:
            return self.model.get_input_embeddings().weight.device
        except Exception:
            return next(self.model.parameters()).device

    def _inputs(self, imgs, questions, budget):
        no_img = int(budget) == V.Q0_BUDGET
        proc = self.procs[min(self.procs)] if no_img else self.procs[int(budget)]
        tok = proc.tokenizer
        tok.padding_side = "left"
        tmpl = self.cfg["prompt_q0"] if no_img else self.cfg["prompt"]
        texts = [proc.apply_chat_template(messages(tmpl.format(q=q), not no_img), add_generation_prompt=True) for q in questions]
        if self.family in BOS_IN_TEMPLATE:
            texts = [strip_bos(t, getattr(tok, "bos_token", None)) for t in texts]
        if tok.pad_token is None:                 # Mistral/Pixtral có thể không đặt token đệm
            tok.pad_token = tok.eos_token
        if no_img:
            inp = proc(text=texts, return_tensors="pt", padding=True)
        else:
            inp = proc(text=texts, images=images_arg(self.family, imgs), return_tensors="pt", padding=True)
        if len(texts) > 1 and not bool(inp["attention_mask"][:, -1].all()):
            raise V.PaddingSideError("đệm không nằm bên trái")
        if no_img:
            n_vis = np.zeros(len(texts), dtype=np.float32)
        else:
            n_vis = count_vis(inp["input_ids"], self.img_tid)
            if self.family == "qwen":
                merge = int(getattr(proc.image_processor, "merge_size", 2))
                ref = qwen_vis_from_thw(inp["image_grid_thw"].tolist(), merge)
                if not np.array_equal(ref, n_vis):
                    raise RuntimeError(f"n_vis lệch công thức Qwen: {n_vis.tolist()} so với {ref.tolist()}")
            elif self.family == "gemma3":
                check_gemma3_vis(n_vis, int(getattr(proc, "image_seq_length", GEMMA3_TOKENS_PER_IMAGE)))
            elif self.family == "pixtral" and "image_sizes" in inp:
                ps = int(getattr(proc, "patch_size", 16)) * int(getattr(proc, "spatial_merge_size", 1))
                ref = pixtral_vis_from_sizes(np.asarray(inp["image_sizes"].cpu() if hasattr(inp["image_sizes"], "cpu") else inp["image_sizes"]).tolist(), ps)
                if not np.array_equal(ref, n_vis):
                    raise RuntimeError(f"n_vis lệch công thức Pixtral: {n_vis.tolist()} so với {ref.tolist()}")
        return inp, tok, n_vis

    def _batch(self, imgs, questions, budget):
        import torch
        inp, tok, n_vis = self._inputs(imgs, questions, budget)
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
            Hf = torch.stack([hs0[L][:, -1, :].float().cpu() for L in self.layer_idx], dim=1).numpy()
            self.n_clipped_primary += int((np.abs(Hf[:, V.LAYER_FRACS.index(V.PRIMARY_FRAC)]) > 6e4).sum())
            H, nclip = V.clip_to_f16(Hf)
            self.n_clipped += nclip
            dec = tok.batch_decode(gen, skip_special_tokens=True)
        return {"text": [t.strip() for t in dec], "p_abst": p_abst.cpu().numpy().astype(np.float32),
                "p_exact": p_exact.cpu().numpy().astype(np.float32), "mean_lp": mean_lp.cpu().numpy().astype(np.float32),
                "ent1": ent.cpu().numpy().astype(np.float32), "top1": top1.cpu().numpy().astype(np.float32), "n_vis": n_vis, "H": H}

    MAX_FAILED = 25   # quá số câu hỏng này thì coi là lỗi hệ thống, dừng lượt

    def _nan_row(self):
        out = {"text": [""]}
        for k, (shp, dt) in self._row_shapes.items():
            fill = np.nan if np.issubdtype(dt, np.floating) else -1
            out[k] = np.full((1,) + shp, fill, dtype=dt)
        return out

    def batch_safe(self, imgs, questions, budget):
        """Như vlmsig.VLMSignals.batch_safe: hết bộ nhớ thì chia đôi lô; đệm sai thì chạy từng câu.
        Thêm ở v2: lỗi khác ở lô nhiều câu thì chạy từng câu; một câu đơn vẫn lỗi thì ghi vào failed_items và trả hàng NaN
        (câu đó không hợp lệ theo mục 18.9), để một câu không làm mất cả lượt. Quá MAX_FAILED câu thì dừng."""
        kind, msg = None, ""
        try:
            res = self._batch(imgs, questions, budget)
            if self._row_shapes is None:
                self._row_shapes = {k: (res[k].shape[1:], res[k].dtype) for k in V.ARR_KEYS}
            return res
        except V.PaddingSideError as e:
            kind, msg = "pad", str(e)
        except Exception as e:
            kind = "oom" if V.is_oom(e) else "other"
            msg = f"{type(e).__name__}: {str(e)[:160]}"
        V.cleanup()
        if len(imgs) == 1:
            if self._row_shapes is None:
                raise RuntimeError("không chạy được một câu đơn (chưa có lô nào chạy được): " + msg)
            self.failed_items.append({"budget": int(budget), "q": questions[0][:80], "kind": kind, "msg": msg})
            self.log(f"  câu đơn lỗi ({kind}), ghi NaN: {msg}")
            if len(self.failed_items) > self.MAX_FAILED:
                raise RuntimeError(f"quá {self.MAX_FAILED} câu lỗi: dừng lượt. Lỗi cuối: " + msg)
            return self._nan_row()
        if kind == "oom":
            self.batch_hint[int(budget)] = max(1, len(imgs) // 2)
            self.log(f"  hết bộ nhớ ở lô {len(imgs)} (ngân sách {budget}): chia đôi")
            m = len(imgs) // 2
            parts = [self.batch_safe(imgs[:m], questions[:m], budget), self.batch_safe(imgs[m:], questions[m:], budget)]
        else:
            self.log(f"  {'đệm sai' if kind == 'pad' else 'lỗi ' + msg}: chạy từng câu một")
            parts = [self.batch_safe([im], [q], budget) for im, q in zip(imgs, questions)]
        return {"text": [t for p in parts for t in p["text"]], **{k: np.concatenate([p[k] for p in parts]) for k in V.ARR_KEYS}}

    def sample(self, img, question, budget, k=5, temperature=0.7, top_p=0.9, seed=0):
        """SC: k mẫu cho MỘT câu trong một lần gọi generate (num_return_sequences = k; transformers nhân bản đầu vào,
        nên prefill chạy k lần, không dùng chung), hạt giống theo câu. top_k = 0 tắt top-k, để không lấy top_k của
        generation_config của mô hình (Qwen2.5-VL ghi top_k nhỏ, sẽ làm k mẫu giống hệt nhau)."""
        import torch
        inp, tok, _ = self._inputs([img], [question], budget)
        inp = inp.to(self._device())
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))
        with torch.no_grad():
            out = self.model.generate(**inp, max_new_tokens=self.max_new, do_sample=True, temperature=float(temperature),
                                      top_p=float(top_p), top_k=0, num_return_sequences=int(k), repetition_penalty=1.0,
                                      pad_token_id=pad_id)
        plen = inp["input_ids"].shape[1]
        return [t.strip() for t in tok.batch_decode(out[:, plen:], skip_special_tokens=True)]
