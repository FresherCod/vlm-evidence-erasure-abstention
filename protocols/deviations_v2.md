# Deviation của protocol v2

Protocol v2 đã khóa bước 1 (`docs/protocol_v2_LOCK1.txt`), nên không sửa `protocol_v2.md`. Các deviation ghi ở đây; mục 14 của protocol sẽ trỏ tới tệp này ở bước khóa 2.

## V2-D1 (2026-12-08): thay Idefics3-8B bằng Gemma 3 4B

- **Sự kiện.** Thăm dò T lần 3 (`data/kaggle_out_v2/T_run3_20261208/`, Kaggle 2 × T4), bước T3: kiểm fp16 so với bf16 của Idefics3-8B-Llama3 trên 16 câu PILOT dùng được (ngân sách cao, N = 4). Trùng văn bản 0,4375 < 0,75, nên chạm điều kiện dừng thứ hai ở mục 4.5. Số đo khác: Spearman log-prob 0,49; L2 tương đối trạng thái ẩn ở lớp 0,75 là 0,48; EM 8/16 ở cả hai bản; không có hàng không hữu hạn; `n_clipped` = 0. Lần 2 (3 câu) cũng chạm cùng điều kiện.
- **Không chạy Idefics3 bằng bf16:** mục 4.5 ghi bf16 trên T4 chậm 6–20 lần; E-M6 ước 6 giờ GPU ở fp16.
- **Quyết định.** Theo thứ tự dự phòng ở mục 4.4, thay bằng **Gemma 3 4B (bản it), Pan & Scan**. Chủ dự án chọn trong chat ngày 2026-12-08, nguyên văn "Thay Gemma 3 4B", trả lời câu hỏi "Idefics3 trượt fp16: xử lý thế nào?".
- **Thời điểm.** Trước khi đọc bất kỳ đáp án nào của FIT (en) hay EVAL (en). Chưa có lượt chạy nào của Idefics3 trên FIT hay EVAL.
- **Nguồn mô hình.** Kaggle Models `google/gemma-3/transformers/gemma-3-4b-it`, phiên bản 1, giấy phép Gemma (claims V16). Chủ dự án tự bấm "Request Access" trên Kaggle. Notebook tải bằng `kagglehub`, không cần khóa Hugging Face.
- **Ngân sách (đề xuất, chốt ở bước khóa 2 sau thăm dò T3g).** Gemma 3 mã hóa ảnh 896² thành 256 token; Pan & Scan thêm 256 token cho mỗi mảnh (V12). Ba mức:
  - mã 256: tắt Pan & Scan, `n_vis` = 256;
  - mã 512: Pan & Scan, tối đa 2 mảnh, `pan_and_scan_min_ratio_to_activate` = 1,0, `n_vis` ≤ 768;
  - mã 1024: Pan & Scan, tối đa 4 mảnh, ngưỡng tỉ lệ 1,0, `n_vis` ≤ 1.280.
  Với ngưỡng mặc định 1,2, ảnh gần vuông không được cắt mảnh, và ba mức sẽ trùng nhau. Vì vậy đặt ngưỡng 1,0. `n_vis` đếm token ảnh mềm (`image_token_index` của cấu hình), không đếm token mở ảnh.
- **Lớp.** Giữ lớp 0,75 cho mọi mô hình. Gemma 3 4B có 34 lớp, nên lớp 0,75 là lớp 25 (theo `layer_indices` của v1).
- **Hệ quả cho bài.** Ô A5/A6 nay kiểm "phần ngôn ngữ khác" bằng Gemma 3 (Google), không phải Llama 3.1. Gemma 3 4B nhỏ hơn các mô hình 7–8B khác; bài phải ghi rõ, và không so AUROC tuyệt đối giữa các họ (mục 15).
- **Rủi ro.** Gemma 3 cũng phải qua kiểm fp16 ở mục 4.5. Nếu trượt, mục 4.4 không còn dự phòng thứ hai cho ô này; khi đó chủ dự án quyết lại (bỏ ô A5/A6 hoặc cách khác).

### V2-D1, bổ sung cùng ngày: Pixtral-12B làm dự phòng thứ hai, quy tắc chọn ghi trước
- **Quyết định.** Chủ dự án chọn "Thêm Pixtral" (2026-12-08), trả lời câu hỏi "Thêm Pixtral-12B làm dự phòng thứ hai trong cùng lượt T3g?". Lý do: nếu Gemma 3 trượt kiểm fp16 thì không phải chạy thêm một vòng.
- **Mô hình.** `mistral-community/pixtral-12b` trên Hugging Face Hub (claims V17):
  - Apache 2.0, không thấy ghi gated;
  - lớp `LlavaForConditionalGeneration`, phần ngôn ngữ Mistral 40 lớp, hidden 5.120, patch 16;
  - trọng số BF16 25,4 GB;
  - ngôn ngữ khác Qwen.
- **Ngân sách.** Điều khiển bằng `longest_edge`. Thăm dò đo `n_vis` ở 384/512/640/768/896 điểm ảnh, gợi ý ba mã có `n_vis` trung vị gần 256/512/1.024, như cách làm với Idefics3. `n_vis` chỉ đếm token `[IMG]`, không đếm `[IMG_BREAK]` và `[IMG_END]`, như quy ước không tính token đánh dấu vị trí ở mục 4.2. Mã còn kiểm `n_vis` = (h // 16)·(w // 16).
- **Quy tắc chọn, ghi trước khi chạy T3g.**
  1. Dùng Gemma 3 4B nếu đạt kiểm fp16 (mục 4.5) và EM C0 ở mức cao ≥ 0,15 (ngưỡng của cổng đọc được) trên 16 câu PILOT dùng được.
  2. Không thì dùng Pixtral-12B nếu đạt cả hai điều kiện.
  3. Không thì bỏ ô A5/A6, ghi thành hạn chế.

  Chỉ dùng tiêu chí kỹ thuật này. Không xét AUROC, H1–H8, hay bất kỳ đáp án nào của FIT/EVAL. Chốt ở bước khóa 2.
- **Rủi ro.**
  - 25,4 GB trọng số gần chạm giới hạn 2 × 14 GiB của `load_vlm`.
  - Notebook bỏ Pixtral nếu đĩa trống dưới 30 GB.
  - Khả năng đọc tiếng Việt của Pixtral (ô A6) chưa biết; cổng đọc được của ô tiếng Việt sẽ kiểm.

### V2-D1, kết quả T3g (2026-12-09)
Áp quy tắc chọn đã ghi trước lên thăm dò T3g (`docs/t3g_ket_qua_20261209.md`):
- Gemma 3 4B trượt kiểm fp16: 100% hàng không hữu hạn, EM fp16 0/16 so với bf16 12/16.
- Pixtral-12B đạt kiểm fp16, EM C0 ở mã 768 là 0,375 (ngưỡng 0,15).
- Vì vậy **Pixtral-12B thay cho ô A5/A6**.

Còn chốt ở bước khóa 2: ba mã ngân sách. Quy tắc gợi ý cho hai mức trùng nhau (384, 384, 640). Đề xuất {384, 512, 640}; chủ dự án quyết.
- **Mã ngân sách Pixtral-12B: CHỦ DỰ ÁN CHỌN {384, 512, 640}** (2026-12-09, trả lời trong chat, nguyên văn "384, 512, 640"). Ba mã là `longest_edge` 384 / 512 / 640, có `n_vis` trung vị trên PILOT là 372 / 656 / 1.020. Mức cao là 640. Lựa chọn dựa trên thăm dò T3g, chỉ dùng tiêu chí kỹ thuật, chưa đọc đáp án FIT hay EVAL. Sẽ ghi vào protocol ở bước khóa 2.

## Ghi chú 2026-12-09 (không phải deviation): GEE mục 8.13 "không làm"

Chủ dự án quyết trong chat, nguyên văn: "Không, ghi \"không làm\"" (trả lời câu hỏi "Cài statsmodels (10,8 MB, kéo thêm patsy và formulaic) để làm GEE?"). Không cài `statsmodels`. Theo mục 18 điểm 21 của bản khóa 2, GEE gộp (mục 8.13) ghi "không làm"; `analyze_v2.py` đã xử lý đúng nhánh này (chạy thử khô 2026-12-09). Đây là nhánh đã ghi trước trong protocol, nên không đổi giả thuyết hay phân tích nào khác. Bản thảo nêu GEE là phân tích dự kiến nhưng không thực hiện.

## Ghi chú 2026-12-10 (không phải deviation): nhận đầu ra E-M1 và E-M2 trên Windows

Đầu ra Kaggle sinh trên Linux có ba loại tên tệp mà Windows không giữ nguyên được. Không đổi thiết kế, mã phân tích đã khóa hay số liệu nào. Claude chỉ sửa `scripts/receive_kaggle_v2.py`, tệp không nằm trong bảng khóa mục 13; bản trước khi sửa lưu ở scratchpad.

1. **E-M2: đường dẫn dài quá 260 ký tự** (2 tệp đệm OCR). Hàm `extract` nay ghi tệp qua tiền tố `\\?\`. Không đổi registry hay thiết lập hệ thống.
2. **E-M1: hai ảnh FIT khác nhau, tên chỉ khác hoa/thường**: `Social-Media-Infographic.jpg` (3 câu, 2 câu trong 629 câu FIT) và `social-media-infographic.jpg` (6 câu, cả 6 trong FIT). Hai tệp đệm OCR khác nội dung (SHA-256 bắt đầu 8f8be930 và 2b16a924).
   - Cờ mới `--allow-ocr-case` giữ tệp thứ nhất ở `ocr/` và chuyển tệp thứ hai sang `ocr_case_collisions/`, không ghi đè.
   - Trên Windows, `analyze_main.item_features` sẽ đọc cùng một tệp OCR cho cả hai ảnh. Với FIT, `analyze_v2` chỉ dùng chiều cao hộp đáp án (`_, _, hF = item_features_v2(F, fit_dir)`), lấy từ `erase_records.json`, không từ OCR. Vì vậy không đầu ra nào đổi.
   - EVAL (E-M2) không có cặp trùng nào.
3. **E-M1: tên ảnh có ký tự cấm**: `1*hpP4H-ahSzTSrBXrVINfeA.png`, 1 câu, không nằm trong 629 câu FIT. Tệp đệm OCR được ghi với `*` thành `_`, như `zipfile.extract` vẫn làm. Phân tích không đọc tệp này.

Kết quả nhận: `EM1_20261210c` ĐẠT, `EM2_20261210b` ĐẠT, cùng `EM3_20261210` và `EM4_20261210`. Các thư mục `EM1_20261210`, `EM1_20261210b`, `EM2_20261210` là lần nhận dở dang; không dùng, chờ chủ dự án cho xóa.

### Bổ sung 2026-12-10 (tối, không phải deviation): chạy `analyze_v2.py` qua junction đường dẫn ngắn
- Lần gọi đầu (`results/analyze_v2_en_20261210_lan1_loi_duongdan.log`) dừng ngay trong ô A1, trước khi in số nào: `FileNotFoundError` vì tệp đệm OCR của một ảnh FIT có đường dẫn tuyệt đối 262 ký tự (tệp có trên đĩa, đọc được qua `\\?\`). Không có kết quả nào được in hay ghi ra.
- Sửa câu ở điểm 2 bên trên: `item_features` **có mở** tệp OCR của mọi ảnh FIT, vì nó tính cả "xóa trọn hộp" và "cùng loại chữ". `analyze_v2` bỏ hai giá trị đó của FIT và chỉ giữ chiều cao hộp, lấy từ `erase_records.json`. Kết luận "không đầu ra nào đổi" vẫn đúng.
- Với EVAL, hai giá trị đó được dùng ở phân tích nhạy 3 và 4. Hai tệp OCR dài quá 260 ký tự của E-M2 phải đọc được, và qua junction thì đọc được.
- Cách xử lý không sửa mã đã khóa. Tạo hai junction `data/x1_em1_fit` → `data/kaggle_out_v2/EM1_20261210c/out/nckh2_evabst_v2_EM1_en_fit_erase` và `data/x2_em2_eval` → `data/kaggle_out_v2/EM2_20261210b/out/nckh2_evabst_v2_EM2_en_eval_erase` (`mklink /J`, không cần quyền quản trị, không đổi thiết lập hệ thống). Đường dẫn dài nhất qua junction là 212 ký tự. Rồi gọi lại với `--en-fit-erase data/x1_em1_fit --en-eval-erase data/x2_em2_eval`; mọi đối số khác giữ nguyên.

## V2-D2 (2026-12-12): E-M6b chạy lại, thêm ô đặt chế độ cấp phát bộ nhớ CUDA

- **Sự kiện.** E-M6b (Pixtral-12B, vi) lần 1: `notebook2ec9670de6` Version 3, run 381314838, bắt đầu 2026-12-11 14:00 UTC. Lượt này dừng sau 13,9 phút.
  - Hai bước kiểm mã băm ảnh đã đạt: EVAL 262 câu, FIT 543 câu.
  - Lỗi: `torch.OutOfMemoryError` trong `check_fp16` → `cast_params`, khi ép trọng số sang fp16, TRƯỚC khi sinh câu trả lời cho điều kiện nào. GPU 1 cần 1,25 GiB, còn trống 1,22 GiB, và 1,29 GiB "reserved but unallocated" (phân mảnh).
  - Ngay trước đó có dòng "hết bộ nhớ ở lô 2 (ngân sách 640): chia đôi". E-M6a (en) cũng có dòng này (`run_stdout.txt` dòng 13) nhưng bước ép fp16 vẫn qua.
  - Lỗi bị bắt trong vòng mô hình: Kaggle vẫn ghi "Successfully ran", log ghi "Đủ: False". Không có đầu ra suy luận nào. Log Kaggle của lần 1 được giữ làm bằng chứng.
- **Thay đổi.** Thêm MỘT ô code đứng ngay sau ô markdown, trước mọi ô khác (torch được import ở ô sau). Nguyên văn:
  `import os; os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"; print("V2-D2:", os.environ["PYTORCH_CUDA_ALLOC_CONF"])`.
  Các ô còn lại giống lần 1 từng ký tự; Claude đã đọc lại mã nguồn JSON của Version 4 trên Kaggle.
  - Lần 2: Version 4 "E-M6b Pixtral vi (V2-D2 alloc)", run 381559655, bắt đầu 2026-12-12 03:05:30 UTC. Log Kaggle in "V2-D2: expandable_segments:True" trước dòng "bắt đầu".
  - Kiểm fp16 lần 2 ĐẠT: n 16, ngân sách 640, Spearman mean_lp 0,991, trùng văn bản 0,8125, không có hàng không hữu hạn.
  - Môi trường (`env` trong log) trùng E-M5a/E-M6a: torch 2.11.0+cu130, transformers 5.20.2, accelerate 1.15.0, Python 3.13.16.
- **Có trung tính với kết quả không: không tuyệt đối.**
  - Biến này không đổi kernel hay kiểu số. Nhưng nó có thể đổi THỜI ĐIỂM hết bộ nhớ, do đó đổi đường chia đôi lô (`batch_safe`, `batch_hint` trong `vlmsig2`/`vlmsig`) và câu nào vào `failed_items`. Lô 2 có đệm và câu đơn không cho số trùng bit ở fp16.
  - Ở mức cao (640), lượt chính chạy lô 1, nên ảnh hưởng chỉ có thể ở các điều kiện lô 2 trở lên (D1, D2, Q0, mức thấp và giữa).
  - E-M6a không có dòng hết bộ nhớ nào trong lượt chính, `n_failed_items` = 0.
  - Kiểm khi nhận đầu ra: nếu `run_stdout.txt` của lần 2 không có dòng "hết bộ nhớ" nào SAU dòng "kiểm fp16" và `failed_items` rỗng, thì đường xử lý của lượt chính giống lúc không có V2-D2, và ảnh hưởng tới số chính coi như không. Nếu có, ghi số dòng và điều kiện vào đây.
  - Không chứng minh được trùng bit: lần 1 không có đầu ra, mã không đặt cờ tất định.
  - Ô A5 (en, không V2-D2) và A6 (vi, có V2-D2) khác cấu hình cấp phát; bài phải ghi rõ.
- **Quan hệ với quy tắc ghi trước.**
  - Mục 18 điểm 11 xếp "lượt lỗi" vào "không đánh giá được".
  - Ở đây lỗi là lỗi hạ tầng (bộ nhớ GPU), xảy ra trước khi sinh bất kỳ câu trả lời nào. Lượt không có đầu ra nên chưa có gì để đánh giá. Chạy lại cùng mã là lặp lại lượt, không phải chọn lại kết quả.
  - Mục 18 điểm 14 (câu lỗi khi chạy VLM) áp như cũ cho lần 2.
- **Quyết định và thời điểm.** Chủ dự án chọn "Chạy lại ngay" (2026-12-12), trả lời câu hỏi "Chạy lại E-M6b ngay với ô cấp phát bộ nhớ (deviation V2-D2)?".
  - Lúc đó CHƯA có đáp án nào của ô A6.
  - ĐÃ biết: A5 (Pixtral en) "chưa kết luận" (Δ 0,027), K2 đang tạm là "lặp lại một phần", và log của E-M5b đã in EM/tỉ lệ từ chối trên FIT tiếng Việt của InternVL3.
  - Quyết định chỉ dựa trên lỗi kỹ thuật. Phương án khác (không chạy lại, A6 "không đánh giá được") đã được nêu cùng lúc.
- **Phạm vi.** Chỉ E-M6b. E-M5b chạy KHÔNG có ô V2-D2. Cả hai đều dùng cách chạy ở ghi chú 2026-12-12 dưới đây.

## Ghi chú 2026-12-12 (cách chạy E-M5b, E-M6b trên Kaggle; không đổi mã đã khóa)

- **Tệp thực chạy không phải tệp có SHA ở mục 13.** `EM5b_internvl3_vi.ipynb`, `EM6b_pixtral_vi.ipynb` và `_launcher.txt` chưa được tải lên Kaggle.
- **Cách làm.** Sửa ngay notebook E-M5a (`notebook03b5c2f54f`) và E-M6a (`notebook2ec9670de6`).
  - Bản a và b chỉ khác ở ô 0 (markdown), 1, 4, 6. Rà độc lập ngày 2026-12-12 đã xác nhận các ô 2, 3, 5, 7–10 và metadata trùng từng ký tự.
  - Mỗi ô 1, 4, 6 được thay bằng một dòng: `import base64,zlib,hashlib;_c=zlib.decompress(base64.b64decode("…"));assert hashlib.sha256(_c).hexdigest()=="<SHA ô khóa>";exec(compile(_c.decode("utf-8"),"cellN_5b|6b","exec"))`. Lệnh `exec` không truyền dict riêng, nên chạy trong không gian tên toàn cục của notebook như ô gốc.
  - SHA-256 đầy đủ của ô khóa (nguồn UTF-8, LF):
    - 5b: ô 1 `d9fe6d4cf0c0712f09dfe942e28afca56c86ff1043e1d1f00489de813bc7c06d`, ô 4 `c43835982a8d4dc49c964e11769b238568bb4446efba768ac217c7cddf65e14f`, ô 6 `d1c93173367ae87d75cc8c0f0ca1c9baa27ee20e8b5e537a123e1dcdb5665ab7`.
    - 6b: ô 1 `2bf4f08b6cfe749ffee993ac777541da9fc262eeb1e82c6eb9bd9d39ec1ba83f`, ô 4 `27130bd79519719b18505d43370329502c2dd7a54a0da11d77c363eac47abf5a`, ô 6 như 5b.
  - Kaggle báo diff so với bản a là +3 −74. Cả hai lượt đã qua bước kiểm mã băm ảnh ở ô 8.
- **Còn lại khác bản khóa.**
  - Ô markdown 0 và tên notebook vẫn ghi E-M5a/E-M6a.
  - Đầu ra E-M1/E-M2 tiếng Anh vẫn gắn. Vô hại: `find_stage` so `stage ==` chính xác và `assert len(cand_) == 1`.
  - M1/M2 tiếng Việt (v1) gắn dưới dạng dataset Kaggle `phctrngnh/m1-fit-erase`, `m2-eval-erase`, không phải đầu ra notebook như ô markdown ghi. Mã của chúng trùng `CHECK_MODS["vi"]`; số câu dùng được 262/543 khớp v1.
- **Môi trường.** LOG ngày 12-11 có chỗ ghi "môi trường mới nhất", có chỗ ghi "ghim 2026-11-19": cách gọi trên giao diện Kaggle không nhất quán. Phiên bản gói thực chạy (`env`) của E-M5b/E-M6b trùng E-M5a/E-M6a.
- **Lưu trữ (việc khi nhận đầu ra).** Tải `.ipynb` nguồn của Version 3 (cả hai notebook) và Version 4 (E-M6b). Giải mã ba payload ngoại tuyến, so với ô khóa, lưu cùng đầu ra. Lưu log Kaggle, vì dòng "V2-D2:" không có trong `run_stdout.txt`.
- **E-M7 (bổ sung trưa 2026-12-12).** Chạy cùng cách trên notebook `notebook03b5c2f54f` (Version 5 "E-M7 Qwen vi D2", run 381579431).
  - Bản E-M7 khác EM5b chỉ ở ô 0, 1, 4; ô 6 và các ô còn lại trùng từng ký tự (so tệp khóa ngày 2026-12-12).
  - Chỉ thay ô 1 và ô 4. SHA ô khóa: ô 1 `6ffa574f18426d7913e35d57efa84ee5911bb0c9601f9957468cd45fa0fc6d51` (`cell1_7`), ô 4 `72188a583f8d8f03c12606f6a0e41275729aac27d9a9acd672a04dfdb6b5f822` (`cell4_7`). Ô 6 vẫn là dòng `cell6_5b`, cùng nội dung với ô 6 của E-M7. Kaggle báo diff +2 −2.
  - Không có ô V2-D2 (không cần: Qwen không hết bộ nhớ ở bước ép fp16 trong E-M3, E-M4).
  - Ô markdown 0 vẫn ghi E-M5a. Lưu trữ: tải thêm `.ipynb` Version 5 và log Kaggle.
