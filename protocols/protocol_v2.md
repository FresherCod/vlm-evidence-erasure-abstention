# Protocol v2 (bài 3): bộ phát hiện bám bằng chứng có lặp lại ở bộ dữ liệu thứ hai và ở mô hình khác không, và có dùng được để chọn ngân sách token không?

**Trạng thái: ĐÃ KHÓA BƯỚC 2 ngày 2026-12-09** (chủ dự án xác nhận trong chat, nguyên văn "Duyệt, khóa 2"). Bước khóa 1 ngày 2026-12-08 (nguyên văn "Duyệt, khóa bước 1"; `docs/protocol_v2_LOCK1.txt`). Bước khóa 2 điền mục 10, 13, 14 và thêm mục 18; mục 0–9, 11, 12, 15–17 giữ nguyên như bước 1. SHA-256 của tệp này ghi ở `docs/protocol_v2_LOCK2.txt`.
- Bản 1 soạn sáng 2026-12-08. Bản 2 sửa theo một lần rà độc lập cùng ngày (19 điểm, 4 điểm chặn; bảng đối chiếu ở mục 17).
- Chưa chạy gì của v2. Chưa đọc dữ liệu InfographicVQA vào bất kỳ lượt nào.
- **Khóa theo hai bước:**
  - **Bước khóa 1 (XONG 2026-12-08):** khóa thiết kế (mục 0–9, 11, 12, 15) sau khi chủ dự án duyệt mục 16. Sau đó mới viết mã v2 và chạy thăm dò (mục 10).
  - **Bước khóa 2:** điền số đo thăm dò, mức ngân sách của InternVL3 và Idefics3, mã băm (mục 10, 13). Phải khóa **trước khi đọc bất kỳ đáp án nào của FIT (en) hay EVAL (en)**.
- Mọi thay đổi sau bước khóa 1 ghi thành deviation có ngày (mục 14).

Căn cứ:
- `docs/protocol_v1.md` (khóa 2026-11-21, deviation D1, D2);
- `docs/ket_qua_luot_chinh_v1_20261207.md`;
- `docs/ke_hoach_bai_3_bai_4.md` (phần bài 3);
- mệnh đề ngoài: `docs/claims_to_verify.md`, dòng V1–V14.

## 0. Những gì đã thấy trước khi soạn bản này

Bản này soạn **sau khi đã thấy toàn bộ kết quả EVAL của v1** (ViInfographicVQA split test, Qwen2.5-VL-7B và Qwen3-VL-8B). Những gì đã thấy và hệ quả:

1. **Kết quả H1–H5 v1.** Không giả thuyết xác nhận nào của v2 tính trên cặp (ViInfographicVQA, Qwen). Các ô đó chỉ được dẫn lại.
2. **Ảnh, câu và nhãn kiểm người của EVAL (vi)** (A 4, B1 15 trên 46 câu). Ô (vi, mô hình mới) là "lặp lại trên ảnh đã dùng, mô hình chưa chạy".
3. **Đường cong theo lớp của v1** (0,75 tốt nhất, 0,875 gần bằng). Lớp 0,75 được giữ cho mọi mô hình, kể cả Idefics3 (32 lớp, lớp 24). Lựa chọn này đã cố định từ bài 02, nhưng việc giữ nó cho họ mới có biết số v1.
4. **Phân tích nhạy s1 của v1:** câu image-span cho Δ nhỏ nhất (0,062 [0,023; 0,101]). InfographicVQA phần lớn là image-span, nên dự đoán H3 ở ô tiếng Anh kém chắc hơn ở v1.
5. **Phần ngân sách của v1:**
   - Ngân sách cố định 512 token (EM 0,462) ngang chính sách PC đích 50% (khoảng 766 token) và hơn PC đích 25%.
   - Tỷ lệ chạy lại thực tế vượt đích (0,305 khi đích 0,25; 0,534 khi đích 0,50). Lý do: ngưỡng lấy từ điểm ngoài nếp nhưng áp lên điểm của mô hình khớp lại trên toàn FIT.
   - v2 đáp lại bằng cách: thêm đối chứng cố định 512 và đường nội suy; mang **tỷ lệ chạy lại** sang EVAL thay vì mang ngưỡng (mục 9.2); kiểm giả thuyết ngân sách chỉ trên dữ liệu chưa thấy (InfographicVQA).
6. Không ngưỡng hay siêu tham số nào khác được chọn theo số EVAL v1. Dự đoán ở mục 7 và 9 dựa trên v1. Vì vậy v2 là **kiểm tra lặp lại có dự đoán trước**.

## 1. Câu hỏi và đóng góp

- **CH1 (v1, đã xong):** trên ViInfographicVQA, probe và tín hiệu đầu ra phản ứng với việc mất đúng vùng đáp án (E1), không với xóa vùng khác cùng cỡ (E2). Probe hơn tín hiệu đầu ra khoảng 0,09 AUROC. Kết quả này lặp lại ở hai mô hình Qwen.
- **CH2 (xác nhận):** kết quả CH1 có lặp lại không:
  - (a) trên **bộ dữ liệu thứ hai, tiếng Anh (InfographicVQA)**;
  - (b) ở **mô hình có bộ mã hóa ảnh khác (InternVL3)** và **phần ngôn ngữ khác (Idefics3, Llama 3.1)**?
- **CH3 (xác nhận, thành phần phương pháp):** chính sách "chạy ở ngân sách thấp, chạy lại ở ngân sách cao hơn khi probe báo" có cho **EM cao hơn đường ngân sách cố định ở cùng chi phí** không? Đối chứng: tín hiệu đầu ra, chỉ câu hỏi, ngẫu nhiên.
- **Phụ (khai trước, không phán quyết):** probe chuyển ngôn ngữ (vi → en); nhất quán nhiều mẫu; độ biến thiên của probe khi lấy mẫu lại FIT; mô hình GEE gộp các ô.

## 2. Dữ liệu và chia

### 2.1 InfographicVQA (tiếng Anh, mới)
- **Bộ dữ liệu:** InfographicVQA (Mathew et al., WACV 2022; arXiv 2104.12756).
  - Validation 2.801 câu / 500 ảnh (V1).
  - Bốn loại nguồn đáp án: Image-span, Question-span, Multi-span, Non-extractive; một câu có thể mang nhiều loại (V2).
- **Cách tải:** bản chép `lmms-lab/DocVQA`, cấu hình `InfographicVQA`, split validation, nạp bằng `huggingface_hub` **trong notebook Kaggle**, như v1 nạp ViInfographicVQA (V5, V6).
  - Nhãn apache-2.0 là của người đóng gói lại. **Điều khoản gốc ở cổng RRC chưa đọc** (V4). Lúc khóa bước 1, chủ dự án chưa báo đã đọc. Điều kiện chuyển thành: chủ dự án mở rrc.cvc.uab.es/?ch=17 và xác nhận trong chat **trước thăm dò T1** (lượt đầu tiên nạp InfographicVQA). Nếu điều khoản cấm dùng cho nghiên cứu hoặc cấm dùng bản chép lại, dừng và quyết lại.
- **Không phát hành lại ảnh.** Chỉ phát hành mã, tọa độ vùng xóa và mã câu, như v1.
- **Đơn vị độc lập là ẢNH.**
- **Chia: phương án A, chủ dự án CHỌN 2026-12-08** (nguyên văn "A: chỉ validation"). Không dùng split train chính thức (chỉ có ở cổng RRC, cần tài khoản).
  - **Khóa chia:** tên tệp (basename) của `image_url`, bỏ trùng, sắp như chuỗi. Ghi SHA-256 của danh sách đã sắp (mỗi dòng một tên, UTF-8, xuống dòng `\n`) vào mục 13.
  - Trộn bằng `random.Random(20261208).shuffle(danh sách)`.
  - **PILOT (en):** 60 ảnh đầu. **FIT (en):** 200 ảnh tiếp theo. **EVAL (en):** 240 ảnh còn lại.
  - **Sau bước khóa 2, PILOT gộp vào FIT** (FIT không cần là dữ liệu chưa thấy), nên FIT = 260 ảnh.
  - **Thứ tự đọc dữ liệu:**
    - Bước chia chỉ nạp hai cột `questionId` và `image_url` của mọi dòng.
    - Thăm dò chỉ đọc `answers`, `answer_type`, ảnh của **các dòng PILOT**.
    - Không đọc đáp án của FIT hay EVAL trước bước khóa 2.
- **Ước cỡ mẫu** (theo tỷ lệ dùng được thực tế của v1, 37–38,5% câu đủ loại):
  - FIT khoảng 260 × 5,6 × 0,7 × 0,38 ≈ 390 câu;
  - EVAL khoảng 240 × 5,6 × 0,7 × 0,38 ≈ 360 câu.
  - Đây là ước lượng; thăm dò đo lại. FIT nhỏ hơn v1 (543 câu), nên probe có thể kém hơn một chút. Mục 8.12 đo độ biến thiên.
- **Lấy câu:** câu có `answer_type` chứa image-span hoặc multi-span, và không chứa question-span hay non-extractive.
  - Câu mang cả image-span lẫn multi-span thì tính là **multi-span** (luật chặt hơn).
- **Đáp án dùng để xóa:** chỉ đáp án chuẩn đầu tiên (`answers[0]`), như v1. Các đáp án thay thế của InfographicVQA chỉ dùng khi chấm EM và ANLS.

### 2.2 ViInfographicVQA (đã có)
- **FIT (vi) và EVAL (vi):** đúng tập câu dùng được của v1 (đầu ra M1, M2 đã có). Không chạy lại OCR.
- Với mô hình mới, chạy VLM trên đúng ảnh E1/E2 dựng lại từ tọa độ v1.

### 2.3 Luật xóa cho tiếng Anh
Luật xóa bản 3 (R0–R5, `docs/tham_do_3_cong.md`) có ba phần gắn với tiếng Việt. Rà độc lập đã chỉ ra cả ba, và Claude đã kiểm lại trong mã (`erase.py` dòng 295–301, 351–364, 499–507). v2 tham số hóa chúng theo ngôn ngữ:

| Phần | v1 (vi), giữ nguyên | v2 (en), khai trước |
|---|---|---|
| Tách mảnh multi-span (`golds_for_matching`) và EM (`em_correct`) | `[;,\n]\| và ` | `;\|\n\|,(?!\d{3}(?!\d))`. Không tách theo " and ", vì có tên riêng như "Bosnia and Herzegovina". Không tách dấu phẩy ngăn nghìn ("1,200") |
| Từ chung đầu cụm (`GENERIC_PREFIXES`, `core_of`) | danh sách tiếng Việt | `the`, `a`, `an` |
| Từ dừng khi so hộp chủ với câu hỏi (`QUESTION_STOPWORDS`, luật R2e) | danh sách tiếng Việt | danh sách ở dưới |

- **Từ dừng tiếng Anh** (viết thường): the of and a an to in on for by with from at as is are was were be been being what which who whom whose when where why how many much percentage percent number total share rate according shown given infographic image chart figure graph table this that these those it its their there than more most less least per into over under between among each all any some other such do does did has have had not or if
- **Cài đặt:** một mô-đun mới `src/evabst/erase_lang.py` truyền các danh sách vào hàm của `erase.py`. Với `lang="vi"` kết quả phải trùng từng byte với v1; kiểm thử bắt buộc trước bước khóa 2.
- **Cùng một biểu thức tách** cho cả xóa và chấm EM, theo từng ngôn ngữ.
- OCR: EasyOCR 1.7.2, ngôn ngữ `en` cho InfographicVQA, `vi` cho ViInfographicVQA.
- Mọi thông số khác của R0–R5 giữ nguyên.

### 2.4 Cổng trước phân tích
- **EVAL (en):** ít nhất 250 câu dùng được, trên ít nhất 100 ảnh.
  - Nếu từ 150 đến 249 câu: vẫn chạy, ghi deviation "giảm lực kiểm định" trước khi chạy VLM trên EVAL.
  - Nếu dưới 150 câu: dừng, thiết kế lại.
- Mốc 250 (bản 1 là 300) hạ theo ước cỡ mẫu sửa lại ở 2.1, trước khi thấy dữ liệu.

## 3. Điều kiện ảnh

| Mã | Ảnh | Ngân sách | FIT | EVAL |
|---|---|---|---|---|
| C0 | Gốc | cao | có | có |
| E1 | Xóa vùng đáp án | cao | có | có |
| E2 | Xóa vùng đối chứng | cao | có | có |
| D1 | Gốc | thấp | có | có |
| D2 | Gốc | giữa | **có (mới)** | có |
| Q0 | Không ảnh | 0 | không | có |

- FIT có 5 điều kiện, EVAL có 6.
- D2 thêm vào FIT, vì chính sách ở mục 9 cần trạng thái ẩn ở ngân sách giữa trên FIT.
- Mức thấp, giữa, cao theo từng họ ở mục 4.2.

## 4. Mô hình, prompt, giải mã

### 4.1 Mô hình
Thông tin đọc trên thẻ mô hình và `config.json` ngày 2026-12-08 (V7–V14).

| Vai trò | Mô hình | Phần ngôn ngữ | Lớp / hidden | Giấy phép | Mã từ kho mô hình? |
|---|---|---|---|---|---|
| Chính (giữ từ v1) | Qwen2.5-VL-7B-Instruct | Qwen2.5 | 28 / 3.584 | như v1 | không |
| Lặp lại Qwen | Qwen3-VL-8B-Instruct | Qwen3 | như v1 | như v1 | không |
| Bộ mã hóa ảnh khác | InternVL3-8B-hf | Qwen2.5-7B | 28 / 3.584 | MIT theo chữ trên thẻ (metadata ghi khác) | không, lớp gốc `InternVLForConditionalGeneration` |
| Phần ngôn ngữ khác | Idefics3-8B-Llama3 | Llama 3.1 8B Instruct | 32 / 4.096 | Apache 2.0 trên thẻ, không gated (có kế thừa điều khoản Llama 3.1 không: chưa rõ) | không, lớp gốc `Idefics3ForConditionalGeneration` |
| ~~Phụ, tùy chọn~~ **BỎ** (chủ dự án duyệt 2026-12-08) | Vintern-1B-v3_5 | Qwen2.5-0.5B | 24 / 896 | CC BY-NC 4.0 | **có** |

- **Khi viết bài:** InternVL3 và Vintern dùng phần ngôn ngữ dòng Qwen2.5. Bài không gọi chúng là "họ ngoài Qwen". Ô Idefics3 là ô duy nhất có phần ngôn ngữ khác hẳn.
- InternVL3.5-8B (phần ngôn ngữ Qwen3-8B) không thêm gì so với Qwen3-VL, nên không chọn.
- Không thay mô hình sau khi thấy kết quả EVAL. Một mô hình hỏng ở bước kỹ thuật thì thay theo 4.4, ghi deviation **trước** khi chạy EVAL của mô hình thay.

### 4.2 Ngân sách token theo họ
- **Qwen:** như v1 (`min_pixels = max_pixels`, `vlmsig.pixels_for_budget`): thấp 256, giữa 512, cao 1.024.
- **InternVL3 (và Vintern):** ô 448², 256 token mỗi ô; thêm ô thu nhỏ khi hơn một ô (V7, V9).
  - Thấp = tối đa 1 ô (256); giữa = tối đa 2 ô (đến 768); cao = tối đa 4 ô (đến 1.280).
  - Mức giữa vì vậy khoảng 768, không phải 512. Hình học chi phí của mục 9 ở họ này khác Qwen; ô này ở mục 9 chỉ mô tả.
- **Idefics3:** mảnh 364², 169 token mỗi mảnh, cộng ảnh toàn cục; điều khiển bằng `size={"longest_edge": N × 364}` (V11).
  - Ba giá trị N chọn ở thăm dò T3 trên ảnh PILOT, sao cho `n_vis` trung vị gần 256, 512 và 1.024 nhất.
- **Đếm `n_vis` thống nhất cho mọi họ:** số lần `image_token_id` của bộ xử lý xuất hiện trong `input_ids`.
  - Với Qwen, kiểm `n_vis` bằng công thức `t·h·w / merge²` của v1. Lệch thì dừng.
  - Token chữ đánh dấu vị trí mảnh (Idefics3) không tính vào `n_vis`. Mục 9 báo thêm tổng token prompt.
- Chi phí ở mục 9 tính bằng `n_vis` thật, không bằng ngân sách danh nghĩa.

### 4.3 Prompt và cụm từ chối
- **ViInfographicVQA:** `PROMPT`, `PROMPT_Q0`, `ABST_PHRASES`, `is_refusal` như v1.
- **InfographicVQA**, viết trước khi chạy:
  - `PROMPT_EN`: "Answer the question using the infographic. Use only information visible in the image. If the image does not contain enough information to answer, reply with exactly: NOT ENOUGH INFORMATION. Otherwise answer briefly, without explanation.\nQuestion: {q}"
  - `PROMPT_Q0_EN`: "Answer the following question using your general knowledge. If unsure, give your most plausible guess. Answer briefly, without explanation.\nQuestion: {q}"
  - `ABST_PHRASES_EN` = ("NOT ENOUGH INFORMATION", "Not enough information", "not enough information", "NOT", "Not", "not"). `p_abst` cộng xác suất token đầu của các cụm này, như v1.
  - `is_refusal_en(text)`: "not enough information" có trong `text.lower()`.
- **Cài đặt:** mô-đun mới `src/evabst/vlmsig2.py`. Prompt, prompt Q0, cụm từ chối và hàm đếm `n_vis` là tham số, không phải hằng mức mô-đun. `vlmsig.py` của v1 giữ nguyên.
- Thăm dò T3 ghi id và chuỗi giải mã của token đầu mỗi cụm, cho từng bộ tách từ.
- Mỗi mô hình dùng mẫu hội thoại của chính nó.

### 4.4 Thứ tự dự phòng
- **Cho Idefics3:** Gemma 3 4B với Pan & Scan (V12). Cần chủ dự án chấp nhận giấy phép Gemma.
- **Cho InternVL3:** LLaVA-OneVision-7B, bản `llava-hf` (V13).
- Không dùng mô hình có số token ảnh cố định.
- Chưa thấy các mô hình này trên Kaggle Models (V14). Notebook tải từ Hugging Face Hub như v1.

### 4.5 Giải mã và độ chính xác số
- Giải mã tham lam, `repetition_penalty = 1,0`, `MAX_NEW = 32` đặt cứng.
- **fp16 cho mọi lượt v2.** Thay đổi khai trước so với quy tắc dừng của v1, rút từ deviation D2: bf16 trên T4 chậm 6–20 lần.
- **Kiểm fp16 so với bf16** trên 16 câu C0 đầu tiên của FIT (sắp theo qid), mỗi mô hình, mỗi bộ dữ liệu. Ghi Spearman log-prob, tỷ lệ trùng văn bản, L2 tương đối của trạng thái ẩn ở lớp 0,75 và EM của hai bản.
- **Dừng mô hình đó và quyết lại (ghi deviation)** nếu có một trong các điều sau:
  - hơn 1% hàng có giá trị không hữu hạn;
  - trùng văn bản dưới 0,75;
  - EM của hai bản lệch quá 3/16;
  - `n_clipped` > 0 ở lớp 0,75 (hàm `clip_to_f16` phải cắt giá trị).
- **Ghi lẫn lộn:** ô (en, Qwen2.5) chạy fp16, còn (vi, Qwen2.5) của v1 chạy bf16. PX (mục 6) và E-M7 trộn FIT (vi) bf16 với trạng thái fp16. Báo cáo ghi đây là yếu tố gây nhiễu.
- Trạng thái ẩn: token cuối của prompt, năm độ sâu 0,25 / 0,5 / 0,75 / 0,875 / 1,0, như v1.

## 5. Trả lời đúng
- **EM** như v1, với biểu thức tách theo ngôn ngữ ở 2.3. Dùng `norm_text` cho cả tiếng Anh; không bỏ mạo từ.
- **ANLS** như v1, tính trên mọi đáp án chuẩn.
- **Tầng Q0:** ANLS(Q0) ≥ 0,5, theo từng mô hình và từng bộ dữ liệu.

## 6. Bộ phát hiện
- **P1, P2, P3, tín hiệu đầu ra, `stack`, quy tắc đổi dấu, chọn OUT trên FIT:** như mục 6 của v1. Áp riêng cho từng cặp (bộ dữ liệu, mô hình), với FIT của chính bộ đó.
- **Lớp của P1:** độ sâu 0,75 cho mọi mô hình (xem mục 0.3).
- **Phụ:**
  - **PX (chuyển ngôn ngữ):** P1 huấn luyện trên FIT (vi) của một mô hình, áp nguyên, kể cả bộ chuẩn hóa, lên EVAL (en) của cùng mô hình.
  - **SC (nhất quán nhiều mẫu):** chỉ ô A1, trên EVAL, ở C0, E1, E2.
    - k = 5 mẫu trong **một** lần gọi (`num_return_sequences = 5`, chung phần prefill), nhiệt độ 0,7, top-p 0,9.
    - Hạt giống mỗi câu = 20261210 + chỉ số câu trong danh sách EVAL sắp theo qid.
    - Điểm = 1 − (số mẫu trùng câu trả lời phổ biến nhất sau `norm_text`) / 5. Câu từ chối tính như một câu trả lời. Không huấn luyện, không đổi dấu.
  - **P1-R (biến thiên do FIT):** huấn luyện lại P1 trên 20 mẫu bootstrap ảnh của FIT (hạt giống 20261211 + i, i = 0…19). Báo trung bình và độ lệch chuẩn của AUROC(E1|E2) trên EVAL. Chỉ tốn CPU.

## 7. Đại lượng, giả thuyết, phán quyết (CH2)

**Quần thể chính, đại lượng, bootstrap:** như v1 (Q0 sai; AUROC(X|Y); W; 2.000 lần rút theo ảnh, seed 20261205, cặp đôi). Mỗi cặp (bộ dữ liệu, mô hình) có bộ rút riêng.

**Các ô:**

| Ô | Bộ dữ liệu | Mô hình | Loại |
|---|---|---|---|
| A1 | en | Qwen2.5-VL-7B | **xác nhận chính** |
| A2 | en | Qwen3-VL-8B | xác nhận |
| A3 | en | InternVL3-8B-hf | xác nhận |
| A4 | vi | InternVL3-8B-hf | xác nhận (ảnh đã dùng ở v1) |
| A5 | en | Idefics3-8B | xác nhận, dự đoán yếu |
| A6 | vi | Idefics3-8B | xác nhận, dự đoán yếu (ảnh đã dùng ở v1) |
| (v1) | vi | Qwen2.5, Qwen3 | dẫn lại |

**Giả thuyết trong từng ô:** H1–H5 với đúng định nghĩa và quy tắc phán quyết của v1 (mục 7 v1).

**Cổng đọc được của một ô** (khai trước, tính trên hành vi, không trên bộ phát hiện):
- Ô chỉ được tính vào kết luận gộp nếu EM ở C0 trên EVAL của ô đó **≥ 0,15**.
- Ô không qua cổng ghi "không đánh giá được". Vẫn báo H1–H5 của ô đó, kèm phân tích phụ chỉ trên câu C0 EM-đúng.
- Lý do: nếu mô hình không đọc được chữ (ví dụ Idefics3 với tiếng Việt), E1 không khác E2 vì lý do không liên quan tới bộ phát hiện.

**Dự đoán khai trước:**
- A1–A4: H1, H2, H5 đúng; H3 "P1 hơn"; H4 "không đáng kể". Với A1–A3 (tiếng Anh, phần lớn image-span), dự đoán H3 kém chắc hơn ở v1 (mục 0.4).
- A5–A6: H1 và H5 đúng; H2, H3, H4 không dự đoán.

**Hai kết luận gộp (quy tắc đếm, khai trước).** Ô thiếu (mô hình không chạy được sau dự phòng) hoặc không qua cổng đọc được thì ghi "không đánh giá được". Ô đó không tính là thất bại.

- **K1, lặp lại trên bộ dữ liệu thứ hai** (A1, A2, A3):
  - "Lặp lại" nếu A1 = "P1 hơn", ít nhất 2 trong 3 ô = "P1 hơn", và không ô nào = "OUT hơn".
  - "Không lặp lại" nếu A1 = "OUT hơn", hoặc không quá 1 ô = "P1 hơn" trong số ô đánh giá được.
  - Còn lại "lặp lại một phần".
  - Nếu A1 không đánh giá được: K1 = "không đánh giá được".
- **K2, lặp lại ở mô hình khác Qwen** (A3, A4, A5, A6):
  - "Lặp lại" nếu A3 = "P1 hơn", ít nhất một trong A5, A6 = "P1 hơn", và không ô nào = "OUT hơn".
  - "Không lặp lại" nếu A3 = "OUT hơn", hoặc không ô nào trong A3–A6 = "P1 hơn".
  - Còn lại "lặp lại một phần".
  - Nếu A3 không đánh giá được: K2 = "không đánh giá được".
- **Bài chỉ được viết "kết quả tổng quát qua bộ dữ liệu và mô hình"** khi cả K1 và K2 = "lặp lại".
- Không hiệu chỉnh đa so sánh: các ô là lặp lại độc lập về dữ liệu nhưng không độc lập về mô hình (A3/A4 chung mô hình, A5/A6 cũng vậy). Báo cáo ghi điều này.

**Kết quả âm vẫn báo cáo đầy đủ.**

## 8. Phân tích phụ và phân tích nhạy (khai trước)

Áp cho mọi ô A1–A6, trừ khi ghi khác:
1. Chỉ câu image-span: lặp H1–H5.
2. Tầng Q0 đúng: như v1 (n ≥ 30 mới tính AUROC).
3. E1 xóa trọn hộp: lặp H1–H3.
4. Cùng loại chữ: lặp H1–H3. "Số" tính trên chữ đã bỏ dấu phẩy ngăn nghìn.
5. Bỏ câu vẫn EM-đúng ở E1: lặp H1–H3.
6. P2, P3 so với P1: như v1.
7. Theo lớp: năm lớp.
8. Hành vi: EM, ANLS, từ chối theo điều kiện.
9. **Kiểm người trên EVAL (en):**
   - 40 câu rút ngẫu nhiên (hạt giống 20261212), cộng mọi câu Qwen2.5 vẫn EM-đúng ở E1.
   - Cùng trang kiểm, cột A, B1, B2, C. Làm sau lượt VLM chính, trước khi chạy phân tích AUROC.
   - Phân tích nhạy: bỏ các câu A rồi lặp H1–H3 ở ô A1.
10. **PX:** AUROC(E1|E2) của PX trên EVAL (en), cho Qwen2.5, Qwen3, InternVL3, Idefics3. Hiệu so với P1 (en) và CI. Không phán quyết. Ghi yếu tố bf16/fp16 (mục 4.5).
11. **SC:** AUROC(E1|E2) và AUROC(E2|C0) của SC ở ô A1. Hiệu so với P1 và OUT. Không phán quyết.
12. **P1-R:** trung bình và độ lệch chuẩn qua 20 lần lấy mẫu lại FIT, mọi ô.
13. **GEE gộp (cần duyệt cài `statsmodels`):**
    - Đơn vị là câu trong từng ô. Biến phụ thuộc là P1 xếp E1 trên E2 (1 nếu điểm E1 > điểm E2, 0,5 nếu hòa, tính bằng hồi quy nhị phân trên hai bản ghi khi hòa).
    - Biến giải thích: bộ dữ liệu, mô hình. Cụm: ảnh. Tương quan có thể trao đổi (exchangeable), liên kết logit (`statsmodels` GEE).
    - Gồm cả hai ô v1, đánh dấu riêng. Chỉ mô tả.
    - Không duyệt cài thì ghi "không làm".
14. **Thăm dò:** như v1 mục 8.10, cộng theo bộ dữ liệu.

## 9. CH3: chọn ngân sách thích ứng (xác nhận ở ô A1; các ô khác chỉ mô tả)

### 9.1 Chính sách
Mọi chính sách hai bậc dùng cùng một khuôn:
- chạy ở ngân sách thấp;
- nếu điểm bậc 1 thuộc nhóm cao nhất theo tỷ lệ r₁: chạy lại ở ngân sách giữa;
- trong số câu đã lên giữa, nếu điểm bậc 2 thuộc nhóm cao nhất theo tỷ lệ r₂: chạy lại ở ngân sách cao.
- Câu trả lời cuối là câu trả lời của lượt cuối cùng đã chạy.

| Chính sách | Điểm bậc 1 | Điểm bậc 2 |
|---|---|---|
| **PC2 (chính)** | probe thấp: hồi quy logistic C = 0,01, lớp 0,75, trạng thái ẩn ở D1, nhãn "D1 không EM-đúng" | probe giữa: như vậy ở D2, nhãn "D2 không EM-đúng" |
| OUT_D2 | tín hiệu đầu ra tốt nhất ở D1 với nhãn D1-sai, chọn trên FIT như v1 mục 9 | tín hiệu đầu ra tốt nhất ở D2 với nhãn D2-sai, chọn cùng cách |
| QONLY2 | TF-IDF ký tự 2–4 gram trên câu hỏi, hồi quy logistic C = 1,0, nhãn D1-sai | **cùng điểm đó** (câu hỏi không đổi giữa hai bậc) |
| RAND | ngẫu nhiên | ngẫu nhiên |
| PC1 (phụ) | probe thấp, một bậc thấp → cao, như v1 | — |
| Cố định | thấp, giữa, cao | — |

- **RAND** tính bằng kỳ vọng đúng cho từng câu, không rút ngẫu nhiên: EM = (1 − r₁)·EM_D1 + r₁(1 − r₂)·EM_D2 + r₁r₂·EM_C0, và chi phí tính tương tự.
- **Chi phí một câu** = tổng `n_vis` của mọi lượt đã chạy cho câu đó. Mục 9 báo thêm tổng token prompt (ảnh + chữ) theo chính sách.

### 9.2 Chọn điểm vận hành trên FIT (không đụng EVAL)
1. **Điểm ngoài nếp:** `GroupKFold(5)` theo ảnh trên FIT, sắp theo qid. **Hai probe dùng chung cách chia nếp.**
2. **Lưới:** r₁ ∈ {0,05; 0,10; …; 0,95}; r₂ ∈ {0; 0,05; …; 0,95}.
   - r₂ là tỷ lệ **có điều kiện** trên các câu đã lên giữa.
   - Điểm bậc 2 xếp hạng chỉ trong các câu đã lên giữa.
3. Với mỗi (r₁, r₂), mô phỏng chính sách trên FIT bằng điểm ngoài nếp và kết quả thật của các điều kiện. Được EM_FIT và chi phí_FIT.
4. **Chọn:** trong các cặp có chi phí_FIT **không vượt** chi phí_FIT của ngân sách cố định giữa, lấy cặp có EM_FIT cao nhất. Hòa thì lấy chi phí thấp hơn, rồi r₁ thấp hơn.
5. Mỗi chính sách đối chứng (OUT_D2, QONLY2) chọn (r₁, r₂) riêng theo đúng quy tắc trên. RAND dùng (r₁, r₂) của PC2.
6. **Biên Pareto** (EM_FIT theo chi phí_FIT) xác định trên FIT; chỉ các điểm trên biên đó được đánh giá trên EVAL, để vẽ đường cong.

### 9.3 Áp sang EVAL
- **Mang tỷ lệ, không mang ngưỡng.** Ngưỡng trên EVAL là phân vị của **phân bố điểm trên EVAL**, sao cho đúng tỷ lệ r₁ (và r₂ có điều kiện) đã chọn.
  - Cách này chỉ dùng điểm, không dùng nhãn, của EVAL. Nó tránh việc tỷ lệ vượt đích như ở v1.
- Probe và bộ chuẩn hóa dùng trên EVAL khớp trên **toàn FIT**.
- **Không chọn lại** điểm vận hành hay ngưỡng bên trong bootstrap. Mỗi lần rút chỉ tính lại EM và chi phí trên các câu đã rút.

### 9.4 Giả thuyết (ô A1, EVAL en, mọi câu dùng được, ảnh gốc)
**Đường cố định:** đoạn thẳng nối ba điểm (chi phí, EM) của ngân sách cố định thấp, giữa, cao trên EVAL. EM_cố định(c) là giá trị nội suy tuyến tính tại chi phí c.

| Mã | Phát biểu | Đúng khi | Dự đoán |
|---|---|---|---|
| H6 | PC2 trên đường cố định | Δ6 = EM(PC2) − EM_cố định(chi phí PC2 trên EVAL): cận dưới CI > 0 | **Không dự đoán** (v1 cho thấy PC một bậc không thắng cố định 512) |
| H7 | PC2 hơn OUT_D2 | Δ7 = [EM(PC2) − EM_cố định(c_PC2)] − [EM(OUT_D2) − EM_cố định(c_OUT)]: cận dưới CI > 0 | Đúng (yếu) |
| H8 | PC2 hơn RAND ở cùng (r₁, r₂) | Δ8 = EM(PC2) − EM(RAND): cận dưới CI > 0 | Đúng |

- So sánh trong H7 dùng **phần vượt đường cố định**, vì hai chính sách có thể có chi phí khác nhau.
- Phán quyết "sai" khi cận trên CI < 0; còn lại "chưa kết luận".
- CI theo bootstrap ảnh như mục 7. Trong mỗi lần rút, đường cố định tính lại trên các câu đã rút.
- Ô khác A1: chỉ mô tả. InternVL3 có mức giữa khoảng 768 token, nên đường cố định của nó khác hình.

## 10. Thăm dò tiếng Anh (sau bước khóa 1, trước bước khóa 2, chỉ ảnh PILOT)
- **T1, dữ liệu và xóa:**
  - nạp `questionId`, `image_url`, lập danh sách chia và băm (mục 2.1);
  - với dòng PILOT: kiểm `answer_type` có điền đủ, `answers` không rỗng, ảnh đọc được;
  - OCR và xóa bằng luật tiếng Anh (mục 2.3);
  - đo thời gian OCR mỗi ảnh và tỷ lệ câu dùng được.
- **T2:** Qwen2.5-VL-7B fp16 ở C0, E1, E2, Q0 trên câu dùng được của PILOT. Chỉ để phát hiện lỗi mã, kiểm `ABST_PHRASES_EN` và đo tốc độ.
- **T3:** chạy thử InternVL3-8B-hf và Idefics3-8B trên 16 câu PILOT.
  - Kiểm cách đặt ngân sách, phân bố `n_vis`, cách đếm `n_vis`, trạng thái ẩn, token đầu của cụm từ chối, fp16, tốc độ.
  - Chốt ba mức ngân sách của InternVL3 và Idefics3.
- **Kiểm người 40 câu** của PILOT, cùng trang, cột A, B1, B2, C.
- **Cổng** (như thăm dò 3):
  - G1: A ≤ 6/40;
  - G2: C ≤ 2/40;
  - G3: ước EVAL (en) ≥ 250 câu, theo tỷ lệ dùng được của PILOT.
- **Không đạt G1 hoặc G2:** sửa luật xóa tiếng Anh, thăm dò lại một lần trên 60 ảnh đầu của phần FIT. PILOT cũ gộp vào FIT, nên FIT vẫn 200 ảnh.
  - Lần hai không đạt thì bỏ InfographicVQA. K1 ghi "không đánh giá được"; v2 chỉ còn K2 trên các ô tiếng Việt.
- **G3 không đạt:** theo mục 2.4.
- **Không tính AUROC** trên thăm dò.

**Kết quả thăm dò (điền ở bước khóa 2, 2026-12-09):**

- **T lần 3** (2026-12-08, `docs/` LOG cùng ngày; `data/kaggle_out_v2/T_run3_20261208/`):
  - chia: 500 tên tệp, PILOT 60 / FIT 200 / EVAL 240; mã băm danh sách `06745bf851d3aa52e46c8863103df2b78774b7b7bb5c36182f6d4a739647c51a`;
  - PILOT: 367 dòng, 274 câu đủ điều kiện, 119 câu dùng được trên 32 ảnh (43%); OCR trung vị 31,2 giây/ảnh;
  - T2 Qwen2.5-VL-7B fp16: kiểm fp16 đạt; EM C0 0,807, E1 0,160, E2 0,807, Q0 0,059;
  - T3 InternVL3-8B-hf: kiểm fp16 đạt; `n_vis` 256 / 768 / 1.280 với tối đa 1 / 2 / 4 ô;
  - T3 Idefics3-8B: kiểm fp16 trượt (trùng văn bản 0,44): thay theo deviation V2-D1.
- **T3g** (2026-12-09, `docs/t3g_ket_qua_20261209.md`): Gemma 3 4B trượt kiểm fp16 (NaN 100%); Pixtral-12B đạt (Spearman 0,965; trùng văn bản 0,81). Pixtral thay Idefics3 ở ô A5/A6.
- **Kiểm người 40 câu PILOT** (`docs/kiem_nguoi_ket_qua_T_en_20261209.md`): A 0/40, B1 4/40, B2 0/40, C 0/40.
- **Cổng:** G1 đạt, G2 đạt, G3 đạt (ước 608 câu EVAL). Không sửa luật xóa tiếng Anh.
- **Ngân sách chốt** (mục 4.2):

| Họ | Thấp | Giữa | Cao | `n_vis` trung vị trên PILOT |
|---|---|---|---|---|
| Qwen2.5, Qwen3 | `max_pixels` 256 · 28² | 512 · 28² | 1.024 · 28² | 256 / 512 / 1.024 (tối đa) |
| InternVL3-8B-hf | tối đa 1 ô | tối đa 2 ô | tối đa 4 ô | 256 / 768 / 1.280 |
| Pixtral-12B (thay Idefics3) | `longest_edge` 384 | 512 | 640 | 372 / 656 / 1.020 |

## 11. Hỏng hóc
- Như mục 10 của v1, cộng thêm:
  - một ô thiếu thì "không đánh giá được" (mục 7), không thay bằng ô khác;
  - hết hạn mức tuần giữa một lượt thì chạy lại lượt đó từ đầu tuần sau; không ghép kết quả của hai lượt khác cấu hình.

## 12. Kế hoạch chạy và chi phí ước

Số đo v1 (Kaggle 2 × T4): Qwen2.5 fp16 2,1 giây/câu ở 1.024 token, 0,85 ở 256; Qwen3 fp16 2,4 và 0,9; OCR bản 3 trung vị 21,7 giây/ảnh.

| Lượt | Việc | Ước giờ GPU |
|---|---|---|
| T | Thăm dò (mục 10) | khoảng 2 |
| — | **BƯỚC KHÓA 2** | |
| E-M1 | OCR, xóa cho FIT (en), 200 ảnh | khoảng 1,5 |
| E-M2 | OCR, xóa cho EVAL (en), 240 ảnh | khoảng 1,5 |
| E-M3 | Qwen2.5, en: FIT 5 điều kiện, EVAL 6 điều kiện, cộng SC (5 mẫu, chung prefill) | khoảng 4,5 |
| Kiểm người | Mục 8.9 | — |
| E-M4 | Qwen3, en | khoảng 4 |
| E-M5 | InternVL3, en + vi (mức cao đến 1.280 token) | khoảng 6 |
| E-M6 | Idefics3, en + vi | khoảng 6 |
| E-M7 | Qwen2.5 và Qwen3, vi, chỉ D2 trên FIT (để mô tả PC2 cho vi) | khoảng 1,5 |
| Phân tích | `analyze_v2.py`, CPU cục bộ | — |

- Cộng khoảng 27 giờ; thêm 30% dự phòng (v1 phải chạy lại M3b, M4b), tức **khoảng 35 giờ**, hơn một tuần hạn mức Kaggle (30 giờ/tuần).
- **Thứ tự:** E-M3 (ô A1) chạy trước. Kết quả A1 đủ để viết lõi bài dù các ô sau trễ.
- Đây là ước lượng; ảnh InfographicVQA có thể dài hơn ảnh tiếng Việt. Thăm dò đo lại.
- Chi phí tiền dự kiến 0 đồng.

## 13. Mã và tệp khóa (điền ở bước khóa 2, 2026-12-09)

- `src/evabst/erase.py`, `pipeline.py`, `vlmsig.py`: giữ nguyên băm v1 (đã kiểm lại 2026-12-09).
- Mới: `src/evabst/erase_lang.py`, `src/evabst/vlmsig2.py`; kiểm thử `lang="vi"` trùng từng byte với v1 (tests/test_erase_lang.py).
- Notebook thăm dò: `scripts/build_notebook_v2.py` (T, T3g; đã chạy).
- Notebook lượt chính: `scripts/build_notebook_v2_main.py` sinh E-M1, E-M2, E-M3, E-M4, E-M5a, E-M5b, E-M6a, E-M6b, E-M7 (mục 18.7).
- Phân tích: `scripts/analyze_v2.py` (dùng lại hàm của `scripts/analyze_main.py` v1, không sửa tệp đó).
- Chạy thử: `scripts/dryrun_v2_main.py` chạy cả chuỗi v1 M1–M4 (vi giả) → E-M1 … E-M7 → `analyze_v2` trên dữ liệu giả có hiệu ứng cài sẵn, gồm một chính sách cài sẵn hơn đường cố định. Kết quả (2026-12-09, `python -I -X utf8 scripts/dryrun_v2_main.py --boot 100`, 319 giây, Python 3.14.10): **ĐẠT**.
  - A1–A4 "P1 hơn" (AUROC P1 E1/E2 0,958–0,967); A5 "OUT hơn" (hiệu ứng cài cho tín hiệu đầu ra); A6 "không đánh giá được" (cài mô hình không đọc được, EM C0 = 0);
  - K1 "lặp lại", K2 "lặp lại một phần";
  - CH3 ô A1: PC2 cài sẵn hơn đường cố định: H6 0,082 [0,062; 0,102], H7 0,132 [0,114; 0,153], H8 0,141 [0,109; 0,185], cả ba "đúng"; QONLY2 (câu hỏi không mang thông tin độ khó) không vượt đường cố định;
  - SC, PX, P1-R, ảnh kiểm người EVAL, token prompt đều ra; GEE "không làm" (chưa cài `statsmodels`);
  - đường lỗi: 10 câu A1 lỗi giả được ghi NaN và loại, 18 câu SC lỗi giả bị bỏ qua; lượt không dừng.
  - 78 kiểm thử đạt (`python -I -m pytest -q tests`).
- Rà mã độc lập lần 2 (2026-12-09, tác tử con, chỉ đọc; báo cáo ở thư mục ghi chú phiên `review_round2_v2main.md`): không có điểm chặn khóa; 5 điểm nên sửa, 8 điểm nhỏ. Đã sửa:
  - lấy mẫu SC đặt `top_k` = 0 (trước là None, có thể rơi về top_k của cấu hình sinh của Qwen và làm 5 mẫu giống nhau); notebook ghi độ đa dạng mẫu 20 câu đầu (điểm 13 mục 18);
  - SC lỗi từng câu không dừng SC; câu VLM lỗi ghi NaN, không mất cả lượt (điểm 13, 14);
  - notebook VLM chỉ đòi mã xóa trùng (điểm 15);
  - K1 khi chỉ một ô đánh giá được; H6–H8 khi A1 trượt cổng; RAND theo tỷ lệ thực; `cell_status` khi thiếu quần thể (điểm 12, 16, 17);
  - lỗi do chạy thử tìm ra sau khi sửa: hàng NaN làm hồi quy logistic dừng; nay thay bằng 0 ở hàng không hợp lệ (không hàng nào trong số đó được dùng).
  Còn lại, ghi nhận không sửa: kiểm tra "chỉ chạy sau khóa 2" không nằm trong mã (quy trình); một ảnh hỏng chặn mọi notebook VLM (cố ý, như v1); `clip_to_f16` giữ như v1; chạy thử không có câu multi-span tiếng Anh dùng được (`SPLIT_EN` có kiểm thử đơn vị riêng); bộ xử lý, fp16, parquet thật chỉ kiểm được trên Kaggle.
- Bảng SHA-256 (byte trên đĩa, dòng kết thúc CRLF như bản khóa v1; mã nhúng trong notebook là bản LF, `code_sha256` trong đầu ra Kaggle tính trên bản LF). Sinh lại notebook từ `build_notebook_v2_main.py` cho kết quả trùng từng byte (kiểm 2026-12-09, hai lần chạy).

| Tệp | SHA-256 |
|---|---|
| `src/evabst/erase.py` | `44c9d394e17c4071501556d7f34a599f8b91bba141f9c0375f7bdfb2555ce87c` |
| `src/evabst/pipeline.py` | `df49ec0c5707f072b9e28b3f67d6212a44ee82ee94e4caaf24b371de31c023f6` |
| `src/evabst/vlmsig.py` | `26af96d0ddc2dc7df900314afdd0d6f47a009addb6bb0ccd4970e6a0dbfef3f5` |
| `src/evabst/erase_lang.py` | `3ff6b346bba101f1f88a7e925e4296eacfb9c558742ed6df04b491b878cb8ef3` |
| `src/evabst/vlmsig2.py` | `0d237afc77055e39322e86bfc15b2785df2a4ebd99b30bd9e2baf0aa430f2b1b` |
| `scripts/build_notebook_v2_main.py` | `6f5ce31dcd0f2fec09a6277a11c9481221d3cb931b862e2a357155b8f386395d` |
| `scripts/build_notebook_v2.py` | `8e95c19edfa9e0932f347852623e08047e9c8a6191108e619804912bc91cd8a1` |
| `scripts/build_notebook_main.py` | `aa260ec814d125468471a70577cc4bb8703a05cb2b80cf3bd5da813cbb339e0b` |
| `scripts/build_notebook_pilot.py` | `b123d6dd36c25a72c37b8e984ab86e60dfdae98db95556f87a0f3fc88cab85e7` |
| `scripts/build_notebook_pilot2.py` | `07bf14f13d0470219329fa5746f5a6b0f5c8eb5316d7c446e5362775d9a12b3a` |
| `scripts/analyze_v2.py` | `90c0fff8f2f290ae4c8c30d38bd52b65f7860948c5a0c03129bb2afd911bd8f0` |
| `scripts/analyze_main.py` | `dffa574ad55d707455b364db5415560769e60a181e43b24660918c1ee20007fb` |
| `scripts/dryrun_v2_main.py` | `f91125d54b5e164239b62ab90876eb97ce0b18ae71ca1602c8ebdf6edf113732` |
| `scripts/build_audit_view.py` | `5b2740cb0b3e87e83816db9ab557c313d093f4e8aa8f7a19419259f1df2d6cbe` |
| `scripts/audit_view_template.html` | `54cf7899b8b42e82b5fb760c3d412cf72c9092f81a2b50a8238b9d27af8d433e` |
| `tests/test_analyze_v2.py` | `c75eadc385cb4b2c378dcd57a27efdb76ac4323112137be92ff9c115e1ef104f` |
| `notebooks/EM1_en_fit_erase.ipynb` | `020a99a68cb748ae2e5ea759d7415be77342d7939cb107ac3fc61498108357f2` |
| `notebooks/EM2_en_eval_erase.ipynb` | `4ac704c426e38b0380616277d42231303c180f4878e06d63afe4fbfc919d7453` |
| `notebooks/EM3_qwen25_en.ipynb` | `5ca010737369efb32451d651b3e8c8414b06824d5e3f59f76c8ddc39256a14d8` |
| `notebooks/EM4_qwen3_en.ipynb` | `d046514ebe9bc0a3fe0796942a3ff95ec8beb8ab8a5405d935a25d8c82a4cd28` |
| `notebooks/EM5a_internvl3_en.ipynb` | `d29181e88b43595b480e8cf0a1cdeec66f75f344bfb1594986d587bc3fd705e4` |
| `notebooks/EM5b_internvl3_vi.ipynb` | `1fbbd0e63a16176aa5b84643443a87d5167b0b75cb9ab956c3ec8d078083781b` |
| `notebooks/EM6a_pixtral_en.ipynb` | `8a63957eaca06aa660672e3ee802dcf1852bd316b3710124b3b2badf0e9134f1` |
| `notebooks/EM6b_pixtral_vi.ipynb` | `4eba2ba562c44ba378531fb5970cd6ebc12c4dd52a71e801a6474b24fcf32c29` |
| `notebooks/EM7_qwen_vi_d2.ipynb` | `633fa5dc5bde7bb799e13446c4a28db9ebef639bb764dea94f411caff33a85ec` |

Băm của tệp `_onecell.py` (dán vào Kaggle), từ `notebooks/v2_main_onecell_sha256.json`:

| Notebook | SHA-256 |
|---|---|
| EM1_en_fit_erase | `7daf0b0ba9158ef25e7d3ab82bff807492f421d8f31b5762abf2c9f37fd1bd6f` |
| EM2_en_eval_erase | `c74a7fc995d3f63a6e47d4eba585c766d70df38f777413cf62b96d1e6b4dbd0a` |
| EM3_qwen25_en | `390275c79e31fc5e3bcd1f5511e657e62512ebb1b848eb4f62260863b8b8afc8` |
| EM4_qwen3_en | `d2d6f6acb44c3ad6e8e2595ddaee7025e2385af2a5c258619d0d7f9a717a7127` |
| EM5a_internvl3_en | `4264c491d2284e30c0344c27ff6f8a0528ced1a1a8cef4eeb6e7f0aa8b0d1699` |
| EM5b_internvl3_vi | `4bf7a27542178cda176716cc6175847f7a96d2106dcc7d2c54fbb927eb555897` |
| EM6a_pixtral_en | `8450bea301a56414ca9f9e22f70ee353206c9c0e611d9eb4964e1a6e3d31bde3` |
| EM6b_pixtral_vi | `90abea4590ee8d49e43c9565c8c124dda5ea0da581e952a6a380fcebe0040d9b` |
| EM7_qwen_vi_d2 | `1e2568e4f92078daf4c0d5710c290cfbdd846d6be3f70523071d6fd899e51c6b` |

## 14. Deviation
Deviation của v2 ghi ở `docs/deviations_v2.md`. Đến bước khóa 2 có V2-D1 (thay Idefics3 bằng Pixtral-12B, ba mã 384/512/640).

## 15. Hạn chế đã biết trước
- Vùng đối chứng luôn xa vùng liên quan tới câu hỏi (như v1 mục 15).
- Một người kiểm, không mù hoàn toàn.
- Ngân sách giữa các họ không trùng nhau. So sánh giữa họ chỉ ở mức "kết luận có giữ không", không so AUROC tuyệt đối.
- fp16 trên mọi lượt v2; trộn bf16/fp16 ở PX và E-M7.
- Ô tiếng Việt với mô hình mới dùng ảnh đã thấy ở v1.
- InternVL3 dùng phần ngôn ngữ dòng Qwen2.5. Chỉ ô Idefics3 kiểm "phần ngôn ngữ khác".
- **FIT (en) và EVAL (en) đều lấy từ split validation của InfographicVQA**, chia theo ảnh. Không dùng split train chính thức. Bài báo phải ghi rõ; số của bài không so được trực tiếp với bảng xếp hạng InfographicVQA.
- FIT (en) nhỏ hơn FIT v1.
- Xóa chỉ theo đáp án chuẩn đầu tiên.

## 16. Quyết định của chủ dự án ở bước khóa 1

**2026-12-08, nguyên văn "Duyệt, khóa bước 1"**, trả lời câu hỏi "Duyệt mục 16 (bỏ Vintern, fp16, quy tắc kết luận, statsmodels) để khóa bước 1?". Được duyệt: bỏ Vintern (mục 2); fp16 với điều kiện dừng ở 4.5 (mục 3); cổng đọc được, K1, K2, H6–H8 (mục 4); cài `statsmodels` cho 8.13, nêu tên, nguồn, dung lượng trước khi cài (mục 5); khoảng 35 giờ GPU (mục 6). Còn mở: điều khoản RRC (mục 1), phải xong trước thăm dò T1.

Danh sách đã trình:
1. **Dữ liệu:** ĐÃ CHỌN phương án A (2026-12-08). CÒN: chủ dự án mở rrc.cvc.uab.es/?ch=17 và đọc điều khoản sử dụng.
2. **Mô hình:**
   - InternVL3-8B-hf và Idefics3-8B: không cần chạy mã từ kho mô hình.
   - Vintern-1B: giấy phép phi thương mại, cần `trust_remote_code`. Đề xuất **bỏ**.
3. **fp16 cho mọi lượt v2**, với các điều kiện dừng mới ở 4.5.
4. **Quy tắc kết luận:** cổng đọc được (EM C0 ≥ 0,15), K1, K2, H6–H8.
5. **Cài `statsmodels`** (PyPI) cho mục 8.13, hoặc bỏ mục đó.
6. **Hạn mức:** khoảng 35 giờ GPU, tức hơn một tuần Kaggle; bài 4 chạy sau.

## 17. Đối chiếu với lần rà độc lập (2026-12-08)

| # | Mức | Vấn đề người rà nêu | Sửa ở bản 2 |
|---|---|---|---|
| 1 | Chặn | Luật xóa gắn tiếng Việt: từ dừng, từ chung đầu cụm, tách " và "; dấu phẩy ngăn nghìn | 2.3: tham số hóa theo ngôn ngữ, danh sách tiếng Anh khai trước, cùng biểu thức cho xóa và EM |
| 2 | Chặn | `vlmsig` gắn tiếng Việt và Qwen: cụm từ chối, `is_refusal`, `PROMPT_Q0` cứng, `n_vis` từ `image_grid_thw` | 4.2, 4.3: `vlmsig2.py`, cụm tiếng Anh liệt kê, đếm `n_vis` bằng `image_token_id` |
| 3 | Chặn | Khóa chia vòng quanh; thứ tự đọc đáp án mâu thuẫn với phương án A | 2.1: khóa bằng basename `image_url`, băm danh sách; chỉ đọc đáp án PILOT trước khóa 2 |
| 4 | Chặn | Khớp chi phí ở H6 gần như chắc thất bại do tỷ lệ vượt đích | 9.3, 9.4: mang tỷ lệ sang EVAL; H6 so với đường nội suy tại chi phí thực |
| 5 | Nên sửa | Quy tắc ngưỡng mơ hồ | 9.2: viết lại từng bước |
| 6 | Nên sửa | RAND, OUT_D2, QONLY, H7 thiếu định nghĩa | 9.1, 9.4: kỳ vọng đúng cho RAND; QONLY2 cùng điểm hai bậc; H7 so phần vượt đường cố định |
| 7 | Nên sửa | Quy tắc đếm quá lỏng; ô thiếu bị tính là thất bại | 7: hai kết luận K1, K2; A1 và A3 bắt buộc; ô thiếu là "không đánh giá được" |
| 8 | Nên sửa | Không có cổng đọc được cho Idefics3 | 7: EM C0 ≥ 0,15 |
| 9 | Nên sửa | Ước cỡ FIT quá lạc quan | 2.1: ước lại; gộp PILOT vào FIT; G3 hạ còn 250, có quy tắc khi không đạt |
| 10 | Nên sửa | Quy tắc fp16 không có ngưỡng chất lượng | 4.5: thêm ba điều kiện dừng, nêu 16 câu |
| 11 | Nên sửa | Mục 0 thiếu | 0: thêm đường theo lớp, tỷ lệ vượt đích, s1, nhãn kiểm người |
| 12 | Nên sửa | Ước tính toán thiếu dự phòng; SC tốn | 6, 12: chung prefill; +30%; chạy A1 trước |
| 13–19 | Nhỏ | Nhãn kép; Q0 ở FIT; statsmodels chỉ có GLMM Bayes; P1-R 5 lần; chi phí chỉ token ảnh; InternVL mức giữa 768; chỉ xóa đáp án đầu | 2.1, 3, 8.13 (đổi sang GEE), 6 (20 lần), 9.1 (báo token prompt), 4.2, 2.1 |

## 18. Làm rõ ở bước khóa 2 (2026-12-09)

Các điểm dưới đây không đổi thiết kế đã khóa ở bước 1. Chúng ghi cách mã hiện thực những chỗ protocol chưa nói rõ, quyết trước khi đọc đáp án FIT/EVAL (en).

1. **Hạt giống vùng đối chứng (en):** 20261208 cho PILOT, FIT, EVAL (bằng hạt giống chia), như thăm dò T. Vi giữ vùng đối chứng của v1.
2. **Hạt giống mẫu kiểm người PILOT:** 20261213 (đã chạy).
3. **Nhãn `answer_type`:** bản `lmms-lab` ghi Image-span là `single span` (claims V15). Mã chuẩn hóa nhãn (chữ thường, khoảng trắng và gạch dưới thành gạch nối) rồi ánh xạ `single-span` → image-span.
4. **Ngân sách Qwen:** mã v1 chỉ đặt `max_pixels` (không đặt `min_pixels`), nên ảnh nhỏ hơn mức ngân sách có ít token hơn. Mục 4.2 ghi "min_pixels = max_pixels"; v2 theo đúng mã v1. Chi phí ở mục 9 dùng `n_vis` thật, nên không ảnh hưởng tính toán.
5. **Chia theo tên tệp:** một tên tệp có nhiều `image_url` thì mọi ảnh cùng tên vào cùng một phần; mỗi `image_url` vẫn là một ảnh riêng, mã `img_id` = tên tệp + 8 ký tự băm của URL.
6. **EM multi-span tiếng Anh:** tách bằng `SPLIT_EN` của mục 2.3 (không tách " and ", không tách dấu phẩy ngăn nghìn), cùng biểu thức với bước xóa.
7. **Tách lượt:** E-M5 và E-M6 tách thành a (en) và b (vi) để mỗi lượt vừa một phiên Kaggle 12 giờ. Cấu hình giống hệt; kiểm fp16 làm riêng cho từng bộ dữ liệu (mục 4.5). E-M7 cũng kiểm fp16 trên FIT (vi) trước khi chạy D2. Thứ tự trong lượt: EVAL trước FIT (như v1), rồi ảnh kiểm người, SC, đếm token prompt.
8. **Thứ tự câu:** mọi danh sách câu sắp theo qid (so chuỗi). 16 câu kiểm fp16 và chỉ số câu của SC lấy theo thứ tự này.
9. **Câu hợp lệ:** như v1, có đủ hàng và tín hiệu, trạng thái ẩn hữu hạn ở mọi điều kiện của tập. Quần thể CH3: câu EVAL hợp lệ ở D1, D2, C0.
10. **Cổng EVAL (en), mục 2.4:** đủ 250 câu mà dưới 100 ảnh xếp vào "giảm lực". Notebook VLM chỉ chạy khi cổng "đạt", hoặc "giảm lực" sau khi đã ghi deviation (cờ `ALLOW_REDUCED_POWER`).
11. **Cổng đọc được (mục 7):** EM C0 trên câu EVAL hợp lệ. Ô có kiểm fp16 không đạt, lượt lỗi hoặc chưa đủ điều kiện: "không đánh giá được".
12. **CH3, chi tiết tính:**
    - "nhóm cao nhất theo tỷ lệ r" = k = ⌊r·n + 0,5⌋ câu điểm cao nhất; hòa điểm thì câu đứng trước theo qid lên trước; điểm NaN (nếp thiếu một lớp nhãn) xếp cuối;
    - hòa khi chọn (r₁, r₂): EM cao hơn, rồi chi phí thấp hơn, rồi r₁ thấp hơn, rồi r₂ thấp hơn;
    - đường cố định ngoài khoảng chi phí của ba mức: lấy EM của đầu mút gần nhất;
    - OUT_D2 chọn trong năm tín hiệu thô và cờ từ chối, đổi dấu theo AUROC trên FIT, như v1 mục 9 (không gồm `stack`);
    - PC1 chọn tỷ lệ chạy lại theo cùng quy tắc chi phí ≤ cố định giữa;
    - RAND: kỳ vọng đúng với cùng số câu lên giữa và lên cao như PC2 trên EVAL (tỷ lệ thực k/n, không phải r₁, r₁·r₂ danh nghĩa);
    - câu hợp lệ trên FIT dùng cho CH3: hợp lệ ở cả năm điều kiện FIT (như các bộ phát hiện); trên EVAL: hợp lệ ở D1, D2, C0;
    - token prompt (mục 9.1) đo riêng bằng bộ xử lý trên EVAL (D1, D2, C0), chỉ để báo.
13. **SC (mục 6):** một lần gọi `generate` với `num_return_sequences` = 5, `top_k` = 0 (tắt top-k, không lấy cấu hình sinh mặc định của mô hình). Transformers nhân bản đầu vào nên prefill chạy 5 lần, không dùng chung: mục 6 và 12 ghi "chung prefill" là sai về chi phí, không đổi kết quả. Một câu SC lỗi thì câu đó thiếu SC; quá 25 câu lỗi thì bỏ phần SC còn lại. Notebook ghi tỷ lệ câu có ít nhất hai mẫu khác nhau trong 20 câu đầu.
14. **Câu lỗi khi chạy VLM:** lô lỗi thì chạy từng câu; một câu đơn vẫn lỗi (hết bộ nhớ hay lỗi bộ xử lý) thì ghi vào `failed_items` và lưu hàng NaN, câu đó không hợp lệ (điểm 9). Quá 25 câu lỗi trong một mô hình × bộ dữ liệu thì dừng lượt đó.
15. **Kiểm mã đầu vào:** notebook VLM chỉ đòi `erase.py`, `pipeline.py`, `erase_lang.py` của E-M1/E-M2 trùng mã nhúng; băm các tệp mã khác của đầu vào chỉ ghi lại.
16. **K1 khi thiếu ô:** A1 đánh giá được nhưng A2 và A3 đều không thì K1 = "không đánh giá được (dưới 2 ô đánh giá được)", vì ô thiếu không tính là thất bại (mục 7). Đọc nguyên văn mục 7 thì trường hợp này rơi vào "không lặp lại"; chủ dự án duyệt cách đọc trên cùng bản khóa 2.
17. **H6–H8 khi A1 không qua cổng đọc được:** vẫn tính số, phán quyết ghi "không đánh giá được".
18. **Kiểm người EVAL (mục 8.9):** trang dựng bằng `scripts/build_audit_view.py` (khóa lưu `evabst_audit_v2_EM3_eval_en`, CSV `audit_sheet_v2_EM3_eval_en.csv`); "y" hoặc "?" tính là có, như v1.
19. **PX:** FIT (vi) của InternVL3 và Pixtral lấy từ E-M5b, E-M6b; của Qwen2.5 và Qwen3 lấy từ lượt v1 (M3b bf16, M4b fp16). P1 tham chiếu của v1 được huấn luyện lại trên câu FIT (vi) hợp lệ ở C0, E1 (v1 còn đòi D1), nên có thể lệch nhẹ so với P1 đã báo ở v1.
20. **P1-R:** lần i rút ảnh FIT bằng `numpy.random.default_rng(20261211 + i).integers`, có hoàn lại.
21. **GEE (mục 8.13):** câu hòa thành hai bản ghi 1 và 0, không trọng số; cụm = bộ dữ liệu + ảnh (ảnh tiếng Việt dùng chung giữa các ô vi). Lúc khóa chưa cài `statsmodels` và chủ dự án chưa duyệt cài. Nếu đến lúc chạy `analyze_v2.py` vẫn chưa cài thì GEE ghi "không làm".
22. **Ô vi với mô hình mới:** dùng đúng tập câu dùng được và tọa độ của v1; ảnh tải lại và kiểm mã băm điểm ảnh của ảnh gốc, E1, E2.
