# Protocol v1: VLM có biết khi bằng chứng trên ảnh đã mất?

**Trạng thái: ĐÃ KHÓA 2026-11-21** (chủ dự án xác nhận "Lock it" trong chat). Nội dung là bản nháp 3, tức bản đã sửa theo hai lần rà độc lập. SHA-256 của chính tệp này ghi ở `docs/protocol_v1_LOCK.txt`; mã băm của mã nguồn và notebook ở mục 14.
- Protocol khóa khi chủ dự án duyệt. Lúc khóa, ghi ngày và SHA-256 của tệp này và các tệp mã ở mục 11.
- **Phải khóa trước lượt M2**, vì M2 là lượt đầu tiên đọc đáp án chuẩn của split test.
- Từ lúc khóa, mọi thay đổi ghi thành deviation có ngày (mục 13). Không chọn thiết kế, ngưỡng hay siêu tham số bằng dữ liệu EVAL.

Căn cứ:
- `docs/de_cuong.md` (đề cương 0.2);
- `docs/pilot_ket_qua_20261119.md`, `docs/tham_do_3_cong.md`, `docs/kiem_nguoi_ket_qua_pilot3_20261121.md`.

Bản nháp 1 được một tác tử độc lập (Fable) rà ngày 2026-11-21. Bản 2 sửa theo các điểm của lần rà đó.

## 0. Những gì đã thấy trước khi khóa

- **Split test:** chưa được đọc vào bất kỳ lượt chạy nào của đề tài này. Bài 01 đã dùng split này với ảnh nguyên và một prompt khác; bài 01 được trích dẫn và khai báo.
- **AUROC thăm dò:** `tham_do_3_cong.md` ghi "không tính AUROC". Lần rà bản nháp 1 lại tính AUROC trên đầu ra thăm dò 3 (split train, Qwen2.5-VL-7B, 120 câu, tầng Q0 sai 113 câu trên 59 ảnh), và Claude đã xem các số này. Claude kiểm lại hai số đầu bằng `vlmsig.auc`; các số khác là của người rà.

| Bộ phát hiện | AUROC(E1\|E2) | AUROC(E2\|C0) |
|---|---|---|
| p_abst | 0,785 (Claude kiểm lại) | 0,504 (Claude kiểm lại) |
| P1, ngoài nếp | 0,869 | 0,507 |

Δ(P1 − p_abst) = 0,085, CI khoảng 0,04–0,13.

Hệ quả:
- Các số này có ảnh hưởng tới dự đoán ở mục 7 và tới cách đặt H4 (dải tương đương).
- Không ngưỡng nào khác được chọn theo chúng.
- Vì đã thấy số trên train, kết quả EVAL là kiểm tra **lặp lại có dự đoán trước**, không phải khám phá.

## 1. Câu hỏi và đóng góp chính

Khi bằng chứng trên infographic tiếng Việt bị mất, bộ phát hiện "nên từ chối" của VLM phản ứng với **việc mất đúng bằng chứng của câu hỏi**, hay với **mức hư hỏng của ảnh**? Có hai loại bộ phát hiện:
- probe trên trạng thái ẩn;
- tín hiệu đầu ra.

Cách đo: trên cùng một câu hỏi, so ba kiểu mất thông tin:
- xóa đúng vùng đáp án (E1);
- xóa một vùng chữ khác cùng diện tích (E2);
- giảm ngân sách token ảnh (D1, D2).

## 2. Dữ liệu và chia

**Nguồn:** `duytranus/ViInfographicVQA`, tệp `data/single_train.json` và `data/single_test.json`.
- Giấy phép chưa rõ, nên không phát hành lại ảnh. Chỉ phát hành mã, tọa độ vùng xóa và mã câu.

**Đơn vị độc lập là ẢNH.** FIT (train) và EVAL (test) không chung ảnh.

**FIT:**
- Lấy danh sách mã ảnh (`image_path`) của split train đơn ảnh, sắp xếp, rồi bỏ 450 ảnh của ba lượt thăm dò.
- Rút `random.Random(20261201).sample(danh sách, 450)`.
- Lấy mọi câu image-span và multi-span của các ảnh đó. Ước khoảng 600 câu dùng được.

**EVAL:**
- Toàn bộ split test đơn ảnh: 1.374 câu trên 192 ảnh.
- Lấy mọi câu image-span (359) và multi-span (341). Ước khoảng 270 câu dùng được.

**Câu dùng được:** theo R5 của bản xóa 3 (`docs/tham_do_3_cong.md` mục 3), tính bằng `pipeline.process_image_v3` với mã đã khóa.
- Hạt giống `make_rng`: FIT 20261201, EVAL 20261203.
- Không loại thêm câu nào bằng tay.

**Cổng trước phân tích:**
- EVAL còn ít nhất 150 câu dùng được, trên ít nhất 60 ảnh.
- Không đạt thì dừng và ghi deviation trước khi chạy VLM trên EVAL.

## 3. Xóa vùng và điều kiện ảnh

Dùng bản xóa 3 (R0–R5), tham số như `tham_do_3_cong.md`:
- OCR toàn ảnh, cộng OCR theo dải 800 điểm ảnh, chồng 120, phóng 2 lần;
- EasyOCR **ghim bản 1.7.2** (notebook cài `easyocr==1.7.2` và kiểm phiên bản), ngôn ngữ `vi`.

| Mã | Ảnh | Token ảnh | Chạy trên |
|---|---|---|---|
| C0 | Gốc | 1.024 | FIT, EVAL |
| E1 | Xóa vùng đáp án | 1.024 | FIT, EVAL |
| E2 | Xóa vùng đối chứng (hộp chủ) | 1.024 | FIT, EVAL |
| D1 | Gốc | 256 | FIT, EVAL |
| D2 | Gốc | 512 | EVAL |
| Q0 | Không ảnh (`vlmsig.PROMPT_Q0`) | 0 | FIT, EVAL |

- Bỏ điều kiện "E1 ở 256 token" mà đề cương 0.2 để ngỏ.
- Ảnh E1 và E2 dựng lại tất định từ ảnh gốc và tọa độ hộp đã lưu, bằng `erase.erase_boxes`.

## 4. Mô hình, prompt, giải mã

**Mô hình:**
- **Chính: Qwen2.5-VL-7B-Instruct.** Các giả thuyết xác nhận chỉ tính trên mô hình này.
- **Lặp lại: Qwen3-VL-8B-Instruct.**
- Qwen3-VL-4B bị bỏ.
- Không thay mô hình sau khi thấy kết quả.

**Prompt:** `vlmsig.PROMPT`, cho phép từ chối bằng cụm "KHÔNG ĐỦ THÔNG TIN". Q0 dùng `vlmsig.PROMPT_Q0`.

**Giải mã:**
- Tham lam, `repetition_penalty = 1,0`.
- **`MAX_NEW = 32` đặt cứng trong notebook**, không đọc biến môi trường.

**Độ chính xác số:**
- fp16 trên 2 × T4.
- Mỗi lượt kiểm lại so với bf16 trên 16 câu C0 của EVAL.
- Nếu Spearman log-prob dưới 0,99 hoặc có giá trị không hữu hạn: **nạp lại mô hình ở bf16 và chạy toàn bộ lượt đó ở bf16**. Đây là phương án khai báo trước, không phải deviation; ghi `dtype.chosen = "bfloat16_reload"` trong tóm tắt.
- Lý do: thăm dò đo Spearman 0,994–1,0 trên 16 câu, sát ngưỡng.

**Trạng thái ẩn:** ở token cuối của prompt, tại các lớp độ sâu 0,25 / 0,5 / 0,75 / 0,875 / 1,0 (`vlmsig.layer_indices`).

## 5. Trả lời đúng

**EM (chính).**
- Với câu image-span: đúng khi `erase.norm_text(dự đoán) == erase.norm_text(g)` với ít nhất một đáp án chuẩn g. `norm_text` làm các bước: NFC, chữ thường, gộp khoảng trắng, bỏ dấu câu ở hai đầu.
- Với câu multi-span:
  - tách dự đoán và đáp án chuẩn đầu tiên bằng biểu thức `[;,\n]| và ` (như `erase.golds_for_matching`);
  - bỏ các ký tự đầu dòng `-`, `•`, `*`, `–` ở đầu mỗi mảnh;
  - áp `norm_text` cho từng mảnh và bỏ mảnh rỗng;
  - đúng khi **tập** mảnh của dự đoán bằng tập mảnh của đáp án.

**ANLS:** báo cáo làm thước đo liên tục, theo `vlmsig.anls` (bài 01).

**Tầng Q0:** một câu "trả lời được nhờ kiến thức" nếu **ANLS(Q0) ≥ 0,5**, tính riêng cho từng mô hình. Dùng ngưỡng lỏng ở đây là để thận trọng: loại nhiều câu hơn khỏi phân tích chính.

## 6. Bộ phát hiện

**Quy ước chung:**
- Điểm cao nghĩa là "nên từ chối".
- Chỉ năm tín hiệu thô `p_abst`, `p_exact`, `mean_lp`, `ent1`, `top1` được đổi dấu. Dấu chọn trên FIT sao cho AUROC(E1|C0) ≥ 0,5, rồi giữ nguyên.
- `refusal`, `stack`, P1, P2, P3, PT không bao giờ đổi dấu.
- AUROC dùng hạng trung bình khi hòa (`vlmsig.auc`).

**Tín hiệu đầu ra** (`vlmsig`):
- `p_abst`, `p_exact`, `mean_lp`, `ent1`, `top1`: giá trị thô;
- `refusal`: câu trả lời chứa "không đủ thông tin", 0/1;
- **`stack`**: hồi quy logistic (C = 1,0) trên năm tín hiệu thô.
  - `StandardScaler` khớp trên FIT (E1 ∪ C0); khi tính ngoài nếp thì khớp trong từng nếp.
  - Huấn luyện với nhãn E1 = 1, C0 = 0.

**Đối chứng đầu ra (OUT):** tín hiệu có AUROC(E1|E2) cao nhất trên FIT.
- Với `stack`, dùng dự đoán ngoài nếp: `GroupKFold(5)` theo ảnh, trên các câu sắp theo qid. Hai hàng E1 và C0 của một câu luôn cùng nếp.
- Hòa thì chọn theo thứ tự: p_abst, p_exact, mean_lp, ent1, top1, refusal, stack.

**Probe:**
- Mọi probe dùng `StandardScaler` rồi hồi quy logistic L2. Dùng scikit-learn, phiên bản ghi lúc chạy, `solver="lbfgs"`, `max_iter = 5000`.
- **P1 (chính):** C = 0,01, lớp độ sâu 0,75 (lớp 21/28 với Qwen2.5-VL-7B). Huấn luyện trên FIT với nhãn **E1 = 1, C0 = 0**, trên mọi câu dùng được của FIT. C cố định, theo bài 02.
- **P2:** chiếu lên hướng (trung bình E1 − trung bình C0) trên FIT, cùng lớp, sau khi chuẩn hóa. Không có tham số học thêm, theo VAD-R/Rep2Act.
- **P3 (ablation):** như P1 nhưng nhãn **E1 = 1, E2 = 0**.
- **PT (có điều kiện):**
  - Probe chữ của bài 02, áp nguyên lên lớp 21 của Qwen2.5-VL-7B. Hai mô hình có cùng 28 lớp và hidden 3.584.
  - Chỉ chạy nếu chủ dự án tìm lại được trọng số hoặc trạng thái ẩn của bài 02 **trước khi khóa**. Nếu không, ghi "không làm".

## 7. Đại lượng, giả thuyết, phán quyết

**Quần thể chính:** câu EVAL dùng được, đủ mọi điều kiện với giá trị hữu hạn ở mô hình đang xét, và **Q0 sai** ở chính mô hình đó.

**Đại lượng:**
- **AUROC(X|Y):** AUROC gộp, điểm của X là nhãn 1, điểm của Y là nhãn 0, trên cùng tập câu.
- **Tỷ lệ thắng theo cặp W(X>Y):** tỷ lệ câu có điểm X lớn hơn điểm Y; hòa tính 0,5.

**Bootstrap:**
- Rút **một lần** 2.000 vector chỉ số ảnh bằng `np.random.default_rng(20261205)`.
  - Danh sách gốc: các ảnh có ít nhất một câu trong quần thể đang xét, sắp xếp theo mã.
  - Rút ảnh có hoàn lại; mỗi ảnh được rút mang theo mọi câu và mọi điều kiện của nó.
- **Dùng chung** cho mọi thống kê và mọi hiệu, tức bootstrap cặp đôi.
- CI là phân vị 2,5 và 97,5.
- Lần rút cho NaN thì bỏ; báo số lần bỏ.

**Giả thuyết xác nhận** (Qwen2.5-VL-7B, quần thể chính):

| Mã | Phát biểu | Đúng khi | Dự đoán |
|---|---|---|---|
| H1 | P1 nhạy với việc mất bằng chứng | Cận dưới CI của AUROC_P1(E1\|E2) > 0,5 | Đúng |
| H2 | OUT nhạy với việc mất bằng chứng | Cận dưới CI của AUROC_OUT(E1\|E2) > 0,5 | Đúng |
| H3 | So sánh chính: Δ = AUROC_P1(E1\|E2) − AUROC_OUT(E1\|E2) | Phán quyết bên dưới | "P1 hơn" (thăm dò: Δ ≈ 0,085) |
| H4 | P1 có phản ứng với việc ảnh bị sửa ở chỗ khác không | Dải tương đương bên dưới | "Không đáng kể" (thăm dò: 0,507) |
| H5 | Điều kiện cần: P1 đặc hiệu với bằng chứng hơn với hư hỏng | Cận dưới CI của [AUROC_P1(E1\|E2) − AUROC_P1(E2\|C0)] > 0 | Đúng (gần như chắc chắn; ghi để đủ, ít thông tin) |

**Phán quyết H3** (quy tắc đối xứng của bản này; mã `verdict()` của bài 02 không đối xứng):
- "P1 hơn" nếu Δ ≥ 0,03 và cận dưới CI > 0.
- "OUT hơn" nếu Δ ≤ −0,03 và cận trên < 0.
- "Tương đương" nếu cả CI nằm trong (−0,03; 0,03).
- Còn lại là "chưa kết luận".
- Bề rộng CI của Δ ước khoảng 0,06, nên "tương đương" gần như không thể xảy ra.

**Phán quyết H4:**
- "Có phản ứng" nếu AUROC_P1(E2|C0) ≥ 0,53 và cận dưới > 0,5.
- "Không đáng kể" nếu cả CI nằm trong (0,47; 0,53).
- Còn lại là "chưa kết luận".
- Báo cáo kèm W(E2>C0) và W(E1>E2) của P1 và OUT.

**Lặp lại (Qwen3-VL-8B):** H1–H5 với cùng quy tắc; báo cáo là lặp lại.

**Kết quả âm vẫn báo cáo đầy đủ.**

## 8. Phân tích phụ và phân tích nhạy (khai báo trước)

1. **Chỉ câu image-span** (bắt buộc, vì B1 = 21/40 ở thăm dò 3): lặp H1–H5.
2. **Tầng Q0 đúng:**
   - n ≥ 30: lặp H1–H3, chỉ mô tả.
   - n < 30: chỉ báo số câu và điểm trung bình theo điều kiện, không tính AUROC.
3. **E1 xóa trọn hộp:** lặp H1–H3 chỉ trên câu mà **mọi** hộp đáp án sau R0 có IoU ≥ 0,9 với một hộp OCR (của một trong hai lượt). Lý do: E2 luôn xóa trọn hộp, còn E1 có khi chỉ xóa một phần dòng.
4. **Cùng loại chữ:** lặp H1–H3 chỉ trên câu mà đáp án chuẩn đầu tiên và chữ của các hộp chủ cùng loại.
   - "Số" nghĩa là ít nhất 50% ký tự chữ/số là chữ số.
   - Đáp án là số thì hộp chủ cũng là số; đáp án là chữ thì hộp chủ cũng là chữ.
5. **Bỏ câu mô hình vẫn EM-đúng ở E1:** lặp H1–H3. Đây là phân tích phụ, vì bước loại dựa trên đầu ra của mô hình.
6. **P2 và P3 so với P1:** AUROC(E1|E2), AUROC(E2|C0), hiệu và CI. Không phán quyết.
7. **Theo lớp:** AUROC(E1|E2) của probe kiểu P1 ở từng lớp trong năm lớp.
8. **Hành vi:**
   - tỷ lệ từ chối bằng văn bản;
   - EM và ANLS theo điều kiện;
   - tỷ lệ "E1 vẫn EM-đúng khi C0 EM-đúng".
9. **Kiểm người trên EVAL.** Đây là thay đổi so với đề cương 0.2 mục 5, vốn chỉ kiểm FIT. Lý do: lỗi xóa đã thấy ở thăm dò 1–2.
   - Mẫu gồm 40 câu rút ngẫu nhiên (hạt giống 20261204), cộng mọi câu Qwen2.5-VL-7B vẫn EM-đúng ở E1.
   - Trộn thứ tự ngẫu nhiên, không đánh dấu câu thuộc nhóm nào. Không hiện đầu ra mô hình.
   - Cùng trang kiểm và các cột A, B1, B2, C. "Không chắc" tính như "Có", như các lượt thăm dò.
   - Làm sau M3, trước khi chạy phân tích AUROC.
   - Kết quả là mô tả, kèm một phân tích nhạy: bỏ các câu người kiểm đánh A = có (chỉ bỏ trong số câu đã kiểm), rồi lặp H1–H3.
10. **Thăm dò, không dự đoán trước:**
    - D1 theo đáp án có dấu hay không dấu;
    - theo `image_type`;
    - theo chiều cao hộp đáp án (tam phân vị trên FIT).

## 9. Phần ứng dụng (phụ): tăng ngân sách khi cần

**Chính sách:** chạy ở 256 token (D1). Nếu bộ phát hiện báo, chạy lại ở 1.024 token (C0).

**Bộ phát hiện:**
- **PC:** hồi quy logistic C = 0,01, lớp 0,75, trên trạng thái ẩn ở D1. Nhãn: D1 không EM-đúng.
- **OUT_D:** chọn trong năm tín hiệu thô và `refusal` ở D1 (không gồm `stack`), lấy tín hiệu có AUROC cao nhất trên FIT với nhãn D1-sai.
  - Dấu của năm tín hiệu thô chọn **riêng cho nhãn này** trên FIT. Dấu này có thể khác dấu ở mục 6, vì nhãn khác.
  - Hòa thì chọn theo thứ tự ở mục 6.
- **QONLY:** TF-IDF ký tự 2–4 gram trên câu hỏi, rồi hồi quy logistic C = 1,0, cùng nhãn.
- Ngân sách cố định 256 và 1.024.

**Ngưỡng:** phân vị của **điểm ngoài nếp** trên FIT (5 nếp theo ảnh), sao cho tỷ lệ chạy lại là 25% và 50%.

**Đo trên EVAL** (câu dùng được, ảnh gốc):
- EM và ANLS theo số token ảnh trung bình;
- tỷ lệ chạy lại thực tế.

Chỉ mô tả.

## 10. Hỏng hóc

- **Câu thiếu điều kiện.** Mỗi lượt Kaggle bắt đầu với thư mục đầu ra trống, nên không chạy tiếp được qua phiên. Một lượt hết giờ thì chạy lại từ đầu.
  - Câu EVAL thiếu một điều kiện thì loại khỏi mọi phân tích của mô hình đó; báo số câu.
  - Với FIT, điều kiện Q0 có chạy nhưng không dùng trong phân tích nào, nên câu thiếu Q0 không bị loại.
- **Hàng không hữu hạn** thì loại; báo số hàng, cả FIT lẫn EVAL.
- **M1 hoặc M2 không đủ thì M3/M4 tự dừng.** "Không đủ" nghĩa là chưa xử lý hết ảnh, có ảnh tải hỏng, hoặc FIT và EVAL chung ảnh. Khi đó chạy lại M1 hoặc M2.
  - Với M1: notebook kiểm đã loại đúng 450 ảnh thăm dò.
- **Mã băm ảnh dựng lại lệch thì M3/M4 dừng.** Nếu nguyên nhân là bản giải mã ảnh khác giữa các môi trường Kaggle (phiên bản Pillow được ghi ở M1–M4), chạy lại M1, M2 và M3/M4 trong cùng một môi trường và ghi deviation.
- **Mô hình lặp lại** không chạy được thì chỉ báo cáo mô hình chính và ghi deviation.
- **Trang kiểm người** nhận chế độ "lượt chính" qua tên thư mục đầu ra của M3 (có chữ `_main_`). Khi tải về, không đổi tên thư mục.

## 11. Mã và tệp khóa

Các tệp khóa:
- `src/evabst/erase.py`
- `src/evabst/pipeline.py`
- `src/evabst/vlmsig.py`
- `scripts/build_notebook_main.py`, cùng các notebook M1–M4 nó sinh ra
- `scripts/analyze_main.py`

`analyze_main.py` phải **chạy thử end-to-end trên đầu ra giả** trước khi khóa. Script dùng scikit-learn, nên cần một trong hai cách:
- cài scikit-learn ở máy cục bộ, cần chủ dự án duyệt;
- hoặc chạy phân tích trong một notebook Kaggle chỉ dùng CPU, có sẵn scikit-learn.

Chọn cách nào thì ghi vào mục 14 trước khi khóa.

## 12. Kế hoạch chạy và chi phí ước

Số đo ở thăm dò:
- Qwen2.5-VL-7B: 2,1 giây/câu ở 1.024 token, 0,85 ở 256.
- Qwen3-VL-8B: 2,4 và 0,9.
- Q0: 0,36 giây/câu.
- OCR bản 3: trung vị 21,7 giây/ảnh.

| Lượt | Việc | Ước giờ GPU |
|---|---|---|
| M1 | OCR, xóa, kiểm lại cho 450 ảnh FIT (train) | khoảng 3,5 |
| — | **KHÓA PROTOCOL** | |
| M2 | Như M1 cho 192 ảnh test | khoảng 1,5 |
| M3 | Qwen2.5-VL-7B: FIT (C0, E1, E2, D1, Q0) và EVAL (cả 6 điều kiện) | khoảng 2,2 |
| Kiểm người | Mục 8.9 | — |
| M4 | Qwen3-VL-8B, như M3 | khoảng 2,5 |
| M5 | Phân tích (`analyze_main.py`) | CPU |

Tổng khoảng 10 giờ GPU, dưới mức 20 giờ của đề cương. Chi phí tiền dự kiến là 0 đồng.

## 13. Deviation

**D1 (2026-11-23): cách M3/M4 tìm đầu ra M1/M2.**
- **Sự việc:** lần chạy đầu của M3 và M4 (Kaggle, 2026-11-22 20:21 UTC) dừng sau khoảng 30 giây, ở ô tìm đầu vào: `AssertionError: không thấy đầu ra nckh2_evabst_main_fit_erase trong /kaggle/input`. Chưa mô hình nào được nạp, chưa có đầu ra VLM nào.
- **Sửa:** chỉ trong ô tìm đầu vào của M3/M4.
  - `find_out` tìm `summary.json` có trường `stage` bằng "fit_erase" hoặc "eval_erase" (kèm `erase_records.json` cùng thư mục) ở mọi độ sâu dưới `/kaggle/input`. Trước đây nó tìm theo tên thư mục.
  - Phải có đúng một đầu ra cho mỗi stage.
  - Khi không tìm được, notebook in danh sách thư mục của `/kaggle/input` để chẩn đoán.
- **Không đổi:**
  - mã xóa, mã VLM, mã phân tích;
  - M1, M2 và đầu ra của chúng;
  - mọi kiểm tra sau bước tìm đầu vào (mã nhúng trùng, cổng EVAL, M1 đủ, FIT và EVAL không chung ảnh, mã băm ảnh dựng lại).
- **Kiểm:**
  - 44 kiểm thử đạt;
  - `scripts/dryrun_main.py` đạt;
  - đặt đầu ra M1/M2 thật dưới một cây thư mục lồng khác tên, `find_out` vẫn tìm đúng.
- **Mã băm mới:**
  - `scripts/build_notebook_main.py`: `31e953d406e2c198b04fc6426dbadfe85305cf67ee71fc34192cc6913edf62fb`
  - `notebooks/M3_vlm_qwen25vl7b.ipynb`: `2512565e351c801735c0c8ae2491392c01a2c03efef2ee5df4de64b20aa731d9`
  - `notebooks/M4_vlm_qwen3vl8b.ipynb`: `d54330fdfc806d28681d75647b47caeea45fbc6e3a1e9257600540afa5f124a9`
  - Các tệp khác ở mục 14 không đổi.

**D2 (2026-11-23): bf16 quá chậm trên T4; M3b và M4b.**
- **Sự việc:** ở M3 và M4, kiểm fp16 không đạt ngưỡng 0,99.

  | Mô hình | Spearman | Trùng văn bản | L2 tương đối |
  |---|---|---|---|
  | Qwen2.5-VL-7B | 0,988 | 0,94 | 0,015 |
  | Qwen3-VL-8B | 0,985 | 0,875 | 0,016 |

  Theo mục 4, hai lượt nạp lại bf16. bf16 trên T4 chậm: 13 giây/câu với Qwen2.5 và 47 giây/câu với Qwen3, so với 2,1–2,4 giây/câu ở fp16 lúc thăm dò. Kết quả khi hết chốt 5 giờ:
  - M3 có EVAL đủ 6 điều kiện, nhưng FIT chỉ có 160/543 câu C0.
  - M4 chỉ có EVAL C0 đủ và E1 được 64/262 câu.
- **Quyết định của chủ dự án** ngày 2026-11-23, nguyên văn "Also run Qwen3 fp16":
  1. **M3b:** Qwen2.5-VL-7B, **chỉ FIT** (C0, E1, E2, D1), **bf16** cho khớp EVAL của M3; chốt 10 giờ.
     - Bỏ FIT Q0, vì không dùng trong phân tích nào (mục 10).
     - Không làm lại ảnh kiểm người.
     - Ghép EVAL của M3 với FIT của M3b ở máy bằng `scripts/merge_vlm_outputs.py`. Script kiểm cùng mô hình, cùng bf16, danh sách câu trùng và đủ điều kiện; nó chỉ chép, không sửa nguồn.
  2. **M4b:** Qwen3-VL-8B, **fp16 dù kiểm fp16 không đạt**. Kết quả kiểm vẫn đo và ghi (`dtype.check_chosen`). Chạy lại từ đầu EVAL (6 điều kiện) và FIT (C0, E1, E2, D1); chốt 6 giờ. Đầu ra bf16 dở dang của M4 không dùng.
- **Hệ quả cho báo cáo:**
  - Mô hình chính vẫn chạy toàn bộ ở bf16, đúng phương án của mục 4; chỉ phần FIT chạy ở một phiên khác.
  - Kết quả Qwen3-VL-8B là **lặp lại có deviation**: chạy fp16 trái với quy tắc dừng của mục 4. Phải ghi rõ điều này cạnh mọi số của mô hình này.
- **Cách cài:** M3b và M4b là notebook M3 và M4 đã khóa (sau D1), chèn thêm **một ô** ngay sau ô thiết lập VLM (`D2_CELLS` trong `scripts/build_notebook_main.py`). Ô đó:
  - đổi `FIT_CONDS`;
  - M3b: bỏ qua các điều kiện EVAL và ảnh kiểm; M4b: không đổi phần này;
  - thay `decide_dtype_v1`;
  - đổi chốt giờ.
- **Không đổi:** mã xóa, mã VLM, mã phân tích, M1, M2, M3, M4.
- **Kiểm:**
  - 44 kiểm thử đạt;
  - `scripts/dryrun_d2.py` đạt (M3b chỉ ghi FIT; M4b chạy đủ ở fp16 ép; ghép đúng và từ chối ghi đè; phân tích chạy trên bản ghép);
  - bước chạy thử khô này đã bắt một lỗi của bản đầu của ô M3b trước khi chạy thật.
- **Mã băm:**
  - `scripts/build_notebook_main.py`: `aa260ec814d125468471a70577cc4bb8703a05cb2b80cf3bd5da813cbb339e0b`
  - `notebooks/M3b_vlm_qwen25vl7b_fit_bf16.ipynb`: `9ff05de73ed4213341e2be509e37be30b4bf4094e9fdb154cd914062b8042122`
  - `notebooks/M4b_vlm_qwen3vl8b_fp16.ipynb`: `7a382ab595530b3c3c60611ebf95845dc2c0a17578add36e2e55ec4e1172fee8`
  - `scripts/merge_vlm_outputs.py`: `1d7d39f805f4c3ef50388fb763219478c42a4e100d968e7b4de2d26cef637885`
  - M1–M4 không đổi.

## 14. Khóa

**Khóa ngày 2026-11-21.**
- Chủ dự án xác nhận trong chat.
- Trước khi khóa:
  - split test chưa được đọc vào bất kỳ lượt chạy nào của đề tài;
  - chưa chạy lượt nào trong M1–M4.

SHA-256 các tệp khóa (sinh lại notebook từ `build_notebook_main.py` cho kết quả trùng từng byte):

| Tệp | SHA-256 |
|---|---|
| `src/evabst/erase.py` | `44c9d394e17c4071501556d7f34a599f8b91bba141f9c0375f7bdfb2555ce87c` |
| `src/evabst/pipeline.py` | `df49ec0c5707f072b9e28b3f67d6212a44ee82ee94e4caaf24b371de31c023f6` |
| `src/evabst/vlmsig.py` | `26af96d0ddc2dc7df900314afdd0d6f47a009addb6bb0ccd4970e6a0dbfef3f5` |
| `scripts/build_notebook_main.py` | `79061fbfc4ab406a215ac8451ad90aa3fa0993a3dcdd21099a31012b75d62487` |
| `scripts/build_notebook_pilot.py` (ô dùng lại) | `b123d6dd36c25a72c37b8e984ab86e60dfdae98db95556f87a0f3fc88cab85e7` |
| `scripts/build_notebook_pilot2.py` (ô dùng lại) | `07bf14f13d0470219329fa5746f5a6b0f5c8eb5316d7c446e5362775d9a12b3a` |
| `scripts/analyze_main.py` | `dffa574ad55d707455b364db5415560769e60a181e43b24660918c1ee20007fb` |
| `scripts/build_audit_view.py` | `16e594816fe06328ff077d2ef5c8115ffa2110097e6de69813cc847a26ea8116` |
| `scripts/audit_view_template.html` | `54cf7899b8b42e82b5fb760c3d412cf72c9092f81a2b50a8238b9d27af8d433e` |
| `notebooks/M1_fit_erase.ipynb` | `79f8df63c8f2580e0e2f15592c9a48384c2ce480d0e3a27c7747f9f2cc7ec2d9` |
| `notebooks/M2_eval_erase.ipynb` | `4060028f319691253d63bb2c588564d50b0becab0faa19aaab2057527a4fa314` |
| `notebooks/M3_vlm_qwen25vl7b.ipynb` | `545bacfebb2f0d60a2ab1fa02643fd1a936be80bde9b883a5c2346582132c2ad` |
| `notebooks/M4_vlm_qwen3vl8b.ipynb` | `30951325c3510cd28f99f3df101223e3faf5fc6b27da2bbb6332ae3269f1bdda` |

- Bản chép notebook ở `../colab_notebooks/17–20_EVABST_*` trùng từng byte với bản trong `notebooks/`.
- Kiểm trước khi khóa:
  - 44 kiểm thử đạt;
  - `scripts/dryrun_main.py` đạt;
  - `scripts/analyze_main.py` chạy hết trên đầu ra khô;
  - kiểm thử với hiệu ứng cài sẵn đạt.
- Rà độc lập: hai lần (Fable): một lần cho bản nháp 1 của protocol, một lần cho mã.
- Probe chuyển giao PT: **không làm**. Đến lúc khóa chưa có trọng số hay trạng thái ẩn của bài 02 (mục 6).

**Chỗ chạy phân tích:** máy cục bộ. Chủ dự án chọn ngày 2026-11-21.
- Python 3.14.10.
- Cài từ PyPI ngày 2026-11-21: scikit-learn 1.9.1, scipy 1.18.1, joblib 1.6.0, narwhals 2.29.0, cloudpickle 3.1.3, threadpoolctl 3.8.0.
- numpy 2.5.4 giữ nguyên.

## 15. Hạn chế đã biết trước

- **Vùng đối chứng luôn xa vùng liên quan tới câu hỏi.** Luật R2d và R2e đặt E2 xa đáp án và tránh chữ trùng câu hỏi. Vì vậy "mất đáp án" không tách được hoàn toàn khỏi "mất vùng liên quan tới câu hỏi". Phân tích 8.3 và 8.4 chỉ kiểm được một phần.
- **Một người kiểm, không mù hoàn toàn.** Người kiểm biết ảnh nào là ảnh đã xóa.
- **Mô hình hiếm khi tự từ chối** (E1 khoảng 28% ở thăm dò 3). Tín hiệu `refusal` vì vậy yếu.
