# MSDI 2027 oil-spill smoke test (R1-Lite)

Repo thử nghiệm quy trình bán tự động: **GitHub → Colab T4 → Google Drive → DeepSeek**.

Mục tiêu buổi chiều đầu tiên là kiểm tra một vòng thật, không phải tối ưu SOTA:

1. Tải checkpoint **H1 YOLO26s-seg** đã huấn luyện sẵn.
2. Tải dataset **Refined SOS dạng YOLO**.
3. Chạy baseline trên **100 ảnh test** (seed 42).
4. Tính mask Dice/IoU nhị phân, mask mAP và F1 mức ảnh.
5. Ghi `results.csv`, `metrics.json`, `per_image.csv`, `run.log` vào Google Drive.
6. In thời gian từng giai đoạn, tiến độ mỗi 10 ảnh và ETA; cuối cùng in tổng thời gian.

## Cấu trúc

```text
configs/smoke.json             # cấu hình chạy smoke
configs/finetune.json          # cấu hình fine-tune 5 epoch
configs/eval_finetune.json     # cấu hình đánh giá checkpoint fine-tune
configs/calibrate.json         # ngưỡng confidence cho E03 (chỉ validation)
src/metrics.py                 # metric Dice/IoU, chuyển polygon → mask
src/smoke_eval.py              # tải dữ liệu/model, chạy đánh giá, ghi kết quả
src/finetune_eval.py           # fine-tune nhẹ từ H1, chọn checkpoint bằng val
src/calibrate_threshold.py     # quét ngưỡng trên validation, chọn ngưỡng
src/offline_analysis.py        # bảng + 5 hình từ CSV E01/E03, không cần GPU
src/extra_offline_analysis.py  # sai số diện tích + độ nhạy mask toàn tile (CPU)
src/make_architecture_figure.py # sơ đồ kiến trúc H1 + quy trình đánh giá (CPU)
src/make_data_samples.py       # lưới tile SAR + GT mask, phân bố diện tích (CPU)
src/prepare_hardneg_pilot.py    # tạo pilot Refined SOS + OSD Class_0 hard negatives
src/train_hardneg_pilot.py      # train một nhánh official YOLO-seg; mAP + mIoU/Dice + look-alike
src/analyze_controlled_pilot.py # bootstrap cặp + McNemar cho HNC (CPU)
src/aggregate_multiseed.py      # tổng hợp mean ± SD qua 3 seed (CPU)
src/aggregate_test_results.py   # tổng hợp full test 1.615 ảnh qua 3 seed (CPU)
src/prepare_lookalike_eval.py   # tạo đúng 1.000 ảnh OSD holdout cho đánh giá H1 (CPU)
src/prepare_dartis_lookalike.py # tải DARTIS no_oil làm look-alike ngoài domain
tests/test_metrics.py          # unit test metric (chạy local không cần GPU)
notebooks/colab_smoke_H1.ipynb # notebook Colab
notebooks/colab_finetune_H1.ipynb # notebook Colab cho E02
notebooks/colab_calibration_H1.ipynb # notebook Colab cho E03
notebooks/colab_TTA_imgsz_H1.ipynb # notebook Colab cho E04 (imgsz × TTA)
notebooks/colab_data_samples.ipynb # notebook Colab cho hình dữ liệu mẫu (CPU)
notebooks/colab_hardneg_pilot.ipynb # notebook Colab pilot hard-negative 1 epoch
notebooks/colab_hardneg_pilot_e5.ipynb # HNP02: kiểm tra đường học tập 5 epoch
notebooks/colab_hardneg_controlled_pilot.ipynb # HNC: SOS-only so với SOS + negative
notebooks/colab_H1_lookalike_1000.ipynb # H1 E01/E03 inference trên 1.000 look-alike
notebooks/colab_hardneg_full_experiment.ipynb # HNF: đối chứng full Refined SOS
notebooks/colab_hardneg_full_3seeds.ipynb # HNF-3seed: 2 nhánh × seed 42/43/44
notebooks/colab_final_test_3seeds.ipynb # đánh giá full test 1.615 ảnh, 6 checkpoint
notebooks/colab_DARTIS_lookalike_3seeds.ipynb # kiểm tra look-alike ngoài OSD
requirements.txt
```

## 1. Đưa code lên GitHub (Git CLI)

Tạo một repository **rỗng** trên GitHub, ví dụ `msdi2027-oil-spill`. Nếu mới có tài khoản, tạo tại https://github.com/signup.

```powershell
cd D:\Research\automated\msdi2027-oil-spill
git remote add origin https://github.com/<USER>/msdi2027-oil-spill.git
git branch -M main
git push -u origin main
```

- Thay `<USER>` bằng username GitHub.
- Nếu prompt mật khẩu, dùng **Personal Access Token** (PAT) thay cho mật khẩu, hoặc đăng nhập bằng Git Credential Manager.
- Không dán PAT/token vào chat, README hoặc notebook.
- Repo cần **public** trong buổi test để Colab clone không cần token. Không có dữ liệu/khóa bí mật nào được đưa lên repo.

## 2. Chạy trên Colab

1. Mở notebook `notebooks/colab_smoke_H1.ipynb` trên GitHub → nút **Open in Colab**, hoặc upload notebook lên Colab.
2. Chọn **Runtime → Change runtime type → T4 GPU**.
3. Trong ô đầu tiên, thay `YOUR_USERNAME` bằng username GitHub.
4. Chạy lần lượt các ô:
   - mount Google Drive;
   - clone repo public và cài `requirements.txt`;
   - gọi `src/smoke_eval.py`;
   - đọc kết quả.

Kết quả được ghi tại:

```text
/content/drive/MyDrive/MSDI2027_OilSpill/07_Results/smoke100_<UTC timestamp>/
```

Lần tải đầu sẽ tải dataset khoảng 460 MB, model khoảng 21 MB. Nếu Colab ngắt, chạy lại notebook; `hf_hub_download` dùng cache.

## 3. Kết quả và bước phân tích

- `results.csv`: một dòng cho lần chạy baseline.
- `metrics.json`: cấu hình, hash checkpoint, metric chi tiết và lỗi (nếu có).
- `per_image.csv`: Dice/IoU từng ảnh để tìm ca lỗi.
- `run.log`: log tải/tiến trình.

Sau khi có CSV, tải `results.csv` (và nếu cần `per_image.csv`) vào **DeepSeek Chat** hoặc dùng API để phân tích. Chỉ coi đề xuất của AI là giả thuyết cần duyệt.

## 4. Chạy full test sau khi smoke test ổn

Sửa `smoke_n` trong `configs/smoke.json` từ `100` thành `0`, đổi `experiment_id`, rồi chạy lại. Chạy full là 1.615 ảnh. Không dùng test để chọn siêu tham số.

## 5. Fine-tune nhẹ (E02)

Chỉ chạy sau khi E01 thành công. Mở:

```text
https://colab.research.google.com/github/meirpad/msdi2027-oil-spill/blob/main/notebooks/colab_finetune_H1.ipynb
```

Notebook này:

- fine-tune 5 epoch từ H1 `best.pt` trên `train/images`;
- chọn checkpoint bằng `val/images` (960 ảnh), **không dùng test**;
- lưu checkpoint tại Drive `06_Experiments/R1L_E02_H1_finetune5/best.pt`;
- đánh giá lại trên đúng 100 ảnh test đã khóa, so sánh với E01.
- in heartbeat mỗi 30 giây và cập nhật `progress.json` để biết đã chạy bao lâu.

Cấu hình hiện tại: `lr0=0.0005`, `batch=16`, `imgsz=640`, `freeze=null`, `seed=42`. Thời gian ước tính 20–40 phút trên T4.

**Lưu ý lịch sử:** E02 đã bị loại vì trainer hiện tại dựng lại nhánh mask `Proto` cũ thành `Proto26` và mask sụp. Không dùng checkpoint E02 và không lặp lại cách fine-tune H1 này.

## 6. E03 — hiệu chỉnh ngưỡng, chỉ suy luận

**E02 đã bị loại** vì nhánh mask hỏng sau khi fine-tune. E03 thay thế bằng một thí nghiệm chỉ suy luận, tốn ít GPU:

```text
https://colab.research.google.com/github/meirpad/msdi2027-oil-spill/blob/main/notebooks/colab_calibration_H1.ipynb
```

Notebook:

- chạy H1 trên 960 ảnh validation với confidence thấp;
- đánh giá nhiều ngưỡng trên cùng dự đoán và chọn ngưỡng theo mean image Dice trên validation;
- đánh giá full test 1.615 ảnh **một lần** với ngưỡng đã chọn.

Ước tính 5–10 phút trên T4. Không dùng test để chọn ngưỡng.

## 7. E04 — TTA và kích thước ảnh

```text
https://colab.research.google.com/github/meirpad/msdi2027-oil-spill/blob/main/notebooks/colab_TTA_imgsz_H1.ipynb
```

Quét 4 cấu hình trên validation 960 ảnh: `640/no-TTA`, `640/TTA`, `768/no-TTA`, `768/TTA`; mỗi cấu hình chọn ngưỡng confidence trên validation. Cấu hình tốt nhất theo mean image Dice validation được đánh giá một lần trên full test 1.615 ảnh. Không train, không dùng test để chọn.

## 8. Hard-negative pilot với official YOLO-seg

```text
https://colab.research.google.com/github/meirpad/msdi2027-oil-spill/blob/main/notebooks/colab_hardneg_pilot.ipynb
```

Pilot chỉ để kiểm tra nhánh mask của checkpoint Ultralytics chính thức `yolo26s-seg.pt` có train ổn định không:

- Refined SOS: 600 ảnh dương train, 200 ảnh dương validation;
- OSD `Class_0`: 150 hard negatives train (label rỗng), 200 ảnh giữ riêng làm look-alike test;
- `epochs=1`, `imgsz=640`, `batch=8`, `lr0=1e-4`, `freeze=10`, `seed=42`; lưu ý `optimizer=auto` của Ultralytics đã dùng LR thực tế 0.002 thay vì 1e-4;
- sau train, kiểm tra mask mAP trên validation và tỷ lệ ảnh báo nhầm trên 200 look-alike chưa train.

Lưu ý: pilot chưa có nhánh đối chứng SOS-only, nên **chưa được kết luận hard negatives cải thiện bao nhiêu điểm %**. Nếu `status=pilot_mask_ok`, bước tiếp theo mới là so sánh hai lần train giống hệt nhau: SOS-only so với SOS + hard negatives.

Không dùng H1 trong notebook này. Nếu `status=pilot_mask_check_failed`, dừng và không kéo dài epoch.

Kết quả HNP01 (1 epoch): `status=pilot_mask_ok` theo tiêu chí kỹ thuật, `Proto26` hoạt động, `val/seg_loss=17.9154` hữu hạn, mask mAP50 ≈ 0.000095, box mAP50 ≈ 0.0101. **Head ổn định nhưng model gần như chưa học được gì**, nên không dùng checkpoint HNP01 cho bản thảo. Trên 200 look-alike giữ riêng: 4/200 báo nhầm ở conf 0.10, 1/200 ở conf 0.25.

### HNP02 — kiểm tra đường học tập 5 epoch

```text
https://colab.research.google.com/github/meirpad/msdi2027-oil-spill/blob/main/notebooks/colab_hardneg_pilot_e5.ipynb
```

Train lại từ official checkpoint trên cùng pilot data, `epochs=5`, `optimizer=AdamW`, `lr0=0.001`, `warmup_epochs=0.5`, `freeze=10`. Nếu mask/box mAP vẫn gần 0 sau 5 epoch thì dừng hướng official-COCO và xử lý phần nền tảng (dùng full dữ liệu dương hoặc chuyển một phần backbone/neck H1) trước khi làm thí nghiệm hard-negative có đối chứng.

Kết quả HNP02: mask mAP50 = 0,3259, mask mAP50–95 = 0,1058, box mAP50 = 0,3933, `val/seg_loss` giảm còn 2,8655; mAP tăng rõ rệt qua các epoch (0,126 → 0,250 → 0,310 → 0,296 → 0,326). Trên 200 look-alike cũ: FP 3/200 ở conf 0.10, 1/200 ở 0.25, 0/200 ở 0.50. Đây là **tín hiệu học tập dương**, nhưng HNP02 chưa có nhánh SOS-only nên không đo được tác dụng của negative.

### HNC — so sánh đối chứng SOS-only vs SOS + negative

```text
https://colab.research.google.com/github/meirpad/msdi2027-oil-spill/blob/main/notebooks/colab_hardneg_controlled_pilot.ipynb
```

Notebook tạo hai dataset khớp nhau: 600 dương train, 200 dương validation và **cùng 1.000 look-alike holdout**; nhánh control có 0 negative train, nhánh treatment có 150 OSD `Class_0`. Cả hai bắt đầu từ `yolo26s-seg.pt`, cùng 5 epoch, AdamW, `lr0=0.001`, warmup 0.5, freeze 10, seed 42. Notebook kiểm tra danh sách positive/validation/holdout giống hệt nhau trước khi train và lưu `comparison.json`.

Notebook báo cáo **mask/box mAP** (metric instance của Ultralytics) và **mIoU/Dice nhị phân** tự tính sau khi gộp instance mask ở conf 0,10/0,25/0,50, cùng cách đo với E01/E03. Hai họ metric bổ sung cho nhau, không thay thế nhau; HNC dùng validation 200 ảnh nên không so trực tiếp số mIoU với E03 test 1.615 ảnh.

Đây vẫn là pilot một seed, 600 ảnh dương; chưa phải thí nghiệm cuối trên toàn bộ dữ liệu.

Kết quả HNC tại `conf=0.10` (cả hai nhánh đều tốt nhất tại ngưỡng này trong ba ngưỡng đã quét):

| Chỉ số | SOS-only | SOS + 150 negative | Thay đổi |
|---|---:|---:|---:|
| mIoU nhị phân | 0,6129 | 0,6013 | −1,15 điểm %, bootstrap 95% CI [−2,94; +0,63] |
| Dice nhị phân | 0,7390 | 0,7291 | −0,99 điểm %, 95% CI [−2,82; +0,80] |
| Mask mAP@50 | 0,3291 | 0,3273 | −0,18 điểm % |
| Mask mAP@50–95 | 0,1033 | 0,1149 | +1,16 điểm % |
| Ảnh dầu được phát hiện | 197/200 | 200/200 | +3 ảnh |
| **Look-alike FP ảnh** | **823/1.000 = 82,3%** | **43/1.000 = 4,3%** | **−78,0 điểm %, 95% CI [−80,5; −75,4]; McNemar p ≈ 3,15e−235** |

Ở conf 0,10 không có ảnh nào treatment báo nhầm mà control không báo nhầm: 780 ca control-only, 0 ca treatment-only. Tuy nhiên ở conf 0,25 treatment giảm mIoU còn 0,4629 (so với 0,5515 của control) và giảm box mAP50; model có dịch chuyển confidence. Vì vậy phải chốt ngưỡng trên validation, không chọn ngưỡng theo test, và không tuyên bố treatment tốt hơn ở mọi ngưỡng.

Phân tích cặp đầy đủ: `analysis/statistical_analysis.json` (bản trên Drive trong thư mục `06_Experiments/hardneg_controlled_pilot_e5/`). Đây là **pilot một seed, 600 ảnh dương, 5 epoch**; chưa phải kết quả cuối.

### Kiểm tra tiếp theo — H1 trên cùng 1.000 look-alike

```text
https://colab.research.google.com/github/meirpad/msdi2027-oil-spill/blob/main/notebooks/colab_H1_lookalike_1000.ipynb
```

Chạy suy luận H1 E03 (`conf=0.10`) và H1 E01 (`conf=0.25`) trên đúng 1.000 ảnh look-alike của HNC, không train. Kết quả: **H1 E03 báo nhầm 730/1.000 = 73,0%**; **H1 E01 báo nhầm 624/1.000 = 62,4%**. Cùng tập ảnh, official SOS-only là 82,3% / 64,4%, official + negative là 4,3% / 2,2%. Như vậy vấn đề look-alike có thật ngay ở H1 pretrained trên dầu loang; hard-negative trên official giảm mạnh false alarm nhưng đây vẫn là hai checkpoint khởi đầu khác nhau, không phải so sánh nhân quả trực tiếp.

Chi tiết: `07_Results/lookalike_baseline_H1_vs_official.json` trên Drive.

### HNF — đối chứng full Refined SOS

```text
https://colab.research.google.com/github/meirpad/msdi2027-oil-spill/blob/main/notebooks/colab_hardneg_full_experiment.ipynb
```

Sau khi H1 xác nhận vấn đề, bước tiếp theo là lặp lại thí nghiệm đối chứng trên full dữ liệu:

- Refined SOS train: **5.495** ảnh, gồm 5.268 ảnh có polygon và 227 ảnh label rỗng;
- Refined SOS validation: **960** ảnh, gồm 912 ảnh có polygon và 48 ảnh label rỗng;
- control có 0 negative; treatment thêm **1.374** ảnh OSD `Class_0` (giữ tỷ lệ 25% so với 5.495 ảnh positive như 150:600 ở pilot);
- dùng chung 1.000 ảnh look-alike holdout giống HNC/H1, seed 42, 5 epoch, cùng cấu hình.

Notebook train cả hai nhánh, tự bỏ qua nhánh đã hoàn tất nếu runtime bị ngắt, xuất mIoU/Dice, mAP, look-alike FPR, `comparison.json` và `statistical_analysis.json`. Ước tính 40–60 phút T4.

### HNF-3seed — thí nghiệm chính với 3 seed (khuyến nghị cho bản thảo)

```text
https://colab.research.google.com/github/meirpad/msdi2027-oil-spill/blob/main/notebooks/colab_hardneg_full_3seeds.ipynb
```

Chạy 6 lần train: 2 nhánh × seed huấn luyện **42, 43, 44**. Dữ liệu, 1.374 ảnh negative train và 1.000 ảnh look-alike holdout được chuẩn bị **một lần**, cố định cho cả 6 lần; chỉ seed huấn luyện thay đổi. Notebook tự bỏ qua run đã hoàn tất, chạy bootstrap/McNemar cho từng seed và tổng hợp mean ± sample SD cùng delta treatment − control.

Ước tính **2–2,5 giờ T4**. Nếu Colab ngắt, chạy lại notebook để tiếp tục các run còn thiếu. Đây là phiên bản nên dùng cho thí nghiệm chính; HNF một seed ở trên chỉ là bản rút gọn nếu không đủ thời gian.

Nếu phiên T4 chỉ còn **1,5 giờ**, đặt `SEEDS_THIS_SESSION = [42]` trong notebook (mặc định hiện tại) để chắc chắn hoàn tất một cặp control + treatment; mỗi seed chạy trọn cặp trước khi sang seed kế. Khi còn thời gian hoặc ở phiên sau, đổi thành `[43]` rồi `[44]`; các nhánh đã xong sẽ tự được bỏ qua. Chỉ chạy aggregate khi đủ cả 3 seed. Không giảm epoch/batch hoặc đổi seed giữa chừng để cho kịp giờ.

### Đánh giá full test 1.615 ảnh (một lần)

```text
https://colab.research.google.com/github/meirpad/msdi2027-oil-spill/blob/main/notebooks/colab_final_test_3seeds.ipynb
```

Sau khi đã chốt checkpoint và ngưỡng conf 0,10 trên validation, notebook đánh giá 6 checkpoint (`control/treatment × seed 42/43/44`) trên full test 1.615 ảnh, xuất mIoU/Dice nhị phân, mask mAP, image-level precision/recall/F1, rồi tổng hợp mean ± SD qua 3 seed. Không dùng test để chọn lại ngưỡng/checkpoint. Ước tính 10–20 phút T4.

Kết quả test: mIoU **0,6898 → 0,6903**, Dice **0,7925 → 0,7928**, mask mAP@50 **0,4883 → 0,4777**, image F1 **0,9950 → 0,9934** (control → treatment, mean trên 3 seed). Tức là không mất mát mIoU/Dice đáng kể, mask mAP giảm khoảng 1,06 điểm %, F1 giảm 0,16 điểm %.

### Kiểm tra look-alike ngoài OSD: DARTIS no_oil

```text
https://colab.research.google.com/github/meirpad/msdi2027-oil-spill/blob/main/notebooks/colab_DARTIS_lookalike_3seeds.ipynb
```

Tải 2.290 ảnh DARTIS `no_oil` (`nw`/`nc`, PANGAEA DOI 10.1594/PANGAEA.980773) và đo false alarm của 6 checkpoint official tại conf 0,10, kèm H1 E03 làm reference. Đây là bộ look-alike ngoài domain, không dùng để train/chọn ngưỡng. Ước tính 10–20 phút T4. Không bắt buộc cho bản nháp nhưng tăng độ thuyết phục về generalization.

Kết quả DARTIS: control **81,79% ± 5,98**, treatment **60,03% ± 10,51**, H1 E03 reference **81,40%**. Treatment giảm trung bình **21,76 điểm %** và cả 3 seed đều giảm, nhưng FPR tuyệt đối vẫn cao và mức giảm nhỏ hơn nhiều so với OSD. Đây là generalization **một phần**; phải ghi rõ giới hạn, không tuyên bố đã giải quyết look-alike nói chung.

## 9. Hình dữ liệu mẫu và kiến trúc

- Notebook CPU: `notebooks/colab_data_samples.ipynb` tạo lưới 6 tile SAR + ground-truth overlay và biểu đồ phân bố diện tích.
- Sơ đồ H1 và quy trình đánh giá đã tạo sẵn tại `07_Results/architecture_figures/` trên Drive; script `src/make_architecture_figure.py`.

## 10. Lưu ý khoa học và giấy phép

- H1 là model cộng đồng **chưa được kiểm chứng độc lập**; metric trong model card là do tác giả báo cáo. Kết quả smoke test không thay thế tái lập đầy đủ.
- Split YOLO có cảnh báo tile cùng scene có thể nằm ở các split khác nhau; ghi rõ hạn chế khi báo cáo.
- H1 weights: **AGPL-3.0**; dataset: **CC BY 4.0**. Nếu phát hành code/trọng số phái sinh, tuân thủ AGPL và ghi công.
- Checkpoint official `yolo26s-seg.pt` thuộc Ultralytics (AGPL-3.0); Refined SOS là CC BY 4.0; OSD/CSIRO là CC BY-SA 4.0; DARTIS là CC BY 4.0. Ghi công đầy đủ khi dùng.
- Pilot gán toàn bộ ảnh OSD `Class_0` là background, nên chỉ đo **image-level false alarm**, không có pixel-level ground truth cho look-alike. OSD `Class_0` gồm cả clean sea và look-alikes, không phải toàn bộ đều khó.
- `Class_1` (có dầu) của OSD không được dùng làm negative. Tập look-alike giữ riêng (200 ảnh ở HNP01/HNP02; 1.000 ảnh ở HNC/HNF/H1-eval) không xuất hiện trong train.
- Chưa chọn giấy phép cho repo này; để **private** cho đến khi nhóm quyết định. Trong buổi test có thể public tạm thời vì repo chỉ chứa code.
- Không đưa dataset, checkpoint, token, API key lên GitHub.

## 11. Kiểm tra local (không cần GPU)

```powershell
cd D:\Research\automated\msdi2027-oil-spill
python -m unittest discover -s tests -v
python -m py_compile src/smoke_eval.py src/metrics.py
```
