# Kết quả thực nghiệm và minh chứng (mục 4.6.4)

Đo lại ngày 2026-12-17 trên máy RTX 3050 Laptop, ultralytics 8.4.198, ảnh 640 px, `max_det=1000`, không cắt ô (trừ khi ghi khác). Mọi minh chứng nằm trong thư mục `docs/01_tong_quan/minh_chung/`.

## 1. Cách đọc và cách chạy lại

**Sai số đếm** = trung bình của |máy đếm − số thật| / số thật trên các ảnh có tôm. Số thật lấy từ file nhãn; riêng mlpro lấy từ bảng đếm tay tạm.

| Minh chứng | Chứa gì |
|---|---|
| `so_dem_tung_anh.csv` | Số thật và số máy đếm của từng ảnh, từng model, từng ngưỡng |
| `tong_hop.csv` | Sai số trung bình tính lại từ file trên |
| `H4_H8.csv`, `H4_H8_tong_hop.csv` | Recall và precision trên 2 ảnh ngoài |
| `verify_report.json` | Precision, recall, mAP của v8 và v9 |
| `log_train/<model>/` | Cấu hình (`args.yaml`), lịch sử từng epoch (`results.csv`), biểu đồ |
| `anh_test_v8_seed0_conf035/` | 15 ảnh test có khung, kèm số thật và số máy đếm |
| `onnx_so_sanh.csv`, `onnx_tom_tat.txt` | So sánh ONNX với model gốc |
| `ma_bam_model_sha256.txt` | Mã băm của từng file model đã đo |

Lệnh chạy lại, từ thư mục gốc dự án:

```powershell
.\.venv26\Scripts\python.exe dataset_expansion\verify_report.py
.\.venv26\Scripts\python.exe dataset_expansion\export_evidence.py
.\.venv26\Scripts\python.exe dataset_expansion\check_onnx.py --service ..\ChillShrimp_GROUP\AI_SERVICE
```

Lệnh thứ ba cần thêm `onnxruntime==1.20.1`, `fastapi`, `cloudinary`, `python-dotenv`, `python-multipart`.

## 2. Bảng 4.6. Kết quả trên tập valid và test (v8 seed 0)

| Tập đo | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| Valid (21 ảnh) | 0,918 | 0,917 | 0,962 | 0,430 |
| Test (15 ảnh nguyên bản) | 0,674 | 0,710 | 0,528 | 0,173 |

mAP trên valid cao hơn test nhiều, vì valid chủ yếu là các ô cắt giống ảnh train, còn test là ảnh nguyên bản, dày hơn.

**Minh chứng:** đo lại cho đúng cả 8 con số (`verify_report.json`, mục `detection`). Lịch sử train ở `log_train/v8_yolo26s_seed0/results.csv`, epoch tốt nhất là 46.

## 3. Thực nghiệm 1: So sánh YOLOv8s và YOLO26s

**Bảng 4.7. Sai số đếm theo kiến trúc (`conf=0,25`)**

| Dữ liệu | Mô hình | Test loại A | Test loại C | Ảnh ngoài: recall / precision |
|---|---|---:|---:|---|
| v5 | YOLOv8s | 13,7% | 19,3% | 44% / 81% |
| v5 | YOLO26s | 22,7% | 17,3% | 44% / 53% |
| v6 | YOLOv8s | 20% | 32% | 76% / 68% |
| v6 | YOLO26s | 16% | 19% | 47% / 67% |

Mỗi mô hình tốt hơn ở một số phép đo, và chênh lệch giữa các seed lớn, nên chưa kết luận được mô hình nào chính xác hơn. Nhóm chọn YOLO26s vì các lý do ở mục 2.5.3 của báo cáo.

**Số đo lại của seed 0**

| Model | Test A | Test C | Recall | Precision |
|---|---:|---:|---:|---:|
| v5 YOLOv8s | 12,1% | 11,6% | 44,4% | 81,2% |
| v5 YOLO26s | 27,3% | 20,1% | 44,4% | 53,4% |
| v6 YOLOv8s | 19,9% | 32,3% | 76,4% | 67,3% |
| v6 YOLO26s | 16,0% | 19,3% | 47,2% | 66,7% |

**Lưu ý:** hai cột test của v5 trong bảng 4.7 là trung bình 3 seed, lấy từ `TECHSPEC.md` mục 13.4.1. Weights seed 1 và 2 của v5 không còn, nên phần này không đo lại được. Precision của v6 YOLOv8s đo được 67% (bảng ghi 68%).

## 4. Thực nghiệm 2: Mở rộng dữ liệu huấn luyện

**Bảng 4.8. Kết quả YOLO26s qua các bộ dữ liệu (`conf=0,25`)**

| Chỉ số | v5 (401 ảnh) | v6 (493 ảnh, seed 0) | v8 (1.495 ảnh, seed 0) |
|---|---:|---:|---:|
| Test loại A | 22,7% | 16% | 22% |
| Test loại C | 17,3% | 19% | 18% |
| Ảnh ngoài: recall | 44% | 47% | 85% |
| mlpro giữ riêng, loại A | 22% | 19% | 8% |
| mlpro giữ riêng, loại C (đếm dư mỗi ảnh) | 48 con | 86 con | 1,7 con |

Ở cột v5, hai dòng test là trung bình 3 seed; ba dòng còn lại là seed 0.

Thêm dữ liệu mlpro giúp mô hình tìm được nhiều tôm hơn trên ảnh ngoài và giảm mạnh lỗi đếm dư ở ảnh thưa. Kết quả trên tập test không đổi rõ rệt. Phép đo mlpro lạc quan vì cùng nơi chụp với dữ liệu huấn luyện.

**Minh chứng:** `tong_hop.csv` (các dòng `v6_yolo26s_seed0`, `v8_yolo26s_seed0` ở `conf` 0,25). mlpro loại A của v6 đo được 19,5%. Ba dòng cuối của cột v5 khớp với seed 0.

## 5. Thực nghiệm 3: Độ ổn định giữa các lần huấn luyện và chọn ngưỡng

**Bảng 4.9. Kết quả của ba seed, dữ liệu v8 (`conf=0,25`)**

| Chỉ số | Seed 0 | Seed 1 | Seed 2 |
|---|---:|---:|---:|
| Test loại A | 22% | 24% | 10% |
| Test loại C | 18% | 13% | 8% |
| Ảnh ngoài: recall / precision | 85% / 79% | 63% / 77% | 68% / 81% |

Cùng dữ liệu và cấu hình, sai số loại A dao động từ 10% đến 24%. Vì vậy chênh lệch vài phần trăm giữa hai mô hình chưa đủ để kết luận. Seed 0 được dùng có recall cao nhất trên ảnh ngoài, nhưng không có sai số thấp nhất trên test.

Về ngưỡng (mục 2.5.4), `conf=0,35` cho sai số 10,8% ở cả hai loại với seed 0. Con số này lạc quan vì ngưỡng được chọn trên chính tập test.

**Minh chứng:** đo lại khớp cả ba cột (`tong_hop.csv`, `H4_H8_tong_hop.csv`).

**Chi tiết từng ảnh test của v8 seed 0 ở `conf=0,35`**

| Ảnh minh chứng | Loại | Số thật | Máy đếm | Sai số |
|---|---|---:|---:|---:|
| test_A_01.jpg | A | 124 | 172 | 38,7% |
| test_A_02.jpg | A | 109 | 108 | 0,9% |
| test_A_03.jpg | A | 150 | 160 | 6,7% |
| test_A_04.jpg | A | 146 | 142 | 2,7% |
| test_A_05.jpg | A | 121 | 127 | 5,0% |
| test_C_06.jpg | C | 4 | 6 | 50,0% |
| test_C_07.jpg | C | 8 | 8 | 0,0% |
| test_C_08.jpg | C | 3 | 3 | 0,0% |
| test_C_09.jpg | C | 5 | 6 | 20,0% |
| test_C_10.jpg | C | 4 | 4 | 0,0% |
| test_C_11.jpg | C | 12 | 12 | 0,0% |
| test_C_12.jpg | C | 0 | 0 | không tính (không có tôm) |
| test_C_13.jpg | C | 0 | 0 | không tính (không có tôm) |
| test_C_14.jpg | C | 9 | 9 | 0,0% |
| test_C_15.jpg | C | 12 | 10 | 16,7% |

Trung bình loại A là 10,8% trên 5 ảnh. Trung bình loại C là 10,8% trên 8 ảnh, vì 2 ảnh không có tôm không tính được sai số tương đối.

![Ảnh APL_1002: thật 109, máy đếm 108](minh_chung/hinh/vi_du_sat.png)

![Ảnh real_007, trường hợp lệch nhất: thật 124, máy đếm 172](minh_chung/hinh/vi_du_lech.png)

## 6. Thực nghiệm 4: Kiểm tra trên nguồn ảnh mới

Nhóm thử trên bộ Counting PL-BABY [38], gồm 24 ảnh của 6 mẫu không dùng để huấn luyện. Sau đó nhóm thêm 326 ảnh từ PL-BABY và PL Detection [36] để huấn luyện bản v9 (1.821 ảnh).

**Bảng 4.10. So sánh v8 và v9, mỗi mô hình ở ngưỡng riêng**

| Tập đo | v8 seed 0 (`conf` 0,35) | v9 seed 2 (`conf` 0,30) |
|---|---:|---:|
| PL-BABY giữ riêng (24 ảnh) | 59,0% | 22,4% |
| Test loại A | 10,8% | 11,0% |
| Test loại C | 10,8% | 13,4% |
| mlpro loại A | 6,7% | 4,9% |
| Ảnh ngoài: recall / precision | 72% / 78% | 88% / 81% |

**PL-BABY ở cùng ngưỡng 0,30, ba seed**

| Bản | Seed 0 | Seed 1 | Seed 2 | Trung bình |
|---|---:|---:|---:|---:|
| v8 | 55,1% | 39,8% | 49,6% | 48,2% |
| v9 | 11,6% | 17,8% | 22,4% | 17,3% |

Bản v8 đếm thiếu nhiều khi gặp nguồn ảnh mới. Bổ sung ảnh cùng kiểu giảm sai số rõ rệt. Trên các tập cũ, chênh lệch nhỏ hoặc khoảng dao động chồng lên nhau, và mỗi tập chỉ 2 đến 12 ảnh, nên chưa kết luận được. Ảnh PL-BABY dùng để thử cùng nguồn với một phần dữ liệu huấn luyện v9 và nhãn chưa được duyệt tay, nên kết quả này chưa chứng minh v9 đúng trên nguồn hoàn toàn lạ.

**Minh chứng:** đo lại khớp cả 5 dòng (`tong_hop.csv`, `H4_H8_tong_hop.csv`, `so_dem_tung_anh.csv`).

## 7. Thực nghiệm 5: Chuyển mô hình sang ONNX

Bản v8 được xuất sang ONNX để dịch vụ chạy không cần PyTorch. File `best.pt` của dịch vụ trùng mã băm với v8 seed 0.

| Nội dung | Ghi trong báo cáo và README dịch vụ | Đo lại |
|---|---|---|
| Số lần chạy có số đếm trùng model gốc | 138/138 (46 ảnh) | 189/189 (63 ảnh) |
| Lệch tọa độ khung lớn nhất | dưới 0,01 px | 0,010 px |
| Bộ nhớ đỉnh, ảnh 640 px | 340 MB | 191 MB |
| Bộ nhớ đỉnh, ảnh 2048 px | 360 MB | 212 MB |
| Bộ nhớ đỉnh, ảnh cỡ 12 MP | 450 MB | 289 MB (cạnh dài 4000 px) |

Cấu hình đo lại: (`conf` 0,35, không cắt ô), (0,25, không cắt ô), (0,25, cắt ô 320). Cả hai model đi qua cùng hàm `run_detection` của dịch vụ.

**Lưu ý:** script của lần đo 138/138 không được lưu, nên đây là phép đo mới trên bộ ảnh khác. Bộ nhớ đo lại chỉ gồm tiến trình nạp dịch vụ và đếm một ảnh, không chạy máy chủ web, không tải ảnh lên Cloudinary, nên thấp hơn và không so trực tiếp được với số cũ. Cả hai đều dưới giới hạn 512 MB của Render.

**Chạy lại bộ ảnh của lần đo 138/138:** nhật ký chạy ngày 15/11/2026 cho thấy lần đo đó dùng 46 ảnh khác tên (2 ảnh demo, 15 ảnh test và 21 ảnh valid của `dataset_v8`, 8 ảnh khác kích thước). Còn xác định được 39 ảnh, 7 ảnh còn lại không xác định được. Chạy lại 39 ảnh với đúng ba cấu hình cũ: (0,35, không cắt ô), (0,35, cắt ô 320), (0,25, không cắt ô): **117/117** lần chạy trùng số đếm, khung lệch lớn nhất 0,010 px. Minh chứng: `onnx_so_sanh_39anh.csv`, `onnx_tom_tat_39anh.txt` (chạy lại bằng `check_onnx.py --old`).

**Minh chứng:** `onnx_so_sanh.csv`, `onnx_tom_tat.txt`. Mã xuất và chạy ONNX ở `ChillShrimp_GROUP/AI_SERVICE` (`scripts/export_onnx.py`, `app/detector.py`).
