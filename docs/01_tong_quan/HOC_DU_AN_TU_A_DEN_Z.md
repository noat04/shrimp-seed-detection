# Học dự án từ A đến Z: kiến trúc, dữ liệu, train, đánh giá, test

Tài liệu này tổng hợp một lần review toàn bộ mã nguồn và tài liệu của dự án (ngày 2026-12-16). Đọc theo thứ tự từ 0 đến 10: mỗi phần dựa trên phần trước. Mọi số liệu lấy từ code, manifest, `results.csv` và báo cáo trong repo. Chỗ nào chưa kiểm chứng được thì ghi rõ.

## 0. Một trang để nhớ

| Câu hỏi | Trả lời ngắn |
|---|---|
| Dự án làm gì? | Phát hiện từng con tôm giống trong ảnh và **đếm** bằng số khung. |
| Công nghệ lõi? | YOLO (Ultralytics), bản đóng gói là YOLO26s, 1 lớp `shrimp-seed`. |
| Cách dùng? | FastAPI `POST /predict`, ảnh gốc và ảnh có khung được lưu lên Cloudinary. |
| Model nào được triển khai? | **`v8_yolo26s_seed0`**, loại A và C, `conf=0,35` (gói `deliverables/AI_SERVICE_integration_v8_yolo26s_seed0.zip`, chạy ONNX theo thesis). `v9_yolo26s_seed2` (`conf=0,30`) là hướng thay thế, chưa triển khai. |
| Dữ liệu từ đâu? | Roboflow gốc, mlpro, Teramina, PL-BABY, ảnh internet tự gán nhãn. |
| Thước đo chính? | **Sai số đếm** = \|đếm − thật\| / thật, không chỉ mAP. |
| Quy tắc vàng? | Chia theo ảnh gốc, 3 seed, chọn `conf` trên valid, không chọn bằng test. |
| Điểm yếu lớn nhất? | Tập đo rất nhỏ, nhãn bên thứ ba chưa duyệt, kết quả phụ thuộc nguồn ảnh. |

## 1. Bài toán và phạm vi

- **Đầu vào:** một ảnh chụp tôm giống (post-larvae) trong bát, chậu hoặc bể.
- **Đầu ra:** số lượng, khung từng con, độ tin cậy, cảnh báo chất lượng ảnh.
- **Quy tắc nhãn:** một khung quanh **vùng đầu và thân sẫm** của mỗi con, không bao râu và đuôi.
- **Vai trò của AI:** hỗ trợ đánh giá, **không thay** việc đếm của kỹ thuật viên. Kết quả AI luôn đi kèm số xác nhận của người dùng.

Các loại ảnh (domain):

| Loại | Mô tả | Cách xử lý dữ liệu |
|---|---|---|
| **A** | Tôm nhỏ, thân sẫm, rất dày (trên 100 con) | Cắt ô 320 px khi train |
| **C** | Cận cảnh, thưa (1 đến 9 con) | Giữ nguyên ảnh |
| **M** (từ v9) | Vừa và dày (từ 10 khung), nguyên ảnh | Không cắt ô |
| **B** | Trong suốt, ruột cam | **Đã bỏ từ v8** (không đủ ảnh) |

Ngoài phạm vi: tôm to, ảnh chụp lại màn hình, tôm xếp nhiều lớp, video.

> Giai đoạn và loài tôm là **giả định của đồ án** (không xác nhận được với trại giống). Phân loại theo đặc điểm nhìn thấy: màu, hình dạng, mật độ, kích thước tương đối.

## 2. Kiến trúc tổng thể

![Hình 1. Kiến trúc tổng thể: dữ liệu, huấn luyện và đánh giá, dịch vụ AI](../so_do/kien_truc_tong_the.png)

Đọc hình từ trái sang phải: **(1) Dữ liệu** được dựng thành `dataset_vN` → **(2) Huấn luyện và đánh giá** cho ra `best.pt`, rồi chọn model → **(3) Dịch vụ AI** nạp model, nhận ảnh qua API và trả số đếm. Ba ô dưới cùng nhắc quy tắc xuyên suốt, các tập giữ riêng không bao giờ train, và công nghệ dùng.

### Luồng xử lý của `/predict`
![Hình 2. Luồng xử lý của POST /predict, kèm các mã lỗi](../so_do/luong_predict.png)

1. Đọc file, kiểm tra ảnh hợp lệ (lỗi → 400).
2. Kiểm tra Cloudinary đã cấu hình chưa (chưa → 503, **trước khi** nạp model).
3. Nạp model (lười, một lần).
4. Suy luận: `tile_size=0` chạy cả ảnh; `tile_size>0` cắt ô chồng nhau, chạy từng ô, cộng offset, gộp trùng bằng NMS theo IoU.
5. Vẽ khung (ảnh có khung vẽ trên **ảnh gốc**, không vẽ từng ô).
6. Upload ảnh gốc, rồi ảnh có khung. Lỗi upload → 502 (kèm cờ `image_saved`).
7. Trả JSON, gồm `photo_warnings` từ `photo_check`.

## 3. Công nghệ và thư viện

| Nhóm | Thư viện | Dùng ở đâu |
|---|---|---|
| Model | `ultralytics` (YOLO), `torch` | Train, suy luận |
| API | `fastapi`, `uvicorn`, `python-multipart` | `ai_service/main.py` |
| Ảnh | `Pillow`, `numpy`, `opencv` | Đọc ảnh, vẽ khung, đo mờ và sáng |
| Lưu trữ | `cloudinary`, `python-dotenv` | Backup ảnh, đọc `.env` |
| Test | `unittest` + `unittest.mock` | `tests/` |

Hai môi trường ảo:

| Venv | ultralytics | Dùng cho |
|---|---|---|
| `.venv` | 8.3.184 | Dựng dataset, chạy test cũ |
| `.venv26` | 8.4.198 (+ torch 2.7.1 CUDA) | Train và chạy YOLO26 (YOLO26 cần 8.4 trở lên) |

## 4. Cấu trúc thư mục

### 4.1 Được git theo dõi (42 file)
| Đường dẫn | Vai trò |
|---|---|
| `ai_service/main.py` | API, cắt ô, gộp NMS, vẽ khung, upload |
| `ai_service/photo_check.py` | Cảnh báo: độ phân giải, mờ, tối, sáng, cỡ tôm, conf thấp, chạm `max_det` |
| `ai_service/cloudinary_config.py` | Đọc credential từ `.env` (thiếu một phần → lỗi khi khởi động) |
| `evaluate_counting.py`, `evaluate_domains.py` | Đo sai số đếm |
| `predict_folder.py` | Chạy thử cục bộ, lưu ảnh có khung, không upload |
| `train_yolo.py` | Script train đời đầu (YOLOv8n) |
| `tests/` | 4 file, 20 test |
| `docs/` | Tài liệu và sơ đồ |

### 4.2 Không nằm trong git (theo `.gitignore`)
| Đường dẫn | Vai trò |
|---|---|
| `dataset_expansion/` | Bộ công cụ dữ liệu: dựng, cắt ô, train, so sánh, chọn `conf`, công cụ vẽ nhãn |
| `dataset_v2` … `dataset_v9`, `dataset_pl_custom_v1` | Các phiên bản dữ liệu |
| `external_mlpro`, `external_plbaby`, `external_teramina`, `external_datasets` | Nguồn ngoài đã lọc |
| `to_label/` | Ảnh chờ nhãn, ảnh internet, ảnh giữ riêng H4 và H8 |
| `train/ valid/ test/` (gốc) | Dataset Roboflow gốc (210, 60, 30 ảnh) |
| `runs/` (738 MB) | Các lần train, script `train_v9_3seeds.py`, các file `compare_*.json` |
| `*.pt`, `*.zip` | Trọng số, gói tích hợp |
| `inspection/`, `recovery/` | Kiểm tra dữ liệu, thư mục cứu hộ (lỡ giải nén) |

> Hệ quả: clone repo từ git **không** có dataset và không có model v8, v9. Chỉ có `best.pt` YOLOv8n cũ.

### 4.3 Cấu trúc sau khi dọn (2026-12-16)
Các mục không còn dùng đã được chuyển (không xóa) vào `_archive/`, gói bàn giao vào `deliverables/`, tài liệu cũ vào `docs/_cu/`.

| Vị trí mới | Gồm |
|---|---|
| `_archive/runs/detect/` | Các lần train cũ: `shrimp_domains_*`, `shrimp_pl_custom_v1`, `shrimp_seed_real_v2`, `v6_*`, `v8_yolov8s_seed0`, `val*` |
| `_archive/` | `dataset_v2` đến `dataset_v7`, `external_datasets`, `recovery`, `inspection`, `yolo11n.pt`, `yolov8s.pt` |
| `_archive/dataset_expansion/` | `run_v2_training.py`, `draft_pending_labels.py`, `domains_spec.json`, `domains_spec_v6.json`, `pending/` |
| `deliverables/` | `AI_SERVICE_integration_v8_yolo26s_seed0.zip` |
| `docs/_cu/` | `PROJECT_STATUS`, `NEXT_STEPS`, `HOW_TO_USE_AND_TEST`, `AI_SERVICE_GUIDE` (số liệu cũ) |

`.gitignore` đã thêm ngoại lệ `!/dataset_expansion/` (trước đó mẫu `/dataset_*/` làm bộ công cụ dựng dữ liệu nằm ngoài git) và bỏ qua `_archive/`, `deliverables/`.

## 5. Nguồn ảnh và giấy phép

| Nguồn | Dùng cho | Giấy phép | Điểm cần nhớ |
|---|---|---|---|
| Roboflow `shrimp-seed-detection` (toan-minh-mshdd) | C | CC BY 4.0 | 300 ảnh 640×640 (stretch). Các split có cùng ảnh nguồn. |
| mlpro (Shrimp larvae detection) | A và C | CC BY 4.0 | Khoảng 85 ảnh điện thoại, 2 ngày, một nơi. Chiếm khoảng 88% loại A. |
| Teramina (PL detection) | A, M, C | MIT | Đã loại ảnh chụp cách valid/test dưới 10 phút. |
| Counting PL-BABY (taikisgroup2) | M, C và tập test | CC BY 4.0 | 6 mẫu (24 ảnh) giữ riêng làm tập thử nguồn mới. |
| Ảnh internet do bạn gán nhãn | A | **Chưa xác minh** | Xem `to_label/SOURCES.json`. Cần ghi rõ nếu công bố. |

## 6. Dataset qua các phiên bản (phần quan trọng nhất)

### 6.1 Quy trình dựng, áp dụng cho mọi bản từ v3
1. **Spec JSON** (`domains_spec_vN.json`) liệt kê domain, tham số `tile`, nguồn, và `split` ghim (nếu có).
2. **Chia theo ảnh gốc** (hash byte, tên trước `.rf.`): mọi mảnh của một ảnh cùng một split. Ảnh trùng byte bị bỏ.
3. **Giữ riêng** cho mỗi domain: `--holdout 5` (test), `--valid 2`, chọn theo xếp hạng hash để lặp lại được.
4. **Cắt ô 320 px** (overlap 0,2) chỉ cho ảnh **train** loại A. Giữ khung nếu còn từ 50% diện tích trong ô. Ảnh test luôn nguyên bản.
5. **Cân bằng** bằng cách lặp file train domain nhỏ (tối đa `--max-repeat`). Từ v8: `--no-balance`.
6. **Kiểm tra** trước khi train: nhãn hợp lệ, khung nằm trong ảnh, không trùng byte giữa các split.

### 6.1b Ví dụ cụ thể: dựng `dataset_v8` từng bước
![Hình 3. Quy trình dựng dataset (ví dụ v8): 5 bước, số liệu thật và cách chia loại A](../so_do/dung_dataset.png)

Hình trên tóm tắt 5 bước; các đoạn dưới giải thích chi tiết từng bước.

Lệnh (spec `domains_spec_v8.json`, seed 0):
```powershell
python dataset_expansion\build_domain_dataset.py --spec dataset_expansion\domains_spec_v8.json --out dataset_v8 --holdout 5 --valid 2 --no-balance --lenient --reviewed
```
Cờ `--reviewed` bắt buộc: chỉ bật sau khi đã duyệt tay nhãn. `--lenient` cho phép domain thiếu ảnh thì không giữ riêng thêm ảnh nào, thay vì báo lỗi.

**Bước 1. Đọc nguồn và gom nhóm (`collect`).** Spec của v8 có 8 nguồn thuộc 2 domain (A, C). Với mỗi nguồn, script:
- gom các file thành **nhóm ảnh gốc**: tên bỏ phần `.rf.<hash>` của Roboflow, nên các bản tăng cường của một ảnh vào chung một nhóm;
- sắp các nhóm theo `sha256(seed:tên nhóm)`, nghĩa là thứ tự **ngẫu nhiên nhưng lặp lại được**;
- bỏ ảnh trùng byte (so `sha256` nội dung file);
- ghi nhận khóa `split` nếu spec ghim nguồn đó vào train, valid hoặc test.

**Bước 2. Chia split cho từng domain (`assign_splits`).** Quy tắc:
1. Nhóm bị ghim thì theo split được ghim.
2. Số ảnh test cần thêm = `--holdout` trừ số ảnh đã ghim vào test. Số valid tính tương tự.
3. Các nhóm không ghim đã xếp theo hash: nhóm đầu vào test, nhóm kế tiếp vào valid, còn lại vào train.

| Domain | Nguồn | Cách chia | Kết quả (ảnh gốc) |
|---|---|---|---|
| A | `real_001`, `real_004` | ghim train | 2 train |
| A | `real_007` | **ghim test** (để có ít nhất 1 ảnh bồn thật trong test) | 1 test |
| A | `A_pl_dense` (13 ảnh) | không ghim: test = 5 − 1 = 4, valid = 2, còn lại train | 4 test, 2 valid, 7 train |
| A | 4 ảnh internet (`new_real`) | ghim train | 4 train |
| A | mlpro A (phần train) | ghim train | 93 train |
| C | Roboflow `train/` và `valid/` | không ghim: test = 5, valid = 2, còn lại train | 5 test, 2 valid, 138 train |
| C | mlpro C (phần train) | ghim train | 291 train |

Cộng lại: **A = 106 train, 2 valid, 5 test; C = 429 train, 2 valid, 5 test.** Hai thư mục Roboflow `train/` và `valid/` chứa các bản tăng cường của cùng một ảnh gốc. Vì nhóm theo tên gốc, chúng được gộp lại và luôn vào chung một split. Đây chính là cách xử lý rủi ro "các split cùng ảnh nguồn" mà README ban đầu cảnh báo.

**Bước 3. Ghi file (`write_item`).**
- **Ảnh test** (mọi domain) và **mọi ảnh loại C**: chép nguyên byte, đặt tên `<domain>__<tên gốc>`.
- **Ảnh loại A ở train và valid**: cắt ô 320 px với lưới `tile_origins` (overlap 0,2, **cùng lưới với service**). Mỗi ô chỉ giữ khung còn nhìn thấy ít nhất 50% diện tích (và rộng, cao từ 2 px). Ô không có khung nào thì bỏ. Ô lưu JPEG chất lượng 95, tên `A__<tên>_x<x0>_y<y0>`.
- Hệ quả: 2 ảnh A trong valid thành **18 ô**, còn 5 ảnh A trong test vẫn là 5 ảnh nguyên bản. Đó là lý do mAP valid cao hơn test nhiều.

**Bước 4. Cân bằng.** v8 dùng `--no-balance` nên không lặp ảnh. (v3 đến v7 lặp file train của domain nhỏ: số lần lặp = `round(kích thước domain lớn nhất / kích thước domain)`, tối đa `--max-repeat`; ví dụ B bị lặp ×8.)

**Bước 5. Ghi kết quả.** Sinh `data.yaml` và `domain_manifest.json` (ghi spec, tham số, và với mỗi file: domain, split, nhóm, nguồn, số khung, lần lặp). Từ manifest tái tạo và kiểm tra được mọi phép chia.

**Kết quả `dataset_v8`:**

| Domain | Nguồn | File train | Khung train |
|---|---|---:|---:|
| A | mlpro | 837 | 28.928 |
| A | `A_pl_dense` | 63 | 2.664 |
| A | `real_001`, `real_004` | 5 | 979 |
| A | 4 ảnh internet | 42 | 1.118 |
| C | Roboflow (`train/` + `valid/`) | 257 | 1.984 |
| C | mlpro | 291 | 1.264 |
| **Tổng train** | | **1.495** | **36.937** |

Valid: 21 file, 521 khung (18 ô A + 3 ảnh C). Test: 15 ảnh nguyên bản, 707 khung (5 A, 10 C). Các số này khớp bảng 4.4 và 4.6 của báo cáo thesis.

**Bước 6. Kiểm tra trước khi train.** `train_reviewed.py --check-only` xác nhận nhãn hợp lệ (lớp 0, tọa độ trong [0,1], khung nằm trong ảnh) và không có ảnh trùng byte giữa các split:
```powershell
python dataset_expansion\train_reviewed.py --data dataset_v8\data.yaml --check-only
```

**Vì sao quy trình thiết kế như vậy**
| Thiết kế | Mục đích |
|---|---|
| Chia theo nhóm ảnh gốc | Không để mảnh hay bản tăng cường của một ảnh nằm ở cả train lẫn test (rò rỉ) |
| Hash cố định theo `seed` | Dựng lại lần sau ra đúng kết quả cũ, so sánh được giữa các phiên bản |
| Ghim `split` trong spec | Giữ ảnh giữ riêng không bị lẫn vào train, và giữ valid, test không đổi giữa v8 và v9 |
| Chỉ cắt ô ảnh train, valid | Test là ảnh nguyên bản để đo đúng cách người dùng chụp |
| Cắt ô cùng lưới với service | Model học đúng kiểu ảnh sẽ gặp khi suy luận theo ô |
| `domain_manifest.json` | Truy vết được mỗi file đến từ đâu, thuộc split nào |

### 6.2 Bảng các phiên bản (số file train sau khi cắt ô và lặp, theo `domain_manifest.json`)

![Hình 4. Số file train qua các phiên bản v3 đến v9, theo domain](../so_do/dataset_qua_cac_ban.png)

| Bản | A | B | C | M | Thay đổi chính |
|---|---:|---:|---:|---:|---|
| v2 | — | — | 210/60/30 ảnh gốc | — | Chưa chia domain. |
| v3 | 26 | 8 | 22 | — | Bắt đầu chia domain. Test A rỗng vì thiếu ảnh. |
| v4 | 68 | 8 | 66 | — | Thêm 13 ảnh PL dày vào A. |
| v5 | 136 | 8 | 257 | — | C dùng toàn bộ train và valid gốc. Mốc 3 seed (401 ảnh). |
| v6 | 220 | 16 | 257 | — | Thêm 5 ảnh internet tự gán nhãn (493 ảnh). |
| v7 | 220 | 4 | 257 | — | Giảm `max-repeat` xuống 2. |
| **v8** | **947** | bỏ | **548** | — | **Bỏ B.** Thêm phần train mlpro. 1.495 file, 36.937 khung. |
| **v9** | 947 | — | 616 | **258** | v8 + PL-BABY + Teramina. 1.821 file, 46.647 khung. |

### 6.3 Thành phần v9 (khớp bảng 4.4 của báo cáo thesis)

| Loại | Nguồn | Số file | Số khung |
|---|---|---:|---:|
| A (ô 320) | mlpro | 837 | 28.928 |
| A (ô 320) | PL dày, ảnh thật cũ, 4 ảnh internet | 110 | 4.761 |
| C | Roboflow gốc | 257 | 1.984 |
| C | mlpro | 291 | 1.264 |
| C (mới) | Teramina 61, PL-BABY 7 | 68 | 447 |
| M (mới, nguyên ảnh) | PL-BABY 99, Teramina 159 | 258 | 9.263 |
| **Tổng** | | **1.821** | **46.647** |

Lưu ý khi viết thesis: cột "Số ảnh" thực chất là số **file/mảnh** sau khi cắt ô, không phải số ảnh gốc.

### 6.4 Quy tắc chống rò rỉ
- `valid` và `test` của v8 và v9 **giống từng byte**, nên so sánh được trực tiếp.
- **Không bao giờ train:** H4, H8 (`to_label/holdout_real`), 22 mảnh `external_mlpro/holdout_review`, 24 ảnh `external_plbaby/test`.
- Lọc nguồn mới (v9): một bản cho mỗi ảnh gốc Roboflow, loại trùng mã ảnh, loại ảnh chụp cách valid/test dưới 10 phút, loại gần trùng bằng dHash (Hamming ≤ 20), gộp lớp `Shrimp-baby` về lớp 0.
- Ảnh train mới gần nhất với ảnh đánh giá có dHash 29, trên ngưỡng 20.
- Còn một rò rỉ nhẹ đã biết: 4 ảnh test C cùng cảnh với ảnh train. Vì vậy có tập "test C bỏ 4 ảnh trùng cảnh" (6 ảnh).

## 7. Cách huấn luyện

![Hình 5. Quy trình huấn luyện: từ dataset_v8 đến best.pt, cấu hình và kết quả ba seed](../so_do/quy_trinh_train.png)

Công cụ: `dataset_expansion/train_reviewed.py` (kiểm tra dataset rồi train), `runs/train_v9_3seeds.py` (chạy 3 seed, tự resume).

| Tham số | Giá trị | Lý do |
|---|---|---|
| Model | `yolo26s.pt` (fine-tune), 1 lớp | Chỉ giữ model này |
| Epoch / batch / imgsz | 60 / 4 / 640 | Batch 8 hết bộ nhớ GPU 4 GB |
| Lật ngang, lật dọc | 0,5 và 0,5 | Ảnh nhìn từ trên xuống, không có hướng cố định |
| Xoay | **Tắt** | Xoay làm khung quanh tôm mảnh bị lỏng |
| HSV, scale, mosaic | 0,015 / 0,5 / 0,4, 0,5, 1,0 (tắt mosaic ở 10 epoch cuối) | Chịu được khác biệt ánh sáng và kiểu ảnh |
| `max_det` | 1000 | Ảnh dày |
| Seed | 0, 1, 2 | Đo độ dao động giữa các lần train |

Quy trình rút ra từ dự án:
- Chạy **3 seed** vì cùng dữ liệu và cấu hình mà sai số loại A có thể dao động 10% đến 24% chỉ do đổi seed.
- Mỗi run mất khoảng 45 đến 62 phút trên GPU RTX 3050 Laptop (4 GB).
- v9 seed 0 bị dừng ở epoch 39 do lỗi cuDNN và được train tiếp từ checkpoint. Seed 1 và 2 chạy một mạch.

### Epoch tốt nhất (đã xác minh)
![Hình 6. Đường học của v8_yolo26s qua 60 epoch: mAP50-95 trên valid (3 seed) và box loss (seed 0)](../so_do/duong_hoc_v8.png)

`results.csv` của v8 seed 0 (60 dòng): epoch tốt nhất là **46** theo fitness của Ultralytics (0,1·mAP50 + 0,9·mAP50-95).

| Epoch | P | R | mAP50 | mAP50-95 |
|---:|---:|---:|---:|---:|
| 46 | 0,920 | 0,919 | 0,962 | 0,430 |
| 60 (cuối) | 0,916 | 0,891 | 0,955 | 0,409 |

Bảng valid trong báo cáo (P 0,918, R 0,917, mAP50 0,962, mAP50-95 0,430) khớp epoch 46. Chênh lệch giữa các epoch lân cận nhỏ (khoảng 0,01), nằm trong nhiễu của valid 21 ảnh. `best.pt` đã bị tước thông tin huấn luyện nên không đọc được epoch trực tiếp từ file trọng số.

## 8. Đánh giá và so sánh

### 8.1 Các chỉ số
- **Sai số tương đối** = \|đếm − thật\| / thật (chỉ tính ảnh có thật > 0).
- **MAE** = sai số tuyệt đối trung bình (số con). **Bias** = trung bình (đếm − thật): dương là đếm dư, âm là đếm thiếu.
- **P/R/F1** với khớp khung IoU ≥ 0,5 (valid), hoặc **tâm khung dự đoán nằm trong khung thật** (H4, H8, mlpro, vì khung gán tay to hơn khung model).
- mAP50 và mAP50-95: phụ, vì thưởng cho khung khít, ít liên quan đến số đếm.

### 8.2 Các tập đo
| Tập | Số ảnh | Ghi chú |
|---|---:|---|
| Valid | 21 | 18 ô A (từ vài ảnh gốc) + 3 ảnh C. Dùng để chọn `conf` và seed. |
| Test | 15 | 5 loại A, 10 loại C, ảnh nguyên bản |
| H4, H8 | 2 | Ảnh ngoài. Đo recall và precision. |
| mlpro giữ riêng | 22 | Số đếm tay **tạm**, một người đếm. Cùng nơi chụp với train nên lạc quan. |
| PL-BABY giữ riêng | 24 | 6 mẫu × 4 ảnh. Nhãn bên thứ ba chưa duyệt. Cùng nguồn với phần train PL-BABY. |

### 8.3 Quy tắc so sánh công bằng
1. Cùng ảnh, cùng `conf`, `imgsz`, cách cắt ô.
2. Mỗi cách có 3 điểm (3 seed): lấy **trung bình** và **khoảng [min..max]**.
3. Chỉ coi là cải thiện thật khi **cả 3 seed** tốt hơn mốc và khoảng không chồng nhau.
4. Chọn `conf` và seed trên **valid**, không dùng test (chọn trên test làm số bị lạc quan).
5. Mỗi vòng chỉ đổi một thứ chính. Không đổi cấu hình giữa hai lần đo.
6. Nhìn ảnh có khung bằng mắt: số đúng có thể che việc bỏ sót bù với đếm thừa.

### 8.4 Kết quả chính
**Thực nghiệm 1, kiến trúc (v5, v6):** YOLOv8s và YOLO26s mỗi bên tốt hơn ở vài phép đo và dao động lớn, nên chưa kết luận được mô hình nào chính xác hơn. Chọn YOLO26s vì các lý do kỹ thuật khác.

**Thực nghiệm 2, mở rộng dữ liệu (YOLO26s):**

| Chỉ số | v5 (3 seed) | v6 (seed 0) | v8 (seed 0) |
|---|---|---|---|
| Test loại A | 22,7% | 16% | 22% |
| Test loại C | 17,3% | 19% | 18% |
| Ảnh ngoài: recall | 44% | 47% | 85% |
| mlpro A | 22% | 19% | 8% |
| mlpro C (đếm dư mỗi ảnh) | 48 con | 86 con | 1,7 con |

Thêm mlpro giúp tìm thêm tôm ở ảnh ngoài và giảm mạnh đếm dư ở ảnh thưa. Test không đổi rõ rệt.

**Thực nghiệm 3, ba seed (v8):** test loại A là 22%, 24% và 10%; test loại C là 18%, 13% và 8%. Seed 0 được dùng vì recall ảnh ngoài cao nhất (85%), không phải vì sai số thấp nhất.

**Thực nghiệm 4, v8 và v9 trên nguồn mới:**

| Tập | v8 seed 0 (conf 0,35) | v9 seed 2 (conf 0,30) |
|---|---|---|
| PL-BABY giữ riêng | 59,0% | **22,4%** |
| Test A | 10,8% | 11,0% |
| Test C | **10,8%** | 13,4% |
| mlpro A | 6,7% | **4,9%** |
| H4 và H8, recall / precision | 0,72 / 0,78 | **0,88 / 0,81** |

So sánh công bằng cùng `conf=0,30`, trung bình 3 seed: PL-BABY giảm từ 48,2% xuống 17,3% (ba seed đều tốt hơn, không chồng nhau). Các tập khác chồng nhau, chưa kết luận được.

**Chọn `conf` trên valid (v9, 3 seed):** 0,25 → 8,9%; **0,30 → 7,1% (bias −0,1)**; 0,35 → 7,9%. v9 chọn seed 2 (sai số valid 5,1%, F1 0,909).

### 8.5 Điều có thể và không thể khẳng định
| Có thể nói | Không thể nói |
|---|---|
| Thêm ảnh cùng kiểu từ nguồn mới giảm mạnh sai số ở kiểu ảnh đó | v9 đúng trên nguồn hoàn toàn lạ |
| v9 không kém v8 trên tập cũ (trong nhiễu seed) | v9 tốt hơn v8 ở mọi loại ảnh |
| `conf=0,30` chọn đúng quy trình | 0,30 là ngưỡng tốt nhất cho ảnh thực tế |
| Sai số dao động khoảng 5% đến 22% tùy nguồn | Có một con số sai số duy nhất đại diện cho model |
| mAP valid không dùng để kết luận chất lượng | `confidence` báo trước được ảnh đếm sai (nó **không** báo được) |

Vì sao mAP valid (0,96) cao hơn nhiều mAP test (0,53 ở v8): valid chủ yếu là ô cắt giống ảnh train, test là ảnh nguyên bản dày hơn.

## 9. Cách test

### 9.1 Unit test (20 test, pass)
Chạy: `python -m unittest discover -s tests -v` (dùng mock Cloudinary, không cần tài khoản).

| File | Kiểm tra |
|---|---|
| `test_cloudinary_predict.py` | Chưa cấu hình → 503; upload thành công; lỗi upload → 502; ảnh hỏng → 400 |
| `test_tiled_counting.py` | Lưới ô (`tile_origins`), loại trùng khung, thứ tự màu RGB/BGR, vẽ khung lên ảnh gốc |
| `test_photo_check.py` | Ảnh tốt không cảnh báo; ảnh nhỏ, tối, mờ; cỡ tôm bất thường; chạm `max_det`; conf thấp |
| `test_confidence_summary.py` | Tóm tắt confidence |

Test **không** đo độ chính xác model và không chạy API với model thật.

### 9.2 Đánh giá độ chính xác
| Script | Làm gì |
|---|---|
| `dataset_expansion/sweep_conf_valid.py` | Quét `conf` 0,15 đến 0,55 trên valid, 3 seed |
| `dataset_expansion/compare_v8_v9.py` | So v8 và v9 trên các tập giữ riêng, ở `conf` 0,25 và 0,35 |
| `dataset_expansion/compare_tile_valid.py` | So nguyên ảnh với cắt ô (IoU, IOS) |
| `evaluate_domains.py` | Sai số đếm theo domain trên ảnh test |
| `evaluate_counting.py` | So các cấu hình suy luận (conf, imgsz, tile) |
| `predict_folder.py` | Chạy thử một thư mục ảnh, lưu ảnh có khung |

### 9.3 Chạy API thử
```powershell
uvicorn ai_service.main:app --host 0.0.0.0 --port 8001
curl.exe -X POST "http://localhost:8001/predict?conf=0.30" -F "file=@duong-dan-anh.jpg"
```
Swagger: `http://localhost:8001/docs`. Health: `/health`.

## 10. Vấn đề đã phát hiện và cách sửa

### 10.1 Đã biết, không sửa (đã chốt triển khai v8, loại A và C)
Các mục này chỉ để biết khi đọc repo. Dự án đã chốt triển khai v8 nên không cần sửa; v9 chỉ là hướng thay thế.

| # | Vấn đề | Vì sao không sửa |
|---|---|---|
| 1 | `DEFAULT_MODEL_PATH` trong `main.py` vẫn trỏ model YOLOv8n cũ, mô tả service vẫn ghi YOLOv8. `evaluate_counting.py` kế thừa. | Gói triển khai v8 có model riêng (`models/best.pt`), nên mặc định trong repo không ảnh hưởng. Khi chạy tay trong repo, đặt biến môi trường `MODEL_PATH`. |
| 2 | `requirements.txt` ghim ultralytics 8.3.184, không load được weights YOLO26 (cần 8.4 trở lên). | Train và đánh giá chạy trong `.venv26` (8.4.198). Khi cài mới cho YOLO26, dùng ultralytics từ 8.4. |
| 3 | `docs/README.md` nhắc gói `AI_SERVICE_integration_v9_yolo26s_seed2.zip` nhưng file này không tồn tại. | v9 không triển khai nên không đóng gói. Chỉ gói v8 có thật (nay ở `deliverables/`). |
| 4 | `conf` mặc định của API là 0,25. | Báo cáo v8 dùng 0,35 (chọn trên test, nên hơi lạc quan). Khi gọi API cần truyền `conf` rõ ràng. |
| 5 | README còn nói 300 ảnh và YOLOv8n; TECHSPEC chưa cập nhật v9; `LABELING_GUIDE.md` hỏng mã hóa (toàn ký tự `?`). | Chưa xử lý, không ảnh hưởng chạy. |

### 10.2 Rủi ro vận hành
- `/predict` là `async` nhưng gọi suy luận đồng bộ, nên một ảnh nặng chặn event loop. Chưa có giới hạn dung lượng upload, xác thực; URL Cloudinary là public.
- Gộp ô bằng IoU, chưa dùng IOS như SAHI (đã thử trong `compare_tile_valid.py`).
- Nhãn PL-BABY và Teramina chưa duyệt tay, quy ước khung (vòng đầu hay cả thân) không đồng nhất giữa các nguồn.

### 10.3 Độ tin cậy kết quả
- Tập đo rất nhỏ: valid 21 ảnh, test 15, H4 và H8 chỉ 2. Việc chọn `conf` và seed dựa trên ít ảnh.
- Khoảng cách valid và test lớn (mAP50 0,955 so với 0,594 ở v9 seed 2).
- Tập PL-BABY giữ riêng cùng nguồn với phần train PL-BABY, nên không phải nguồn hoàn toàn lạ.
- Ảnh internet chưa rõ giấy phép.
- Seed 0 của v9 bị resume. `args.yaml` ghi optimizer AdamW, lr0 0,002, khác dòng "auto" của seed 2. Chưa xác minh resume có đổi optimizer hay không (ảnh hưởng nhỏ vì chọn seed 2).

### 10.4 Dọn dẹp
`run_v2_training.py`, `draft_pending_labels.py`, `train_yolo.py` và thư mục `recovery/` là phần lịch sử. `test_tiled_counting.py` có `unittest.main()` nằm giữa file. Nhiều đoạn code lặp (đọc nhãn, tính sai số) giữa các script đánh giá.

## 11. Chưa kiểm chứng

Các số sau xuất hiện trong báo cáo thesis nhưng **không có trong code hay log đã đọc**:
- Tốc độ suy luận: khoảng 297 ms/ảnh CPU, 39 ms GPU RTX 3050 Laptop.
- Xuất ONNX: số đếm trùng ở 138/138 lần chạy; bộ nhớ 340 đến 450 MB, dưới giới hạn 512 MB của Render.

Cần đo lại hoặc dẫn log trước khi đưa vào bản nộp.

## 12. Lộ trình học nhanh (2 giờ)

| Bước | Đọc | Mục tiêu |
|---|---|---|
| 1 | Phần 0 đến 2 của tài liệu này | Hiểu bài toán và luồng |
| 2 | `ai_service/main.py` (300 dòng) | Hiểu suy luận, cắt ô, upload |
| 3 | `dataset_expansion/build_domain_dataset.py` và `domains_spec_v9.json` | Hiểu cách dựng dữ liệu và chống rò rỉ |
| 4 | `dataset_expansion/train_reviewed.py` | Hiểu cấu hình train |
| 5 | `docs/02_train_danh_gia/QUY_TRINH_TRAIN_VA_DANH_GIA.md` | Hiểu cách so sánh công bằng |
| 6 | `BAO_CAO_MODEL_V8_YOLO26S_SEED0.md`, rồi `BAO_CAO_MODEL_V9_YOLO26S_SEED2.md` | Hiểu số liệu model triển khai (v8), sau đó hướng thay thế (v9) |
| 7 | `tests/` | Hiểu cái gì đã được kiểm thử |
| 8 | `HOI_DAP_BAO_VE.md` | Luyện trả lời bảo vệ |

## 13. Gợi ý trả lời bảo vệ (rút ra từ review)

- **"Sai số bao nhiêu?"** Khoảng 5% đến 22% tùy nguồn ảnh. Không có một con số duy nhất. Nêu cả số tập đo (2 đến 24 ảnh).
- **"Vì sao YOLO26s?"** Kết quả so với YOLOv8s ngang nhau trong nhiễu giữa các seed. Không nói YOLO26s chính xác hơn.
- **"Sao v9 tốt hơn v8 ở PL-BABY?"** Chỉ khẳng định cải thiện rõ ở PL-BABY, và nói thẳng nguồn đó đã có trong train. Các tập khác chưa kết luận.
- **"Sao không tin mAP valid?"** Valid là ô cắt giống train, mAP50 0,96 so với test 0,53.
- **"Chọn `conf` thế nào?"** v8 (bản triển khai) dùng 0,35, chọn trên chính ảnh test nên sai số khoảng 11% là lạc quan. v9 chọn 0,30 trên valid đúng quy trình hơn.
- **"Sao không dùng v9?"** v9 cải thiện rõ chỉ ở PL-BABY (cùng nguồn với dữ liệu train v9, nhãn chưa duyệt tay); các tập cũ ngang v8. Chuyển sang v9 cần xuất ONNX và đối chiếu lại, nên v9 là hướng thay thế.
- **"Có dùng thực tế được không?"** Chỉ hỗ trợ đánh giá. Kết quả AI luôn đi kèm số đếm xác nhận của kỹ thuật viên, và đã có `photo_warnings` để cảnh báo ảnh kém.
