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

Quy trình rút ra từ dự án:
- Chạy **3 seed** vì cùng dữ liệu và cấu hình mà sai số loại A có thể dao động 10% đến 24% chỉ do đổi seed.
- Thời gian mỗi run và giới hạn máy: xem mục 7.5.
- v9 seed 0 bị dừng ở epoch 39 do lỗi cuDNN và được train tiếp từ checkpoint. Seed 1 và 2 chạy một mạch.

### 7.1 Train như thế nào

Dự án không train model từ con số 0 mà **fine-tune**: lấy `yolo26s.pt` đã học ảnh đời thường rồi dạy tiếp để nhận ra tôm, vì dữ liệu ít (khoảng 535 ảnh gốc).

1. **Gán nhãn:** một khung quanh đầu và thân sẫm của mỗi con. Đuôi và râu mảnh hay chồng lên con bên cạnh nên không bao.
2. **Chia tập theo ảnh gốc:** mảnh cắt của cùng một ảnh luôn nằm chung một tập, nếu không điểm sẽ cao giả.
3. **Cắt ô 320 px cho ảnh dày (loại A):** ảnh lớn thu về 640 px thì mỗi con quá nhỏ; cắt ô rồi phóng lên giúp model thấy rõ hơn.
4. **Kiểm tra dữ liệu** bằng `train_reviewed.py`: nhãn đúng định dạng, khung nằm trong ảnh, không trùng ảnh giữa các tập.
5. **Train 60 epoch:** sau mỗi epoch đo trên valid, giữ lại bản tốt nhất (`best.pt`).
6. **Lặp lại với 3 seed** để biết kết quả dao động bao nhiêu do may rủi.

### 7.2 Vì sao chọn các tham số này

**Dự án chủ động chọn:**

| Tham số | Giá trị | Vì sao |
|---|---|---|
| Batch | 4 | Batch 8 làm hết bộ nhớ GPU 4 GB |
| imgsz | 640 | Bằng kích thước lúc đếm thật |
| Epoch | 60 | Bản tốt nhất rơi vào khoảng epoch 34 đến 46 |
| Lật dọc | 0,5 | Ảnh chụp từ trên xuống, tôm nằm hướng nào cũng được |
| Xoay | Tắt | Khung luôn nằm ngang, xoay ảnh làm khung quanh tôm mảnh bị lỏng |
| Độ bão hoà màu | 0,5 (mặc định 0,7) | Đổi màu vừa phải để chịu được ánh sáng khác nhau |
| `max_det` | 1000 (mặc định 300) | Ảnh dày có hàng trăm con |
| Seed | 0, 1, 2 | Đo độ dao động giữa các lần train |

**Giữ mặc định của Ultralytics:** lật ngang 0,5, phóng thu 0,5, mosaic (ghép 4 ảnh, tắt ở 10 epoch cuối), màu h 0,015 và v 0,4, momentum, weight decay, warmup và bộ tối ưu `auto`.

### 7.3 Tài liệu tham khảo cho các tham số

Không có quy tắc nào cho ra đúng những con số này. Tài liệu chỉ ủng hộ **hướng chọn**; giá trị cụ thể đến từ giới hạn máy, đặc điểm ảnh và mặc định của thư viện.

| Tham số | Tài liệu nói gì | Mức ủng hộ |
|---|---|---|
| imgsz 640 | [Ultralytics, mẹo huấn luyện](https://docs.ultralytics.com/yolov5/tutorials/tips_for_best_training_results/): kết quả tốt nhất khi suy luận cùng kích thước đã train; nhiều vật nhỏ thì nên train ở độ phân giải gốc hoặc cao hơn. Về cắt ô: [SAHI](https://arxiv.org/abs/2202.06934) | Tốt |
| Xoay tắt | [Kalra và cộng sự, ICCV 2021](https://arxiv.org/abs/2109.13488): xoay ảnh tạo khung nhãn quá lớn, nhiều trường hợp kém hơn không xoay | Tốt, nguồn mạnh nhất |
| Lật dọc 0,5 | [Ultralytics, tăng cường dữ liệu](https://docs.ultralytics.com/guides/yolo-data-augmentation/): hữu ích khi vật có thể xuất hiện lộn ngược; mặc định 0 | Tốt |
| Mosaic tắt cuối | [YOLOX](https://arxiv.org/abs/2107.08430) tắt mosaic ở 15 epoch cuối; Ultralytics mặc định 10 | Tốt |
| Độ bão hoà 0,5 | Trang tăng cường dữ liệu: mặc định 0,7, để chịu được thời tiết và máy ảnh khác nhau | Yếu, không có nguồn cho số 0,5 |
| Epoch 60 | Ultralytics khuyên bắt đầu với 300, quá khớp thì giảm | Yếu, chỉ dựa vào đường học của dự án |
| Batch 4 | Ultralytics khuyên dùng batch lớn nhất máy cho phép và tránh batch nhỏ | Ngược lời khuyên, do GPU 4 GB |
| `max_det` 1000 | Không tìm được tài liệu khuyến nghị | Lý do thực tế: mặc định 300, ảnh đánh giá đã có tới 254 con |

Trang mẹo huấn luyện viết cho YOLOv5, không phải YOLO26, nên khi trích phải ghi rõ.

**Cần nói đúng khi bảo vệ:**

- Không nói đã tối ưu tham số. Lý do tắt xoay và các giá trị tăng cường là suy luận thiết kế, chưa có thí nghiệm bật/tắt để so.
- Vì `optimizer=auto`, thư viện tự chọn tốc độ học và bỏ qua `lr0 = 0,01` trong cấu hình (hình 5 vẫn ghi số này).
- Epoch tốt nhất chỉ mang tính tương đối, vì valid có 21 ảnh.
- Batch 4: "Giới hạn phần cứng, batch 8 hết bộ nhớ. Nhóm biết batch nhỏ không lý tưởng."
- 60 epoch: "Nhóm fine-tune, bản tốt nhất của v8 rơi ở epoch 42 đến 46, sau đó không tăng thêm."
- Xoay: dẫn bài ICCV 2021. Trang Ultralytics lại nói xoay quan trọng khi vật có nhiều hướng; lật ngang và dọc chỉ bù được một phần.

> Câu trả lời ngắn: "Nhóm fine-tune YOLO26s vì dữ liệu ít. Cấu hình được chọn theo giới hạn GPU 4 GB và đặc điểm ảnh: chụp từ trên xuống, tôm nhỏ và dày. Mỗi cấu hình train 3 lần với seed khác nhau để không kết luận từ một lần may mắn."

### 7.4 Các câu lệnh chạy train

Chạy trong PowerShell, tại thư mục gốc dự án. Train YOLO26 dùng `.venv26` (cần ultralytics từ 8.4).

**1. Dựng dataset.** `dataset_v8` và `dataset_v9` đã có sẵn nên thường bỏ qua. Nếu dựng lại, đổi `--out` sang tên mới để giữ bản cũ.

```powershell
.\.venv\Scripts\python.exe dataset_expansion\build_domain_dataset.py --spec dataset_expansion\domains_spec_v8.json --out dataset_v8_moi --holdout 5 --valid 2 --no-balance --lenient --reviewed
```

**2. Kiểm tra dữ liệu, không train.**

```powershell
.\.venv26\Scripts\python.exe dataset_expansion\train_reviewed.py --data dataset_v8\data.yaml --check-only
```

**3. Train v8 (bản đang triển khai), 3 seed.** Mỗi seed khoảng 48 đến 53 phút trên RTX 3050 Laptop. Tên `v8_lai` để không lẫn với model gốc.

```powershell
foreach ($s in 0,1,2) {
  .\.venv26\Scripts\python.exe dataset_expansion\train_reviewed.py --data dataset_v8\data.yaml --reviewed --model yolo26s.pt --name "v8_lai_seed$s" --epochs 60 --seed $s
}
```

**4. Train v9.** Script bỏ qua seed đã đủ 60 epoch (dự án hiện tại đã đủ), seed dừng giữa chừng thì chạy tiếp từ `last.pt`.

```powershell
.\.venv26\Scripts\python.exe runs\train_v9_3seeds.py
```

**5. Train YOLOv8s để so cho đủ (chưa làm).**

```powershell
foreach ($s in 0,1,2) {
  .\.venv26\Scripts\python.exe dataset_expansion\train_reviewed.py --data dataset_v8\data.yaml --reviewed --model _archive\yolov8s.pt --name "v8_yolov8s_full_seed$s" --epochs 60 --seed $s
}
```

Lưu ý:

- `--reviewed` là bắt buộc khi train, để xác nhận nhãn đã được xem lại.
- Luôn ghi `--model`: mặc định của script là `yolov8s.pt`.
- Mặc định `--epochs` là 100, nên phải ghi `--epochs 60` cho khớp báo cáo.
- `train_yolo.py` ở thư mục gốc là bản thử đầu tiên (YOLOv8n, 30 epoch), không dùng cho v8 hay v9.

### 7.5 Giới hạn của máy train và thời gian train

**Cấu hình máy:**

| Thành phần | Thông số |
|---|---|
| GPU | NVIDIA GeForce RTX 3050 Laptop, **4 GB VRAM** |
| CPU | Intel Core i5-11400H, 6 nhân 12 luồng |
| RAM | 7,8 GB |
| Hệ điều hành | Windows 11 Home Single Language |

**Giới hạn đã gặp và cách xử lý:**

| Giới hạn | Biểu hiện | Cách xử lý |
|---|---|---|
| VRAM 4 GB | Batch 8 hết bộ nhớ GPU với ảnh dày (run `shrimp_domains_v1`) | Giảm còn batch 4, giữ imgsz 640 |
| Máy laptop train liên tục | v9 seed 0 dừng ở epoch 39 do lỗi cuDNN, sau khi máy treo khoảng 2 giờ | Train tiếp từ `last.pt` |
| Chỉ có một GPU | Không chạy song song được | Chạy 3 seed lần lượt |
| Kích thước model | Chỉ dùng bản "s", chưa thử bản lớn hơn | Ghi vào hướng phát triển |

Trong log v9, cột `GPU_mem` của Ultralytics dao động 1,3 đến 2,2 GB ở batch 4. Đây là số ghi theo từng bước, không phải đỉnh sử dụng, nên không suy ra được batch lớn hơn sẽ vừa.

**Thời gian train** (60 epoch, batch 4, imgsz 640, đọc từ cột `time` của `results.csv`):

| Model | Dữ liệu (số file train) | Seed 0 | Seed 1 | Seed 2 |
|---|---:|---:|---:|---:|
| YOLOv8s | v5 (401) | 12,8 phút | | |
| YOLO26s | v5 (401) | 14,4 phút | | |
| YOLOv8s | v6 (493) | 14,9 phút | | |
| YOLO26s | v6 (493) | 17,7 phút | | |
| **YOLO26s** | **v8 (1.495)** | **48,4 phút** | **48,4 phút** | **53,0 phút** |
| YOLO26s | v9 (1.821) | 76,8 phút (bị dừng rồi train tiếp) | 63,0 phút | 61,7 phút |

- v8, 3 seed: tổng khoảng **2 giờ 30 phút**, trung bình khoảng 0,8 phút mỗi epoch.
- v9 mỗi epoch khoảng 1 phút.
- 76,8 phút của v9 seed 0 là tổng hai đoạn train, không tính thời gian máy treo.
- Thời gian phụ thuộc tải máy lúc chạy, nên chỉ dùng để ước lượng.

> Câu trả lời khi bảo vệ: "Nhóm train trên laptop RTX 3050 4 GB. Giới hạn chính là bộ nhớ GPU nên dùng batch 4 và model cỡ nhỏ. Mỗi lần train bản v8 mất khoảng 50 phút, ba seed khoảng 2 giờ rưỡi."

### 7.6 Vì sao thời gian train khác nhau giữa các lần

Máy train **không đổi** ở mọi lần (cùng máy, cùng 4 GB VRAM). Cái khác nhau là khối lượng việc và điều kiện lúc chạy.

| Nguyên nhân | Ví dụ trong dự án |
|---|---|
| **Số ảnh train** (ảnh hưởng nhiều nhất) | v5 có 401 file, mất khoảng 14 phút; v8 có 1.495 file, mất 48 phút; v9 có 1.821 file, mất 62 phút |
| **Số con trong ảnh** | Ảnh dày có nhiều khung phải tính hơn. v9 nhiều hơn v8 22% số file, 26% số khung và lâu hơn khoảng 28% |
| **Kiến trúc model** | Cùng dữ liệu, YOLO26s lâu hơn YOLOv8s: v5 là 14,4 so với 12,8 phút, v6 là 17,7 so với 14,9 phút |
| **Thiết bị** | Các bản đầu train bằng CPU: `shrimp_seed_real_v2` mất 75 phút dù dữ liệu nhỏ. Dùng GPU thì nhanh hơn nhiều |
| **Sự cố** | v9 seed 0 bị lỗi cuDNN, phải train tiếp, tổng 77 phút |
| **Tải máy lúc chạy** | v8 seed 2 mất 53 phút, seed 0 và 1 mất 48 phút dù cùng dữ liệu và cấu hình. Nguyên nhân là suy đoán (tải máy hoặc nhiệt độ laptop), log không ghi |

**Bộ nhớ GPU:** lỗi hết bộ nhớ ở batch 8 xảy ra với ảnh dày. Ảnh càng nhiều con thì mỗi batch càng tốn bộ nhớ.

**Cấu hình giữa các lần train cũng khác nhau:** các bản đầu dùng batch 8 hoặc 30 đến 100 epoch vì đang thử nghiệm. Từ v5 trở đi giữ cố định 60 epoch và batch 4 để so sánh công bằng.

> Câu trả lời khi bảo vệ: "Máy train không đổi. Thời gian khác nhau chủ yếu do lượng dữ liệu tăng qua các phiên bản, từ khoảng 400 lên 1.800 file, nên mỗi epoch lâu hơn."

### 7.7 Vì sao train với 3 seed

Train cùng dữ liệu, cùng cấu hình mà chỉ đổi seed thì kết quả vẫn khác nhau đáng kể. Nếu train một lần, không biết model tốt lên thật hay chỉ do may.

**Seed** là con số khởi tạo cho các bước ngẫu nhiên khi train: trọng số ban đầu của phần model học mới, thứ tự đưa ảnh vào và cách tăng cường dữ liệu (lật, ghép, đổi màu).

**Bằng chứng từ dự án (v8, `conf=0,25`):**

| Chỉ số | Seed 0 | Seed 1 | Seed 2 |
|---|---:|---:|---:|
| Sai số đếm loại A | 22% | 24% | **10%** |
| Sai số đếm loại C | 18% | 13% | **8%** |
| Recall ảnh ngoài | **85%** | 63% | 68% |
| mAP50-95 trên valid | 0,430 | 0,428 | 0,424 |

- Sai số loại A chênh hơn hai lần chỉ vì đổi seed.
- Không seed nào tốt nhất ở mọi mặt: seed 2 đếm test tốt nhất, seed 0 tìm được nhiều tôm nhất trên ảnh ngoài.
- mAP trên valid gần như bằng nhau, nên nhìn mAP không thấy được sự khác biệt khi đếm.

**Dùng 3 seed để so sánh:** chỉ coi là cải thiện thật khi cả 3 seed của bản mới đều tốt hơn và hai khoảng dao động không chồng nhau. Ví dụ trên 24 ảnh PL-BABY (`conf=0,30`):

| Bản | Seed 0, 1, 2 | Trung bình |
|---|---|---:|
| v8 | 55,1%, 39,8%, 49,6% | 48,2% |
| v9 | 11,6%, 17,8%, 22,4% | **17,3%** |

Seed tệ nhất của v9 vẫn hơn seed tốt nhất của v8, nên kết luận được. Ở các tập khác chênh lệch nhỏ hoặc chồng nhau, nên chưa kết luận.

**Vì sao là 3 mà không phải 5 hay 10:** mỗi lần train mất 48 đến 63 phút, nên 3 là mức cân bằng giữa thời gian và độ tin cậy. Đây là lựa chọn của dự án, không phải quy tắc bắt buộc. Ba lần vẫn ít về thống kê, và các tập test cũng nhỏ.

> Câu trả lời khi bảo vệ: "Kết quả train có yếu tố ngẫu nhiên: cùng cấu hình mà sai số loại A dao động từ 10% đến 24%. Nhóm train 3 seed để báo cáo trung bình và khoảng dao động, tránh kết luận từ một lần may mắn."

### 7.8 Mỗi seed khác gì, và quan hệ với ngưỡng

**Seed làm thay đổi ba thứ ngẫu nhiên:**

| Cái thay đổi | Nghĩa là gì |
|---|---|
| Trọng số ban đầu của phần học mới | Model gốc nhận 80 loại vật, ở đây chỉ còn 1 loại (tôm), nên lớp phân loại được khởi tạo lại ngẫu nhiên |
| Thứ tự đưa ảnh vào | Mỗi epoch ảnh được xáo trộn khác nhau, mỗi batch gồm 4 ảnh khác nhau |
| Tăng cường dữ liệu | Ảnh nào bị lật, ghép với ảnh nào, đổi màu và phóng thu bao nhiêu |

**Giữ nguyên:** bộ ảnh và cách chia train, valid, test; trọng số gốc `yolo26s.pt`; 60 epoch, batch 4, imgsz 640 và các tham số còn lại. Số seed không mang ý nghĩa gì: seed 2 không tốt hơn seed 0 vì là số 2.

**Trong v8, ở `conf=0,25`** (độ lệch là số con đếm dư (+) hoặc thiếu (−) trung bình mỗi ảnh):

| Phép đo | Seed 0 | Seed 1 | Seed 2 |
|---|---:|---:|---:|
| Test loại A: sai số | 21,6% | 23,6% | **10,2%** |
| Test loại A: độ lệch | +28,4 | +31,2 | +11,4 |
| Test loại C: sai số | 18,1% | 12,8% | **8,3%** |
| mlpro loại A: độ lệch | +8,5 | +6,9 | −7,9 |
| PL-BABY (nguồn mới): sai số | 53,5% | **32,2%** | 39,4% |
| Ảnh ngoài H4, H8: recall | **85%** | 63% | 68% |
| Ảnh ngoài H4, H8: precision | 79% | 77% | 81% |

- Seed 0 tìm được nhiều tôm nhất trên ảnh ngoài, nhưng đếm dư trên test loại A.
- Seed 1 cũng đếm dư ở loại A, nhưng tốt nhất trên PL-BABY.
- Seed 2 tốt nhất trên test cũ, nhưng đếm thiếu trên mlpro.

**Seed và ngưỡng là hai thứ tách biệt:**

| | Seed | Ngưỡng tin cậy (`conf`) |
|---|---|---|
| Dùng lúc nào | Khi train | Khi đếm (model đã train xong) |
| Ai quyết định | Đặt trước khi train: 0, 1, 2 | Tự chọn lúc gọi, đổi bao nhiêu lần cũng được |
| Đổi nó thì | Ra một model khác | Cùng model, giữ lại nhiều hay ít khung |

Mỗi khung model dự đoán có một điểm tin cậy; ngưỡng là mức lọc, khung dưới mức đó thì bỏ. Vì mỗi seed ra một model khác, điểm tin cậy cũng hơi khác, nên ngưỡng cho kết quả tốt nhất có thể khác nhau:

| Sai số test loại A | `conf` 0,25 | `conf` 0,30 | `conf` 0,35 |
|---|---:|---:|---:|
| Seed 0 | 21,6% | 14,8% | **10,8%** |
| Seed 1 | 23,6% | 14,4% | **11,3%** |
| Seed 2 | **10,2%** | 11,1% | 13,5% |

Seed 0 và 1 hợp với 0,35, còn seed 2 hợp với 0,25 (chỉ xét ba mức này). Ở test loại C, thứ hạng cũng đổi: tại 0,35 seed 0 là 10,8%, seed 1 là 14,8%, seed 2 là 15,5%.

- Bản triển khai là **v8 seed 0 với `conf=0,35`**, một cặp được chọn cùng nhau. Đổi seed hay train lại thì phải chọn lại ngưỡng.
- Mặc định của API là 0,25, nên khi gọi phải truyền `conf=0.35`.
- Không nói "seed 0 là seed tốt nhất": nó tốt ở ngưỡng 0,35 trên test, mà ngưỡng này được chọn trên chính tập đó.

> Câu trả lời khi bảo vệ: "Seed quyết định model train ra, còn ngưỡng là mức lọc khi đếm. Hai thứ tách biệt, nhưng mỗi model có ngưỡng phù hợp riêng, nên ngưỡng được chọn đi cùng model triển khai."

### 7.9 Chi tiết từng seed khác nhau ở đâu (v8)

Cùng dữ liệu và cấu hình nhưng mỗi seed đi một con đường khác khi train. Khác biệt chủ yếu là **mức độ tự tin** khi khoanh, nên đếm nhiều ít khác nhau, nhất là ở vài ảnh dày.

**Số đếm từng ảnh loại A (`conf=0,25`):**

| Ảnh | Số thật | Seed 0 | Seed 1 | Seed 2 |
|---|---:|---:|---:|---:|
| real_007 | 124 | 193 | 206 | 182 |
| APL_1002 | 109 | 110 | 112 | 106 |
| APL_940 | 150 | 192 | 200 | **151** |
| APL_930 | 146 | 154 | 156 | 147 |
| APL_928 | 121 | 143 | 132 | **121** |
| **Tổng** | **650** | 792 | 806 | 707 |

- Ảnh dễ thì ba seed gần như nhau (APL_1002: 106 đến 112).
- Ảnh khó thì tách ra: ở APL_940, seed 2 đếm 151, seed 0 và 1 đếm dư 42 và 50.
- real_007 cả ba đều đếm dư nhiều, nên đây là vấn đề chung. Nhãn ảnh này khoanh khung to hơn quy ước, có thể là một phần nguyên nhân.

**Khác nhau ở điểm tin cậy:**

| Trên 5 ảnh loại A | Seed 0 | Seed 1 | Seed 2 |
|---|---:|---:|---:|
| Số khung từ 0,25 trở lên | 792 | 806 | 707 |
| Trong đó sát ngưỡng (0,25 đến 0,35) | 83 | **119** | **49** |
| Tổng đếm khi nâng ngưỡng lên 0,35 | 709 | 687 | 658 |

Seed 1 có nhiều khung "lưng chừng" nhất nên nhạy với ngưỡng nhất; seed 2 ít nhất nên ổn định nhất và đếm ít nhất.

**Tóm tắt:**

| Seed | Đặc điểm | Điểm yếu |
|---|---|---|
| 0 (triển khai) | Tìm tôm ảnh ngoài tốt nhất (recall 85%); ở 0,35 test tốt nhất | Ở 0,25 đếm dư rõ |
| 1 | Tốt nhất trên PL-BABY (nguồn mới) | Đếm dư nhiều nhất ở 0,25, nhạy ngưỡng |
| 2 | Đếm test tốt nhất ở 0,25, ổn định theo ngưỡng | Ở 0,35 đếm thiếu ở ảnh dày (APL_940: 129 trên 150) |

**Cẩn thận với tổng số:** ở 0,35, seed 2 có tổng 658, sát 650 nhất, nhưng sai số từng ảnh lại cao nhất (13,5%), vì ảnh dư và ảnh thiếu bù nhau. Phải tính sai số từng ảnh.

**Giới hạn:** các số trên cho thấy các seed khác nhau ở đâu, không giải thích được vì sao seed 2 dè dặt hơn (kết quả ngẫu nhiên của quá trình train). Chỉ so số khung, chưa soi từng khung đúng hay sai.

### 7.10 Bảng gộp kết quả 3 seed của v8

| v8 YOLO26s | Seed 0 (triển khai) | Seed 1 | Seed 2 |
|---|---:|---:|---:|
| Epoch tốt nhất | 46 | 42 | 46 |
| Precision (valid) | 0,920 | 0,936 | 0,931 |
| Recall (valid) | 0,919 | 0,903 | 0,903 |
| mAP50 (valid) | 0,962 | 0,969 | 0,955 |
| mAP50-95 (valid) | 0,430 | 0,428 | 0,424 |
| Thời gian train | 48 phút | 48 phút | 53 phút |
| Test A, sai số (`conf=0,25`) | 21,6% | 23,6% | 10,2% |
| Test C, sai số (`conf=0,25`) | 18,1% | 12,8% | 8,3% |
| Test A, sai số (`conf=0,35`) | 10,8% | 11,3% | 13,5% |
| Test C, sai số (`conf=0,35`) | 10,8% | 14,8% | 15,5% |
| Ảnh ngoài H4, H8: recall / precision (`conf=0,25`) | 85% / 79% | 63% / 77% | 68% / 81% |

- Chỉ số valid là số ở epoch tốt nhất, đọc từ `results.csv`. Đo lại bằng `model.val` với seed 0 ra 0,918 / 0,917 / 0,962 / 0,430.
- Sai số đếm đo lại ngày 2026-12-17 bằng `verify_report.py` (mục 9.4).
- Test chỉ có 5 ảnh loại A và 10 ảnh loại C, nên chênh lệch vài điểm chưa nói lên seed nào tốt hơn.

### 7.11 Fine-tune được dùng ở đâu và như thế nào

Fine-tune nằm ở một chỗ: `dataset_expansion/train_reviewed.py` (dòng 94), khi chạy với `--model yolo26s.pt`. Dạng rút gọn:

```python
YOLO("yolo26s.pt").train(data="dataset_v8/data.yaml", epochs=60, batch=4, imgsz=640, ...)
```

- `YOLO("yolo26s.pt")` nạp model **đã học sẵn** trên 80 loại vật đời thường (người, xe đạp, ô tô…), không có tôm. Trong script, tên file model lấy từ tham số `--model`.
- `.train(data=...)` cho model đó học tiếp trên ảnh tôm. Chính việc nạp file `.pt` thay vì dựng model rỗng làm nên fine-tune.

**Bên trong diễn ra thế nào:**

| Bước | Dòng trong log | Nghĩa là |
|---|---|---|
| 1. Đổi số lớp | `Overriding model.yaml nc=80 with nc=1` | Từ 80 loại vật xuống còn 1 loại: tôm |
| 2. Chuyển trọng số | `Transferred 696/708 items` | Giữ lại 696 trên 708 phần trọng số đã học; 12 phần còn lại khởi tạo mới, chủ yếu do số lớp thay đổi |
| 3. Học tiếp | `freeze: null` trong `args.yaml` | Không đóng băng tầng nào, toàn bộ model được cập nhật trong 60 epoch |

Hai dòng log lấy từ lần train v9 seed 1 (`_archive/runs/v9_logs`), vì log của v8 không còn. Hai bản dùng cùng model gốc và cùng script.

**Vì sao làm vậy:** model gốc đã biết nhận cạnh, góc, hình khối và phân biệt vật với nền. Nó chỉ cần học thêm con tôm trông thế nào, nên vài trăm ảnh gốc là đủ để ra kết quả dùng được.

Dự án **không so sánh** với train từ đầu, nên chỉ nói fine-tune là lựa chọn hợp lý khi dữ liệu ít, không nói đã chứng minh nó tốt hơn.

> Câu trả lời khi bảo vệ: "Em nạp `yolo26s.pt` đã học sẵn 80 loại vật, đổi đầu ra thành 1 lớp là tôm, rồi train tiếp toàn bộ model trên dữ liệu của em trong 60 epoch, không đóng băng tầng nào."

### 7.12 File `.pt`: xuất ra thế nào và chứa gì

**Cách file được tạo.** Dự án không có code xuất file riêng. Ultralytics tự ghi khi chạy `.train()`, vào `runs/detect/<tên run>/weights/`:

1. Sau mỗi epoch, ghi đè `last.pt` (bản mới nhất).
2. Nếu epoch đó có điểm trên valid cao nhất từ trước đến lúc đó, ghi thêm vào `best.pt`.
3. Train xong thì làm gọn hai file: bỏ phần chỉ dùng để train (optimizer, EMA) và lưu trọng số ở dạng số thực 16 bit.

| File (v8 seed 0) | Là epoch | mAP50-95 valid |
|---|---|---:|
| `best.pt` | 46 (tốt nhất) | 0,430 |
| `last.pt` | 60 (cuối) | 0,409 |

**File `.pt` chứa gì** (mở trực tiếp `best.pt` của v8 seed 0):

| Phần | Nội dung |
|---|---|
| `model` | Cấu trúc mạng và trọng số: 9.948.638 tham số, 708 mảng số |
| Tên lớp | `{0: 'shrimp-seed'}` |
| `train_args` | Cấu hình đã train: imgsz 640, 60 epoch, batch 4, seed 0, đường dẫn dữ liệu |
| `train_metrics` | Precision 0,920, recall 0,919, mAP50 0,962, mAP50-95 0,430 |
| `train_results` | Lịch sử từng epoch (thời gian, loss) |
| `date`, `version` | 08/11/2026, Ultralytics 8.4.198 |

**Không chứa** ảnh train, nhãn hay ngưỡng `conf`. Ngưỡng 0,35 phải truyền vào khi đếm.

Dung lượng khoảng 20,4 MB, vì gần 10 triệu tham số × 2 byte.

**Đóng gói:** gói `deliverables/AI_SERVICE_integration_v8_yolo26s_seed0.zip` chứa `models/best.pt`. Trong dự án này không có file `.onnx` nào.

> Câu trả lời khi bảo vệ: "Sau khi train, Ultralytics tự lưu `best.pt` là bản tốt nhất trên valid. File gồm cấu trúc mạng, trọng số, tên lớp và thông tin lần train; không chứa ảnh hay ngưỡng đếm."

### 7.13 "1 lớp" nghĩa là gì

**Lớp (class)** là loại vật mà model được dạy để nhận ra. Ở đây chỉ có một loại là tôm giống, tên `shrimp-seed`.

| Model | Số lớp | Với mỗi khung, model trả lời |
|---|---:|---|
| `yolo26s.pt` gốc | 80 | Đây là người, xe đạp, ô tô… (chọn 1 trong 80) |
| Model của dự án | 1 | Đây là tôm, với độ tin cậy bao nhiêu |

Ví dụ một khung model trả về:

```text
lớp: shrimp-seed | độ tin cậy: 0,82 | vị trí: (526, 457) đến (587, 504)
```

Những gì không phải tôm (bọt, vết bẩn, mép tô) không được coi là một loại khác. Chúng là **nền**, và model học cách không khoanh. Số đếm là số khung tôm có độ tin cậy từ ngưỡng trở lên (bản triển khai: 0,35).

**Chỗ dễ nhầm:**

- "1 lớp" không phải là "1 con". Một ảnh có thể có hàng trăm khung, cùng thuộc lớp tôm.
- "Lớp" ở đây không phải "tầng" (layer) của mạng nơ-ron. Model có rất nhiều tầng; "1 lớp" là 1 loại vật.
- Loại A và loại C không phải là lớp. Đó là cách chia **ảnh** (dày hay thưa); trong cả hai loại model chỉ tìm một lớp là tôm.

Trong tệp nhãn, số `0` đầu mỗi dòng là mã của lớp duy nhất đó.

> Câu trả lời khi bảo vệ: "Bài toán chỉ cần đếm tôm giống, không phân loại loài hay giai đoạn, nên em dùng một lớp. Vì không có trại giống xác nhận loài và tuổi PL, em cũng không có cơ sở để gán nhiều lớp."

### Epoch tốt nhất (đã xác minh)
![Hình 6. Đường học của v8_yolo26s qua 60 epoch: mAP50-95 trên valid (3 seed) và box loss (seed 0)](../so_do/duong_hoc_v8.png)

`results.csv` của v8 seed 0 (60 dòng): epoch tốt nhất là **46** theo fitness của Ultralytics (0,1·mAP50 + 0,9·mAP50-95).

| Epoch | P | R | mAP50 | mAP50-95 |
|---:|---:|---:|---:|---:|
| 46 | 0,920 | 0,919 | 0,962 | 0,430 |
| 60 (cuối) | 0,916 | 0,891 | 0,955 | 0,409 |

Bảng valid trong báo cáo (P 0,918, R 0,917, mAP50 0,962, mAP50-95 0,430) khớp epoch 46. Chênh lệch giữa các epoch lân cận nhỏ (khoảng 0,01), nằm trong nhiễu của valid 21 ảnh. Trong `best.pt`, ô `epoch` bị đặt thành −1 sau khi làm gọn file, nhưng chỉ số lưu kèm khớp epoch 46 (mục 7.12).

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

| Chỉ số (`conf=0,25`) | v5 (test: 3 seed; còn lại: seed 0) | v6 (seed 0) | v8 (seed 0) |
|---|---|---|---|
| Test loại A | 22,7% | 16% | 22% |
| Test loại C | 17,3% | 19% | 18% |
| Ảnh ngoài: recall | 44% | 47% | 85% |
| mlpro A | 22% | 19% | 8% |
| mlpro C (đếm dư mỗi ảnh) | 48 con | 86 con | 1,7 con |

Thêm mlpro giúp tìm thêm tôm ở ảnh ngoài và giảm mạnh đếm dư ở ảnh thưa. Test không đổi rõ rệt.

**Thực nghiệm 3, ba seed (v8, `conf=0,25`):** test loại A là 22%, 24% và 10%; test loại C là 18%, 13% và 8%. Seed 0 được dùng vì recall ảnh ngoài cao nhất (85%), không phải vì sai số thấp nhất.

**Thực nghiệm 4, v8 và v9 trên nguồn mới:**

| Tập | v8 seed 0 (conf 0,35) | v9 seed 2 (conf 0,30) |
|---|---|---|
| PL-BABY giữ riêng | 59,0% | **22,4%** |
| Test A | 10,8% | 11,0% |
| Test C | **10,8%** | 13,4% |
| mlpro A | 6,7% | **4,9%** |
| H4 và H8, recall / precision | 0,72 / 0,78 | **0,88 / 0,81** |

So sánh công bằng cùng `conf=0,30`, trung bình 3 seed: PL-BABY giảm từ 48,2% xuống 17,3% (ba seed đều tốt hơn, không chồng nhau). Các tập khác chênh nhỏ hoặc chồng nhau, chưa kết luận được (test A xem mục 9.4).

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
| `dataset_expansion/verify_report.py` | Đo lại các bảng 4.4 đến 4.10 của báo cáo (mục 9.4) |

### 9.3 Chạy API thử
```powershell
uvicorn ai_service.main:app --host 0.0.0.0 --port 8001
curl.exe -X POST "http://localhost:8001/predict?conf=0.30" -F "file=@duong-dan-anh.jpg"
```
Swagger: `http://localhost:8001/docs`. Health: `/health`.

### 9.4 Kiểm tra lại số liệu mục 4.6 của báo cáo (đo ngày 2026-12-17)

**Dữ liệu kiểm tra**

| Tập | Số ảnh | Số con (khung) | Nằm ở | Vai trò |
|---|---:|---:|---|---|
| Valid | 21 (18 loại A, 3 loại C) | 521 | `dataset_v8/valid` (v9 giống hệt) | Chỉ số P, R, mAP |
| Test loại A | 5 | 650 | `dataset_v8/test` | Sai số đếm |
| Test loại C | 10 | 57 | `dataset_v8/test` | Sai số đếm |
| Test C bỏ 4 ảnh trùng cảnh train | 6 | 45 | tập con của test C | Đối chiếu rò rỉ |
| mlpro giữ riêng loại A | 10 | 1.249 | `external_mlpro/holdout_review` | Sai số đếm (số đếm tạm) |
| mlpro giữ riêng loại C | 12 | 51 | `external_mlpro/holdout_review` | MAE, đếm dư (số đếm tạm) |
| PL-BABY giữ riêng | 24 | 1.112 | `external_plbaby/test` | Nguồn mới |
| H4 và H8 | 2 | 72 | `to_label/holdout_real` | Recall, precision trên ảnh ngoài |

Số đúng của test và PL-BABY là số dòng trong file nhãn. Số đúng của mlpro là cột `agreed_count`, nếu trống thì `hand_count_person1`, trong `review_template.csv`.

**Cách kiểm tra**

```powershell
.\.venv26\Scripts\python.exe dataset_expansion\verify_report.py
```

Kết quả ghi vào `runs/verify_report.json`. Model v5 và v6 được đọc từ `_archive/runs/detect`, nên cần giữ thư mục đó.

| Phép đo | Cách tính |
|---|---|
| Thành phần dữ liệu | Đếm file và khung theo `domain_manifest.json` và file nhãn |
| Đếm | `imgsz=640`, `max_det=1000`, cả ảnh (không cắt ô). Sai số = trung bình \|đếm − thật\| / thật |
| H4 và H8 | Một khung đúng khi tâm khung dự đoán nằm trong khung thật |
| P, R, mAP | `model.val` trên tập `val` và `test` |
| Tốc độ | 15 ảnh test, lặp 3 lần, tính trọn lệnh `predict` (PyTorch, không phải ONNX) |

**Kết quả đối chiếu**

| Bảng | Nội dung | Kết quả đo lại |
|---|---|---|
| 4.4 | Thành phần dữ liệu | **Khớp**: 837, 68, 42, 257, 291; tổng 1.495 file, 36.937 khung; valid 521 khung, test 707 khung |
| 4.5 | Cấu hình | **Khớp** `args.yaml`; 9.948.638 tham số; epoch 46 |
| 4.6 | Valid và test (v8 seed 0) | **Khớp**: 0,918 / 0,917 / 0,962 / 0,430 và 0,674 / 0,710 / 0,528 / 0,173 |
| 4.7 | YOLOv8s và YOLO26s | Khớp, trừ precision v6 YOLOv8s đo được **67%** (báo cáo 68%). Cột test của v5 là trung bình 3 seed, chỉ đo lại được seed 0 |
| 4.8 | v5, v6, v8 | Khớp. mlpro A của v6 đo được 19,5%. Cần sửa tiêu đề cột v5 (xem dưới) |
| 4.9 | Ba seed v8 | **Khớp** ở `conf=0,25` |
| 4.10 | v8 seed 0 và v9 seed 2 | **Khớp** cả 5 dòng. PL-BABY 3 seed ở 0,30: 48,2% và 17,3% |
| Đoạn chữ | Tốc độ suy luận | **Không khớp**: đo được CPU 122 đến 134 ms, GPU 22 đến 25 ms (báo cáo ghi 297 ms và 39 ms) |

Số đo seed 0 của v5 (A / C / recall / precision): YOLOv8s 12,1% / 11,6% / 44% / 81%; YOLO26s 27,3% / 20,1% / 44% / 53%. Trung bình 3 seed của v5 (13,7% / 19,3% và 22,7% / 17,3%) lấy từ TECHSPEC mục 13.4.1; weights seed 1 và 2 không còn trong dự án.

**Nên sửa trong báo cáo**

1. **Ghi ngưỡng cho bảng 4.7, 4.8, 4.9:** cả ba đo ở `conf=0,25`. Báo cáo không ghi, trong khi bảng 4.10 và đoạn về ngưỡng dùng 0,35, nên dễ bị hỏi vì sao test loại A lúc 22% lúc 10,8%.
2. **Bảng 4.8, cột "v5 (401 ảnh, 3 seed)":** chỉ hai dòng test là trung bình 3 seed. Ba dòng còn lại (recall 44%, mlpro 22% và 48 con) là của seed 0.
3. **Tốc độ suy luận:** ghi "khoảng 125 ms mỗi ảnh trên CPU và 23 ms trên GPU RTX 3050 Laptop (PyTorch, ảnh 640, đo trên 15 ảnh test)". Con số 297 ms và 39 ms có trong báo cáo model v8, là một lần đo đơn lẻ; lần đo này không lặp lại được.
4. **Câu "trên các tập cũ, khoảng dao động của hai bản chồng lên nhau":** với test loại A ở 0,30 thì không chồng, v8 là 11,1 đến 14,8% còn v9 là 4,1 đến 11,0%, cách nhau chỉ 0,1 điểm trên 5 ảnh. Nên viết: "trên các tập cũ, chênh lệch nhỏ hoặc khoảng dao động chồng lên nhau, và mỗi tập chỉ 2 đến 12 ảnh, nên chưa kết luận được".
5. **Ngưỡng 0,35:** sai số khoảng 11% ở cả hai loại là của seed 0. Trung bình 3 seed là 11,9% (A) và 13,7% (C).
6. **Cột "Số ảnh" ở bảng 4.4:** đây là số file sau khi cắt ô, nên đổi thành "Số file".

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

- ONNX: đã đo lại, số đếm trùng 189/189 lần chạy trên 63 ảnh (xem `KET_QUA_THUC_NGHIEM.md`). Mã ONNX ở `ChillShrimp_GROUP/AI_SERVICE`. Script của lần đo 138/138 không được lưu.
- Bộ nhớ 340 đến 450 MB: chưa lặp lại được cùng cách đo (đo riêng phần đếm chỉ 191 đến 289 MB).
- Trung bình 3 seed của v5: weights seed 1 và 2 không còn, chỉ có số ghi trong TECHSPEC.
- Tốc độ suy luận đã đo lại (mục 9.4): khác con số trong báo cáo.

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
- **"Vì sao YOLO26s?"** Bản "s" (9,95 triệu tham số, khoảng 20 MB) vừa GPU 4 GB, chạy được trên CPU, xuất ONNX được và còn hướng mở rộng bên dưới. Độ chính xác so với YOLOv8s ngang nhau trong nhiễu giữa các seed, nên không nói YOLO26s chính xác hơn.
- **"YOLO26s còn phát triển thêm được gì?"** YOLO26s có hai đầu dự đoán: một đầu cần NMS (lọc khung trùng) và một đầu không cần NMS. File model đang triển khai dùng đầu **có NMS** (`end2end=False`), nên mọi số liệu trong dự án đo với NMS. Hướng tiếp theo:
    1. Thử đầu không NMS (`nms=False`) để hậu xử lý đơn giản hơn khi xuất ONNX hoặc chạy trên thiết bị biên. Đo thử v8 seed 0 ở `conf=0,35`: sai số loại A 9,2% (có NMS: 10,8%), loại C 16,7% (có NMS: 10,8%). Chưa tốt hơn rõ; cần chọn lại `conf` trên valid và đo đủ 3 seed.
    2. Thử các ngưỡng IoU của NMS cho ảnh tôm dày, chồng lên nhau (hiện dùng mặc định), chọn trên valid.
    3. Đưa model lên điện thoại để đếm ngay tại bể (đề xuất, chưa thử).
    4. Thu ảnh thật từ nhiều nơi rồi so lại hai kiến trúc. Đây là việc ảnh hưởng đến kết quả nhiều nhất.
- **"Sao v9 tốt hơn v8 ở PL-BABY?"** Chỉ khẳng định cải thiện rõ ở PL-BABY, và nói thẳng nguồn đó đã có trong train. Các tập khác chưa kết luận.
- **"Sao không tin mAP valid?"** Valid là ô cắt giống train, mAP50 0,96 so với test 0,53.
- **"Chọn `conf` thế nào?"** v8 (bản triển khai) dùng 0,35, chọn trên chính ảnh test nên sai số khoảng 11% là lạc quan. v9 chọn 0,30 trên valid đúng quy trình hơn.
- **"Sao không dùng v9?"** v9 cải thiện rõ chỉ ở PL-BABY (cùng nguồn với dữ liệu train v9, nhãn chưa duyệt tay); các tập cũ ngang v8. Chuyển sang v9 cần xuất ONNX và đối chiếu lại, nên v9 là hướng thay thế.
- **"Có dùng thực tế được không?"** Chỉ hỗ trợ đánh giá. Kết quả AI luôn đi kèm số đếm xác nhận của kỹ thuật viên, và đã có `photo_warnings` để cảnh báo ảnh kém.

### 13.1 Vì sao chọn YOLO26s thay vì YOLOv8s

YOLO26s được chọn vì **gọn hơn và còn hướng phát triển**, không phải vì chính xác hơn hay nhanh hơn.

| Tiêu chí | YOLOv8s | YOLO26s |
|---|---:|---:|
| Số tham số | 11,14 triệu | **9,95 triệu** (ít hơn khoảng 11%) |
| Dung lượng file model | 22,5 MB | **20,4 MB** |
| Đầu dự đoán không cần NMS | Không | **Có** |
| Tính toạ độ khung | Dùng thêm bước DFL | **Bỏ DFL**, xuất model đơn giản hơn |

**Không nên nêu làm lý do:**

- **Độ chính xác:** hai bản ngang nhau. Trên test, YOLO26s tốt hơn ở v6 (16% và 19% so với 20% và 32%), nhưng kém hơn ở loại A của v5 và ở ảnh ngoài của v5, v6.
- **Tốc độ:** đo lại ngày 2026-12-17, CPU gần như nhau (128 đến 136 ms), GPU thì YOLOv8s nhanh hơn (khoảng 18 ms so với 23 ms). Câu "YOLO26s nhanh hơn trên CPU khoảng 30%" trong TECHSPEC không lặp lại được.

> Câu trả lời khi bảo vệ: "Hai model cho độ chính xác tương đương, chênh lệch nằm trong dao động giữa các lần train. Nhóm chọn YOLO26s vì là thế hệ mới hơn, ít tham số và file nhỏ hơn, và có thêm chế độ không cần NMS để phát triển tiếp khi đưa lên thiết bị nhỏ. Nhóm không khẳng định YOLO26s chính xác hơn."

**Nếu bị hỏi "trên dữ liệu v8 thì sao?":** dự án có một lần train YOLOv8s trên dữ liệu v8 nhưng chỉ chạy **31 trên 60 epoch**, nên không so công bằng được. Ở `conf=0,25`, bản dở dang này tốt hơn YOLO26s ở test loại A (14% so với 22%) và kém hơn ở test loại C (26% so với 18%). Trả lời "chưa so đủ trên v8", không nói YOLO26s hơn. Muốn kết luận thì train YOLOv8s đủ 60 epoch, 3 seed (lệnh ở mục 7.4).
