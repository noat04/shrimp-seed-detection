# Báo cáo model `v9_yolo26s_seed2`

Đối tượng: model YOLO26s train trên `dataset_v9`, seed 2. Đây là bản kế tiếp của [báo cáo v8](BAO_CAO_MODEL_V8_YOLO26S_SEED0.md). Mọi số liệu do tôi đo trực tiếp. Phần không thay đổi so với v8 (quy tắc gán nhãn, cấu hình train, quy định chụp ảnh, cảnh báo tự động) không chép lại mà trỏ về báo cáo v8.

## 1. Tóm tắt
- **v9 = v8 + 258 ảnh dày và vừa (loại M) + 68 ảnh thưa** lấy từ hai bộ dữ liệu công khai mới: Counting PL-BABY (CC BY 4.0) và Teramina PL detection (MIT). Valid và test **giống hệt v8**, nên so sánh được trực tiếp.
- **Cải thiện rõ duy nhất:** trên 24 ảnh PL-BABY **chưa từng train** (6 mẫu), sai số đếm giảm từ khoảng 48% (v8) xuống khoảng 17% (v9), trung bình 3 seed ở `conf=0,30`. Cả 3 seed v9 đều tốt hơn seed tốt nhất của v8. Lưu ý: các ảnh này **cùng nguồn** với phần PL-BABY đã train (khác mẫu), nên đây không phải là phép thử trên nguồn hoàn toàn lạ.
- **Các tập khác:** test A, mlpro A, H4 và H8 có xu hướng tốt hơn nhưng **khoảng dao động giữa các seed chồng lên nhau**, nên chưa khẳng định được. Loại C (test C, mlpro C) **không tốt hơn**.
- **Ngưỡng `conf=0,30`** được chọn trên **tập valid** (không dùng ảnh test), khác với v8 (0,35 chọn bằng ảnh test).
- **Seed 2** được chọn vì có sai số đếm thấp nhất trên valid ở ngưỡng đó, cũng không dùng ảnh test.
- Valid chỉ có 21 ảnh (18 ô A cắt từ vài ảnh gốc, 3 ảnh C), nên cả việc chọn `conf` lẫn chọn seed đều dựa trên rất ít ảnh.

## 2. Nhận dạng model
| Mục | Giá trị |
|---|---|
| Tệp trọng số | `runs/detect/v9_yolo26s_seed2/weights/best.pt` |
| Kiến trúc | YOLO26s (Ultralytics 8.4.198), giống v8 |
| Số lớp | 1: `shrimp-seed` |
| Khởi tạo | `yolo26s.pt` (fine-tune) |
| Môi trường | `.venv26` (cần ultralytics từ 8.4.0) |
| Tốc độ suy luận | Không đo lại; cùng kiến trúc với v8 (xem báo cáo v8, mục 2) |
| Cấu hình khuyến nghị | `conf=0,30`, `imgsz=640`, `max_det=1000`, `tile_size=0` (cả ảnh) |

## 3. Vì sao làm v9
Kiểm tra dữ liệu v8 cho thấy:
- 88% loại A đến từ một nơi chụp (mlpro, 2 ngày).
- Không có ảnh vừa và dày **nguyên ảnh** (loại A luôn bị cắt thành ô 320), trong khi người dùng chụp nguyên ảnh.

Nên thêm dữ liệu từ nơi khác là hướng có cơ sở nhất. Thử nghiệm tiền xử lý trước đó (CLAHE, TTA, đổi imgsz, cân bằng màu, cắt ô) không cho cải thiện rõ.

## 4. Dataset (`dataset_v9`)
### 4.1 Thành phần dữ liệu train
| Loại | Nguồn | Số file | Số khung |
|---|---|---:|---:|
| A (ô 320) | mlpro | 837 | 28.928 |
| A (ô 320) | PL dày, ảnh thật cũ, 4 ảnh internet | 110 | 4.761 |
| C | Dataset C gốc (Roboflow) | 257 | 1.984 |
| C | mlpro | 291 | 1.264 |
| **C (mới)** | Teramina 61, PL-BABY 7 | 68 | 447 |
| **M (mới, nguyên ảnh)** | PL-BABY 99, Teramina 159 | 258 | 9.263 |
| **Tổng** | | **1.821** | **46.647** |

- **Loại M** là ảnh có từ 10 khung trở lên, dáng tôm giống loại A, **không cắt ô**.
- Ảnh từ 1 đến 9 khung xếp vào loại C.
- Không lặp ảnh (`--no-balance`).

### 4.2 Lọc chống rò rỉ dữ liệu (nguồn mới)
Mục tiêu: không ảnh mới nào trùng, hoặc gần trùng, với ảnh valid, test hay ảnh giữ riêng.

| Bước | Cách làm | Đã loại |
|---|---|---|
| Một bản cho mỗi ảnh gốc | Nhóm theo tên trước `.rf.`, giữ bản không tăng cường | các bản tăng cường của Roboflow |
| Trùng mã ảnh | Chuỗi số từ 9 chữ số trong tên file | Teramina: 6 ảnh trùng valid/test, 2 ảnh trùng train v8 |
| Chụp cùng lúc | Mốc thời gian trong tên cách ảnh valid/test dưới 10 phút | Teramina: 78 ảnh |
| Gần trùng cảnh | dHash 17×16, Hamming ≤ 20 với valid/test/giữ riêng | 0 ảnh sau các bước trên |
| Ảnh hỏng | Ảnh dính giao diện ứng dụng | 1 ảnh |
| Đổi nhãn | PL-BABY có lớp 1 `Shrimp-baby`, gộp về lớp 0 | 47 file nhãn được sửa |

**Kết quả kiểm tra:** ảnh train mới gần nhất với ảnh đánh giá có khoảng cách dHash 29 (trên ngưỡng 20). Valid và test của v9 **giống từng byte** với v8. Chi tiết nằm ở `external_plbaby/SOURCE.json` và `external_teramina/SOURCE.json`.

### 4.3 Tập thử nguồn mới: PL-BABY giữ riêng
- 24 ảnh của **6 mẫu** PL-BABY không đưa vào train, nằm ở `external_plbaby/test/`.
- Mỗi mẫu có 4 ảnh: Android và iPhone, có và không có phản chiếu. Mỗi ảnh có 12 đến 104 con, trung bình 46.
- Cả 4 ảnh của một mẫu luôn cùng một phía (train hoặc test), để không có mẫu nào vừa train vừa test.
- Nhãn là nhãn của bên thứ ba, **chưa duyệt tay**.

### 4.4 Hạn chế
- Nhãn PL-BABY và Teramina **chưa duyệt tay**. Quy ước khung (vòng đầu hay cả thân) không đồng nhất giữa các nguồn.
- PL-BABY chỉ có khoảng 24 mẫu độc lập, nên phần M vẫn **ít nguồn**.
- Loại A vẫn chủ yếu là mlpro.

## 5. Train
- Cấu hình **giống hệt v8** (60 epoch, batch 4, imgsz 640, tăng cường như báo cáo v8, mục 6.1). Chỉ khác dữ liệu và seed.
- Đã train 3 seed (0, 1, 2), mỗi seed khoảng 62 phút.
- Seed 0 bị dừng ở epoch 39 do lỗi GPU (cuDNN, sau khi máy treo khoảng 2 giờ) và được **train tiếp** từ checkpoint epoch 38. Seed 1 và 2 chạy một mạch.
- **Seed 2:** epoch tốt nhất theo chỉ số tổng hợp của Ultralytics là **epoch 34** (P 0,938, R 0,893, mAP50 0,956, mAP50-95 0,411). Epoch 60: mAP50 0,893, mAP50-95 0,365. `best.pt` là epoch 34.

Lệnh tái tạo:
```powershell
.\.venv\Scripts\python.exe dataset_expansion\build_domain_dataset.py --spec dataset_expansion\domains_spec_v9.json --out dataset_v9 --holdout 5 --valid 2 --no-balance --lenient --reviewed
.\.venv26\Scripts\python.exe runs\train_v9_3seeds.py      # 3 seed, tự train tiếp nếu bị dừng
```

## 6. Chọn ngưỡng `conf` và seed (chỉ dùng tập valid)
Script: `dataset_expansion/sweep_conf_valid.py`, kết quả ở `runs/sweep_conf_valid.json`.

### 6.1 Sai số đếm trên valid, trung bình 3 seed [nhỏ nhất..lớn nhất]
| `conf` | v8 | v9 | Bias v9 (con/ảnh) |
|---:|---|---|---:|
| 0,20 | 8,7% | 14,4% [11,2..17,1] | +3,1 |
| 0,25 | **5,9%** [4,9..7,1] | 8,9% [6,5..12,2] | +1,2 |
| **0,30** | 6,0% [5,5..6,8] | **7,1%** [5,1..8,8] | **−0,1** |
| 0,35 | 7,8% | 7,9% [6,5..10,3] | −1,4 |
| 0,40 | 12,0% | 12,7% | −2,8 |

- v9 có sai số thấp nhất và bias gần 0 ở **0,30**.
- Ở 0,25 v9 đếm dư, ở 0,35 bắt đầu đếm thiếu.
- Trên valid, v8 nhỉnh hơn v9 một chút. Điều này đúng như dự đoán, vì valid cùng nguồn với dữ liệu v8 (mlpro, PL, dataset C gốc).

### 6.2 Chọn seed ở `conf=0,30`
| Seed v9 | Sai số đếm valid | F1 valid (IoU 0,5) | mAP50-95 valid |
|---:|---:|---:|---:|
| 0 | 8,8% | 0,867 | 0,421 |
| 1 | 7,5% | 0,901 | 0,418 |
| **2** | **5,1%** | **0,909** | 0,411 |

- Chọn **seed 2** theo sai số đếm và F1, vì mục tiêu của hệ thống là đếm.
- Seed 0 có mAP50-95 cao nhất, nhưng chỉ số này thưởng cho khung khít ở IoU đến 0,95, ít liên quan đến số đếm. Seed 0 cũng là seed đã bị train tiếp giữa chừng.
- Kết quả test **không được dùng** để chọn. Trên vài tập test (PL-BABY, test C), seed 0 tốt hơn seed 2, nhưng lựa chọn vẫn giữ theo valid. Chọn lại theo test sẽ làm con số test bị lạc quan, giống ngưỡng 0,35 của v8.

## 7. Kết quả đánh giá
### 7.1 Chỉ số phát hiện (seed 2)
| Tập | P | R | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| Valid (21 ảnh) | 0,943 | 0,885 | 0,955 | 0,406 |
| Test (15 ảnh nguyên bản) | 0,664 | 0,694 | **0,594** | **0,187** |
| *v8 seed 0, test* | *0,674* | *0,710* | *0,528* | *0,173* |

Khoảng cách giữa valid và test vẫn lớn, cùng lý do như v8 (báo cáo v8, mục 8.1).

### 7.2 Số đếm: 3 seed, cùng `conf=0,30` (so sánh công bằng giữa hai dataset)
Trung bình [nhỏ nhất..lớn nhất] qua 3 seed. Sai số = |đếm − thật| / thật.

| Tập | Số ảnh | v8 | v9 | Kết luận |
|---|---:|---|---|---|
| **PL-BABY giữ riêng** | 24 | 48,2% [39,8..55,1] | **17,3%** [11,6..22,4] | **v9 tốt hơn rõ** (không chồng nhau) |
| Test A | 5 | 13,4% [11,1..14,8] | 8,7% [4,1..11,0] | xu hướng tốt hơn, chưa chắc |
| Test C | 10 | 11,7% [4,7..17,1] | 11,1% [7,1..13,4] | như nhau |
| Test C bỏ 4 ảnh trùng cảnh train | 6 | 5,1% [0,0..9,3] | 7,1% [3,2..10,7] | như nhau |
| mlpro A (số đếm tạm) | 10 | 8,3% [6,6..10,7] | 6,6% [4,9..7,7] | xu hướng tốt hơn, chưa chắc |
| mlpro C (số đếm tạm) | 12 | MAE 1,3 con | MAE 1,1 con | như nhau |
| H4 và H8, recall | 2 | 0,68 [0,56..0,85] | 0,80 [0,68..0,88] | xu hướng tốt hơn, chưa chắc |
| H4 và H8, precision | 2 | 0,79 | 0,80 | như nhau |

Quy tắc đọc: chỉ coi là cải thiện thật khi **cả 3 seed** v9 tốt hơn và khoảng dao động không chồng lên v8. Chỉ PL-BABY đạt.

Kết quả ở `conf` 0,25 và 0,35 (`runs/compare_v8_v9.json`) cho cùng kết luận: PL-BABY cải thiện rõ ở cả hai ngưỡng, các tập khác chồng nhau.

### 7.3 Model đóng gói: v9 seed 2 (`conf=0,30`) so với v8 seed 0 (`conf=0,35`)
| Tập | v8 seed 0, `conf=0,35` | v9 seed 2, `conf=0,30` |
|---|---|---|
| PL-BABY giữ riêng | 59,0%, thiếu 24 con/ảnh | **22,4%**, thiếu 9 con/ảnh |
| Test A | 10,8% | 11,0% |
| Test C | **10,8%** | 13,4% |
| mlpro A | 6,7% | **4,9%** |
| mlpro C, MAE | 1,1 con | 1,2 con |
| H4 và H8, recall / precision | 0,72 / 0,78 | **0,88 / 0,81** |

- Con số của v8 ở bảng này **lạc quan**, vì ngưỡng 0,35 được chọn bằng chính các ảnh test.
- v9 seed 2 kém hơn ở test C (13,4% so với 10,8%), nhưng chênh lệch nằm trong mức dao động giữa các seed.
- **Điểm còn lại sau khi đóng gói:** ở PL-BABY, v9 seed 2 vẫn **đếm thiếu** khoảng 9 con mỗi ảnh (ảnh trung bình 46 con).

## 8. Độ tin cậy và sai số
| Có thể nói | Không thể nói |
|---|---|
| Thêm ảnh nguyên ảnh dày và vừa từ nguồn mới giúp model đếm loại ảnh đó tốt hơn nhiều | Model chính xác trên ảnh từ một nguồn hoàn toàn chưa thấy |
| v9 không kém v8 trên các tập cũ (trong mức nhiễu seed) | v9 tốt hơn v8 trên mọi loại ảnh |
| Ngưỡng 0,30 được chọn đúng quy trình (trên valid) | 0,30 là ngưỡng tốt nhất cho ảnh thực tế (valid chỉ 21 ảnh, không có ảnh loại M) |
| Sai số đếm trên các tập nhỏ dao động khoảng 5% đến 22% tùy nguồn | Có một con số sai số duy nhất đại diện cho model |

Điểm tin cậy `confidence` vẫn **không báo trước** được ảnh đếm sai (như v8).

## 9. Điểm yếu đã biết
1. **Loại C không cải thiện**. mlpro C vẫn có sai số tương đối cao vì mẫu số nhỏ (1 đến 8 con).
2. **Đếm thiếu ở ảnh dày nguồn mới** (PL-BABY: thiếu khoảng 9 con mỗi ảnh ở seed 2).
3. **Valid nhỏ và không có ảnh loại M**, nên việc chọn `conf` và seed dựa trên ít ảnh.
4. **Nhãn bên thứ ba chưa duyệt**. Quy ước khung khác nhau giữa các nguồn.
5. Các tập test nhỏ (2 đến 24 ảnh). Tập PL-BABY giữ riêng chỉ có 6 mẫu độc lập.
6. Giai đoạn và loài tôm chưa xác nhận. Loại B không hỗ trợ.

## 10. Dịch vụ, quy định chụp ảnh, cảnh báo
- Định dạng kết quả `/predict` giống v8 (báo cáo v8, mục 7), bao gồm `photo_warnings`.
- Quy tắc gán nhãn (báo cáo v8, mục 5), quy định chụp ảnh (mục 11) và cảnh báo tự động (mục 11.5b) **giữ nguyên**.
- Ảnh tôm cỡ khác nhau giữa các nguồn mới **chưa được dùng** để chỉnh lại ngưỡng cỡ tôm của `photo_check.py`.
- Khi chạy thử bằng script: `.\.venv26\Scripts\python.exe predict_folder.py --source <thư mục> --model runs\detect\v9_yolo26s_seed2\weights\best.pt --conf 0.30`.

## 11. Việc cần làm tiếp
1. Thêm vài ảnh loại M (nguyên ảnh, nguồn khác) vào **valid**, để chọn `conf` sát với ảnh thực hơn.
2. Duyệt tay nhãn PL-BABY và Teramina, nhất là ảnh test giữ riêng.
3. Thu ảnh thật từ **nơi và máy khác** để có tập thử nguồn hoàn toàn lạ.
4. Đếm lại 22 ảnh mlpro với người thứ hai (như báo cáo v8).
