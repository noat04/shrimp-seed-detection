# Quy trình train và đánh giá của dự án

Tài liệu này giải thích bằng ngôn ngữ đơn giản cách dự án dạy model đếm tôm giống và cách biết một lần train có tốt hơn lần trước hay không. Chi tiết kỹ thuật đầy đủ nằm ở `TECHSPEC.md` (mục 9 đến 13).

## 1. Mục tiêu
Đếm tôm giống trong ảnh bằng cách phát hiện từng con (một lớp `shrimp-seed`, mỗi con một khung). **Số đếm bằng số khung** còn lại sau khi lọc. Mục tiêu cuối là số đếm đủ sát số con thật để người dùng chỉ phải hiệu chỉnh nhỏ. Vì vậy thước đo chính là **sai số số đếm**, không chỉ chất lượng khung.

**Phạm vi hiện tại:** loại A (tôm nhỏ, thân sẫm, trên 100 con) và loại C (cận cảnh, thưa). Loại B (trong suốt, ruột cam) đã bỏ từ `dataset_v8` vì không thu được đủ ảnh.

## 2. Ví dụ dễ hiểu: dạy một học sinh đếm tôm
| Trong dự án | Giống như |
|---|---|
| Train | Dạy học sinh bằng nhiều ảnh đã khoanh sẵn từng con |
| Model | Học sinh |
| Ảnh test và ảnh giữ riêng | Bài thi cuối kỳ, học sinh chưa từng thấy |
| Sai số đếm | Điểm thi (càng thấp càng giỏi) |
| Seed | Mỗi lần dạy lại: cùng cách dạy nhưng học sinh học dở giỏi hơi khác nhau |

## 3. Các bước

### Bước 1. Thu ảnh
Gom ảnh từ nhiều nguồn (dataset trên mạng, ảnh internet, ảnh tự thu). Ảnh càng nhiều kiểu (vật chứa, ánh sáng) thì model càng ít bị bất ngờ. Mỗi ảnh phải ghi nguồn và giấy phép (`to_label/SOURCES.json`).

### Bước 2. Gán nhãn
Vẽ một khung quanh **đầu** (vòng đầu) của mỗi con tôm, không vẽ râu và đuôi. Khung là "đáp án" để model học, nên quy ước vẽ phải giống nhau ở mọi ảnh.

### Bước 3. Chia ảnh thành 3 phần
| Phần | Dùng để | Giống như |
|---|---|---|
| Train | Dạy model | Sách giáo khoa |
| Valid | Theo dõi lúc học, chọn lần học tốt nhất | Kiểm tra giữa kỳ |
| Test và ảnh giữ riêng | Chấm điểm cuối | Thi cuối kỳ |

Hai nguyên tắc bắt buộc:
- **Ảnh thi tuyệt đối không được lọt vào phần học.** Nếu lọt, model thuộc đáp án và điểm cao là điểm giả.
- **Chia theo ảnh gốc.** Mọi mảnh cắt từ một ảnh gốc phải nằm cùng một phần.

### Bước 4. Dựng bộ dữ liệu và kiểm tra
Một công cụ chia ảnh theo ảnh gốc, cắt ảnh to thành ô 320 px (loại A), giữ ảnh test nguyên bản. Sau đó kiểm tra nhãn hợp lệ và không có ảnh trùng giữa các phần.

```powershell
# dựng dataset_v8 (chỉ A và C, thêm phần train của mlpro, không lặp ảnh)
.\.venv\Scripts\python.exe dataset_expansion\build_domain_dataset.py --spec dataset_expansion\domains_spec_v8.json --out dataset_v8 --holdout 5 --valid 2 --no-balance --lenient --reviewed

# kiểm tra
.\.venv\Scripts\python.exe dataset_expansion\train_reviewed.py --data dataset_v8\data.yaml --check-only
```
`dataset_v8`: 1.495 ảnh train, 21 ảnh valid, 15 ảnh test. Valid và test giống hệt `dataset_v5` và `dataset_v6` nên so sánh được.

### Bước 5. Train
Cho model xem các ảnh train **60 vòng**; mỗi lần đoán rồi so với đáp án và tự sửa. Bắt đầu từ model đã biết nhìn ảnh nói chung rồi dạy riêng cho tôm.

| Tham số | Giá trị | Lý do |
|---|---|---|
| Model | YOLO26s | Hiện chỉ giữ model này |
| Epoch, batch, imgsz | 60, 4, 640 | Batch 8 từng hết bộ nhớ GPU 4 GB |
| Lật ngang và dọc | Bật | Ảnh nhìn từ trên xuống, không có hướng cố định |
| Xoay | **Tắt** | Xoay làm khung quanh tôm mảnh bị lỏng |
| Đổi màu, sáng, phóng thu, ghép 4 ảnh | Bật | Để model chịu được ánh sáng và kiểu ảnh khác nhau |

```powershell
# môi trường .venv26 (YOLO26 cần ultralytics 8.4 trở lên)
.\.venv26\Scripts\python.exe dataset_expansion\train_reviewed.py --data dataset_v8\data.yaml --reviewed --model yolo26s.pt --name v8_yolo26s_seed0 --epochs 60 --seed 0
```
Kết quả: file `runs/detect/<tên run>/weights/best.pt`. Mất khoảng 45 đến 55 phút cho một lần.

### Bước 6. Lặp lại với 3 seed
Train lại 3 lần bằng cùng cách, chỉ đổi `--seed` (0, 1, 2) và `--name`. **Seed** quyết định thứ tự ảnh, các phép tăng cường ngẫu nhiên và giá trị khởi tạo, nên mỗi lần model dừng ở chỗ hơi khác.

Trong dự án này, cùng dữ liệu và cấu hình mà sai số từng dao động từ 8% đến 27% chỉ vì đổi seed. Một lần train duy nhất vì vậy không đủ tin.

### Bước 7. Chấm điểm trên 4 nơi
| Bài thi | Số ảnh | Ý nghĩa |
|---|---:|---|
| Ảnh test cũ của dự án | 15 | Để so với các lần train trước |
| H4 và H8 | 2 | Ảnh ngoài, chưa từng train |
| Ảnh mlpro giữ riêng (`external_mlpro/holdout_review`) | 22 | Ảnh mới, cần số đếm tay làm đáp án |

```powershell
.\.venv26\Scripts\python.exe evaluate_domains.py --dataset dataset_v8 --model runs/detect/v8_yolo26s_seed0/weights/best.pt --tiles 0 320 --confs 0.25
```

**Cách tính cho mỗi ảnh:**
- Sai số tương đối = |số model đếm − số thật| chia cho số thật. Ví dụ thật 100, đếm 85, sai 15 con, tức **15%**.
- **MAE:** sai số tuyệt đối trung bình (số con).
- **Bias:** trung bình (đếm − thật). Dương là hay đếm dư, âm là hay đếm thiếu.
- Với ảnh H4, H8 và mlpro, đo thêm recall và precision theo tiêu chí **tâm khung dự đoán nằm trong khung thật** (khung gán tay thường to hơn khung model nên không dùng IoU).

### Bước 8. So sánh giữa các lần train
Mục đích: biết dữ liệu hoặc cách train mới có thật sự tốt hơn không.

1. Cho các cách train làm **cùng bài thi**: cùng ảnh, cùng `conf`, `imgsz`, cùng cách cắt ô.
2. Mỗi cách có 3 điểm (3 seed). Tính **trung bình** và **khoảng dao động** (nhỏ nhất đến lớn nhất).
3. **Chỉ coi là cải thiện thật khi** trung bình tốt hơn mốc nhiều hơn khoảng dao động, **và** cả 3 seed đều tốt hơn mốc.

Ví dụ:
- Mốc cũ 15%. Cách mới ra 12%, 17%, 21%: dao động 9 điểm, mức tốt hơn không vượt dao động, nên **chưa kết luận được**.
- Cách mới ra 8%, 9%, 10%: mốc 15% nằm ngoài khoảng, nên **có cải thiện thật**.

### Bước 9. Nhìn tận mắt
Vẽ khung lên ảnh để xem model sai ở đâu. Con số trung bình có thể che lỗi (ví dụ bỏ sót 20 con nhưng vẽ thừa 20 con lên đốm bẩn thì số đếm vẫn "đúng").

## 4. Quy tắc để kết quả đáng tin
1. Ảnh giữ riêng phải có **số đếm tay đáng tin** (hai người đếm độc lập trên ảnh sạch), không dùng nhãn nháp của bên thứ ba hay của model.
2. **Không chọn seed hay cấu hình tốt nhất bằng chính ảnh test** rồi báo số đó (lạc quan giả). Chọn seed gần trung vị, hoặc chọn theo ảnh valid.
3. Không đổi cấu hình giữa hai lần đo rồi so với nhau.
4. Mỗi vòng chỉ đổi **một thứ chính** để biết nguyên nhân.
5. Ảnh giữ riêng không bao giờ được đưa vào train, ở bất kỳ vòng nào.

## 5. Các vòng đã làm
| Vòng | Dữ liệu | Điều học được |
|---|---|---|
| Model gốc | 210 ảnh loại C | Đếm thiếu nặng ở ảnh dày |
| Thêm ảnh thật, ảnh PL | Chia theo loại A, B, C | Dữ liệu quan trọng hơn kiến trúc |
| `v5` | YOLOv8s và YOLO26s, 3 seed | Hai model ngang nhau trong mức nhiễu giữa các seed |
| `v6` | Thêm 5 ảnh internet | Có tác dụng đo được ở một số ảnh ngoài, nhưng không đều |
| `v8` | Bỏ loại B, thêm mlpro | Đang đo (chỉ YOLO26s, 3 seed) |

## 6. Hạn chế cần nhớ
- Mốc `v5` và `v6` chỉ còn **một seed** (các seed khác đã bị xóa), nên so với `v8` chỉ có mốc đơn lẻ. Riêng 15 ảnh test cũ còn bảng 3 seed của `v5` trong TECHSPEC mục 13.4.1.
- Chỉ còn một model (YOLO26s), nên không cập nhật được so sánh YOLOv8s với YOLO26s trên dữ liệu `v8`.
- mlpro chỉ từ một nơi chụp trong 2 ngày, nên kết quả trên ảnh mlpro giữ riêng lạc quan hơn ảnh từ nơi khác.
- Khoảng dao động từ 3 seed chỉ là ước lượng thô, không phải khoảng tin cậy thống kê.
- Loại B không được hỗ trợ.
