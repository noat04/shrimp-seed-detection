# Kịch bản trình bày dự án huấn luyện mô hình đếm tôm giống

Thời lượng khoảng 12 đến 14 phút, gồm demo (riêng lời nói khoảng 7 đến 8 phút). Chữ trong ngoặc vuông là thao tác, không đọc.

## Trình tự

| Bước | Nội dung | Mở cái gì | Thời lượng |
|---|---|---|---:|
| 1 | Bài toán | | 40 giây |
| 2 | Tổng quan quy trình | Hình kiến trúc tổng thể | 40 giây |
| 3 | Dữ liệu và gán nhãn | `dataset_expansion/annotate.html` | 2 phút 30 |
| 4 | Dựng dataset | Hình dựng dataset | 1 phút 45 |
| 5 | Huấn luyện và file model | Hình quy trình train, `train_reviewed.py`, thư mục `weights` | 2 phút |
| 6 | Vì sao train 3 seed | Bảng 3 seed | 45 giây |
| 7 | Đánh giá và kết quả | Đường học, bảng kết quả | 2 phút |
| 8 | Dịch vụ và demo | `predict_folder.py` | 1 phút 30 |
| 9 | Hạn chế và hướng phát triển | | 45 giây |

## Bước 1. Bài toán

Kính thưa quý thầy cô, em xin trình bày phần huấn luyện mô hình đếm tôm giống. Ở trại giống, người ta đếm tôm trong mẫu bằng mắt: tốn thời gian và mỗi lần một số, vì tôm rất nhỏ, nằm dày và chồng lên nhau.

Mục tiêu của em là chụp một ảnh mẫu, máy đánh dấu từng con và trả về số đếm. Em dùng phương pháp phát hiện vật thể: mỗi con một khung, số con bằng số khung. Nhờ vậy người dùng đối chiếu được máy đã đếm những con nào.

## Bước 2. Tổng quan quy trình

[Mở `docs/so_do/kien_truc_tong_the.png`, chỉ từ trái sang phải]

Dự án gồm ba khối. Khối dữ liệu: thu ảnh, gán nhãn, dựng dataset. Khối huấn luyện và đánh giá: train, đo sai số đếm, chọn model. Khối dịch vụ: đưa model vào một API để hệ thống khác gọi.

## Bước 3. Dữ liệu và gán nhãn

### 3.1 Nguồn ảnh

Ảnh lấy từ các bộ công khai trên Roboflow, gồm bộ gốc 300 ảnh, bộ mlpro, PL Detection, và một số ảnh em tự gán nhãn. Đề tài không có trại giống hợp tác, nên em phân loại ảnh theo những gì nhìn thấy được.

Ảnh chia thành hai loại. Loại A là ảnh dày, tôm nhỏ, trên 100 con. Loại C là ảnh cận cảnh, tôm thưa.

Em xin nói rõ: em chỉ tự gán một phần ảnh, phần lớn nhãn lấy từ các bộ công khai và chưa được duyệt tay hết.

### Một lớp: model chỉ tìm tôm

Model gốc nhận 80 loại vật đời thường. Em đổi đầu ra thành một lớp duy nhất là tôm giống. Với mỗi khung, model chỉ trả lời: đây là tôm, với độ tin cậy bao nhiêu. Bọt, vết bẩn hay mép tô không phải là một lớp khác, mà là nền, model học cách không khoanh.

Một lớp không có nghĩa là một con: một ảnh có thể có hàng trăm khung, tất cả cùng là tôm. Em dùng một lớp vì bài toán chỉ cần đếm, và không có trại giống xác nhận loài hay tuổi PL để gán nhiều lớp.

### 3.2 Cách gán nhãn

Gán nhãn là tạo đáp án cho model học: chỉ ra con tôm nào nằm ở đâu. Em dùng khung chữ nhật, vì gán nhanh, đúng định dạng YOLO và vẽ lại được để người dùng đối chiếu.

[Mở `dataset_expansion/annotate.html`, nạp một ảnh, kéo thử vài khung] Đây là công cụ em viết để gán nhãn ngay trên trình duyệt. Em kéo chuột để vẽ khung, nhấp chuột phải để xóa, rồi tải về tệp nhãn.

Quy tắc khoanh của em:

1. Mỗi con phân biệt được có đúng một khung.
2. Khung bao đầu và thân sẫm, không bao đuôi và râu, vì chúng trong suốt và hay chồng lên con bên cạnh.
3. Con bị che một phần thì chỉ khoanh phần nhìn thấy; bị che kín thì không gán.
4. Không gán bọt, vết bẩn, bóng đổ, chữ trên ảnh.

Mỗi ảnh có một tệp chữ cùng tên, mỗi dòng là một con, gồm mã lớp, tọa độ tâm, chiều rộng và chiều cao của khung. Các giá trị chia theo kích thước ảnh nên đổi cỡ ảnh thì nhãn vẫn đúng.

```text
0 0.869531 0.750781 0.094531 0.071875
```

## Bước 4. Dựng dataset

[Mở `docs/so_do/dung_dataset.png`, chỉ lần lượt 5 bước]

Từ ảnh và nhãn, script `build_domain_dataset.py` dựng bộ dữ liệu theo năm bước.

**Một, đọc file cấu hình.** File này liệt kê nguồn ảnh nào thuộc loại nào, và ảnh nào đã ghim sẵn vào tập nào.

**Hai, gom theo ảnh gốc.** Các bản tăng cường của cùng một ảnh được gom thành một nhóm, ảnh trùng hệt thì bỏ.

**Ba, chia tập.** Cả nhóm vào chung train, valid hoặc test. Nhờ vậy model không thấy trước đề kiểm tra. Thứ tự chia cố định theo seed, nên dựng lại vẫn ra kết quả cũ.

**Bốn, cắt ô.** Ảnh loại A ở train và valid được cắt thành ô 320 pixel, vì ảnh dày thu về 640 pixel thì mỗi con quá nhỏ. Con tôm nằm trên đường cắt chỉ được giữ nhãn nếu còn ít nhất một nửa diện tích trong ô. Ảnh test giữ nguyên, đúng cách người dùng sẽ chụp.

**Năm, kiểm tra.** Nhãn phải đúng định dạng, khung nằm trong ảnh và không có ảnh trùng giữa các tập.

Kết quả là bản v8 đang dùng:

| Tập | Số file | Số khung | Dùng để |
|---|---:|---:|---|
| Train | 1.495 | 36.937 | Dạy model |
| Valid | 21 | 521 | Chọn bản tốt nhất khi train |
| Test | 15 | 707 | Đo sai số đếm |

Con số 1.495 là số file sau khi cắt ô, số ảnh gốc khoảng 535.

[Nếu còn thời gian, mở `dataset_qua_cac_ban.png`] Dữ liệu tăng dần từ 56 file ở v3 lên 1.821 file ở v9.

## Bước 5. Huấn luyện

[Mở `docs/so_do/quy_trinh_train.png`]

Em không train từ đầu mà fine-tune YOLO26s từ trọng số có sẵn, vì dữ liệu ít. Mô hình có 9,95 triệu tham số, vừa với máy của em.

Em train 60 epoch, batch 4, ảnh 640 pixel. Sau mỗi epoch, model được đo trên tập valid và bản tốt nhất được giữ lại. Batch chỉ là 4 vì GPU RTX 3050 có 4 GB, batch 8 bị hết bộ nhớ.

Về tăng cường dữ liệu, em lật ngang và lật dọc vì ảnh chụp từ trên xuống, không có hướng cố định. Em tắt xoay, vì khung luôn nằm ngang, xoay ảnh làm khung quanh con tôm mảnh bị lỏng.

[Mở `dataset_expansion/train_reviewed.py`, dòng 94 đến 98] Đây là lệnh train với toàn bộ tham số. Script kiểm tra nhãn trước khi train.

Mỗi lần train bản v8 mất khoảng 50 phút.

### File model sau khi train

Train xong, em không phải xuất file bằng tay. Thư viện tự lưu hai file: `last.pt` là bản ở epoch cuối, và `best.pt` là bản có điểm cao nhất trên tập valid. Với bản v8, `best.pt` là epoch 46.

[Mở thư mục `runs/detect/v8_yolo26s_seed0/weights`] File `best.pt` nặng khoảng 20 MB, gồm cấu trúc mạng, gần 10 triệu trọng số, tên lớp là tôm giống, cùng cấu hình và chỉ số của lần train. File không chứa ảnh train, và cũng không chứa ngưỡng đếm; ngưỡng 0,35 được truyền vào lúc chạy.

## Bước 6. Vì sao train 3 seed

Kết quả train có yếu tố ngẫu nhiên: trọng số ban đầu, thứ tự ảnh và cách tăng cường. Cùng dữ liệu, cùng cấu hình, em được:

| Sai số đếm (ngưỡng 0,25) | Seed 0 | Seed 1 | Seed 2 |
|---|---:|---:|---:|
| Test loại A | 21,6% | 23,6% | 10,2% |
| Test loại C | 18,1% | 12,8% | 8,3% |

Vì vậy em chỉ kết luận một bản tốt hơn khi cả 3 seed đều tốt hơn và hai khoảng dao động không chồng nhau.

## Bước 7. Đánh giá và kết quả

[Mở `docs/so_do/duong_hoc_v8.png`] Cả ba seed đạt đỉnh ở epoch 42 đến 46. Trên valid, mAP50 đạt 0,962. Trên test chỉ 0,528, vì test là ảnh nguyên bản, khó hơn các ô cắt. Em không dùng con số 0,96 để nói về chất lượng.

Vì mục tiêu là đếm, thước đo chính của em là sai số đếm: chênh lệch giữa số máy đếm và số thật, chia cho số thật.

Với seed 0 ở ngưỡng 0,35, sai số khoảng 11% ở cả hai loại. Em xin nói rõ con số này lạc quan, vì ngưỡng được chọn trên chính tập test.

Trên 24 ảnh từ nguồn mới, sai số là 59%, chủ yếu đếm thiếu. Em thêm ảnh cùng kiểu để train bản v9: trung bình ba seed giảm từ 48% còn 17%. Tuy nhiên ảnh thử cùng nguồn với dữ liệu thêm, và các tập khác chưa cho thấy khác biệt rõ, nên em chốt triển khai v8.

### Chứng minh kết quả

Các model em đã train vẫn được lưu, kèm cấu hình và kết quả từng epoch. Em có một script chạy lại model trên ảnh test để tính lại các số chính trong báo cáo. Thầy cô muốn kiểm tra thì em chạy được.

[Chỉ mở khi được hỏi]

| Cần cho xem | Mở cái gì |
|---|---|
| Model đã train | `runs/detect/v8_yolo26s_seed0/weights/best.pt` |
| Cấu hình | `args.yaml` trong thư mục run |
| Kết quả từng epoch | `results.csv` trong thư mục run |
| Số đo lại | `runs/verify_report.json` (chạy sẵn ở nhà) |
| Cách chia dữ liệu | `dataset_v8/domain_manifest.json` |

```powershell
.\.venv26\Scripts\python.exe dataset_expansion\verify_report.py
```

Lệnh này mất vài phút, nên mở file kết quả đã chạy sẵn. Script không đo lại được trung bình 3 seed của v5 và phần ONNX.

## Bước 8. Dịch vụ và demo

Model được đưa vào API viết bằng FastAPI. API nhận ảnh, trả số đếm, vị trí từng con, ảnh đã khoanh khung và cảnh báo nếu ảnh mờ, tối hoặc độ phân giải thấp.

[Chạy lệnh, tại thư mục gốc dự án]

```powershell
.\.venv26\Scripts\python.exe predict_folder.py --source dataset_v8\test\images --model runs\detect\v8_yolo26s_seed0\weights\best.pt --conf 0.35
```

[Mở ảnh trong `predict_out`, chọn ảnh tên APL_1002] Ảnh này đếm tay được 109 con, máy đếm 108. Đây là ảnh minh họa; trung bình trên 5 ảnh dày, máy đếm dư khoảng 12 con mỗi ảnh.

Lệnh sẽ cảnh báo ảnh chỉ 640 pixel, vì đây là ảnh trong tập dữ liệu; ảnh chụp thật nên từ 1600 pixel.

## Bước 9. Hạn chế và hướng phát triển

Dự án còn ba hạn chế. Khoảng 88% mảnh loại A đến từ một bộ ảnh chụp trong hai ngày. Tập test nhỏ, chỉ 15 ảnh. Nhãn lấy từ bên thứ ba chưa được duyệt tay hết.

Hướng tiếp theo là thu ảnh thật từ nhiều nơi và đếm tay độc lập, chọn ngưỡng trên một tập riêng, và thử chế độ không cần NMS của YOLO26s khi đưa lên thiết bị nhỏ.

Phần trình bày của em đến đây là hết. Em xin cảm ơn và mong nhận được góp ý của quý thầy cô.

## Câu hỏi có thể gặp

| Câu hỏi | Trả lời |
|---|---|
| Vì sao YOLO26s mà không YOLOv8s? | Độ chính xác ngang nhau. YOLO26s ít tham số hơn (9,95 so với 11,14 triệu), file nhỏ hơn, có thêm chế độ không NMS. |
| Model có dùng NMS không? | Có. Chế độ không NMS có sẵn nhưng chưa dùng. |
| Vì sao 60 epoch? | Fine-tune, bản tốt nhất rơi ở epoch 42 đến 46. |
| Tắt xoay có căn cứ không? | Kalra và cộng sự (ICCV 2021): xoay làm khung nhãn lỏng. Em chưa làm thí nghiệm bật/tắt. |
| Seed và ngưỡng khác gì? | Seed quyết định model train ra; ngưỡng là mức lọc khi đếm. |
| Vì sao chọn seed 0? | Recall trên ảnh ngoài cao nhất (85%), không phải vì sai số thấp nhất. |
| Ảnh ngoài phạm vi thì sao? | Tôm to, ảnh chụp màn hình, tôm xếp nhiều lớp không được đảm bảo. |
| Tốc độ? | Khoảng 125 ms mỗi ảnh trên CPU, 23 ms trên GPU. |
| "1 lớp" nghĩa là gì? | Một loại vật cần nhận là tôm giống. Không phải 1 con, cũng không phải 1 tầng mạng. Loại A, C là cách chia ảnh, không phải lớp. |
| Làm sao biết số liệu là thật? | Model, cấu hình, kết quả từng epoch đều được lưu; script chạy lại model trên ảnh test và tính lại các số chính. |
| `best.pt` khác `last.pt` chỗ nào? | `best.pt` là epoch tốt nhất trên valid (46), `last.pt` là epoch cuối (60). |
| Train lại bằng lệnh nào? | `train_reviewed.py --data dataset_v8\data.yaml --reviewed --model yolo26s.pt --epochs 60 --seed 0`, chạy bằng `.venv26`. |

## Chuẩn bị trước khi trình bày

- Mở sẵn: 4 hình trong `docs/so_do`, `annotate.html`, `train_reviewed.py` và cửa sổ PowerShell tại thư mục dự án.
- Chạy lệnh demo một lần trước để chắc máy chạy được; giữ lại thư mục `predict_out` làm dự phòng.
- Chạy `verify_report.py` trước một lần; mang theo cả thư mục `_archive` (model v5, v6).
- Bấm giờ khi tập. Nếu quá giờ, bỏ biểu đồ qua các phiên bản và phần mở code.
