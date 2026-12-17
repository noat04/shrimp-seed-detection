# Trình bày thử nghiệm và câu hỏi về huấn luyện

## Phần A. Trình bày các thử nghiệm

**Câu mở đầu:** "Em làm 5 thử nghiệm để trả lời 5 câu hỏi: chọn kiến trúc nào, thêm dữ liệu có ích không, kết quả có ổn định không, gặp ảnh lạ thì sao, và chuyển sang ONNX có đổi kết quả không."

**Thước đo:** "Thước đo chính là sai số đếm, bằng |máy đếm − số thật| chia số thật, lấy trung bình trên các ảnh có tôm."

### Thử nghiệm 1: YOLOv8s hay YOLO26s

"Em train hai kiến trúc trên cùng dữ liệu, ở hai bộ v5 và v6. Với v6, YOLO26s sai 16% ở loại A, YOLOv8s sai 20%. Nhưng trên ảnh ngoài, YOLOv8s tìm được 76% số tôm, YOLO26s chỉ 47%. Mỗi mô hình hơn ở một số phép đo nên em kết luận là **chưa phân được hơn kém**. Em chọn YOLO26s vì các lý do kỹ thuật, không phải vì chính xác hơn."

### Thử nghiệm 2: Thêm dữ liệu

"Em giữ YOLO26s và tăng dữ liệu từ 401 lên 493 rồi 1.495 file ảnh. Trên ảnh ngoài, tỷ lệ tìm được tôm tăng từ 44% lên 85%. Ở ảnh thưa của mlpro, số con đếm dư giảm từ 48 xuống 1,7 mỗi ảnh. Trên tập test thì không đổi rõ. Phép đo mlpro lạc quan vì cùng nơi chụp với dữ liệu train."

### Thử nghiệm 3: Độ ổn định và chọn ngưỡng

"Em train v8 ba lần, chỉ đổi số khởi tạo ngẫu nhiên. Sai số loại A lần lượt là 22%, 24% và 10%. Nghĩa là chênh lệch vài phần trăm chưa nói lên điều gì. Sau đó em thử các ngưỡng giữ khung, mức 0,35 cho sai số khoảng 11%. Con số này lạc quan vì ngưỡng chọn trên chính tập test."

Bảng phụ, v8 seed 0, test loại A:

| Ngưỡng | 0,25 | 0,30 | 0,35 | 0,45 | 0,55 |
|---|---:|---:|---:|---:|---:|
| Sai số | 21,6% | 14,8% | 10,8% | 11,9% | 27,3% |

### Thử nghiệm 4: Nguồn ảnh mới

"Em thử v8 trên 24 ảnh PL-BABY chưa hề học. Sai số là 59%, chủ yếu do đếm thiếu. Em thêm ảnh cùng kiểu vào train thành v9. Ở cùng ngưỡng 0,30, trung bình ba lần train giảm từ 48,2% xuống 17,3%. Nhưng ảnh thử cùng nguồn với ảnh thêm vào, nên em chưa khẳng định v9 đúng trên nguồn hoàn toàn lạ."

### Thử nghiệm 5: ONNX

"Để chạy trên máy chủ 512 MB, em chuyển model sang ONNX. Em cho model gốc và bản ONNX đếm cùng bộ ảnh, số đếm trùng ở 138 trên 138 lượt. Lần đo lại trên 63 ảnh trùng 189 trên 189 lượt."

**Câu kết:** "Tóm lại, dữ liệu ảnh hưởng rõ hơn việc đổi kiến trúc. Hạn chế lớn nhất là tập đo nhỏ và model còn yếu với nguồn ảnh lạ."

## Phần B. Câu hỏi có thể gặp

### Dữ liệu và gán nhãn

| # | Câu hỏi | Trả lời ngắn |
|---|---|---|
| 1 | Ảnh lấy từ đâu? | Các bộ công khai trên Roboflow và một số ảnh nhóm tự gán nhãn |
| 2 | Có bao nhiêu ảnh? | v8: 1.495 file train (36.937 khung), 21 ảnh valid, 15 ảnh test |
| 3 | 1.495 ảnh là 1.495 ảnh chụp khác nhau? | Không. Nhiều file là ô cắt từ ảnh lớn |
| 4 | Gán nhãn thế nào? | Khung quanh đầu và thân sẫm, không bao đuôi và râu |
| 5 | Ai kiểm tra nhãn đúng? | Ảnh nhóm gán do nhóm tự duyệt. Bộ công khai dùng nhãn có sẵn, chưa duyệt tay hết. Không có chuyên gia trại giống |
| 6 | Vì sao chia loại A và C? | A là ảnh dày trên 100 con, C là ảnh cận cảnh thưa. Hai loại sai theo cách khác nhau nên đo riêng |
| 7 | Làm sao tránh model thấy trước đề? | Chia theo ảnh gốc: các ô của một ảnh không nằm ở cả train và test |
| 8 | Có rò rỉ dữ liệu không? | Có 4 ảnh test loại C cùng cảnh với ảnh train. Bỏ 4 ảnh đó, sai số loại C ở ngưỡng 0,35 là 6,1% trên 6 ảnh |
| 9 | Dữ liệu có lệch không? | Có. 88% mảnh loại A đến từ một bộ ảnh, nên model quen kiểu chụp đó |

### Huấn luyện

| # | Câu hỏi | Trả lời ngắn |
|---|---|---|
| 10 | Train từ đầu hay fine-tune? | Fine-tune từ YOLO26s đã học COCO, đổi đầu ra từ 80 lớp thành 1 lớp |
| 11 | Vì sao fine-tune? | Dữ liệu ít, model đã biết sẵn cạnh, hình khối nên chỉ cần học thêm con tôm |
| 12 | Có đóng băng lớp nào không? | Không, tất cả các lớp đều được cập nhật |
| 13 | Một lớp nghĩa là gì? | Model chỉ tìm một loại vật là tôm giống, không phân loài hay tuổi |
| 14 | Vì sao 60 epoch? | Bản tốt nhất trên valid ở epoch 46, train thêm không cải thiện rõ |
| 15 | Vì sao batch 4, ảnh 640? | GPU chỉ 4 GB, batch 8 hết bộ nhớ. 640 cũng là cỡ dùng khi đếm |
| 16 | Tăng cường dữ liệu gì? | Lật ngang dọc, đổi nhẹ màu và sáng, phóng thu, ghép mosaic. Không xoay |
| 17 | Vì sao không xoay? | Khung là hình chữ nhật thẳng, xoay làm khung bị lỏng |
| 18 | Có quá khớp không? | Có dấu hiệu khoảng cách lớn: mAP50 valid 0,962 nhưng test 0,528. Một phần do valid là ô cắt giống train |
| 19 | Seed là gì, sao train 3 lần? | Số khởi tạo ngẫu nhiên. Train 3 lần để biết kết quả dao động bao nhiêu |
| 20 | Train mất bao lâu? | Mỗi seed v8 khoảng 48 đến 53 phút trên RTX 3050 Laptop |

### Đánh giá và kết quả

| # | Câu hỏi | Trả lời ngắn |
|---|---|---|
| 21 | Sao không dùng mAP làm thước đo chính? | Người dùng cần số con. mAP đo độ khít khung, không nói trực tiếp đếm lệch bao nhiêu |
| 22 | mAP50-95 chỉ 0,17 trên test, model có kém? | Tôm rất nhỏ, khung lệch vài điểm ảnh là điểm tụt mạnh. Đếm vẫn có thể đúng, nhưng con số này cũng cho thấy test khó |
| 23 | Sai 11% là chính xác 89%? | Không. Đó là sai lệch số đếm trên tập nhỏ. Sót và thừa có thể bù nhau |
| 24 | Ảnh sai nhiều nhất là ảnh nào? | Một ảnh loại A: thật 124, máy đếm 172, lệch 38,7% |
| 25 | Ảnh đúng nhất? | Loại A: thật 109, máy đếm 108 |
| 26 | Test 15 ảnh có đủ không? | Không đủ để kết luận chắc. Vì vậy em coi kết quả là tham khảo |
| 27 | Loại C có 10 ảnh, sao nói trung bình 8 ảnh? | 2 ảnh không có tôm, không tính được sai số tương đối |
| 28 | Vì sao chọn ngưỡng 0,35? | Sai số thấp nhất khi quét ngưỡng. Nhưng chọn trên test nên lạc quan, đúng ra phải chọn trên tập riêng |
| 29 | Seed 2 sai ít hơn, sao dùng seed 0? | Seed 0 tìm được nhiều tôm nhất trên ảnh ngoài: 85%, so với 63% và 68% |
| 30 | v9 tốt hơn, sao không triển khai v9? | v9 mới chứng minh tốt trên nguồn đã có trong train. Trên tập cũ chưa thấy hơn rõ |
| 31 | Model có dùng NMS không? | Có, tệp model dùng `end2end=False` |
| 32 | Làm sao tin số liệu này? | Cấu hình, lịch sử từng epoch và số đếm từng ảnh đều lưu, có script chạy lại |
| 33 | Nhóm tự viết thuật toán YOLO? | Không. Dùng thư viện Ultralytics. Phần nhóm làm là dữ liệu, gán nhãn, cấu hình, đánh giá và dịch vụ |
| 34 | Muốn tốt hơn thì làm gì? | Thêm ảnh nhiều nguồn, duyệt lại nhãn, tập test lớn hơn, chọn ngưỡng trên tập riêng |

## Phần C. Khi bị hỏi mà không chắc

- "Phần này em chưa đo nên chưa dám kết luận."
- "Số đó em đo trên tập nhỏ, em chỉ coi là tham khảo."

Đừng nói: "model chính xác 89%", "YOLO26s chính xác hơn YOLOv8s", "model không cần NMS", "v9 đúng trên mọi nguồn ảnh".

Minh chứng mở khi cần: `KET_QUA_THUC_NGHIEM.docx` và thư mục `minh_chung`.
