# Kịch bản trình bày ChillShrimp

Thứ tự theo 21 slide. Chữ trong ngoặc vuông là thao tác, không đọc.

## Bố cục và thời gian

Thời lượng ước theo tốc độ nói khoảng 170 đến 200 tiếng mỗi phút; hãy bấm giờ lại khi tập.

| Phần | Người trình bày | Slide | Nội dung | Thời lượng |
|---|---|---|---|---:|
| 1 | Minh Toàn | 1 đến 6 | Bài toán, vòng đời lô giống, mục tiêu, vai trò | 1 phút 45 |
| 2 | Minh Toàn | 7 đến 10 | Công nghệ, kiến trúc, thiết kế | 1 phút 15 |
| 3 | Minh Toàn | 11 đến 15 | AI đếm tôm | 2 phút 15 |
| 4 | Như Ý | 16, 17 | Trợ lý chat | 30 giây |
| 5 | Như Ý | Demo | Chạy hệ thống | 3 phút 15 |
| 6 | Như Ý | 18 đến 21 | Kiểm thử, ưu điểm, hạn chế, hướng phát triển | 1 phút |
| | | | **Tổng** | **khoảng 10 phút** |

## Phần 1. Bài toán và phạm vi (Minh Toàn)

### Slide 1. Trang bìa

Kính chào quý thầy cô trong hội đồng. Em là Nguyễn Danh Minh Toàn, cùng bạn Phạm Như Ý, dưới sự hướng dẫn của thầy Nguyễn Vũ Lâm. Nhóm em xin trình bày đề tài ChillShrimp, hệ thống quản lý trại tôm, cua giống ứng dụng xử lý ảnh và trí tuệ nhân tạo.

### Slide 2. Vấn đề

[Chỉ số liệu] Con giống là nền tảng của ngành tôm. Năm 2025, cả nước cần khoảng 140 đến 150 tỷ con tôm giống.

[Chỉ ba thẻ] Nhiều trại vẫn ghi sổ tay và bảng tính riêng, từ đó sinh ra ba khó khăn. Một là khó truy vết một lô giống. Hai là nước vượt ngưỡng mà phát hiện chậm. Ba là đếm tôm bằng mắt, tốn thời gian và mỗi lần một số. ChillShrimp giải quyết cả ba trong một hệ thống.

### Slide 3. Vòng đời một lô giống

Mọi chức năng xoay quanh lô giống: thiết lập trại và bể, nhận lô vào bể trống, ương với nhật ký, cảnh báo, đếm mẫu và cấp vật tư, sau đó bán, giao hàng, thu tiền. Giao hết thì bể chuyển sang vệ sinh để nhận lô mới.

### Slide 4. Mục tiêu

Mục tiêu là số hóa quy trình từ nhận lô đến xuất bán: truy vết được lô, cảnh báo kịp thời đúng người, và dùng AI hỗ trợ đếm, còn con số cuối do kỹ thuật viên xác nhận.

### Slide 5 và 6. Vai trò

[Chỉ các cột, không đọc bảng] Có năm vai trò: chủ trại, quản lý trại, quản lý khu vực, kỹ thuật viên và nhân viên kho. Quyền được xét theo cả vai trò lẫn khu vực, nên hai kỹ thuật viên ở hai khu không sửa được số liệu của nhau.

Đề tài không làm nuôi thương phẩm, tôm bố mẹ, chẩn đoán bệnh và thiết bị đo tự động.

> Chuyển ý: "Để hiện thực các chức năng này, nhóm em dùng những công nghệ sau."

## Phần 2. Công nghệ và thiết kế (Minh Toàn)

### Slide 7. Công nghệ

[Chỉ từng dòng] Giao diện dùng Vue 3, Vuetify và đóng gói Android bằng Capacitor để chụp mẫu tại bể. Backend dùng Node.js và Express. Dữ liệu nằm trên PostgreSQL qua Prisma, dùng transaction và khóa dòng để hai người không bán trùng một lô. Đăng nhập dùng Neon Auth. Phần AI viết bằng Python, FastAPI, mô hình chạy dạng ONNX để vừa máy chủ 512 MB. Ngoài ra có Socket.IO cho cảnh báo, Cloudinary lưu ảnh, Gemini và Tavily cho trợ lý chat.

### Slide 8. Kiến trúc

[Chỉ từ trái sang phải] Kiến trúc client–server ba tầng, kèm dịch vụ AI độc lập. Web và app gọi backend; mọi yêu cầu được kiểm tra đăng nhập và phân quyền trước. Khi cần đếm, backend gửi ảnh sang AI Service, nhận về số đếm và ảnh đã khoanh khung. Trợ lý chat là dịch vụ riêng, muốn lấy dữ liệu trại phải đi qua backend.

Tách AI ra vì mô hình viết bằng Python, thư viện nặng, và đổi mô hình chỉ cần thay tệp trọng số.

### Slide 9 và 10. Use case và sơ đồ lớp

[Chỉ sơ đồ] Sơ đồ use case có bảy tác nhân: năm vai trò, AI Service và dịch vụ mô hình ngôn ngữ. Sơ đồ lớp có 28 lớp ứng với 28 bảng, đọc theo vòng đời: trại, khu vực, ao bể, lô giống, nhật ký, đơn bán.

> Chuyển ý: "Tiếp theo, em xin trình bày phần trí tuệ nhân tạo."

## Phần 3. AI đếm tôm (Minh Toàn)

### Slide 11. Cách tiếp cận

Người dùng cần biết số con và cần đối chiếu máy đã đếm những con nào, nên nhóm chọn phát hiện vật thể: mỗi con một khung, số con bằng số khung.

Nhóm fine-tune YOLO26s từ trọng số có sẵn vì dữ liệu ít. Mô hình có 9,95 triệu tham số, huấn luyện được trên GPU 4 GB, mỗi lần khoảng 50 phút. Dữ liệu train gồm 1.495 file ảnh sau khi cắt ô, với gần 37 nghìn khung.

[Chỉ ba thẻ và hai ảnh] Quy trình: kiểm tra chất lượng ảnh, phát hiện từng con, đếm các khung có độ tin cậy từ 0,35. Ảnh ví dụ đếm tay 109 con, AI đếm 108.

### Slide 12. Hai loại dữ liệu

Loại A là ảnh dày, tôm nhỏ, trên 100 con, được cắt ô 320 pixel. Loại C là ảnh cận cảnh, tôm thưa. Mảnh cắt của cùng một ảnh gốc luôn nằm chung một tập, để mô hình không thấy trước đề.

Nhóm em xin nói trước một hạn chế: khoảng 88% mảnh loại A đến từ cùng một bộ ảnh chụp trong hai ngày.

### Slide 13. Độ chính xác

[Thẻ 1] Thước đo chính là sai số đếm. Trên 15 ảnh test, sai số khoảng 11% ở cả hai loại. Con số này lạc quan, vì ngưỡng được chọn trên chính các ảnh đó.

[Thẻ 2] Trên 24 ảnh từ nguồn mới, sai số là 59%, chủ yếu đếm thiếu, đúng với hạn chế dữ liệu vừa nêu. Khi bổ sung ảnh cùng kiểu để train bản v9, trung bình ba lần train giảm từ 48% còn 17%; nhưng ảnh thử cùng nguồn với dữ liệu thêm, nên bản triển khai vẫn là v8.

[Thẻ 3] Bản ONNX cho số đếm trùng mô hình gốc ở 138 trên 138 lần chạy.

[Chỉ dải dưới] Vì vậy AI chỉ hỗ trợ, kỹ thuật viên quyết định con số cuối, và số này được lưu riêng.

### Slide 14. Ảnh minh họa

[Chỉ từng ảnh] Khung màu cam là tôm mô hình phát hiện. Đây là ảnh chọn để minh họa; tính trung bình trên 5 ảnh test loại A, mô hình đếm dư khoảng 12 con mỗi ảnh.

### Slide 15. Ngưỡng 0,35

Nhóm chọn 0,35 vì sai số trên test thấp nhất. Trên tập valid thì 0,25 đến 0,30 tốt hơn, còn ở 0,35 sai số trung bình ba lần train là 7,8%. Ngưỡng này cần được chọn lại trên một tập ảnh riêng.

> Chuyển lời: "Ngoài đếm tôm, hệ thống còn trợ lý chat. Phần này xin mời bạn Như Ý."

## Phần 4. Trợ lý chat (Như Ý)

### Slide 16. Trợ lý giúp gì

Trợ lý giúp ba việc: hỏi dữ liệu của trại, tìm thông tin trên web có kèm nguồn, và điền sẵn biểu mẫu nhật ký để người dùng kiểm tra rồi lưu.

### Slide 17. Cách hoạt động

[Chỉ theo mũi tên] Backend kiểm tra quyền, Gemini chọn công cụ, công cụ đọc dữ liệu qua API bằng phiên của người hỏi, rồi trợ lý soạn câu trả lời. Vì không truy cập trực tiếp cơ sở dữ liệu, trợ lý không xem được quá quyền của người hỏi.

> Chuyển ý: "Sau đây nhóm em xin demo hệ thống."

## Phần 5. Demo (Như Ý)

| Bước | Thời gian | Thao tác | Lời nói |
|---|---:|---|---|
| 1 | 20 giây | Đăng nhập chủ trại | "Dashboard cho thấy các khu, lô đang ương và cảnh báo." |
| 2 | 30 giây | Nhận lô vào bể A1 trống | "Bể tự chuyển sang đang nuôi." |
| 3 | 40 giây | Kỹ thuật viên ghi pH vượt ngưỡng | "Cảnh báo hiện ngay, không cần tải lại trang." |
| 4 | 45 giây | Chụp mẫu trên app, chạy AI | "AI khoanh từng con; kỹ thuật viên nhập số xác nhận." |
| 5 | 30 giây | Hỏi "Hôm nay tôi cần làm gì?", rồi "Ghi thay nước 30% cho bể A1" | "Trợ lý điền sẵn biểu mẫu nhưng không tự lưu." |
| 6 | 30 giây | Lập đơn, thu tiền, xem báo cáo | "Báo cáo xuất được ra Excel." |

**Dự phòng khi phần AI không chạy** (mất mạng hoặc máy chủ ngủ), chạy tại thư mục dự án AI:

```powershell
.\.venv26\Scripts\python.exe predict_folder.py --source dataset_v8\test\images --model runs\detect\v8_yolo26s_seed0\weights\best.pt --conf 0.35
```

Ảnh có khung nằm trong `predict_out`. Lệnh sẽ cảnh báo ảnh chỉ 640 px; nói rằng đây là ảnh trong tập dữ liệu, ảnh chụp thật nên từ 1600 px.

## Phần 6. Kết quả và kết luận (Như Ý)

### Slide 18. Kiểm thử và triển khai

[Chỉ bảng] Kiểm thử chức năng 108 trường hợp thuộc năm chức năng chính, đều đạt. Kiểm thử đơn vị 153 ca cho backend và frontend, đều đạt. Hệ thống đã triển khai thử trên Vercel, Render và app Android; chưa kiểm thử tải và chưa dùng thử tại trại.

### Slide 19. Ưu điểm

[Chỉ từng thẻ] Quy trình liền mạch; phân quyền theo vai trò và khu vực; số liệu nhất quán khi nhiều người thao tác; cảnh báo tự sinh đến đúng người; kết quả AI truy vết được; báo cáo theo ngày, tuần, tháng.

### Slide 20. Hạn chế

Sai số còn cao trên ảnh từ nguồn mới; tập test nhỏ; nhãn bên thứ ba chưa duyệt tay hết. Hệ thống chưa đánh giá kích thước, màu sắc, độ đồng đều, hao hụt và chưa xử lý video.

### Slide 21. Hướng phát triển và cảm ơn

Nhóm sẽ thu ít nhất 100 ảnh tại trại, đếm tay độc lập, đặt mục tiêu sai số không quá 10%; chọn ngưỡng trên tập riêng; đo kích thước tôm; tính giá vốn theo lô và kết nối cảm biến.

Nhóm em xin chân thành cảm ơn quý thầy cô và mong nhận được góp ý.

## Câu hỏi thường gặp về AI

| Câu hỏi | Trả lời |
|---|---|
| Sai số thật là bao nhiêu? | Khoảng 11% trên test cũ (lạc quan); 59% trên nguồn mới. Không có một con số chung. |
| Vì sao YOLO26s mà không YOLOv8s? | Độ chính xác ngang nhau. YOLO26s ít tham số hơn (9,95 so với 11,14 triệu), file nhỏ hơn, có thêm chế độ không NMS để phát triển. |
| Model có dùng NMS không? | Có. Chế độ không NMS có sẵn nhưng chưa dùng. |
| Vì sao batch 4? | Giới hạn GPU 4 GB; batch 8 hết bộ nhớ. |
| Vì sao 60 epoch? | Fine-tune; bản tốt nhất của v8 rơi ở epoch 42 đến 46. |
| Vì sao tắt xoay? | Xoay làm khung nhãn lỏng (Kalra và cộng sự, ICCV 2021). Nhóm chưa làm thí nghiệm bật/tắt. |
| Vì sao train 3 seed? | Cùng cấu hình mà sai số loại A ở ngưỡng 0,25 dao động 10% đến 24%. |
| Seed và ngưỡng khác gì? | Seed quyết định model train ra; ngưỡng là mức lọc khi đếm. |
| Sao mAP valid 0,96 mà test 0,53? | Valid là ô cắt giống ảnh train; test là ảnh nguyên bản, khó hơn. |
| Tốc độ? | Khoảng 125 ms mỗi ảnh trên CPU, 23 ms trên GPU RTX 3050 Laptop, đo bằng PyTorch. |
| Sao không dùng v9? | v9 chỉ tốt hơn rõ trên nguồn PL-BABY đã có trong dữ liệu train; các tập khác chưa kết luận được. |

## Chuẩn bị trước buổi bảo vệ

- Mở hệ thống trước vài phút để đánh thức máy chủ miễn phí; quay sẵn video demo dự phòng.
- Chạy thử lệnh dự phòng một lần trên đúng máy mang đi.
- Không đọc bảng ở slide 5, 6, 7; chỉ nêu ví dụ.
- Bấm giờ khi tập. Nếu quá giờ, rút slide 9, 10 và 14 còn một câu.
- Không nói "YOLO26s chính xác hơn", "model không cần NMS" hay "sai số chỉ 11%" mà thiếu chữ "trên tập test cũ".
