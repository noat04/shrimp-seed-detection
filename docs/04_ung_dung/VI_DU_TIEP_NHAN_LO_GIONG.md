# Ví dụ: Lô giống → Tiếp nhận lô

**Toàn bộ dữ liệu dưới đây là giả lập để minh họa**, không phải lô thật. Mã lô, nhà cung cấp, số lượng và ngày đều tự đặt. Ngày lấy mốc 08/11/2026.

## 1. Các trường của form "Tiếp nhận lô"

| Trường | Kiểu | Bắt buộc | Quy tắc kiểm tra |
|---|---|---|---|
| Mã lô | chuỗi, duy nhất | Có | Dạng `LG-YYYYMMDD-NN`, không trùng |
| Loài | chọn từ danh sách | Có | Danh sách: tôm thẻ chân trắng, tôm sú, khác |
| Giai đoạn | chọn từ danh sách | Có | `PL<n>`, n từ 1 đến 20. Trên PL20 là tôm con, ngoài phạm vi model |
| Nhà cung cấp | chuỗi | Có | Tên trại/đại lý |
| SL ban đầu | số nguyên (con) | Có | Lớn hơn 0; **số do nhà cung cấp công bố**, không phải do model đếm |
| Ngày thả | ngày | Có | Không sau ngày tiếp nhận quá 7 ngày |
| Ngày dự kiến bán | ngày | Có | Sau ngày thả |

## 2. Ba lô ví dụ

| Mã lô | Loài | Giai đoạn | Nhà cung cấp | SL ban đầu | Ngày thả | Ngày dự kiến bán |
|---|---|---|---|---:|---|---|
| LG-20261108-01 | Tôm thẻ chân trắng | PL12 | Trại giống Mẫu A | 200.000 | 08/11/2026 | 08/03/2027 |
| LG-20261108-02 | Tôm thẻ chân trắng | PL10 | Đại lý Mẫu B | 150.000 | 09/11/2026 | 09/03/2027 |
| LG-20261110-01 | Tôm sú | PL15 | Trại giống Mẫu C | 100.000 | 10/11/2026 | 10/04/2027 |

Ngày dự kiến bán ở đây chỉ là giá trị ví dụ (khoảng 4 tháng với thẻ chân trắng, 5 tháng với tôm sú). Hãy thay bằng thời gian nuôi thực tế của cơ sở.

### Dạng JSON (lô 01)
```json
{
  "batch_code": "LG-20261108-01",
  "species": "Tôm thẻ chân trắng",
  "stage": "PL12",
  "supplier": "Trại giống Mẫu A",
  "initial_quantity": 200000,
  "stocking_date": "2026-11-08",
  "expected_sale_date": "2027-03-08",
  "intake_photos": [
    {
      "file": "LG-20261108-01_mau1.jpg",
      "model_count": 118,
      "mean_confidence": 0.62,
      "photo_warnings": [],
      "domain_guess": "A"
    }
  ]
}
```

## 3. Phần liên quan đến model

Model **không** quyết định các trường trên. Nó chỉ cung cấp thêm dữ liệu từ ảnh mẫu chụp lúc tiếp nhận (mục `intake_photos`), lấy từ kết quả `/predict`:

| Trường trong ví dụ | Lấy từ | Dùng để |
|---|---|---|
| `model_count` | `count` | Số con đếm được **trong ảnh mẫu**, không phải số lượng cả lô |
| `mean_confidence` | `mean_confidence` | Tham khảo; đã đo cho thấy không báo trước được số đếm sai |
| `photo_warnings` | `photo_warnings` | Nhắc người chụp nếu ảnh vi phạm quy định chụp (mờ, quá nhỏ, ...) |
| `domain_guess` | do người dùng chọn A hoặc C | Ghi loại ảnh để so sánh theo đúng nhóm |

### Điều model làm được và không làm được ở bước này
- **Làm được (có giới hạn):** đếm tôm trong ảnh mẫu loại A hoặc C; sai số đo được khoảng 8% đến 27% tùy ảnh và seed, chưa kiểm chứng đủ trên ảnh thực tế (báo cáo mục 8 và 9).
- **Không làm được:** suy ra SL ban đầu của lô từ một ảnh. Cần mẫu đại diện và thể tích nước đã biết, và quy trình này chưa được đo trong dự án, nên **không tự động điền** `initial_quantity`.
- **Không xác nhận được:** loài và giai đoạn. Đây là thông tin nhà cung cấp khai. Model chỉ nhận ra tôm giống ở dạng nhìn thấy, không phân biệt PL10 với PL12 hay thẻ với sú. Các mốc giai đoạn của loại A, C trong dự án là giả định (TECHSPEC 2.6).
- **Ngoài phạm vi:** tôm trong suốt ruột cam (loại B, thường PL sớm) và tôm trên khoảng PL20 sẽ không được đếm đáng tin.

## 4. Gợi ý quy trình tiếp nhận
1. Nhập 7 trường của lô.
2. Chụp 3 ảnh mẫu theo quy định chụp (báo cáo mục 11).
3. Gọi `/predict` cho từng ảnh; nếu có `photo_warnings` mức `warning` thì chụp lại.
4. Lưu số đếm của ảnh mẫu cùng lô để đối chiếu về sau, **không** dùng làm số lượng lô.
