# Mục lục tài liệu

Tài liệu chia theo mục đích. Nếu mới vào dự án, đọc theo thứ tự ở cột "Đọc khi nào".

## 01_tong_quan: hiểu dự án
| File | Nội dung | Đọc khi nào |
|---|---|---|
| [TECHSPEC.md](01_tong_quan/TECHSPEC.md) | Đặc tả kỹ thuật đầy đủ: phạm vi, dữ liệu, model, API, kết quả, rủi ro | Cần bức tranh toàn bộ |
| [HOC_DU_AN_TU_A_DEN_Z.md](01_tong_quan/HOC_DU_AN_TU_A_DEN_Z.md) | Bản học tổng hợp từ lần review toàn bộ (12/2026): kiến trúc, dữ liệu theo phiên bản, train, đánh giá, test, vấn đề còn tồn tại | Mới vào dự án, cần học nhanh từ đầu đến cuối |
| [PROJECT_STATUS.md](_cu/PROJECT_STATUS.md) | Trạng thái dự án (bản tháng 10) | Cần biết đã làm gì ở giai đoạn đầu |
| [NEXT_STEPS.md](_cu/NEXT_STEPS.md) | Việc cần làm tiếp (bản tháng 10) | Cần lịch sử kế hoạch |

## 02_train_danh_gia: train, đánh giá, bảo vệ
| File | Nội dung | Đọc khi nào |
|---|---|---|
| [QUY_TRINH_TRAIN_VA_DANH_GIA.md](02_train_danh_gia/QUY_TRINH_TRAIN_VA_DANH_GIA.md) | Quy trình train và cách so sánh các lần train, giải thích đơn giản | Cần hiểu cách train và đánh giá |
| [BAO_CAO_MODEL_V9_YOLO26S_SEED2.md](02_train_danh_gia/BAO_CAO_MODEL_V9_YOLO26S_SEED2.md) | Báo cáo model mới nhất (v9): dữ liệu thêm, chọn `conf` trên valid, so sánh v8 và v9 | Cần số liệu của model mới nhất |
| [BAO_CAO_MODEL_V8_YOLO26S_SEED0.md](02_train_danh_gia/BAO_CAO_MODEL_V8_YOLO26S_SEED0.md) | Báo cáo model v8: dataset, nhãn, train, sai số, **quy định chụp ảnh** (v9 dùng chung) | Cần quy tắc nhãn, quy định chụp ảnh, số liệu v8 |
| [HOI_DAP_BAO_VE.md](02_train_danh_gia/HOI_DAP_BAO_VE.md) | Hỏi đáp mô phỏng bảo vệ | Chuẩn bị bảo vệ |

## 03_tich_hop_trien_khai: chạy và tích hợp dịch vụ
| File | Nội dung |
|---|---|
| [HOW_TO_USE_AND_TEST.md](_cu/HOW_TO_USE_AND_TEST.md) | Cách dùng và kiểm thử dataset ban đầu |
| [AI_SERVICE_GUIDE.md](_cu/AI_SERVICE_GUIDE.md) | Ý tưởng đóng gói AI Service |
| [HUONG_DAN_TICH_HOP_AI_SERVICE.md](03_tich_hop_trien_khai/HUONG_DAN_TICH_HOP_AI_SERVICE.md) | Tích hợp vào codebase khác (chạy Python trực tiếp) |
| [HUONG_DAN_DOCKER_AI_SERVICE.md](03_tich_hop_trien_khai/HUONG_DAN_DOCKER_AI_SERVICE.md) | Tích hợp bằng Docker Compose |
| [CLOUDINARY_DATA.md](03_tich_hop_trien_khai/CLOUDINARY_DATA.md) | Dữ liệu lưu trên Cloudinary |
| [ANNOTATED_IMAGE_INTEGRATION.md](03_tich_hop_trien_khai/ANNOTATED_IMAGE_INTEGRATION.md) | Ảnh kết quả có khung |
| [GIAI_THICH_MA_AI_SERVICE.docx](03_tich_hop_trien_khai/GIAI_THICH_MA_AI_SERVICE.docx) | Giải thích mã `ai_service/main.py` và các thư viện (Word) |

## 04_ung_dung: ví dụ nghiệp vụ
| File | Nội dung |
|---|---|
| [VI_DU_TIEP_NHAN_LO_GIONG.md](04_ung_dung/VI_DU_TIEP_NHAN_LO_GIONG.md) | Ví dụ form tiếp nhận lô giống (dữ liệu giả lập) |

## so_do: sơ đồ
[kien_truc_tong_the](so_do/kien_truc_tong_the.png) (kiến trúc tổng thể, mới), [luong_predict](so_do/luong_predict.png) (luồng `/predict`, mới), [dung_dataset](so_do/dung_dataset.png) (quy trình dựng dataset, mới), [dataset_qua_cac_ban](so_do/dataset_qua_cac_ban.png) (dữ liệu qua các bản, mới), [quy_trinh_train](so_do/quy_trinh_train.png) (quy trình huấn luyện, mới), [duong_hoc_v8](so_do/duong_hoc_v8.png) (đường học v8, mới), [project_flow](so_do/project_flow.png), [train_pipeline](so_do/train_pipeline.png), [train_explained](so_do/train_explained.png) (cùng bản `.svg`).

## Lưu ý về độ mới
- `PROJECT_STATUS.md`, `NEXT_STEPS.md`, `HOW_TO_USE_AND_TEST.md`, `AI_SERVICE_GUIDE.md` viết lúc dự án còn dùng YOLOv8n; **số liệu trong đó đã cũ**. Số liệu hiện tại ở `BAO_CAO_MODEL_V9_YOLO26S_SEED2.md`, `BAO_CAO_MODEL_V8_YOLO26S_SEED0.md` và TECHSPEC mục 10 đến 13 (TECHSPEC chưa cập nhật v9).
- Hai hướng dẫn tích hợp và Docker mô tả gói `AI_SERVICE_integration.zip` (model cũ). Gói mới nhất: `AI_SERVICE_integration_v9_yolo26s_seed2.zip` ở thư mục gốc (bản trước: `AI_SERVICE_integration_v8_yolo26s_seed0.zip`).
