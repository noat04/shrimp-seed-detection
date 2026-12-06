# Hỏi đáp mô phỏng bảo vệ: giám thị chưa biết gì về dự án

Số liệu lấy từ `BAO_CAO_MODEL_V8_YOLO26S_SEED0.md`. **GT** là giám thị, **TB** là người trình bày. Ví dụ trả lời nên nói bằng lời của bạn; điểm quan trọng là các con số và lời thừa nhận hạn chế.

---

## Phần 1. Hiểu đề tài

**GT:** Đề tài của em làm gì, nói ngắn gọn?
**TB:** Em làm hệ thống đếm tôm giống trong ảnh. Người dùng chụp một ảnh, hệ thống vẽ một khung quanh từng con tôm và số khung chính là số con đếm được.

**GT:** Tại sao phải đếm bằng máy? Đếm tay không được sao?
**TB:** Tôm giống rất nhỏ và nhiều, đếm tay chậm và dễ nhầm. Mục tiêu của em là cho ra một con số đủ sát để người dùng chỉ cần hiệu chỉnh nhỏ, không phải đếm lại từ đầu.

**GT:** "Tôm giống" ở đây là loại nào, giai đoạn nào?
**TB:** Em phải nói thẳng: em không xác nhận được loài và giai đoạn với trại giống, vì đây là đồ án. Em phân loại ảnh theo đặc điểm nhìn thấy: loại A là tôm nhỏ, thân sẫm, rất dày (có thể khoảng PL8 đến PL15), loại C là ảnh cận cảnh, thưa. Giai đoạn là giả định của em và em đã ghi rõ như vậy trong báo cáo.

**GT:** Vậy model không dùng được cho mọi loại tôm?
**TB:** Đúng. Em chỉ hỗ trợ loại A và C. Loại B (tôm trong suốt, ruột cam) em đã bỏ vì chỉ có 2 ảnh nguồn và không có ảnh để kiểm tra. Tôm to, trên khoảng PL20, cũng ngoài phạm vi.

---

## Phần 2. Dữ liệu

**GT:** Em dạy model bằng dữ liệu gì? Bao nhiêu ảnh?
**TB:** Bộ `dataset_v8` có 1.495 ảnh train, 21 ảnh valid và 15 ảnh test. Dữ liệu gồm ảnh em tự thu, ảnh từ internet có ghi nguồn và giấy phép, và bộ mlpro (giấy phép CC BY 4.0) gồm các mảnh cắt từ khoảng 85 ảnh chụp bằng điện thoại.

**GT:** Làm sao model biết con nào là tôm?
**TB:** Em gán nhãn: vẽ một khung quanh vòng đầu của mỗi con, không vẽ râu và đuôi. Quy ước này phải giống nhau ở mọi ảnh để model học nhất quán. Em phải nói thêm: khi kiểm lại, bộ dữ liệu gốc loại C dùng khung bao cả thân, nên tập train hiện đang trộn hai quy ước.

**GT:** Ai gán nhãn, có kiểm tra chéo không?
**TB:** Em gán ảnh tự thu và ảnh internet; mlpro, bộ ảnh dày PL và bộ dữ liệu gốc dùng nhãn có sẵn. Em chưa có người thứ hai kiểm, kể cả 22 ảnh mlpro dùng để đánh giá, nên số đếm tay của chúng vẫn là tạm thời. Đây là việc em sẽ làm tiếp.

**GT:** Làm sao em chắc ảnh dùng để kiểm tra không lọt vào lúc học?
**TB:** Em chia theo ảnh gốc, tức mọi mảnh cắt và bản biến đổi của một ảnh nằm cùng một phần, và bỏ file trùng từng byte. Ảnh giữ riêng không bao giờ được đưa vào train. Nhưng khi kiểm lại bằng mã băm hình ảnh, em phát hiện 4 trong 10 ảnh test loại C trùng cảnh với một ảnh train (cùng chậu, cùng góc máy, khác tên file), nên kết quả test loại C có thể lạc quan. Valid thì sạch.

---

## Phần 3. Mô hình

**GT:** Em dùng thuật toán gì?
**TB:** YOLO26s, một model phát hiện đối tượng. Nó có khoảng 9,95 triệu tham số, file nặng 20,4 MB. Em chỉ có một lớp là `shrimp-seed`.

**GT:** Tại sao chọn YOLO26s? Có so với model khác không?
**TB:** Em so với YOLOv8s trên cùng dữ liệu, mỗi loại 3 seed. Hai model ngang nhau trong mức nhiễu giữa các seed, nên em chọn YOLO26s. Em chưa so với phương pháp đếm khác như hồi quy mật độ.

**GT:** "Seed" là gì? Sao phải train nhiều lần?
**TB:** Seed quyết định thứ tự ảnh và các phép biến đổi ngẫu nhiên khi học. Cùng dữ liệu và cấu hình mà đổi seed, sai số đếm của em từng dao động từ 8% đến 27%. Vì vậy một lần train không đủ để kết luận.

**GT:** Em train như thế nào?
**TB:** 60 epoch, ảnh 640 px, batch 4 vì GPU chỉ 4 GB. Em lật ảnh ngang và dọc, tắt xoay vì xoay làm khung quanh con tôm mảnh bị lỏng. Mất khoảng 48 phút, em chọn kết quả epoch 46 theo ảnh valid chứ không theo ảnh test.

---

## Phần 4. Kết quả

**GT:** Kết quả của em tốt đến mức nào?
**TB:** Trên ảnh valid, mAP50 đạt 0,962. Nhưng valid chỉ có 21 ảnh và cùng nguồn với train, nên con số này lạc quan. Trên ảnh test, mAP50 là 0,528. Với mục tiêu là đếm, em quan tâm sai số đếm nhiều hơn.

**GT:** Sai số đếm là bao nhiêu?
**TB:** Ở ngưỡng `conf` 0,35, sai số trung bình khoảng 7% đến 11% trên các tập em đã thử. Nhưng em phải nói: con số này lạc quan, và qua các lần train khác nhau nó có thể từ 8% đến 27%.

**GT:** Em nói "lạc quan" là sao? Tại sao không báo con số thật?
**TB:** Có ba lý do: ngưỡng 0,35 em chọn bằng chính ảnh test, tập test và tập giữ riêng chỉ vài đến mười mấy ảnh mỗi loại, và ảnh giữ riêng mlpro chỉ từ một nơi chụp. Em không có đủ ảnh từ nơi khác để nói chắc hơn.

**GT:** Model đếm dư hay đếm thiếu?
**TB:** Ở loại A, model đếm dư cả 5 ảnh test, khoảng 10%. Lệch cùng một chiều như vậy là điểm em lưu ý vì nó không tự triệt tiêu khi lấy nhiều mẫu.

**GT:** mAP50-95 của em chỉ 0,173, sao thấp vậy?
**TB:** Khung em gán tay thường to hơn khung model vẽ, nên chỉ số đo độ khớp khung bị kéo xuống. Số đếm vẫn dùng được vì đếm theo số khung, nên em đo thêm bằng tiêu chí tâm khung dự đoán nằm trong khung thật.

---

## Phần 5. Tham số, độ tin cậy

**GT:** `conf` em nhắc là gì?
**TB:** Là ngưỡng điểm tối thiểu để giữ một khung. Dưới ngưỡng thì khung bị bỏ. Ngưỡng thấp thì bắt được nhiều hơn nhưng dễ đếm dư, ngưỡng cao thì bỏ bớt cả tôm thật và dễ đếm thiếu.

**GT:** Vì sao em chọn 0,35 thay vì 0,25?
**TB:** Ở 0,25, loại A trên test cũ lệch khoảng 21,6% và đếm dư cả 5 ảnh. Ở 0,35, sai số xuống khoảng 10,8%. Nhưng như em nói, em chọn bằng ảnh test, nên 0,35 chỉ là ứng viên cần kiểm lại trên ảnh mới.

**GT:** Model cho điểm 0,9 thì tôi tin được là đúng không?
**TB:** Không nên. Điểm confidence không phải xác suất đúng. Trong dự án, nó không báo trước được số đếm sai.

---

## Phần 6. Giới hạn, câu hỏi khó

**GT:** Ảnh có 500 con thì sao?
**TB:** Em chưa đo. Tập em thử chỉ đến khoảng 150 đến 254 con trên một ảnh. Ở 500 con, đầu tôm nhỏ và chồng lên nhau hơn, nên sai số có thể lớn hơn và em không biết chắc bao nhiêu.

**GT:** Em đã thử cải thiện bằng cách xử lý ảnh trước chưa?
**TB:** Đã thử tăng độ tương phản (CLAHE), tăng kích thước ảnh, cân bằng màu, cắt ô và TTA. Không cách nào thắng rõ ràng. CLAHE và TTA còn làm xấu đi. Em kết luận đòn bẩy chính là dữ liệu, không phải xử lý ảnh.

**GT:** Vậy muốn tốt hơn thì làm gì?
**TB:** Thêm ảnh từ nhiều nơi và nhiều máy chụp theo quy định chụp ảnh em đã đặt ra, có người thứ hai đếm tay để có thước đo đáng tin, và kiểm tra lại nhãn ở những ảnh model đếm dư.

**GT:** Ảnh chụp thế nào thì model sai?
**TB:** Ảnh mờ, quá nhỏ, nền lẫn đốm bẩn, ảnh chụp lại từ màn hình, hoặc tôm quá to. Hệ thống có sẵn cảnh báo `photo_warnings` cho một số dấu hiệu như độ phân giải thấp, mờ, quá tối, tôm quá nhỏ hoặc quá lớn. Ngưỡng cảnh báo là ước lượng, em chưa kiểm chứng là cảnh báo đi cùng số đếm sai.

---

## Phần 7. Ứng dụng

**GT:** Có thể dùng kết quả này để mua bán, tính tiền không?
**TB:** Em cho là chưa. Sai số 8% đến 27% và lệch một chiều. Với lô giá trị 30 triệu đồng (giả định giá 150 đồng/con, 200.000 con), lệch 10% là 3 triệu đồng. Em đề xuất dùng để ước lượng nhanh hoặc kiểm tra chéo với đếm tay, chứ không để chốt thanh toán.

**GT:** Từ ảnh đếm được 500 con, suy ra cả lô có bao nhiêu?
**TB:** Em không tự động suy ra. Cần mẫu đại diện và thể tích nước đã biết, và quy trình đó chưa được em đo, nên số lượng ban đầu của lô vẫn do nhà cung cấp khai.

**GT:** Hệ thống chạy thế nào?
**TB:** Là một dịch vụ FastAPI. Gửi ảnh vào `/predict` thì nhận số đếm, các khung, độ tin cậy trung bình và danh sách cảnh báo. Mỗi lần gọi đều tải ảnh lên Cloudinary, em lưu ý đây là vấn đề riêng tư và chi phí cần cân nhắc khi triển khai.

---

## Phần 8. Câu hỏi xoáy

Dấu ⚠ đánh dấu chỗ dễ bị bắt lỗi; nên chủ động nhắc trước.

### 8.1 Dữ liệu

**GT:** Em có 1.495 ảnh, đó có phải 1.495 ảnh khác nhau không?
**TB:** Dạ không. Em có 106 ảnh gốc loại A và 429 ảnh gốc loại C. Loại A được cắt thành ô 320 pixel nên thành 947 file. Tính ảnh gốc thì khoảng 535 ảnh.

**GT:** Tại sao chỉ cắt ô loại A mà không cắt loại C?
**TB:** Loại A có tôm rất nhỏ và dày. Đưa nguyên ảnh vào thì model thu về 640 pixel và đầu tôm chỉ còn vài pixel. Cắt ô 320 rồi phóng lên 640 thì mỗi con to gấp đôi. Loại C là ảnh cận cảnh, tôm đã đủ to.

**GT:** Ảnh test có bị cắt ô không?
**TB:** Không, ảnh test giữ nguyên để đo đúng như khi người dùng gửi cả ảnh. ⚠ Ảnh valid loại A thì có bị cắt ô, nên điểm trên valid và test không đo cùng một kiểu ảnh; đây là một lý do valid cao hơn test nhiều.

**GT:** Ba phần tư dữ liệu train từ một nguồn. Model có học thuộc nơi chụp đó không?
**TB:** Có nguy cơ đó. Em chứng minh được một trường hợp: ảnh tôm trong suốt em tự thu chỉ có 5 file, và model gần như không nhận ra con nào trên đó dù đã học trên chính ảnh ấy. Em chưa có đủ ảnh từ nơi khác để đo mức tổng quát hóa.

**GT:** Trong train có ảnh không có tôm không?
**TB:** Có 29 ảnh, đều là loại C, để dạy model rằng nền trống thì không vẽ khung. ⚠ Với loại A, script bỏ mọi ô không có tôm, nên model hầu như không thấy ô nền trống của loại A. Điều này có thể góp phần vào việc đếm dư, nhưng em chưa kiểm chứng.

**GT:** Sao không cân bằng hai loại bằng cách nhân bản ảnh?
**TB:** Sau khi thêm mlpro, hai loại đã đủ lớn (947 và 548 file), mà nhân bản dễ làm model học thuộc bản sao. Ở v8 em tắt cân bằng. Đây là lựa chọn của em, em chưa so sánh có và không cân bằng ở v8.

### 8.2 Model và train

**GT:** Sao chọn YOLO mà không đếm bằng hồi quy mật độ?
**TB:** YOLO cho vị trí từng con nên người dùng kiểm tra được bằng mắt chỗ đếm sai; hồi quy mật độ chỉ cho một con số. Em chưa so sánh hai cách bằng thực nghiệm.

**GT:** Sao chọn YOLO26s mà không phải YOLOv8s?
**TB:** Em train cả hai, mỗi model 3 seed, kết quả ngang nhau trong mức dao động giữa các seed. Em chọn YOLO26s vì là bản mới hơn và có chế độ đầu cuối không cần NMS. Em không nói YOLO26s tốt hơn.

**GT:** Sao bản "s" mà không phải "n" hay "m"?
**TB:** GPU em chỉ 4 GB, batch 8 đã hết bộ nhớ; bản "m" phải giảm batch nữa. Bản "n" là model đầu tiên của dự án nhưng train trên dữ liệu khác. Em chưa so n, s, m trên cùng `dataset_v8`.

**GT:** Train từ đầu hay tinh chỉnh?
**TB:** Tinh chỉnh từ trọng số đã học sẵn `yolo26s.pt` (học trên tập COCO). Model đã biết nhìn cạnh và hình dạng, em chỉ dạy thêm riêng cho tôm.

**GT:** 60 epoch có đủ không, có bị học thuộc không?
**TB:** Đường mAP trên valid đi ngang từ khoảng epoch 25, em chọn epoch 46 theo valid. ⚠ Valid chỉ 21 ảnh và cùng nguồn với train, nên đường này không chứng minh được model không học thuộc. Khoảng cách giữa valid (0,962) và test (0,528) là dấu hiệu model kém tổng quát hóa.

**GT:** Em báo seed nào? Có chọn seed đẹp nhất không?
**TB:** Em báo seed 0, kèm bảng cả 3 seed. Em không chọn seed theo điểm test.

### 8.3 Đánh giá

**GT:** `conf` 0,35 em chọn thế nào?
**TB:** ⚠ Em chọn bằng chính ảnh test, là mức có sai số thấp nhất trong các mức em thử, nên 10,8% là lạc quan. Cách đúng là chọn bằng valid hoặc ảnh mới.

**GT:** mlpro loại C sai 31,7%, sao em nói model ổn?
**TB:** Em không nói model ổn với loại C trên mlpro. Ảnh chỉ có 1 đến 8 con, lệch một con đã là 12% đến 100%. Chiều lệch trung bình chỉ +0,6 con mỗi ảnh; em báo đúng con số đó.

### 8.4 Thư viện

**GT:** Em dùng những thư viện nào?
**TB:** Ultralytics 8.4.198 để train và chạy YOLO; PyTorch 2.7.1 là nền tính toán; FastAPI và Uvicorn để dựng và chạy API; python-multipart để đọc file gửi lên; Pillow để mở và lưu ảnh; NumPy để xử lý mảng pixel và cắt ô; OpenCV để đo độ mờ trong phần cảnh báo ảnh; Cloudinary để lưu ảnh; python-dotenv để đọc khóa từ `.env`.

**GT:** Sao lại cần PyTorch trong mã API?
**TB:** Chỉ một chỗ: khi cắt ô, em gộp khung của các ô rồi tự dựng đối tượng kết quả để vẽ, mà đối tượng đó nhận tensor PyTorch.

**GT:** Phiên bản Ultralytics có quan trọng không?
**TB:** ⚠ Có. YOLO26 cần bản 8.4 trở lên. File `requirements.txt` ở gốc dự án vẫn ghim 8.3.184; gói đóng gói thì đã ghim đúng 8.4.198.

### 8.5 API trả về gì và tại sao

**GT:** API trả về những gì?
**TB:** `count`; `detections` gồm từng khung với điểm và tọa độ; `max_det` và `max_det_reached`; `mean_confidence` và `low_confidence_ratio` chỉ để tham khảo; `photo_warnings`; và đường dẫn ảnh gốc, ảnh vẽ khung trên Cloudinary cùng kích thước ảnh.

**GT:** Sao trả cả từng khung, không chỉ con số?
**TB:** Vì model không hoàn hảo. Có khung thì người dùng thấy model đếm nhầm ở đâu và tự sửa.

**GT:** `max_det_reached` để làm gì?
**TB:** Model có giới hạn số khung. Trước đây giới hạn là 300, ảnh dày bị cắt mà người dùng không biết. Em nâng lên 1000 và thêm cờ này.

**GT:** Sao không trả "độ chính xác %" cho mỗi ảnh?
**TB:** Sai số chỉ tính được khi có số đếm thật để so, mà ảnh người dùng gửi thì không có. Điểm confidence em đã đo, nó không báo trước được số đếm sai. Trả "% chính xác" sẽ làm người dùng tin sai.

**GT:** Sao lưu ảnh lên Cloudinary? Có vấn đề gì không?
**TB:** Để ứng dụng chính hiển thị lại ảnh và để sau này có ảnh thật đo lại sai số. Vấn đề là riêng tư và chi phí, vì mỗi lần gọi đều tải lên. Chưa cấu hình Cloudinary thì API trả 503 trước khi chạy model.

**GT:** `conf` mặc định là 0,25 nhưng em khuyên 0,35. Sao không đổi?
**TB:** Vì 0,35 chưa được kiểm chứng trên ảnh mới. Em để người gọi tự truyền `conf=0.35`, và chỉ đổi mặc định sau khi chọn lại bằng valid.

### 8.6 Gói đóng gói `AI_SERVICE/`

**GT:** Gói gồm những file nào, vì sao?

| File | Lý do có trong gói |
|---|---|
| `app/main.py` | Toàn bộ API: nhận ảnh, chạy model, trả JSON |
| `app/photo_check.py` | Cảnh báo ảnh chụp, `main.py` gọi đến |
| `app/cloudinary_config.py` | Đọc khóa và cấu hình Cloudinary |
| `app/__init__.py` | Để import được `app.main` |
| `models/best.pt` | Trọng số model v8 seed 0, thứ duy nhất của phần train cần cho dự đoán |
| `requirements.txt` | Ghim phiên bản thư viện, nhất là Ultralytics 8.4.198 |
| `Dockerfile` | Dựng container chạy ở máy khác |
| `.env.example` | Mẫu tên biến, không chứa khóa thật |
| `.gitignore` | Ngăn đẩy nhầm `.env` và môi trường ảo lên Git |
| `README.md` | Cách chạy, ý nghĩa kết quả, giới hạn |
| `docs/BAO_CAO_MODEL_V8_YOLO26S_SEED0.md` | Để người tích hợp biết model đáng tin đến đâu |

**GT:** Sao không đưa dataset, thư mục `runs`, script train vào gói?
**TB:** Dịch vụ chỉ dự đoán, không train. Mọi điều model học được nằm trong `best.pt`. Dataset và `runs` rất nặng, có ảnh của bên thứ ba, và không cần khi chạy.

**GT:** Sao chỉ lấy `best.pt`, không lấy `last.pt`?
**TB:** `best.pt` là epoch tốt nhất theo valid (epoch 46); `last.pt` là epoch cuối, không được chọn. Đưa cả hai dễ gây nhầm.

**GT:** Sao không có file `.env` và `.venv`?
**TB:** `.env` chứa khóa bí mật Cloudinary, đưa vào là lộ khóa; người nhận tự điền từ `.env.example`. `.venv` gắn với máy và hệ điều hành của em, chép sang máy khác thường không chạy; người nhận cài lại từ `requirements.txt` hoặc dùng Docker.

**GT:** Dockerfile chép những gì?
**TB:** Chỉ `app/` và `models/`, cộng cài thư viện từ `requirements.txt`. Em thêm `libgl1` và `libglib2.0-0` vì OpenCV cần chúng trên `python:3.11-slim`. `MODEL_PATH` đặt sẵn là `/app/models/best.pt`, cổng 8001.

**GT:** Gói đã chạy thử chưa? Có test không?
**TB:** Em đã giải nén gói vào thư mục riêng và gọi `/health`, `/predict` thật với Cloudinary giả lập; model nạp được và đếm đúng như trong dự án. ⚠ Em chưa build Docker image thật, và gói chưa kèm thư mục `tests/` (20 test đang nằm trong dự án gốc).

**GT:** Đưa gói vào hệ thống khác thì nối thế nào?
**TB:** Chạy như một dịch vụ riêng. Backend gọi `http://<tên dịch vụ>:8001/predict` và lưu JSON cùng `public_id` của ảnh. Giao diện gọi backend, không gọi thẳng dịch vụ AI.

---

## Câu kết

**GT:** Nếu phải nói một điều em chưa làm được, đó là gì?
**TB:** Em chưa chứng minh được model đáng tin trên ảnh từ nơi chụp mới và ở mật độ rất dày. Em có số liệu cho ảnh cùng nguồn, còn phần còn lại em đã ghi là giả định hoặc chưa kiểm chứng, và nêu rõ hướng làm tiếp.

---

## Các điểm yếu nên tự nêu trước khi bị hỏi
1. Tập test và tập giữ riêng nhỏ, một nơi chụp.
2. `conf` 0,35 chọn bằng ảnh test.
3. Loài và giai đoạn chỉ là giả định, không xác nhận được với trại giống.
4. 4 trong 10 ảnh test loại C trùng cảnh với ảnh train.
5. Tập train trộn hai quy ước nhãn (khung đầu và khung cả thân); chưa có người thứ hai kiểm nhãn.
6. Valid loại A bị cắt ô còn test thì không.
7. `requirements.txt` gốc ghim sai phiên bản Ultralytics; Docker chưa build thật; gói chưa kèm test.
