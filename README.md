# ParkingAI · Website Demo Giám sát Đỗ xe Trái phép & Nhận diện Biển số (ALPR)

Ứng dụng web **Streamlit** giao diện tiếng Việt chạy hoàn toàn cục bộ (local) trên Windows, phục vụ demo trực tiếp khi bảo vệ đồ án tốt nghiệp **ParkingAI**.

---

## 1. Cấu trúc thư mục dự án

```text
ParkingViolationAI/
├── app.py                        # Điểm vào chính của Streamlit
├── requirements.txt              # Danh sách thư viện cần cài
├── ParkingAI_ALPR_Runtime.zip    # (Đặt vào đây) Gói model ZIP từ thư mục alpr_international
├── ParkingAI_ALPR_Runtime/       # (Hoặc thư mục đã giải nén sẵn)
├── demo_videos/                  # Đặt các video CCTV (.mp4) demo vào đây
├── configs/clips/                # Tự động lưu cấu hình vùng cấm & OCR theo từng clip
├── local_data/
│   ├── runtime_extracted/        # Gói ZIP được giải nén tự động
│   ├── uploads/                  # Video MP4 tải lên từ giao diện
│   └── runs/                     # Bằng chứng cục bộ: events.csv, events.json, ảnh khung hình, ảnh crop biển
├── src/                          # Xác minh runtime, xử lý video, đa giác, nhật ký sự kiện, tải CSV
├── components/                   # Canvas vẽ đa giác chuẩn hóa [0,1] & bộ phát giọng nói tiếng Việt
├── ui/                           # Trang Demo Video & Trang Đánh giá Mô hình
└── tests/                        # Bộ kiểm thử tự động pytest
```

---

## 2. Hướng dẫn chuẩn bị gói model ZIP và video demo

1. **Đặt gói model:**
   - Chép tệp `ParkingAI_ALPR_Runtime.zip` (từ thư mục `alpr_international`) vào **thư mục gốc dự án** (`D:\AI_Projects\ParkingViolationAI\ParkingAI_ALPR_Runtime.zip`), **hoặc** giữ thư mục `ParkingAI_ALPR_Runtime/` đã giải nén sẵn.
   - Ngoài ra, có thể tải tệp `.zip` trực tiếp từ thanh bên trái trên giao diện web.
   - Ứng dụng tự động xác minh `runtime_manifest.json` (phiên bản `schema=1`, trạng thái `full` hay `smoke`, đủ hai cấu hình OCR `international` và `vietnam`, và đủ các tệp trọng số). Nếu thiếu tệp hoặc sai phiên bản, ứng dụng sẽ liệt kê rõ tên tệp cần bổ sung.
2. **Đặt video CCTV demo:**
   - Chép các tệp video `.mp4` vào thư mục `demo_videos/` (hoặc tải lên trực tiếp tại Bước 1 trên giao diện).

---

## 3. Cài đặt thư viện và chạy ứng dụng (Windows)

Mở **PowerShell** hoặc **Command Prompt** tại thư mục gốc dự án:

```powershell
# 1. Cài đặt thư viện cần thiết
python -m pip install -r requirements.txt

# 2. Chạy ứng dụng web cục bộ
python -m streamlit run app.py
```

Trình duyệt sẽ tự mở địa chỉ `http://localhost:8501`.

> **Lưu ý phần cứng:** Ứng dụng chạy được trực tiếp trên **CPU** và tự động phát hiện **GPU CUDA** nếu máy có card đồ họa NVIDIA hỗ trợ. Khi chạy trên CPU với video 25–30 FPS, mục *Tùy chọn thiết bị & hiệu năng xử lý* tự gợi ý bước khung hình phù hợp (mặc định `2`) nhưng vẫn giữ nguyên timestamp video chuẩn xác.

---

## 4. Kịch bản bảo vệ đồ án gợi ý (5 phút)

1. **Kiểm tra gói model (thanh bên trái):**
   - Chỉ ra gói `ParkingAI_ALPR_Runtime` hợp lệ (`profile=full`), dùng **YOLO11s ParkingAI fine-tuned** để phát hiện xe, **YOLOv8n biển số fine-tuned** để khoanh biển và hai cấu hình OCR **Quốc tế (`international`)** / **Việt Nam (`vietnam`)**.
2. **Bước 1 — Nạp clip nước ngoài:**
   - Chọn clip CCTV quốc tế đã đặt trong `demo_videos/` (hoặc tải MP4 lên).
   - Giới thiệu nhanh khung hình xem trước, độ phân giải, thời lượng và FPS.
3. **Bước 2 — Vẽ vùng cấm đỗ:**
   - Bấm trực tiếp trên khung hình để chấm đa giác vùng cấm (có thể kéo đỉnh, *Hoàn tác*, *Xóa vùng*, *Xem lại vùng*).
   - Bấm **💾 Lưu cấu hình** để lưu tọa độ chuẩn hóa `[0, 1]` cho clip (lần sau nạp lại clip sẽ tự nhận đúng vùng dù đổi kích thước màn hình).
4. **Bước 3 — Chọn chế độ OCR & Bật âm thanh:**
   - Đặt tên vùng (ví dụ `cấm đỗ A`), ngưỡng thời gian dừng mặc định **8 giây**, chế độ OCR **Quốc tế** (`international`).
   - Bấm **🔊 Bật và thử âm thanh** để cấp quyền phát giọng tiếng Việt trên trình duyệt và nghe thử âm lượng.
5. **Bước 4 — Chạy giám sát trực tiếp:**
   - Bấm **▶️ Bắt đầu** để xem khung hình xử lý theo thời gian video:
     - Xe ngoài vùng: khung **xanh dương**.
     - Xe dừng trong vùng cấm: khung **cam** kèm bộ đếm giây dừng.
     - Xe dừng vượt ngưỡng: khung **đỏ**, tạo sự kiện vi phạm. Nếu cùng khung hình đã xác nhận được biển số, hệ thống phát lời cảnh báo có biển số; nếu chưa đọc được biển, hiển thị thông báo *"Hiện tại chưa phát hiện hoặc chưa đọc được biển số từ camera."* và phát ngay cảnh báo chung *"Phát hiện xe đậu đỗ trong vùng cấm. Yêu cầu xe đang vi phạm di chuyển ngay."* (mỗi `event_id` chỉ phát tự động 1 lần; nếu OCR đọc được biển ở khung hình sau sẽ cập nhật biển và ảnh crop mà không phát lặp).
     - Nếu xe rời vùng (`closed`), cảnh báo tự đóng và hủy âm thanh đang chờ/đang phát của sự kiện đó.
   - Có thể bấm **⏸️ Tạm dừng** để giải thích chi tiết rồi bấm **⏯️ Tiếp tục** giữ nguyên tiến độ và Track ID.
6. **Bước 5 — Mở sự kiện, ảnh biển số & xuất CSV:**
   - Mở thẻ sự kiện ở cuối trang để cho hội đồng xem **ảnh crop biển số**, **ảnh bằng chứng khung hình**, trạng thái sự kiện và thử nút **🔊 Đọc lại** nếu cần.
   - Bấm **📥 Tải nhật ký sự kiện (CSV)** để minh họa khả năng xuất dữ liệu lưu cục bộ.
7. **Chuyển sang trang 📊 Đánh giá Mô hình:**
   - Chỉ rõ **Validation** (chọn mô hình/checkpoint) khác **Test** (đánh giá cuối cùng).
   - Trình bày lần lượt 5 nhóm biểu đồ từ CSV thực tế trong gói:
     1. Xe: **COCO gốc vs YOLO11s Fine-tuned** (lọc riêng **Ô tô** và **Xe máy**).
     2. Huấn luyện: **Train/Val Loss & Val mAP** theo 50 epoch.
     3. Khoanh biển số: **YOLOv8n trước/sau fine-tune** theo từng khu vực (kèm số ảnh).
     4. OCR trên ảnh crop thật: **Exact Match, CER, Coverage** theo mô hình & khu vực (kèm số mẫu `n`).
     5. Ảnh gốc quốc tế: so sánh **tỷ lệ khoanh đúng** với **tỷ lệ vừa khoanh đúng vừa đọc đúng toàn bộ biển**, đồng thời phân biệt rõ 3 mức đo: *OCR trên crop* vs *Khoanh + đọc trên ảnh gốc* vs *Sự kiện quan sát trong video demo*.

---

## 5. Chạy kiểm thử tự động

```powershell
python -m pytest tests/test_parkingai_app.py -v
```
