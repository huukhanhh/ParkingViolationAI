# ParkingAI ALPR Runtime

Cài bằng `pip install -r requirements_runtime.txt`. Giải nén cả gói.
Dùng một instance mới cho mỗi video. Tọa độ polygon thuộc [0,1].

```python
from parkingai_alpr import ParkingAI
engine = ParkingAI(".", polygon=[(.2,.3),(.8,.3),(.8,.9),(.2,.9)],
                   dwell_seconds=8, plate_profile="international")
# Khi đọc video, truyền ảnh BGR và timestamp giây tăng dần:
result = engine.process_frame(frame_bgr, timestamp_seconds)
for event in result["alerts"]:
    if event["phase"] == "announce":
        # Hiển thị alert_text và phát speech_text trong ứng dụng web.
        print(event["alert_text"])
```

`phase=created` tạo sự kiện vi phạm theo luật vùng và thời gian, có thể chưa có biển.
`phase=announce` chỉ có khi đủ phiếu OCR từ nhiều khung hình của cùng Track ID.
Gắn phát âm một lần với event_id. `closed` liệt kê event_id cần dừng âm đang phát.
Ảnh crop `plate_image` là mảng BGR, lưu riêng với log JSON nếu ứng dụng cần.
Thông tin vùng đến từ người dùng. Thời gian tính theo video.

Detector biển số đóng gói là **YOLOv8n biển số fine-tuned**. OCR đóng gói có cấu hình **international** và **vietnam**. Cấu hình mặc định là **international**.
Tập validation chọn bộ đọc cho mỗi cấu hình. Cần thử video thật để đo độ chính xác của cả sự kiện.
Mở `speech_preview.html` bằng trình duyệt và bấm nút để thử lời cảnh báo.
Trình duyệt sẽ dùng giọng tiếng Việt của hệ thống nếu có.
Các CSV xe, biển số và OCR dùng ba phép đo riêng. Chỉ số OCR đo trên crop thật,
chưa phải độ chính xác nhận diện cả chuỗi sự kiện trên CCTV.
Gói này là kết quả cấu hình **full**.
