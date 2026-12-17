### Nhận xét trên 604 ảnh test
- **Recall** 64.72% → 81.04% (+16.32 điểm phần trăm). Hộp thật bỏ sót (FN) **791 → 425**.
- **Precision** 84.07% → 82.63% (-1.44 điểm phần trăm). Hộp đúng (TP) **1,451 → 1,817** và hộp thừa (FP) **275 → 382**.
- **mAP50** 77.45% → 76.55% (-0.90 điểm phần trăm). **mAP50–95** 59.57% → 55.45% (-4.12 điểm phần trăm). Sau fine-tune, chênh lệch giữa hai mức là **21.10 điểm**. Khi chênh lệch lớn, nhiều dự đoán khó đạt cùng kết quả ở các IoU khắt khe hơn.
- **PKLot** (ô tô, 50 ảnh) có mAP50–95 **52.53% → 79.85%**.
- **OpenImages** (ô tô và xe máy, 554 ảnh) có mAP50–95 **64.90% → 48.44%**.