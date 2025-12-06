# Vietnamese Sign Language Recognition - Realtime Test

File test realtime với webcam để dự đoán ký hiệu ngôn ngữ ký hiệu Việt Nam.

## 📋 Yêu cầu

- Python 3.8+
- Webcam
- Model đã train (`final_model.keras`)
- Label map (`label_map.json`)

## 🚀 Cài đặt

1. Cài đặt các thư viện cần thiết:
```bash
pip install -r requirements_realtime.txt
```

2. Cập nhật đường dẫn trong file `test_realtime.py`:
```python
MODEL_PATH = "VSL_Data/Hao_zone/Models/checkpoints/final_model.keras"
LABEL_MAP_PATH = "VSL_Data/Hao_zone/label_map.json"
```

Nếu chạy từ Google Drive (Colab):
```python
MODEL_PATH = "/content/drive/MyDrive/VSL_Data/Hao_zone/Models/checkpoints/final_model.keras"
LABEL_MAP_PATH = "/content/drive/MyDrive/VSL_Data/Hao_zone/label_map.json"
```

## 🎮 Sử dụng

Chạy file:
```bash
python test_realtime.py
```

### Điều khiển:
- **SPACE**: Bắt đầu thu thập keypoints và dự đoán (3 giây)
- **'q'**: Thoát chương trình
- **'r'**: Reset

## 📝 Cách hoạt động

1. Mở webcam và hiển thị landmarks (pose, hands)
2. Nhấn SPACE để bắt đầu thu thập keypoints trong 3 giây
3. Tự động nội suy về 60 frames
4. Dự đoán và hiển thị kết quả với độ tin cậy

## ⚙️ Tùy chỉnh

Trong file `test_realtime.py`, bạn có thể thay đổi:
- `COLLECTION_TIME`: Thời gian thu thập keypoints (mặc định: 3.0 giây)
- `TARGET_SEQUENCE_LENGTH`: Độ dài sequence sau nội suy (mặc định: 60)

## 📊 Kết quả

Chương trình sẽ hiển thị:
- Ký hiệu dự đoán
- Độ tin cậy (confidence) của dự đoán

## ⚠️ Lưu ý

- Đảm bảo có đủ ánh sáng khi sử dụng webcam
- Giữ tay và người trong khung hình
- Thực hiện ký hiệu rõ ràng và đầy đủ trong thời gian thu thập



