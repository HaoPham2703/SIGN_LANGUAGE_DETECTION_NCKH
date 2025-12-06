# Test Video - Vietnamese Sign Language Recognition

File Python để test model với video .webm từ Google Drive hoặc local.

## 📋 Yêu cầu

- Python 3.8+
- Model đã train (`final_model.keras`)
- Label map (`label_map.json`)
- Video .webm để test

## 🚀 Cài đặt

Cài đặt các thư viện cần thiết:
```bash
pip install opencv-python tensorflow mediapipe scipy numpy
```

## 💻 Sử dụng

### Trên Google Colab:

1. Upload file `test_video.py` lên Colab hoặc chạy trực tiếp từ Drive
2. Chạy với đường dẫn video:
```python
!python test_video.py --video "/content/drive/MyDrive/VSL_Data/Hao_zone/Dataset/cây_thân_gỗ/video.webm" --colab
```

### Trên Local:

1. Đảm bảo có model và label_map trong thư mục đúng
2. Chạy:
```bash
python test_video.py --video "VSL_Data/Hao_zone/Dataset/cây_thân_gỗ/video.webm"
```

## 📝 Các tùy chọn

```bash
python test_video.py [OPTIONS]

Options:
  --video PATH          Đường dẫn đến video .webm (bắt buộc)
  --model PATH          Đường dẫn đến model (tùy chọn, tự động tìm)
  --label-map PATH      Đường dẫn đến label_map.json (tùy chọn, tự động tìm)
  --colab               Chạy trên Colab (sử dụng đường dẫn Google Drive)
  --list-folders        Liệt kê các folder có sẵn trong Dataset
```

## 📊 Ví dụ

### Ví dụ 1: Test video trên Colab
```bash
python test_video.py --video "/content/drive/MyDrive/VSL_Data/Hao_zone/Dataset/cây_thân_gỗ/video.webm" --colab
```

### Ví dụ 2: Test video trên Local
```bash
python test_video.py --video "VSL_Data/Hao_zone/Dataset/cắm_trại/video.webm"
```

### Ví dụ 3: Liệt kê các folder có sẵn
```bash
python test_video.py --list-folders --colab
```

### Ví dụ 4: Chỉ định model và label_map
```bash
python test_video.py --video "path/to/video.webm" --model "path/to/model.keras" --label-map "path/to/label_map.json"
```

## 🎯 Kết quả

Chương trình sẽ hiển thị:
- ✅ Ký hiệu dự đoán
- 📊 Độ tin cậy (%)
- 📋 Top 3 dự đoán với độ tin cậy

Ví dụ:
```
🎯 KẾT QUẢ DỰ ĐOÁN:
============================================================
📹 Video: video.webm
✅ Ký hiệu dự đoán: cây_thân_gỗ
📊 Độ tin cậy: 95.23%
============================================================

📋 Top 3 dự đoán:
   1. cây_thân_gỗ: 95.23%
   2. cắm_trại: 3.45%
   3. khác: 1.32%
```

## ⚙️ Cấu hình đường dẫn

Nếu muốn thay đổi đường dẫn mặc định, sửa trong file `test_video.py`:

```python
# Cho Colab
DEFAULT_MODEL_PATH = "/content/drive/MyDrive/VSL_Data/Hao_zone/Models/checkpoints/final_model.keras"
DEFAULT_LABEL_MAP_PATH = "/content/drive/MyDrive/VSL_Data/Hao_zone/label_map.json"

# Cho Local
LOCAL_MODEL_PATH = "VSL_Data/Hao_zone/Models/checkpoints/final_model.keras"
LOCAL_LABEL_MAP_PATH = "VSL_Data/Hao_zone/label_map.json"
```

## ⚠️ Lưu ý

- Đảm bảo video có người thực hiện ký hiệu rõ ràng
- Video phải ở định dạng .webm (hoặc các định dạng OpenCV hỗ trợ)
- Model sẽ tự động tìm đường dẫn nếu không chỉ định



