"""
Script để tạo lại label_map.json từ model hoặc từ Dataset_KP
Sử dụng khi label_map.json không khớp với model
"""

import json
import tensorflow as tf
import numpy as np
from pathlib import Path

# Đường dẫn model
MODEL_PATH = "final_model.keras"
LABEL_MAP_OUTPUT = "label_map.json"

# Đường dẫn Dataset_KP (nếu có)
DATASET_KP_PATH = None  # Thay bằng đường dẫn thực tế nếu có
# DATASET_KP_PATH = "VSL_Data/Hao_zone/Dataset_KP"
# DATASET_KP_PATH = "D:/Project/NCKH/giomoibatdau/VSL_Data/Hao_zone/Dataset_KP"

def get_model_num_classes(model_path):
    """Lấy số lượng classes từ model"""
    try:
        model = tf.keras.models.load_model(model_path)
        output_layer = model.layers[-1]
        if hasattr(output_layer, 'units'):
            return int(output_layer.units)
        else:
            # Thử dummy prediction
            dummy_input = np.zeros((1, 60, 201))
            dummy_output = model.predict(dummy_input, verbose=0)
            return int(dummy_output.shape[-1])
    except Exception as e:
        print(f"❌ Lỗi khi load model: {e}")
        return None

def create_label_map_from_dataset(dataset_path):
    """Tạo label_map từ các folder trong Dataset_KP"""
    dataset_dir = Path(dataset_path)
    if not dataset_dir.exists():
        return None
    
    folders = [f for f in dataset_dir.iterdir() if f.is_dir() and not f.name.startswith('.')]
    unique_labels = sorted([f.name for f in folders])
    label_to_idx = {label: idx for idx, label in enumerate(unique_labels)}
    
    return label_to_idx

def create_label_map_from_model(model_path, num_classes):
    """Tạo label_map tạm thời từ số classes (không có tên thực tế)"""
    # Tạo label_map với tên generic (user sẽ cần cập nhật sau)
    label_to_idx = {f"class_{i}": i for i in range(num_classes)}
    return label_to_idx

def main():
    print("🔍 Đang tạo lại label_map.json...")
    print("-" * 50)
    
    # Thử tạo từ Dataset_KP trước (nếu có)
    if DATASET_KP_PATH:
        print(f"📁 Đang tìm Dataset_KP tại: {DATASET_KP_PATH}")
        label_map = create_label_map_from_dataset(DATASET_KP_PATH)
        if label_map:
            print(f"✅ Tìm thấy {len(label_map)} classes từ Dataset_KP")
            print(f"   Classes: {list(label_map.keys())[:10]}..." if len(label_map) > 10 else f"   Classes: {list(label_map.keys())}")
        else:
            print("⚠️  Không tìm thấy Dataset_KP, sẽ tạo từ model")
            label_map = None
    else:
        label_map = None
    
    # Nếu không có Dataset_KP, tạo từ model
    if label_map is None:
        print(f"\n📊 Đang lấy số classes từ model: {MODEL_PATH}")
        num_classes = get_model_num_classes(MODEL_PATH)
        
        if num_classes is None:
            print("❌ Không thể xác định số classes từ model!")
            return
        
        print(f"✅ Model có {num_classes} classes")
        
        # Tạo label_map tạm thời
        label_map = create_label_map_from_model(MODEL_PATH, num_classes)
        print(f"⚠️  Đã tạo label_map tạm thời với tên generic (class_0, class_1, ...)")
        print(f"💡 Bạn cần cập nhật tên thực tế của các classes sau!")
    
    # Lưu label_map.json
    output_path = Path(LABEL_MAP_OUTPUT)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(label_map, f, ensure_ascii=False, indent=2)
    
    print(f"\n✅ Đã lưu label_map.json tại: {output_path.absolute()}")
    print(f"   - Số classes: {len(label_map)}")
    print(f"   - Indices: {sorted(label_map.values())}")
    
    # Kiểm tra xem có khớp với model không
    num_classes = get_model_num_classes(MODEL_PATH)
    if num_classes:
        if len(label_map) == num_classes:
            print(f"\n✅ Số lượng classes khớp với model: {num_classes}")
        else:
            print(f"\n⚠️  CẢNH BÁO: Số lượng classes không khớp!")
            print(f"   - Model có: {num_classes} classes")
            print(f"   - Label map có: {len(label_map)} classes")

if __name__ == "__main__":
    main()

