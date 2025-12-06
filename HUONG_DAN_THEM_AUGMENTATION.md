# Hướng dẫn thêm các hàm augmentation mới vào chuyenfile.ipynb

## Các bước thực hiện:

### 1. Thêm các hàm mới vào Cell 6A

1. Mở file `chuyenfile.ipynb` trong Jupyter/Colab
2. Tìm **Cell 6A** (cell định nghĩa các hàm augmentation)
3. Tìm dòng cuối cùng: `print("✅ Đã định nghĩa tất cả các hàm augmentation từ augment_function.py")`
4. **Thêm code từ file `new_augmentation_functions.py` vào TRƯỚC dòng print đó**
5. Thêm dòng sau dòng print:
   ```python
   print("✅ Đã thêm các hàm augmentation mới: crop, horizontal_flip, shear, salt_pepper_noise")
   ```

### 2. Cập nhật Cell 6 (Tùy chọn - Khuyến nghị)

Cell 6 có phần kiểm tra các hàm augmentation. Để hiển thị thông tin đầy đủ hơn, bạn có thể cập nhật Cell 6 bằng code từ file `CELL_6_UPDATED.py`.

**Lợi ích:**
- Kiểm tra cả các hàm augmentation mới
- Hiển thị thông tin rõ ràng hơn về các hàm đã có
- Cảnh báo nếu thiếu các hàm augmentation mới

**Cách làm:**
1. Mở Cell 6 trong `chuyenfile.ipynb`
2. Thay thế toàn bộ code trong Cell 6 bằng code từ file `CELL_6_UPDATED.py`
3. Hoặc giữ nguyên Cell 6 cũ cũng được (vẫn hoạt động bình thường)

### 3. Cập nhật danh sách augmentations trong Cell 7

Tìm dòng:

```python
augmentations = [
    scale_keypoints_sequence,
    rotate_keypoints_sequence,
    translate_keypoints_sequence,
    time_stretch_keypoints_sequence,
    inter_hand_distance
]
```

**Thay bằng:**

```python
augmentations = [
    scale_keypoints_sequence,           # Phóng to/thu nhỏ
    rotate_keypoints_sequence,          # Xoay (đã có)
    translate_keypoints_sequence,       # Dịch chuyển
    time_stretch_keypoints_sequence,    # Kéo dãn thời gian
    inter_hand_distance,               # Khoảng cách 2 tay
    crop_keypoints_sequence,            # Random cropping (MỚI)
    horizontal_flip_keypoints_sequence, # Lật ngang (MỚI - LƯU Ý: có thể ảnh hưởng ý nghĩa)
    shear_keypoints_sequence,          # Shearing (MỚI)
    salt_pepper_noise_keypoints_sequence # Salt-and-pepper noise (MỚI)
]
```

### 4. Cập nhật số lượng augmented samples (từ 1000 → 4000)

Trong Cell 7, tìm dòng:

```python
# Tạo 1000 augmented samples với tối đa 5 augmentations mỗi sample
augmenteds = generate_augmented_samples(frame_lists, augmentations, 1000, 5)
```

**Thay bằng:**

```python
# Tạo 4000 augmented samples với tối đa 5 augmentations mỗi sample
augmenteds = generate_augmented_samples(frame_lists, augmentations, 4000, 5)
```

### 5. Cập nhật comment mô tả

Tìm các comment có "1000 augmented samples" và thay bằng "4000 augmented samples"

### 6. Lưu ý về Horizontal Flipping

- **Horizontal flipping** có thể ảnh hưởng đến ý nghĩa của một số ký hiệu ngôn ngữ ký hiệu
- Nếu không muốn dùng, có thể bỏ `horizontal_flip_keypoints_sequence` khỏi danh sách `augmentations`
- Hoặc giữ lại để tăng độ đa dạng dữ liệu (model sẽ học được cả hai chiều)

## Tổng kết các kỹ thuật augmentation:

### Đã có (5 kỹ thuật):

1. ✅ `scale_keypoints_sequence` - Phóng to/thu nhỏ
2. ✅ `rotate_keypoints_sequence` - Xoay
3. ✅ `translate_keypoints_sequence` - Dịch chuyển
4. ✅ `time_stretch_keypoints_sequence` - Kéo dãn thời gian
5. ✅ `inter_hand_distance` - Khoảng cách 2 tay

### Mới thêm (4 kỹ thuật):

6. ✅ `crop_keypoints_sequence` - Random cropping
7. ✅ `horizontal_flip_keypoints_sequence` - Lật ngang
8. ✅ `shear_keypoints_sequence` - Shearing
9. ✅ `salt_pepper_noise_keypoints_sequence` - Salt-and-pepper noise

### Tổng cộng: 9 kỹ thuật augmentation

## Lưu ý về Brightness, Contrast, Saturation, Hue:

Các kỹ thuật này **KHÔNG áp dụng được** cho keypoints vì:

- Keypoints chỉ có tọa độ (x, y, z), không có thông tin màu sắc
- Brightness, contrast, saturation, hue là các thao tác trên pixel của video
- Khi làm augmentation trên keypoints, chúng ta chỉ có thể thao tác trên tọa độ

Nếu muốn áp dụng các kỹ thuật này, cần làm augmentation trên video trước khi trích keypoints (nhưng cách này tốn thời gian và không hiệu quả bằng augmentation trực tiếp trên keypoints).
