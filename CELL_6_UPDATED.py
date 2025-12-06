# ============================================================================
# CELL 6: ĐỊNH NGHĨA HÀM GENERATE AUGMENTED SAMPLES
# ============================================================================
# Cell này định nghĩa hàm generate_augmented_samples
# Cần chạy cell 6A TRƯỚC cell này
#
# Chức năng:
# - Định nghĩa hàm generate_augmented_samples để tạo augmented samples
# - Kiểm tra xem các hàm augmentation đã được định nghĩa chưa (từ cell 6A)
# ============================================================================

# Kiểm tra xem các hàm augmentation đã được định nghĩa chưa (từ cell 6A)
try:
    # Kiểm tra các hàm augmentation cơ bản (bắt buộc)
    required_functions = [
        'scale_keypoints_sequence',
        'rotate_keypoints_sequence',
        'translate_keypoints_sequence',
        'time_stretch_keypoints_sequence',
        'inter_hand_distance'
    ]
    
    # Kiểm tra các hàm augmentation mới (tùy chọn - có thể chưa có)
    new_functions = [
        'crop_keypoints_sequence',
        'horizontal_flip_keypoints_sequence',
        'shear_keypoints_sequence',
        'salt_pepper_noise_keypoints_sequence'
    ]
    
    # Kiểm tra các hàm bắt buộc
    all_required_available = all(func in globals() for func in required_functions)
    
    # Kiểm tra các hàm mới
    new_functions_available = [func for func in new_functions if func in globals()]
    
    if all_required_available:
        AUGMENTATION_FUNCTIONS_AVAILABLE = True
        print("✅ Các hàm augmentation cơ bản đã sẵn sàng (từ cell 6A)")
        
        if new_functions_available:
            print(f"✅ Đã tìm thấy {len(new_functions_available)}/{len(new_functions)} hàm augmentation mới:")
            for func in new_functions_available:
                print(f"   - {func}")
        else:
            print("⚠️  Chưa tìm thấy các hàm augmentation mới (crop, horizontal_flip, shear, salt_pepper_noise)")
            print("   💡 Có thể thêm các hàm này vào Cell 6A để tăng đa dạng dữ liệu")
    else:
        AUGMENTATION_FUNCTIONS_AVAILABLE = False
        missing_functions = [func for func in required_functions if func not in globals()]
        print("⚠️  Các hàm augmentation chưa được định nghĩa đầy đủ")
        print(f"   ❌ Thiếu các hàm: {missing_functions}")
        print("   💡 Vui lòng chạy cell 6A trước!")
        
except Exception as e:
    AUGMENTATION_FUNCTIONS_AVAILABLE = False
    print(f"⚠️  Lỗi khi kiểm tra các hàm augmentation: {e}")

# Hàm generate_augmented_samples (từ create_data_augment.py)
def generate_augmented_samples(
    original_sequence,
    augmentation_functions,
    num_samples_to_generate: int,
    max_augs_per_sample: int = 3
):
    """Tạo ra nhiều mẫu tăng cường bằng cách kết hợp ngẫu nhiên các hàm tăng cường"""
    generated_samples = []
    if not original_sequence or not augmentation_functions:
        return generated_samples

    num_available_augs = len(augmentation_functions)

    for i in range(num_samples_to_generate):
        current_sequence = [kp.copy() if isinstance(kp, np.ndarray) else kp for kp in original_sequence]

        # Chọn số lượng phép tăng cường để áp dụng
        num_augs_to_apply = random.randint(1, min(max_augs_per_sample, num_available_augs))

        # Chọn ngẫu nhiên các hàm tăng cường (không lặp lại)
        selected_aug_funcs_indices = random.sample(range(num_available_augs), num_augs_to_apply)
        selected_aug_funcs = [augmentation_functions[idx] for idx in selected_aug_funcs_indices]

        # Xáo trộn thứ tự áp dụng
        random.shuffle(selected_aug_funcs)

        # Áp dụng tuần tự
        for aug_func in selected_aug_funcs:
            current_sequence = aug_func(current_sequence)
            if not current_sequence or all(frame is None for frame in current_sequence):
                break

        if not current_sequence or all(frame is None for frame in current_sequence):
            continue

        generated_samples.append(current_sequence)

    return generated_samples

print("✅ Đã định nghĩa hàm generate_augmented_samples")

