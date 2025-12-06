# ============================================================================
# CÁC HÀM AUGMENTATION MỚI (Theo báo cáo khoa học)
# Thêm vào Cell 6A trong chuyenfile.ipynb, trước dòng print cuối
# ============================================================================

def crop_keypoints_sequence(
    keypoints_sequence,
    crop_ratio_range=(0.85, 1.0),
    num_total_landmarks=N_TOTAL_LANDMARKS
):
    """Random cropping keypoints (tương đương random crop trên video)"""
    cropped_sequence = []
    if not keypoints_sequence:
        return cropped_sequence
    
    crop_ratio = random.uniform(crop_ratio_range[0], crop_ratio_range[1])
    
    for frame_keypoints_flat in keypoints_sequence:
        if frame_keypoints_flat is None:
            cropped_sequence.append(None)
            continue
        
        if not isinstance(frame_keypoints_flat, np.ndarray) or \
           frame_keypoints_flat.shape != (num_total_landmarks * 3,):
            cropped_sequence.append(frame_keypoints_flat.copy())
            continue
        
        try:
            all_points = frame_keypoints_flat.copy().reshape(num_total_landmarks, 3)
            valid_mask = np.any(all_points[:, :2] != 0, axis=1)
            
            if np.any(valid_mask):
                # Tính bounding box
                min_x = np.min(all_points[valid_mask, 0])
                max_x = np.max(all_points[valid_mask, 0])
                min_y = np.min(all_points[valid_mask, 1])
                max_y = np.max(all_points[valid_mask, 1])
                
                # Tính crop region
                width = max_x - min_x
                height = max_y - min_y
                crop_width = width * crop_ratio
                crop_height = height * crop_ratio
                
                # Random crop center
                center_x = random.uniform(min_x + crop_width/2, max_x - crop_width/2) if width > crop_width else (min_x + max_x) / 2
                center_y = random.uniform(min_y + crop_height/2, max_y - crop_height/2) if height > crop_height else (min_y + max_y) / 2
                
                # Scale và translate để fit vào crop region
                crop_min_x = center_x - crop_width/2
                crop_min_y = center_y - crop_height/2
                
                # Normalize về [0, 1] sau khi crop
                all_points[valid_mask, 0] = (all_points[valid_mask, 0] - crop_min_x) / crop_width if crop_width > 1e-7 else all_points[valid_mask, 0]
                all_points[valid_mask, 1] = (all_points[valid_mask, 1] - crop_min_y) / crop_height if crop_height > 1e-7 else all_points[valid_mask, 1]
                
                # Clip về [0, 1]
                all_points[valid_mask, 0] = np.clip(all_points[valid_mask, 0], 0.0, 1.0)
                all_points[valid_mask, 1] = np.clip(all_points[valid_mask, 1], 0.0, 1.0)
            
            cropped_sequence.append(all_points.flatten())
        except Exception:
            cropped_sequence.append(frame_keypoints_flat.copy())
    
    return cropped_sequence


def horizontal_flip_keypoints_sequence(
    keypoints_sequence,
    num_total_landmarks=N_TOTAL_LANDMARKS
):
    """Horizontal flipping (lật ngang) - LƯU Ý: Có thể ảnh hưởng ý nghĩa một số ký hiệu"""
    flipped_sequence = []
    if not keypoints_sequence:
        return flipped_sequence
    
    for frame_keypoints_flat in keypoints_sequence:
        if frame_keypoints_flat is None:
            flipped_sequence.append(None)
            continue
        
        if not isinstance(frame_keypoints_flat, np.ndarray) or \
           frame_keypoints_flat.shape != (num_total_landmarks * 3,):
            flipped_sequence.append(frame_keypoints_flat.copy())
            continue
        
        try:
            all_points = frame_keypoints_flat.copy().reshape(num_total_landmarks, 3)
            valid_mask = np.any(all_points[:, :2] != 0, axis=1)
            
            if np.any(valid_mask):
                # Tính center x
                center_x = np.median(all_points[valid_mask, 0])
                
                # Lật ngang: x_new = 2*center_x - x_old
                all_points[valid_mask, 0] = 2 * center_x - all_points[valid_mask, 0]
                
                # Đổi vị trí tay trái và tay phải
                left_hand_start = N_UPPER_BODY_POSE_LANDMARKS
                left_hand_end = left_hand_start + N_HAND_LANDMARKS
                right_hand_start = left_hand_end
                right_hand_end = right_hand_start + N_HAND_LANDMARKS
                
                # Swap left and right hands
                left_hand = all_points[left_hand_start:left_hand_end].copy()
                right_hand = all_points[right_hand_start:right_hand_end].copy()
                all_points[left_hand_start:left_hand_end] = right_hand
                all_points[right_hand_start:right_hand_end] = left_hand
                
                # Swap left and right pose landmarks (shoulder, elbow, wrist)
                # MediaPipe pose landmarks: 11=left_shoulder, 12=right_shoulder, 13=left_elbow, 14=right_elbow, 15=left_wrist, 16=right_wrist
                if N_UPPER_BODY_POSE_LANDMARKS > 16:
                    left_shoulder_idx = 11
                    right_shoulder_idx = 12
                    left_elbow_idx = 13
                    right_elbow_idx = 14
                    left_wrist_idx = 15
                    right_wrist_idx = 16
                    
                    # Swap shoulders
                    left_shoulder = all_points[left_shoulder_idx].copy()
                    right_shoulder = all_points[right_shoulder_idx].copy()
                    all_points[left_shoulder_idx] = right_shoulder
                    all_points[right_shoulder_idx] = left_shoulder
                    
                    # Swap elbows
                    left_elbow = all_points[left_elbow_idx].copy()
                    right_elbow = all_points[right_elbow_idx].copy()
                    all_points[left_elbow_idx] = right_elbow
                    all_points[right_elbow_idx] = left_elbow
                    
                    # Swap wrists
                    left_wrist = all_points[left_wrist_idx].copy()
                    right_wrist = all_points[right_wrist_idx].copy()
                    all_points[left_wrist_idx] = right_wrist
                    all_points[right_wrist_idx] = left_wrist
                
                # Clip về [0, 1]
                all_points[valid_mask, 0] = np.clip(all_points[valid_mask, 0], 0.0, 1.0)
            
            flipped_sequence.append(all_points.flatten())
        except Exception:
            flipped_sequence.append(frame_keypoints_flat.copy())
    
    return flipped_sequence


def shear_keypoints_sequence(
    keypoints_sequence,
    shear_x_range=(-0.1, 0.1),
    shear_y_range=(-0.1, 0.1),
    num_total_landmarks=N_TOTAL_LANDMARKS
):
    """Shear transformation (nghiêng) - tương đương shearing trên video"""
    sheared_sequence = []
    if not keypoints_sequence:
        return sheared_sequence
    
    shear_x = random.uniform(shear_x_range[0], shear_x_range[1])
    shear_y = random.uniform(shear_y_range[0], shear_y_range[1])
    
    for frame_keypoints_flat in keypoints_sequence:
        if frame_keypoints_flat is None:
            sheared_sequence.append(None)
            continue
        
        if not isinstance(frame_keypoints_flat, np.ndarray) or \
           frame_keypoints_flat.shape != (num_total_landmarks * 3,):
            sheared_sequence.append(frame_keypoints_flat.copy())
            continue
        
        try:
            all_points = frame_keypoints_flat.copy().reshape(num_total_landmarks, 3)
            valid_mask = np.any(all_points[:, :2] != 0, axis=1)
            
            if np.any(valid_mask):
                # Tính center
                center_x = np.median(all_points[valid_mask, 0])
                center_y = np.median(all_points[valid_mask, 1])
                
                # Áp dụng shear transformation
                x_trans = all_points[valid_mask, 0] - center_x
                y_trans = all_points[valid_mask, 1] - center_y
                
                # Shear matrix: [1, shear_x; shear_y, 1]
                all_points[valid_mask, 0] = center_x + x_trans + shear_x * y_trans
                all_points[valid_mask, 1] = center_y + y_trans + shear_y * x_trans
                
                # Clip về [0, 1]
                all_points[valid_mask, 0] = np.clip(all_points[valid_mask, 0], 0.0, 1.0)
                all_points[valid_mask, 1] = np.clip(all_points[valid_mask, 1], 0.0, 1.0)
            
            sheared_sequence.append(all_points.flatten())
        except Exception:
            sheared_sequence.append(frame_keypoints_flat.copy())
    
    return sheared_sequence


def salt_pepper_noise_keypoints_sequence(
    keypoints_sequence,
    noise_probability=0.05,
    salt_value=1.0,
    pepper_value=0.0,
    num_total_landmarks=N_TOTAL_LANDMARKS
):
    """Salt-and-pepper noise - một số keypoints bị set về min/max"""
    noisy_sequence = []
    if not keypoints_sequence:
        return noisy_sequence
    
    for frame_keypoints_flat in keypoints_sequence:
        if frame_keypoints_flat is None:
            noisy_sequence.append(None)
            continue
        
        if not isinstance(frame_keypoints_flat, np.ndarray) or \
           frame_keypoints_flat.shape != (num_total_landmarks * 3,):
            noisy_sequence.append(frame_keypoints_flat.copy())
            continue
        
        try:
            all_points = frame_keypoints_flat.copy().reshape(num_total_landmarks, 3)
            valid_mask = np.any(all_points[:, :2] != 0, axis=1)
            
            if np.any(valid_mask):
                # Tạo mask cho salt-and-pepper noise
                noise_mask = np.random.random(size=np.sum(valid_mask)) < noise_probability
                
                if np.any(noise_mask):
                    # Random chọn salt hoặc pepper
                    salt_mask = np.random.random(size=np.sum(noise_mask)) < 0.5
                    
                    # Áp dụng salt (max) hoặc pepper (min)
                    valid_indices = np.where(valid_mask)[0]
                    noise_indices = valid_indices[noise_mask]
                    
                    for idx, is_salt in zip(noise_indices, salt_mask):
                        if is_salt:
                            all_points[idx, 0] = salt_value
                            all_points[idx, 1] = salt_value
                        else:
                            all_points[idx, 0] = pepper_value
                            all_points[idx, 1] = pepper_value
            
            noisy_sequence.append(all_points.flatten())
        except Exception:
            noisy_sequence.append(frame_keypoints_flat.copy())
    
    return noisy_sequence



