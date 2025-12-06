# ============================================================================
# CELL 6A: ĐỊNH NGHĨA CÁC HÀM AUGMENTATION (từ augment_function.py + các hàm mới)
# ============================================================================
# Cell này chứa toàn bộ code từ augment_function.py + các hàm augmentation mới
# Copy toàn bộ code này vào Cell 6A trong chuyenfile.ipynb
# ============================================================================

# Cài đặt thư viện (nếu cần)
# %pip install mediapipe numpy scipy

import numpy as np
import mediapipe as mp
import random
import math
from scipy.interpolate import interp1d

# MediaPipe constants
mp_holistic = mp.solutions.holistic
N_UPPER_BODY_POSE_LANDMARKS = 25
N_HAND_LANDMARKS = 21
N_TOTAL_LANDMARKS = N_UPPER_BODY_POSE_LANDMARKS + N_HAND_LANDMARKS + N_HAND_LANDMARKS  # 67 landmarks

# ============================================================================
# CÁC HÀM AUGMENTATION CŨ (từ augment_function.py)
# ============================================================================

def scale_keypoints_sequence(
    keypoints_sequence,
    scale_factor_range=(0.7, 1.26),
    num_total_landmarks=N_TOTAL_LANDMARKS,
    num_pose_landmarks_for_center=N_UPPER_BODY_POSE_LANDMARKS - 2,
    normalize_to_01=True
):
    """Scale keypoints sequence"""
    processed_sequence = []
    if not keypoints_sequence:
        return processed_sequence

    current_scale_factor = random.uniform(scale_factor_range[0], scale_factor_range[1])

    # Pre-process: normalize nếu cần
    if normalize_to_01:
        temp_sequence = []
        for frame_flat in keypoints_sequence:
            if frame_flat is None:
                temp_sequence.append(None)
                continue
            try:
                points_to_norm = frame_flat.copy().reshape(num_total_landmarks, 3)
                valid_xy_mask = np.any(points_to_norm[:, :2] != 0, axis=1)
                if np.any(valid_xy_mask):
                    x_coords = points_to_norm[valid_xy_mask, 0]
                    y_coords = points_to_norm[valid_xy_mask, 1]
                    min_x, max_x = np.min(x_coords), np.max(x_coords)
                    min_y, max_y = np.min(y_coords), np.max(y_coords)
                    if (max_x - min_x) > 1e-7:
                        points_to_norm[valid_xy_mask, 0] = (x_coords - min_x) / (max_x - min_x)
                    if (max_y - min_y) > 1e-7:
                        points_to_norm[valid_xy_mask, 1] = (y_coords - min_y) / (max_y - min_y)
                temp_sequence.append(points_to_norm.flatten())
            except Exception:
                temp_sequence.append(frame_flat.copy())
        keypoints_sequence = temp_sequence

    for frame_keypoints_flat in keypoints_sequence:
        if frame_keypoints_flat is None:
            processed_sequence.append(None)
            continue

        if not isinstance(frame_keypoints_flat, np.ndarray) or \
           frame_keypoints_flat.shape != (num_total_landmarks * 3,):
            processed_sequence.append(frame_keypoints_flat.copy())
            continue

        try:
            current_points_3d = frame_keypoints_flat.copy().reshape(num_total_landmarks, 3)
        except ValueError:
            processed_sequence.append(frame_keypoints_flat.copy())
            continue

        pose_points = current_points_3d[0:N_UPPER_BODY_POSE_LANDMARKS]
        hand_points_start_index = N_UPPER_BODY_POSE_LANDMARKS
        other_points_for_center = current_points_3d[hand_points_start_index:]
        points_for_center_pose_part = pose_points[0:num_pose_landmarks_for_center]
        points_to_calculate_center_list = [points_for_center_pose_part]
        if other_points_for_center.shape[0] > 0:
            points_to_calculate_center_list.append(other_points_for_center)
        
        center_x, center_y = 0.0, 0.0
        can_calculate_center = False

        if points_to_calculate_center_list:
            points_to_calculate_center_concat = np.concatenate(points_to_calculate_center_list, axis=0)
            valid_center_points_mask = np.any(points_to_calculate_center_concat != 0, axis=1)
            valid_center_points = points_to_calculate_center_concat[valid_center_points_mask]

            if valid_center_points.shape[0] > 0:
                center_x = np.median(valid_center_points[:, 0])
                center_y = np.median(valid_center_points[:, 1])
                can_calculate_center = True
            else:
                all_valid_points_mask = np.any(current_points_3d != 0, axis=1)
                all_valid_points = current_points_3d[all_valid_points_mask]
                if all_valid_points.shape[0] > 0:
                    center_x = np.median(all_valid_points[:, 0])
                    center_y = np.median(all_valid_points[:, 1])
                    can_calculate_center = True

        if can_calculate_center:
            all_valid_points_mask_for_scaling = np.any(current_points_3d != 0, axis=1)
            
            if np.any(all_valid_points_mask_for_scaling):
                x_all_valid = current_points_3d[all_valid_points_mask_for_scaling, 0]
                y_all_valid = current_points_3d[all_valid_points_mask_for_scaling, 1]

                x_trans = x_all_valid - center_x
                y_trans = y_all_valid - center_y
                x_scaled = x_trans * current_scale_factor
                y_scaled = y_trans * current_scale_factor
                new_x_all_valid = x_scaled + center_x
                new_y_all_valid = y_scaled + center_y

                current_points_3d[all_valid_points_mask_for_scaling, 0] = new_x_all_valid
                current_points_3d[all_valid_points_mask_for_scaling, 1] = new_y_all_valid

        if normalize_to_01:
            valid_xy_mask_norm = np.any(current_points_3d[:, :2] != 0, axis=1)

            if np.any(valid_xy_mask_norm):
                x_coords = current_points_3d[valid_xy_mask_norm, 0]
                y_coords = current_points_3d[valid_xy_mask_norm, 1]
                min_x, max_x = np.min(x_coords), np.max(x_coords)
                min_y, max_y = np.min(y_coords), np.max(y_coords)

                if (max_x - min_x) > 1e-7:
                    current_points_3d[valid_xy_mask_norm, 0] = (x_coords - min_x) / (max_x - min_x)
                elif x_coords.size > 0:
                    current_points_3d[valid_xy_mask_norm, 0] = 0.5

                if (max_y - min_y) > 1e-7:
                    current_points_3d[valid_xy_mask_norm, 1] = (y_coords - min_y) / (max_y - min_y)
                elif y_coords.size > 0:
                    current_points_3d[valid_xy_mask_norm, 1] = 0.5

        processed_frame_flat_output = current_points_3d.flatten()

        if np.isnan(processed_frame_flat_output).any() or np.isinf(processed_frame_flat_output).any():
            processed_sequence.append(frame_keypoints_flat.copy())
        else:
            processed_sequence.append(processed_frame_flat_output)

    return processed_sequence


def rotate_keypoints_sequence(
    keypoints_sequence,
    angle_degrees_range=(-15.0, 15.0),
    num_total_landmarks=N_TOTAL_LANDMARKS,
    num_pose_landmarks_for_center=N_UPPER_BODY_POSE_LANDMARKS - 2
):
    """Rotate keypoints sequence"""
    rotated_sequence = []
    if not keypoints_sequence:
        return rotated_sequence

    angle_deg = random.uniform(angle_degrees_range[0], angle_degrees_range[1])
    angle_rad = math.radians(angle_deg)
    cos_angle = math.cos(angle_rad)
    sin_angle = math.sin(angle_rad)

    for frame_keypoints_flat in keypoints_sequence:
        if frame_keypoints_flat is None:
            rotated_sequence.append(None)
            continue

        if not isinstance(frame_keypoints_flat, np.ndarray) or \
           frame_keypoints_flat.shape != (num_total_landmarks * 3,):
            rotated_sequence.append(frame_keypoints_flat.copy())
            continue

        try:
            all_points = frame_keypoints_flat.copy().reshape(num_total_landmarks, 3)
        except ValueError:
            rotated_sequence.append(frame_keypoints_flat.copy())
            continue

        pose_points = all_points[0:N_UPPER_BODY_POSE_LANDMARKS]
        hand_points_start_index = N_UPPER_BODY_POSE_LANDMARKS
        other_points_for_center = all_points[hand_points_start_index:]
        points_for_center_pose_part = pose_points[0:num_pose_landmarks_for_center]
        points_to_calculate_center_list = [points_for_center_pose_part]
        if other_points_for_center.shape[0] > 0:
            points_to_calculate_center_list.append(other_points_for_center)

        if not points_to_calculate_center_list:
             rotated_sequence.append(frame_keypoints_flat.copy())
             continue

        points_to_calculate_center = np.concatenate(points_to_calculate_center_list, axis=0)
        valid_center_points_mask = np.any(points_to_calculate_center != 0, axis=1)
        valid_center_points = points_to_calculate_center[valid_center_points_mask]

        center_x, center_y = 0.0, 0.0
        can_calculate_center = False

        if valid_center_points.shape[0] > 0:
            center_x = np.median(valid_center_points[:, 0])
            center_y = np.median(valid_center_points[:, 1])
            can_calculate_center = True
        else:
            all_valid_points_mask = np.any(all_points != 0, axis=1)
            all_valid_points = all_points[all_valid_points_mask]
            if all_valid_points.shape[0] > 0:
                center_x = np.median(all_valid_points[:, 0])
                center_y = np.median(all_valid_points[:, 1])
                can_calculate_center = True

        if not can_calculate_center:
            rotated_sequence.append(frame_keypoints_flat.copy())
            continue

        rotated_all_points = all_points.copy()
        all_valid_points_mask_for_rotation = np.any(all_points != 0, axis=1)

        x_original_valid = all_points[all_valid_points_mask_for_rotation, 0]
        y_original_valid = all_points[all_valid_points_mask_for_rotation, 1]

        x_translated = x_original_valid - center_x
        y_translated = y_original_valid - center_y

        x_rotated = x_translated * cos_angle - y_translated * sin_angle
        y_rotated = x_translated * sin_angle + y_translated * cos_angle

        new_x_all_valid = x_rotated + center_x
        new_y_all_valid = y_rotated + center_y

        rotated_all_points[all_valid_points_mask_for_rotation, 0] = new_x_all_valid
        rotated_all_points[all_valid_points_mask_for_rotation, 1] = new_y_all_valid

        rotated_sequence.append(rotated_all_points.flatten())

    return rotated_sequence


def translate_keypoints_sequence(
    keypoints_sequence,
    translate_x_range=(-0.05, 0.05),
    translate_y_range=(-0.05, 0.05),
    clip_to_01=True,
    num_total_landmarks=N_TOTAL_LANDMARKS
):
    """Translate keypoints sequence"""
    translated_sequence = []
    if not keypoints_sequence:
        return translated_sequence

    translate_x = random.uniform(translate_x_range[0], translate_x_range[1])
    translate_y = random.uniform(translate_y_range[0], translate_y_range[1])

    for frame_keypoints_flat in keypoints_sequence:
        if frame_keypoints_flat is None:
            translated_sequence.append(None)
            continue

        if not isinstance(frame_keypoints_flat, np.ndarray) or \
           frame_keypoints_flat.shape != (num_total_landmarks * 3,):
            translated_sequence.append(frame_keypoints_flat.copy())
            continue

        try:
            all_points = frame_keypoints_flat.copy().reshape(num_total_landmarks, 3)
            valid_mask = np.any(all_points[:, :2] != 0, axis=1)

            if np.any(valid_mask):
                all_points[valid_mask, 0] += translate_x
                all_points[valid_mask, 1] += translate_y

                if clip_to_01:
                    all_points[valid_mask, 0] = np.clip(all_points[valid_mask, 0], 0.0, 1.0)
                    all_points[valid_mask, 1] = np.clip(all_points[valid_mask, 1], 0.0, 1.0)

            translated_sequence.append(all_points.flatten())
        except Exception:
            translated_sequence.append(frame_keypoints_flat.copy())

    return translated_sequence


def time_stretch_keypoints_sequence(
    keypoints_sequence,
    speed_factor_range=(0.8, 1.2),
):
    """Time stretch keypoints sequence"""
    perturbed_sequence = []
    if not keypoints_sequence:
        return perturbed_sequence

    speed_factor = random.uniform(speed_factor_range[0], speed_factor_range[1])

    valid_frames = [kp for kp in keypoints_sequence if kp is not None]
    original_num_valid_frames = len(valid_frames)

    if original_num_valid_frames == 0:
        return perturbed_sequence

    num_new_frames = max(1, int(original_num_valid_frames * speed_factor))

    if num_new_frames == 1:
        if original_num_valid_frames > 0:
            perturbed_sequence.append(valid_frames[0].copy() if valid_frames[0] is not None else None)
        return perturbed_sequence

    original_indices = np.linspace(0, original_num_valid_frames - 1, num_new_frames)
    resampled_indices = np.round(original_indices).astype(int)
    resampled_indices = np.clip(resampled_indices, 0, original_num_valid_frames - 1)

    for res_idx in resampled_indices:
        perturbed_sequence.append(valid_frames[res_idx].copy())

    return perturbed_sequence


# Constants for inter_hand_distance
POSE_LM_LEFT_SHOULDER = 11
POSE_LM_RIGHT_SHOULDER = 12
POSE_LM_LEFT_ELBOW = 13
POSE_LM_RIGHT_ELBOW = 14
POSE_LM_LEFT_WRIST = 15
POSE_LM_RIGHT_WRIST = 16


def solve_2_link_ik_2d_v2(p_shoulder_xy: np.ndarray,
                          p_wrist_target_xy: np.ndarray,
                          len_upper_arm: float,
                          len_forearm: float,
                          original_elbow_xy=None,
                          original_wrist_xy=None,
                          prefer_original_bend: bool = True):
    """Solve 2-link IK for arm"""
    d = np.linalg.norm(p_wrist_target_xy - p_shoulder_xy)
    l1 = max(1e-5, len_upper_arm)
    l2 = max(1e-5, len_forearm)

    if d > l1 + l2 - 1e-5:
        if d < 1e-9:
             return p_shoulder_xy + np.array([l1, 0]) if original_elbow_xy is None else original_elbow_xy.copy()
        vec_sw = (p_wrist_target_xy - p_shoulder_xy) / d
        return p_shoulder_xy + vec_sw * l1

    if d < abs(l1 - l2) + 1e-5:
        if original_elbow_xy is not None:
            return original_elbow_xy.copy()
        vec_sw = (p_wrist_target_xy - p_shoulder_xy) / max(d, 1e-9)
        return p_shoulder_xy + vec_sw * l1

    cos_angle = (l1 * l1 + d * d - l2 * l2) / (2 * l1 * d)
    cos_angle = np.clip(cos_angle, -1.0, 1.0)
    angle = math.acos(cos_angle)

    vec_sw = (p_wrist_target_xy - p_shoulder_xy) / d
    perp_vec = np.array([-vec_sw[1], vec_sw[0]])

    if prefer_original_bend and original_elbow_xy is not None:
        elbow_to_shoulder = original_elbow_xy - p_shoulder_xy
        dot_product = np.dot(elbow_to_shoulder[:2], perp_vec)
        if dot_product < 0:
            perp_vec = -perp_vec

    elbow_xy = p_shoulder_xy + vec_sw * l1 * math.cos(angle) + perp_vec * l1 * math.sin(angle)
    return elbow_xy


def inter_hand_distance(
    keypoints_sequence,
    total_dx_change_range=(-0.1, 0.1),
    overall_dy_shift_range=(-0.03, 0.03),
    clip_to_01: bool = True,
    num_total_landmarks: int = N_TOTAL_LANDMARKS,
):
    """Inter hand distance augmentation"""
    augmented_sequence = []
    if not keypoints_sequence: 
        return augmented_sequence

    current_total_dx_change = random.uniform(total_dx_change_range[0], total_dx_change_range[1])
    current_overall_dy_shift = random.uniform(overall_dy_shift_range[0], overall_dy_shift_range[1])

    for frame_keypoints_flat in keypoints_sequence:
        if frame_keypoints_flat is None:
            augmented_sequence.append(None)
            continue

        if not isinstance(frame_keypoints_flat, np.ndarray) or \
           frame_keypoints_flat.shape != (num_total_landmarks * 3,):
            augmented_sequence.append(frame_keypoints_flat.copy())
            continue

        try:
            augmented_points = frame_keypoints_flat.copy().reshape(num_total_landmarks, 3)
        except ValueError:
            augmented_sequence.append(frame_keypoints_flat.copy())
            continue

        s_l_orig_xy = augmented_points[POSE_LM_LEFT_SHOULDER, 0:2]
        s_r_orig_xy = augmented_points[POSE_LM_RIGHT_SHOULDER, 0:2]
        e_l_orig_xy = augmented_points[POSE_LM_LEFT_ELBOW, 0:2]
        e_r_orig_xy = augmented_points[POSE_LM_RIGHT_ELBOW, 0:2]
        w_l_orig_xy = augmented_points[POSE_LM_LEFT_WRIST, 0:2]
        w_r_orig_xy = augmented_points[POSE_LM_RIGHT_WRIST, 0:2]

        left_arm_key_points_valid = (np.any(s_l_orig_xy != 0) and np.any(e_l_orig_xy != 0) and np.any(w_l_orig_xy != 0))
        right_arm_key_points_valid = (np.any(s_r_orig_xy != 0) and np.any(e_r_orig_xy != 0) and np.any(w_r_orig_xy != 0))

        if left_arm_key_points_valid and right_arm_key_points_valid:
            current_dx_per_hand = current_total_dx_change / 2.0
            w_l_target_x = w_l_orig_xy[0] - current_dx_per_hand
            w_r_target_x = w_r_orig_xy[0] + current_dx_per_hand

            if left_arm_key_points_valid:
                len_l_upper = np.linalg.norm(e_l_orig_xy - s_l_orig_xy)
                len_l_forearm = np.linalg.norm(w_l_orig_xy - e_l_orig_xy)
                w_l_target_xy_for_ik = np.array([w_l_target_x, w_l_orig_xy[1]])

                e_l_new_xy = solve_2_link_ik_2d_v2(s_l_orig_xy, w_l_target_xy_for_ik, len_l_upper, len_l_forearm, e_l_orig_xy, w_l_orig_xy)

                if e_l_new_xy is not None:
                    dx_wrist_l = w_l_target_xy_for_ik[0] - w_l_orig_xy[0]
                    dy_wrist_l = w_l_target_xy_for_ik[1] - w_l_orig_xy[1]

                    augmented_points[POSE_LM_LEFT_ELBOW, 0:2] = e_l_new_xy
                    augmented_points[POSE_LM_LEFT_WRIST, 0:2] = w_l_target_xy_for_ik

                    idx_lh_start = N_UPPER_BODY_POSE_LANDMARKS
                    idx_lh_end = idx_lh_start + N_HAND_LANDMARKS
                    left_hand_kps_part = augmented_points[idx_lh_start:idx_lh_end]
                    left_hand_valid_mask = np.any(left_hand_kps_part != 0, axis=1)
                    if np.any(left_hand_valid_mask):
                        left_hand_kps_part[left_hand_valid_mask, 0] += dx_wrist_l
                        left_hand_kps_part[left_hand_valid_mask, 1] += dy_wrist_l
                    augmented_points[idx_lh_start:idx_lh_end] = left_hand_kps_part

            if right_arm_key_points_valid:
                len_r_upper = np.linalg.norm(e_r_orig_xy - s_r_orig_xy)
                len_r_forearm = np.linalg.norm(w_r_orig_xy - e_r_orig_xy)
                w_r_target_xy_for_ik = np.array([w_r_target_x, w_r_orig_xy[1]])

                e_r_new_xy = solve_2_link_ik_2d_v2(s_r_orig_xy, w_r_target_xy_for_ik, len_r_upper, len_r_forearm, e_r_orig_xy, w_r_orig_xy)

                if e_r_new_xy is not None:
                    dx_wrist_r = w_r_target_xy_for_ik[0] - w_r_orig_xy[0]
                    dy_wrist_r = w_r_target_xy_for_ik[1] - w_r_orig_xy[1]

                    augmented_points[POSE_LM_RIGHT_ELBOW, 0:2] = e_r_new_xy
                    augmented_points[POSE_LM_RIGHT_WRIST, 0:2] = w_r_target_xy_for_ik

                    idx_rh_start = N_UPPER_BODY_POSE_LANDMARKS + N_HAND_LANDMARKS
                    idx_rh_end = idx_rh_start + N_HAND_LANDMARKS
                    right_hand_kps_part = augmented_points[idx_rh_start:idx_rh_end]
                    right_hand_valid_mask = np.any(right_hand_kps_part != 0, axis=1)
                    if np.any(right_hand_valid_mask):
                        right_hand_kps_part[right_hand_valid_mask, 0] += dx_wrist_r
                        right_hand_kps_part[right_hand_valid_mask, 1] += dy_wrist_r
                    augmented_points[idx_rh_start:idx_rh_end] = right_hand_kps_part

        if abs(current_overall_dy_shift) > 1e-5:
            arm_and_hand_indices = [
                POSE_LM_LEFT_WRIST, POSE_LM_LEFT_ELBOW,
                POSE_LM_RIGHT_WRIST, POSE_LM_RIGHT_ELBOW
            ]
            arm_and_hand_indices.extend(list(range(N_UPPER_BODY_POSE_LANDMARKS, num_total_landmarks)))
            unique_arm_hand_indices = sorted(list(set(arm_and_hand_indices)))

            for idx in unique_arm_hand_indices:
                is_left_arm_part = (idx == POSE_LM_LEFT_WRIST or idx == POSE_LM_LEFT_ELBOW)
                is_right_arm_part = (idx == POSE_LM_RIGHT_WRIST or idx == POSE_LM_RIGHT_ELBOW)
                is_left_hand_part = (N_UPPER_BODY_POSE_LANDMARKS <= idx < N_UPPER_BODY_POSE_LANDMARKS + N_HAND_LANDMARKS)
                is_right_hand_part = (N_UPPER_BODY_POSE_LANDMARKS + N_HAND_LANDMARKS <= idx < num_total_landmarks)

                should_shift_y = (is_left_arm_part and left_arm_key_points_valid) or \
                                 (is_right_arm_part and right_arm_key_points_valid) or \
                                 (is_left_hand_part and left_arm_key_points_valid) or \
                                 (is_right_hand_part and right_arm_key_points_valid)

                if should_shift_y and idx < len(augmented_points) and np.any(augmented_points[idx, 0:2] != 0):
                    augmented_points[idx, 1] += current_overall_dy_shift

        if clip_to_01:
            indices_to_clip = list(range(POSE_LM_LEFT_SHOULDER, num_total_landmarks))
            for idx in indices_to_clip:
                 if idx < len(augmented_points) and np.any(augmented_points[idx, 0:2] != 0):
                    augmented_points[idx, 0] = np.clip(augmented_points[idx, 0], 0.0, 1.0)
                    augmented_points[idx, 1] = np.clip(augmented_points[idx, 1], 0.0, 1.0)

        augmented_frame_flat_output = augmented_points.flatten()
        if np.isnan(augmented_frame_flat_output).any() or np.isinf(augmented_frame_flat_output).any():
            augmented_sequence.append(frame_keypoints_flat.copy())
        else:
            augmented_sequence.append(augmented_frame_flat_output)
    return augmented_sequence


# ============================================================================
# CÁC HÀM AUGMENTATION MỚI (Theo báo cáo khoa học)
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


def random_rotation_per_frame(
    keypoints_sequence,
    angle_degrees_range=(-10.0, 10.0),
    num_total_landmarks=N_TOTAL_LANDMARKS,
    num_pose_landmarks_for_center=N_UPPER_BODY_POSE_LANDMARKS - 2
):
    """
    Random rotation ±10° mỗi frame (mỗi frame có góc rotation khác nhau)
    Khác với rotate_keypoints_sequence: hàm này áp dụng rotation khác nhau cho mỗi frame
    """
    rotated_sequence = []
    if not keypoints_sequence:
        return rotated_sequence

    for frame_keypoints_flat in keypoints_sequence:
        if frame_keypoints_flat is None:
            rotated_sequence.append(None)
            continue

        if not isinstance(frame_keypoints_flat, np.ndarray) or \
           frame_keypoints_flat.shape != (num_total_landmarks * 3,):
            rotated_sequence.append(frame_keypoints_flat.copy())
            continue

        # Mỗi frame có góc rotation riêng
        angle_deg = random.uniform(angle_degrees_range[0], angle_degrees_range[1])
        angle_rad = math.radians(angle_deg)
        cos_angle = math.cos(angle_rad)
        sin_angle = math.sin(angle_rad)

        try:
            all_points = frame_keypoints_flat.copy().reshape(num_total_landmarks, 3)
        except ValueError:
            rotated_sequence.append(frame_keypoints_flat.copy())
            continue

        pose_points = all_points[0:N_UPPER_BODY_POSE_LANDMARKS]
        hand_points_start_index = N_UPPER_BODY_POSE_LANDMARKS
        other_points_for_center = all_points[hand_points_start_index:]
        points_for_center_pose_part = pose_points[0:num_pose_landmarks_for_center]
        points_to_calculate_center_list = [points_for_center_pose_part]
        if other_points_for_center.shape[0] > 0:
            points_to_calculate_center_list.append(other_points_for_center)

        if not points_to_calculate_center_list:
             rotated_sequence.append(frame_keypoints_flat.copy())
             continue

        points_to_calculate_center = np.concatenate(points_to_calculate_center_list, axis=0)
        valid_center_points_mask = np.any(points_to_calculate_center != 0, axis=1)
        valid_center_points = points_to_calculate_center[valid_center_points_mask]

        center_x, center_y = 0.0, 0.0
        can_calculate_center = False

        if valid_center_points.shape[0] > 0:
            center_x = np.median(valid_center_points[:, 0])
            center_y = np.median(valid_center_points[:, 1])
            can_calculate_center = True
        else:
            all_valid_points_mask = np.any(all_points != 0, axis=1)
            all_valid_points = all_points[all_valid_points_mask]
            if all_valid_points.shape[0] > 0:
                center_x = np.median(all_valid_points[:, 0])
                center_y = np.median(all_valid_points[:, 1])
                can_calculate_center = True

        if not can_calculate_center:
            rotated_sequence.append(frame_keypoints_flat.copy())
            continue

        rotated_all_points = all_points.copy()
        all_valid_points_mask_for_rotation = np.any(all_points != 0, axis=1)

        x_original_valid = all_points[all_valid_points_mask_for_rotation, 0]
        y_original_valid = all_points[all_valid_points_mask_for_rotation, 1]

        x_translated = x_original_valid - center_x
        y_translated = y_original_valid - center_y

        x_rotated = x_translated * cos_angle - y_translated * sin_angle
        y_rotated = x_translated * sin_angle + y_translated * cos_angle

        new_x_all_valid = x_rotated + center_x
        new_y_all_valid = y_rotated + center_y

        rotated_all_points[all_valid_points_mask_for_rotation, 0] = new_x_all_valid
        rotated_all_points[all_valid_points_mask_for_rotation, 1] = new_y_all_valid

        rotated_sequence.append(rotated_all_points.flatten())

    return rotated_sequence


def noise_velocity(
    keypoints_sequence,
    noise_range=(-0.02, 0.02),
    num_total_landmarks=N_TOTAL_LANDMARKS
):
    """
    Thêm noise velocity ±0.01–0.02 vào keypoints
    Mô phỏng sự thay đổi vận tốc nhỏ trong chuyển động bằng cách thêm noise vào velocity
    """
    noisy_sequence = []
    if not keypoints_sequence:
        return noisy_sequence

    # Lưu frame trước để tính velocity
    prev_frame_points = None
    
    for i, frame_keypoints_flat in enumerate(keypoints_sequence):
        if frame_keypoints_flat is None:
            noisy_sequence.append(None)
            prev_frame_points = None
            continue

        if not isinstance(frame_keypoints_flat, np.ndarray) or \
           frame_keypoints_flat.shape != (num_total_landmarks * 3,):
            noisy_sequence.append(frame_keypoints_flat.copy())
            try:
                prev_frame_points = frame_keypoints_flat.copy().reshape(num_total_landmarks, 3)
            except:
                prev_frame_points = None
            continue

        try:
            all_points = frame_keypoints_flat.copy().reshape(num_total_landmarks, 3)
            valid_mask = np.any(all_points[:, :2] != 0, axis=1)

            if np.any(valid_mask) and prev_frame_points is not None:
                try:
                    prev_valid_mask = np.any(prev_frame_points[:, :2] != 0, axis=1)
                    
                    # Tính velocity (thay đổi vị trí giữa 2 frame)
                    # Chỉ tính cho các điểm valid ở cả 2 frame
                    valid_both = valid_mask & prev_valid_mask
                    
                    if np.any(valid_both):
                        # Tính velocity cho các điểm valid
                        velocity_x = all_points[valid_both, 0] - prev_frame_points[valid_both, 0]
                        velocity_y = all_points[valid_both, 1] - prev_frame_points[valid_both, 1]
                        
                        # Thêm noise vào velocity
                        noise_x = np.random.uniform(noise_range[0], noise_range[1], size=np.sum(valid_both))
                        noise_y = np.random.uniform(noise_range[0], noise_range[1], size=np.sum(valid_both))
                        
                        # Áp dụng velocity đã có noise
                        velocity_x_noisy = velocity_x + noise_x
                        velocity_y_noisy = velocity_y + noise_y
                        
                        # Cập nhật vị trí mới dựa trên vị trí frame trước + velocity có noise
                        valid_indices = np.where(valid_both)[0]
                        all_points[valid_indices, 0] = prev_frame_points[valid_indices, 0] + velocity_x_noisy
                        all_points[valid_indices, 1] = prev_frame_points[valid_indices, 1] + velocity_y_noisy
                        
                        # Clip về [0, 1]
                        all_points[valid_indices, 0] = np.clip(all_points[valid_indices, 0], 0.0, 1.0)
                        all_points[valid_indices, 1] = np.clip(all_points[valid_indices, 1], 0.0, 1.0)
                except Exception as e:
                    # Nếu có lỗi khi tính velocity, chỉ thêm noise nhỏ vào vị trí hiện tại
                    noise_x = np.random.uniform(noise_range[0], noise_range[1], size=np.sum(valid_mask))
                    noise_y = np.random.uniform(noise_range[0], noise_range[1], size=np.sum(valid_mask))
                    
                    valid_indices = np.where(valid_mask)[0]
                    all_points[valid_indices, 0] += noise_x
                    all_points[valid_indices, 1] += noise_y
                    
                    all_points[valid_indices, 0] = np.clip(all_points[valid_indices, 0], 0.0, 1.0)
                    all_points[valid_indices, 1] = np.clip(all_points[valid_indices, 1], 0.0, 1.0)
            elif np.any(valid_mask):
                # Frame đầu tiên hoặc không có frame trước, chỉ thêm noise nhỏ vào vị trí hiện tại
                noise_x = np.random.uniform(noise_range[0], noise_range[1], size=np.sum(valid_mask))
                noise_y = np.random.uniform(noise_range[0], noise_range[1], size=np.sum(valid_mask))
                
                valid_indices = np.where(valid_mask)[0]
                all_points[valid_indices, 0] += noise_x
                all_points[valid_indices, 1] += noise_y
                
                all_points[valid_indices, 0] = np.clip(all_points[valid_indices, 0], 0.0, 1.0)
                all_points[valid_indices, 1] = np.clip(all_points[valid_indices, 1], 0.0, 1.0)

            noisy_frame_flat = all_points.flatten()
            if np.isnan(noisy_frame_flat).any() or np.isinf(noisy_frame_flat).any():
                noisy_sequence.append(frame_keypoints_flat.copy())
                prev_frame_points = frame_keypoints_flat.copy().reshape(num_total_landmarks, 3) if frame_keypoints_flat is not None else None
            else:
                noisy_sequence.append(noisy_frame_flat)
                prev_frame_points = all_points.copy()
        except Exception:
            noisy_sequence.append(frame_keypoints_flat.copy())
            try:
                prev_frame_points = frame_keypoints_flat.copy().reshape(num_total_landmarks, 3) if frame_keypoints_flat is not None else None
            except:
                prev_frame_points = None

    return noisy_sequence


def gaussian_noise_jitter(
    keypoints_sequence,
    noise_std=0.01,
    num_total_landmarks=N_TOTAL_LANDMARKS
):
    """
    Gaussian noise / jitter nhỏ trên keypoints
    Thêm nhiễu nhỏ ngẫu nhiên lên từng keypoint, giống như "sensor noise"
    Giúp mô hình không quá nhạy với tọa độ chính xác từng keypoint
    """
    jittered_sequence = []
    if not keypoints_sequence:
        return jittered_sequence

    for frame_keypoints_flat in keypoints_sequence:
        if frame_keypoints_flat is None:
            jittered_sequence.append(None)
            continue

        if not isinstance(frame_keypoints_flat, np.ndarray) or \
           frame_keypoints_flat.shape != (num_total_landmarks * 3,):
            jittered_sequence.append(frame_keypoints_flat.copy())
            continue

        try:
            all_points = frame_keypoints_flat.copy().reshape(num_total_landmarks, 3)
            valid_mask = np.any(all_points[:, :2] != 0, axis=1)

            if np.any(valid_mask):
                # Thêm Gaussian noise chỉ cho các điểm valid
                noise_x = np.random.normal(0, noise_std, size=np.sum(valid_mask))
                noise_y = np.random.normal(0, noise_std, size=np.sum(valid_mask))

                valid_indices = np.where(valid_mask)[0]
                all_points[valid_indices, 0] += noise_x
                all_points[valid_indices, 1] += noise_y

                # Clip về [0, 1]
                all_points[valid_indices, 0] = np.clip(all_points[valid_indices, 0], 0.0, 1.0)
                all_points[valid_indices, 1] = np.clip(all_points[valid_indices, 1], 0.0, 1.0)

            jittered_frame_flat = all_points.flatten()
            if np.isnan(jittered_frame_flat).any() or np.isinf(jittered_frame_flat).any():
                jittered_sequence.append(frame_keypoints_flat.copy())
            else:
                jittered_sequence.append(jittered_frame_flat)
        except Exception:
            jittered_sequence.append(frame_keypoints_flat.copy())

    return jittered_sequence


def mixup_keypoints_sequence(
    keypoints_sequence1,
    keypoints_sequence2,
    alpha=0.2,
    num_total_landmarks=N_TOTAL_LANDMARKS
):
    """
    Mixup / CutMix dạng keypoints
    Kết hợp hai sequence thành một, sử dụng linear interpolation
    Tăng tính generalization, đặc biệt cho dataset nhỏ
    
    Args:
        keypoints_sequence1: Sequence đầu tiên
        keypoints_sequence2: Sequence thứ hai
        alpha: Tham số điều khiển tỷ lệ mix (0-1)
    """
    mixed_sequence = []
    if not keypoints_sequence1 or not keypoints_sequence2:
        return mixed_sequence

    # Lấy độ dài ngắn hơn
    min_len = min(len(keypoints_sequence1), len(keypoints_sequence2))
    
    # Lambda được sample từ Beta distribution
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 0.5
    
    # Đảm bảo lambda không quá gần 0 hoặc 1
    lam = max(0.1, min(0.9, lam))

    for i in range(min_len):
        frame1 = keypoints_sequence1[i]
        frame2 = keypoints_sequence2[i]

        if frame1 is None and frame2 is None:
            mixed_sequence.append(None)
            continue
        elif frame1 is None:
            mixed_sequence.append(frame2.copy() if frame2 is not None else None)
            continue
        elif frame2 is None:
            mixed_sequence.append(frame1.copy())
            continue

        if not isinstance(frame1, np.ndarray) or frame1.shape != (num_total_landmarks * 3,):
            mixed_sequence.append(frame1.copy())
            continue
        if not isinstance(frame2, np.ndarray) or frame2.shape != (num_total_landmarks * 3,):
            mixed_sequence.append(frame1.copy())
            continue

        try:
            points1 = frame1.copy().reshape(num_total_landmarks, 3)
            points2 = frame2.copy().reshape(num_total_landmarks, 3)

            # Linear interpolation: mixed = lam * points1 + (1 - lam) * points2
            mixed_points = lam * points1 + (1 - lam) * points2

            # Xử lý các điểm invalid (nếu một trong hai là 0, giữ giá trị từ frame không phải 0)
            valid_mask1 = np.any(points1[:, :2] != 0, axis=1)
            valid_mask2 = np.any(points2[:, :2] != 0, axis=1)
            
            # Nếu cả hai đều invalid, giữ 0
            # Nếu chỉ một invalid, chỉ dùng frame valid
            only_valid1 = valid_mask1 & ~valid_mask2
            only_valid2 = valid_mask2 & ~valid_mask1
            
            if np.any(only_valid1):
                mixed_points[only_valid1] = points1[only_valid1]
            if np.any(only_valid2):
                mixed_points[only_valid2] = points2[only_valid2]

            # Clip về [0, 1]
            valid_mask = np.any(mixed_points[:, :2] != 0, axis=1)
            if np.any(valid_mask):
                mixed_points[valid_mask, 0] = np.clip(mixed_points[valid_mask, 0], 0.0, 1.0)
                mixed_points[valid_mask, 1] = np.clip(mixed_points[valid_mask, 1], 0.0, 1.0)

            mixed_frame_flat = mixed_points.flatten()
            if np.isnan(mixed_frame_flat).any() or np.isinf(mixed_frame_flat).any():
                mixed_sequence.append(frame1.copy())
            else:
                mixed_sequence.append(mixed_frame_flat)
        except Exception:
            mixed_sequence.append(frame1.copy())

    return mixed_sequence


def occlusion_keypoints_sequence(
    keypoints_sequence,
    dropout_probability=0.1,
    num_total_landmarks=N_TOTAL_LANDMARKS
):
    """
    Occlusion / random dropout keypoints
    Giả lập trường hợp một số keypoints không được nhận diện (set về 0)
    Giúp mô hình mạnh mẽ với các frame thiếu keypoints
    
    Args:
        keypoints_sequence: Sequence cần augment
        dropout_probability: Xác suất một keypoint bị drop (0-1)
    """
    occluded_sequence = []
    if not keypoints_sequence:
        return occluded_sequence

    for frame_keypoints_flat in keypoints_sequence:
        if frame_keypoints_flat is None:
            occluded_sequence.append(None)
            continue

        if not isinstance(frame_keypoints_flat, np.ndarray) or \
           frame_keypoints_flat.shape != (num_total_landmarks * 3,):
            occluded_sequence.append(frame_keypoints_flat.copy())
            continue

        try:
            all_points = frame_keypoints_flat.copy().reshape(num_total_landmarks, 3)
            valid_mask = np.any(all_points[:, :2] != 0, axis=1)

            if np.any(valid_mask):
                # Random dropout một số keypoints
                dropout_mask = np.random.random(size=num_total_landmarks) < dropout_probability
                
                # Chỉ drop các điểm valid (không drop các điểm đã là 0)
                valid_dropout_mask = valid_mask & dropout_mask
                
                if np.any(valid_dropout_mask):
                    # Set các điểm bị drop về 0
                    all_points[valid_dropout_mask, :] = 0.0

            occluded_sequence.append(all_points.flatten())
        except Exception:
            occluded_sequence.append(frame_keypoints_flat.copy())

    return occluded_sequence


def temporal_jitter_keypoints_sequence(
    keypoints_sequence,
    shuffle_probability=0.1,
    repeat_probability=0.05,
    num_total_landmarks=N_TOTAL_LANDMARKS
):
    """
    Temporal jitter / frame shuffling nhẹ
    Thay đổi thứ tự một vài frame, hoặc lặp frame
    Giúp mô hình bớt phụ thuộc quá mức vào tốc độ/chuỗi gốc
    
    Args:
        keypoints_sequence: Sequence cần augment
        shuffle_probability: Xác suất một frame bị shuffle với frame kế bên
        repeat_probability: Xác suất một frame bị lặp lại
    """
    jittered_sequence = []
    if not keypoints_sequence:
        return jittered_sequence

    # Tạo bản copy để có thể modify
    sequence_list = [frame.copy() if frame is not None else None for frame in keypoints_sequence]
    
    if len(sequence_list) < 2:
        return sequence_list

    # Áp dụng temporal jitter
    i = 0
    while i < len(sequence_list):
        # Quyết định có shuffle không
        if i < len(sequence_list) - 1 and np.random.random() < shuffle_probability:
            # Swap với frame kế tiếp
            sequence_list[i], sequence_list[i + 1] = sequence_list[i + 1], sequence_list[i]
            i += 2  # Bỏ qua frame đã swap
        # Quyết định có repeat không
        elif np.random.random() < repeat_probability:
            # Lặp lại frame hiện tại
            sequence_list.insert(i + 1, sequence_list[i].copy() if sequence_list[i] is not None else None)
            i += 2
        else:
            i += 1

    # Giới hạn độ dài sequence (nếu quá dài do repeat)
    max_length = len(keypoints_sequence) * 2
    if len(sequence_list) > max_length:
        sequence_list = sequence_list[:max_length]

    return sequence_list


# ============================================================================
# KẾT THÚC CELL 6A
# ============================================================================

print("✅ Đã định nghĩa tất cả các hàm augmentation từ augment_function.py")
print("✅ Đã thêm các hàm augmentation mới: crop, horizontal_flip, shear, salt_pepper_noise")
print("✅ Đã thêm random_rotation_per_frame (±10° mỗi frame)")
print("✅ Đã thêm noise_velocity (±0.01–0.02)")
print("✅ Đã thêm gaussian_noise_jitter (Gaussian noise/jitter nhỏ trên keypoints)")
print("✅ Đã thêm mixup_keypoints_sequence (Mixup/CutMix dạng keypoints)")
print("✅ Đã thêm occlusion_keypoints_sequence (Occlusion/random dropout keypoints)")
print("✅ Đã thêm temporal_jitter_keypoints_sequence (Temporal jitter/frame shuffling nhẹ)")
print("\n📝 LƯU Ý: Để áp dụng Dropout 0.2–0.5 trong LSTM/Transformer và EarlyStopping (patience 10–15),")
print("   vui lòng chỉnh sửa trong cell tạo model (Cell 9) trong notebook chuyenfile.ipynb")


