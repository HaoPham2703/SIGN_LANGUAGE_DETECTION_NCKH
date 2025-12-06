# -*- coding: utf-8 -*-
"""
Extract Keypoints and Train Model for Vietnamese Sign Language Recognition

File này trích xuất keypoints từ video, áp dụng augmentation và training model.
Được viết theo style của Vietnamese-Sign-Language-Recognition-master.

HƯỚNG DẪN SỬ DỤNG:
------------------
File này được chia thành các CELL để dễ quản lý và có thể chạy từng phần:

CELL 0: Import libraries và định nghĩa constants
CELL 1: Utility classes (GetTime)
CELL 2: Image augmentation functions
CELL 3: Keypoint extraction functions
CELL 4: Keypoint augmentation functions
CELL 5: Data processing functions
CELL 6: Model functions
CELL 7: Main execution - Extract keypoints từ video
CELL 8: Main execution - Load data và chuẩn bị cho training
CELL 9: Main execution - Tạo và training model
CELL 10: Main execution - Đánh giá model
CELL 11: Tóm tắt kết quả
CELL 12: Chạy main function

CÁCH SỬ DỤNG:
--------------
1. Chạy toàn bộ file: python extract_keypoints_and_train.py
2. Hoặc import các hàm để sử dụng trong script khác
3. Có thể comment/uncomment các cell để chạy từng phần riêng biệt

LƯU Ý:
------
- Cần chạy các cell theo thứ tự (0 -> 1 -> 2 -> ... -> 12)
- Cell 0-6: Định nghĩa functions (cần chạy trước)
- Cell 7-11: Main execution (có thể chạy riêng nếu đã có data)
- Cell 12: Chạy toàn bộ pipeline
"""

# ============================================================================
# CELL 0: IMPORT LIBRARIES VÀ ĐỊNH NGHĨA CONSTANTS
# ============================================================================
# Cell này import tất cả các thư viện cần thiết và định nghĩa các constants
# 
# CẦN CHẠY CELL NÀY TRƯỚC TẤT CẢ CÁC CELL KHÁC
# ============================================================================

import cv2
import numpy as np
import os
import mediapipe as mp
import pandas as pd
from tqdm import tqdm
import json
from datetime import datetime
from scipy.interpolate import interp1d
import random
import math
from pathlib import Path
import glob
import shutil
import re
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras import layers, regularizers
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

# ==================== CONSTANTS ====================

mp_holistic = mp.solutions.holistic
N_UPPER_BODY_POSE_LANDMARKS = 25
N_HAND_LANDMARKS = 21
N_TOTAL_LANDMARKS = N_UPPER_BODY_POSE_LANDMARKS + N_HAND_LANDMARKS + N_HAND_LANDMARKS

# MediaPipe Pose landmarks indices
POSE_LM_LEFT_SHOULDER = 11
POSE_LM_RIGHT_SHOULDER = 12
POSE_LM_LEFT_ELBOW = 13
POSE_LM_RIGHT_ELBOW = 14
POSE_LM_LEFT_WRIST = 15
POSE_LM_RIGHT_WRIST = 16

# Training parameters
SEQUENCE_LENGTH = 60
BATCH_SIZE = 32
AUTOTUNE = tf.data.AUTOTUNE
VAL_SPLIT = 0.1
TEST_SPLIT = 0.1
EPOCHS = 100

# ============================================================================
# CELL 1: UTILITY CLASSES
# ============================================================================
# Cell này định nghĩa các class tiện ích
# ============================================================================

class GetTime:
    """Class để theo dõi thời gian xử lý"""
    def __init__(self):
        self.starttime = datetime.now()

    def get_time(self):
        return datetime.now() - self.starttime

# ============================================================================
# CELL 2: IMAGE AUGMENTATION FUNCTIONS
# ============================================================================
# Cell này định nghĩa các hàm augmentation cho ảnh trước khi extract keypoints
# Áp dụng với xác suất 30% (0.3) cho mỗi frame
# ============================================================================

def adjust_brightness(image, brightness_factor_range=(0.7, 1.3)):
    """
    Điều chỉnh độ sáng của ảnh.
    
    Args:
        image: Ảnh BGR từ OpenCV
        brightness_factor_range: Tuple (min_factor, max_factor) - hệ số điều chỉnh độ sáng
    
    Returns:
        Ảnh đã được điều chỉnh độ sáng
    """
    brightness_factor = random.uniform(brightness_factor_range[0], brightness_factor_range[1])
    adjusted = cv2.convertScaleAbs(image, alpha=1, beta=int((brightness_factor - 1) * 127))
    return adjusted


def adjust_contrast(image, contrast_factor_range=(0.7, 1.3)):
    """
    Điều chỉnh độ tương phản của ảnh.
    
    Args:
        image: Ảnh BGR từ OpenCV
        contrast_factor_range: Tuple (min_factor, max_factor) - hệ số điều chỉnh độ tương phản
    
    Returns:
        Ảnh đã được điều chỉnh độ tương phản
    """
    contrast_factor = random.uniform(contrast_factor_range[0], contrast_factor_range[1])
    adjusted = cv2.convertScaleAbs(image, alpha=contrast_factor, beta=0)
    return adjusted


def adjust_saturation(image, saturation_factor_range=(0.7, 1.3)):
    """
    Điều chỉnh độ bão hòa màu của ảnh.
    
    Args:
        image: Ảnh BGR từ OpenCV
        saturation_factor_range: Tuple (min_factor, max_factor) - hệ số điều chỉnh độ bão hòa
    
    Returns:
        Ảnh đã được điều chỉnh độ bão hòa
    """
    saturation_factor = random.uniform(saturation_factor_range[0], saturation_factor_range[1])
    # Chuyển sang HSV
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
    # Điều chỉnh kênh S (saturation)
    hsv[:, :, 1] = hsv[:, :, 1] * saturation_factor
    hsv[:, :, 1] = np.clip(hsv[:, :, 1], 0, 255)
    # Chuyển về BGR
    adjusted = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    return adjusted


def adjust_hue(image, hue_shift_range=(-10, 10)):
    """
    Điều chỉnh màu sắc (hue) của ảnh.
    
    Args:
        image: Ảnh BGR từ OpenCV
        hue_shift_range: Tuple (min_shift, max_shift) - độ dịch chuyển hue (độ)
    
    Returns:
        Ảnh đã được điều chỉnh hue
    """
    hue_shift = random.uniform(hue_shift_range[0], hue_shift_range[1])
    # Chuyển sang HSV
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
    # Điều chỉnh kênh H (hue) - OpenCV dùng 0-179 cho hue
    hsv[:, :, 0] = (hsv[:, :, 0] + hue_shift) % 180
    # Chuyển về BGR
    adjusted = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    return adjusted


def apply_image_augmentation(frame, apply_probability=0.3):
    """
    Áp dụng augmentation ngẫu nhiên cho ảnh trước khi extract keypoints.
    
    Args:
        frame: Ảnh BGR từ OpenCV
        apply_probability: Xác suất áp dụng augmentation (0-1), mặc định 0.3 (30%)
    
    Returns:
        Ảnh đã được augmentation (hoặc ảnh gốc nếu không áp dụng)
    """
    if random.random() > apply_probability:
        return frame
    
    augmented = frame.copy()
    
    # Chọn ngẫu nhiên 1-3 augmentation techniques
    aug_functions = [
        lambda img: adjust_brightness(img, (0.7, 1.3)),
        lambda img: adjust_contrast(img, (0.7, 1.3)),
        lambda img: adjust_saturation(img, (0.7, 1.3)),
        lambda img: adjust_hue(img, (-10, 10)),
    ]
    
    num_augs = random.randint(1, 3)
    selected_augs = random.sample(aug_functions, num_augs)
    random.shuffle(selected_augs)
    
    for aug_func in selected_augs:
        augmented = aug_func(augmented)
    
    return augmented

# ============================================================================
# CELL 3: KEYPOINT EXTRACTION FUNCTIONS
# ============================================================================
# Cell này định nghĩa các hàm trích xuất keypoints từ video sử dụng MediaPipe
# - mediapipe_detection: Xử lý ảnh với MediaPipe Holistic
# - extract_keypoints: Trích xuất 67 landmarks (25 pose + 21 left hand + 21 right hand)
# - interpolate_keypoints: Nội suy về 60 frames
# - sequence_frames: Trích keypoints từ toàn bộ video
# ============================================================================

def mediapipe_detection(image, model):
    """
    Mediapipe dùng RGB, cv2 dùng BGR
    
    Args:
        image: Ảnh BGR từ OpenCV
        model: MediaPipe Holistic model
    
    Returns:
        image: Ảnh đã xử lý
        results: Kết quả từ MediaPipe
    """
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image.flags.writeable = False
    results = model.process(image)
    image.flags.writeable = True
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    return image, results


def extract_keypoints(results):
    """
    Trích keypoint từ MediaPipe Holistic results.
    
    Args:
        results: Kết quả từ MediaPipe Holistic
    
    Returns:
        keypoints: Array 1D chứa 67 landmarks * 3 = 201 features
    """
    pose_kps = np.zeros((N_UPPER_BODY_POSE_LANDMARKS, 3))
    left_hand_kps = np.zeros((N_HAND_LANDMARKS, 3))
    right_hand_kps = np.zeros((N_HAND_LANDMARKS, 3))
    
    if results and results.pose_landmarks:
        for i in range(N_UPPER_BODY_POSE_LANDMARKS):
            if i < len(results.pose_landmarks.landmark):
                res = results.pose_landmarks.landmark[i]
                pose_kps[i] = [res.x, res.y, res.z]
    
    if results and results.left_hand_landmarks:
        left_hand_kps = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark])
    
    if results and results.right_hand_landmarks:
        right_hand_kps = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark])
    
    keypoints = np.concatenate([pose_kps, left_hand_kps, right_hand_kps])
    return keypoints.flatten()


def interpolate_keypoints(keypoints_sequence, target_len=60):
    """
    Nội suy chuỗi keypoints về 60 frames.
    
    Args:
        keypoints_sequence: Danh sách các keypoints frames
        target_len: Độ dài mục tiêu (mặc định 60)
    
    Returns:
        interpolated_sequence: Array numpy (target_len, num_features)
    """
    if len(keypoints_sequence) == 0:
        return None
    
    original_times = np.linspace(0, 1, len(keypoints_sequence))
    target_times = np.linspace(0, 1, target_len)
    
    num_features = keypoints_sequence[0].shape[0]
    interpolated_sequence = np.zeros((target_len, num_features))
    
    for feature_idx in range(num_features):
        feature_values = [frame[feature_idx] for frame in keypoints_sequence]
        
        interpolator = interp1d(
            original_times, feature_values,
            kind='cubic',
            bounds_error=False,
            fill_value="extrapolate"
        )
        interpolated_sequence[:, feature_idx] = interpolator(target_times)
    
    return interpolated_sequence


def sequence_frames(video_path, holistic):
    """
    Trích keypoint từ video.
    
    Args:
        video_path: Đường dẫn đến file video
        holistic: MediaPipe Holistic model
    
    Returns:
        sequence_frames: Danh sách các keypoints frames
    """
    sequence_frames = []
    cap = cv2.VideoCapture(str(video_path))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    step = max(1, total_frames // 100)  # Xác định bước nhảy để lấy mẫu frames
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # Nếu không phải frame cần lấy mẫu thì bỏ qua
        if int(cap.get(cv2.CAP_PROP_POS_FRAMES)) % step != 0:
            continue
        
        try:
            # Áp dụng image augmentation trước khi extract keypoints (30% xác suất)
            augmented_frame = apply_image_augmentation(frame, apply_probability=0.3)
            image, results = mediapipe_detection(augmented_frame, holistic)
            keypoints = extract_keypoints(results)
            
            if keypoints is not None:
                sequence_frames.append(keypoints)
        
        except Exception as e:
            continue
    
    cap.release()
    return sequence_frames

# ============================================================================
# CELL 4: KEYPOINT AUGMENTATION FUNCTIONS
# ============================================================================
# Cell này định nghĩa các hàm augmentation cho keypoints sequence
# Các hàm augmentation cơ bản:
# - scale_keypoints_sequence: Scale keypoints
# - rotate_keypoints_sequence: Xoay keypoints
# - translate_keypoints_sequence: Dịch chuyển keypoints
# - time_stretch_keypoints_sequence: Thay đổi tốc độ
# - inter_hand_distance: Thay đổi khoảng cách giữa 2 tay
# - generate_augmented_samples: Tạo nhiều augmented samples từ một sequence gốc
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


def generate_augmented_samples(
    original_sequence,
    augmentation_functions,
    num_samples_to_generate: int,
    max_augs_per_sample: int = 3
):
    """
    Tạo ra nhiều mẫu tăng cường bằng cách kết hợp ngẫu nhiên các hàm tăng cường.
    
    Args:
        original_sequence: Sequence keypoints gốc
        augmentation_functions: Danh sách các hàm augmentation
        num_samples_to_generate: Số lượng mẫu cần tạo
        max_augs_per_sample: Số lượng augmentation tối đa mỗi mẫu
    
    Returns:
        Danh sách các sequence đã được augmentation
    """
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

# ============================================================================
# CELL 5: DATA PROCESSING FUNCTIONS
# ============================================================================
# Cell này định nghĩa các hàm xử lý dữ liệu
# - create_action_folder: Tạo folder cho action/label
# - extract_video_name: Extract tên video từ tên file .npz (để tránh data leakage)
# ============================================================================

def create_action_folder(data_path, action):
    """
    Tạo folder cho action nếu chưa tồn tại.
    
    Args:
        data_path: Đường dẫn thư mục data
        action: Tên action/label
    
    Returns:
        action_path: Đường dẫn đến folder action
    """
    action_path = os.path.join(data_path, action)
    os.makedirs(action_path, exist_ok=True)
    return action_path


def extract_video_name(npz_path):
    """
    Extract tên video gốc từ tên file .npz.
    
    Args:
        npz_path: Đường dẫn đến file .npz
    
    Returns:
        (video_name, label_folder): Tuple chứa tên video và folder label
    """
    filename = os.path.basename(npz_path)
    label_folder = os.path.basename(os.path.dirname(npz_path))
    
    # Loại bỏ extension .npz
    name_without_ext = filename.replace('.npz', '')
    
    # Tách theo pattern: {video_name}_{type}_{idx}
    if '_original_' in name_without_ext:
        video_name = name_without_ext.split('_original_')[0]
    else:
        parts = name_without_ext.rsplit('_', 2)
        if len(parts) >= 3:
            video_name = parts[0]
        else:
            video_name = name_without_ext
    
    return video_name, label_folder

# ============================================================================
# CELL 6: MODEL FUNCTIONS
# ============================================================================
# Cell này định nghĩa các hàm liên quan đến model
# - create_model: Tạo model Bidirectional LSTM
# - _load_npz: Load file .npz
# - parse_fn: Parse function cho tf.data.Dataset
# - make_dataset: Tạo tf.data.Dataset từ danh sách files
# ============================================================================

def create_model(num_classes, sequence_length=60, num_features=201):
    """
    Tạo model Bidirectional LSTM cho classification.
    
    Args:
        num_classes: Số lượng classes
        sequence_length: Độ dài sequence (mặc định 60)
        num_features: Số features mỗi frame (mặc định 201)
    
    Returns:
        model: Keras model
    """
    inputs = tf.keras.Input(shape=(sequence_length, num_features))
    
    # Khối LSTM thứ nhất
    x = layers.Bidirectional(layers.LSTM(
        256,
        return_sequences=True,
        dropout=0.4,
        kernel_regularizer=regularizers.l2(5e-4),
        recurrent_regularizer=regularizers.l2(5e-4)
    ))(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)
    
    # Khối LSTM thứ hai
    x = layers.Bidirectional(layers.LSTM(
        256,
        return_sequences=True,
        dropout=0.4,
        kernel_regularizer=regularizers.l2(5e-4),
        recurrent_regularizer=regularizers.l2(5e-4)
    ))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)
    
    # Khối LSTM thứ ba
    x = layers.Bidirectional(layers.LSTM(
        256,
        dropout=0.4,
        kernel_regularizer=regularizers.l2(5e-4),
        recurrent_regularizer=regularizers.l2(5e-4)
    ))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)
    
    # Các lớp Dense
    x = layers.Dense(512, activation='relu', kernel_regularizer=regularizers.l2(5e-4))(x)
    x = layers.Dropout(0.5)(x)
    x = layers.BatchNormalization()(x)
    
    x = layers.Dense(256, activation='relu', kernel_regularizer=regularizers.l2(5e-4))(x)
    x = layers.Dropout(0.5)(x)
    x = layers.BatchNormalization()(x)
    
    # Lớp đầu ra
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    model = tf.keras.Model(inputs=inputs, outputs=outputs)
    
    return model


def _load_npz(path):
    """Load file .npz và trả về sequence và label"""
    npz_path = path.decode('utf-8')
    data = np.load(npz_path)
    seq = data['sequence'].astype(np.float32)
    lbl = np.int32(data['label'])
    return seq, lbl


def parse_fn(path):
    """Parse function cho tf.data.Dataset"""
    seq, lbl = tf.numpy_function(
        func=_load_npz,
        inp=[path],
        Tout=[tf.float32, tf.int32]
    )
    seq.set_shape([SEQUENCE_LENGTH, 201])
    lbl.set_shape([])
    return seq, lbl


def make_dataset(file_list, shuffle=False, repeat=False):
    """Tạo tf.data.Dataset từ danh sách files"""
    ds = tf.data.Dataset.from_tensor_slices(file_list)
    if shuffle:
        ds = ds.shuffle(len(file_list), reshuffle_each_iteration=True)
    if repeat:
        ds = ds.repeat()
    ds = ds.map(parse_fn, num_parallel_calls=AUTOTUNE)
    ds = ds.batch(BATCH_SIZE, drop_remainder=True)
    ds = ds.prefetch(AUTOTUNE)
    return ds

# ============================================================================
# CELL 7: MAIN EXECUTION - CONFIGURATION VÀ EXTRACT KEYPOINTS
# ============================================================================
# Cell này thực hiện bước 1: Trích xuất keypoints từ video
# - Cấu hình đường dẫn
# - Tạo label mapping
# - Trích keypoints từ video (.webm)
# - Áp dụng augmentation (1000 samples/video)
# - Lưu keypoints dưới dạng .npz
# ============================================================================

def main():
    """Hàm main để chạy toàn bộ pipeline"""
    
    # ==================== CONFIGURATION ====================
    # Có thể thay đổi các đường dẫn này theo môi trường
    SOURCE_DIR = Path("Dataset")  # Thư mục chứa video gốc
    OUTPUT_DIR = Path("Data")  # Thư mục lưu keypoints
    LOG_PATH = Path("Logs")  # Thư mục lưu logs
    MODEL_PATH = Path("Models/checkpoints")  # Thư mục lưu model
    
    # Tạo các thư mục cần thiết
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(LOG_PATH, exist_ok=True)
    os.makedirs(MODEL_PATH, exist_ok=True)
    
    print("=" * 50)
    print("VIETNAMESE SIGN LANGUAGE RECOGNITION")
    print("Extract Keypoints and Train Model")
    print("=" * 50)
    print(f"📁 Source directory: {SOURCE_DIR.absolute()}")
    print(f"📁 Output directory: {OUTPUT_DIR.absolute()}")
    print(f"📁 Log directory: {LOG_PATH.absolute()}")
    print(f"📁 Model directory: {MODEL_PATH.absolute()}")
    print("-" * 50)
    
    # ==================== STEP 1: EXTRACT KEYPOINTS ====================
    print("\n🔍 Bước 1: Trích xuất keypoints từ video...")
    
    # Lấy tất cả folder con (mỗi folder là một action/label)
    all_folders = [f for f in SOURCE_DIR.iterdir() if f.is_dir()]
    source_folders = [f for f in all_folders if not f.name.startswith('.')]
    source_folders = sorted(source_folders, key=lambda x: x.name)
    
    print(f"📋 Tìm thấy {len(source_folders)} folder (actions):")
    for i, folder in enumerate(source_folders, 1):
        webm_count = len(list(folder.glob("*.webm")))
        print(f"  {i:2d}. {folder.name} ({webm_count} file .webm)")
    
    # Tạo label mapping
    unique_labels = sorted([f.name for f in source_folders])
    label_to_idx = {label: idx for idx, label in enumerate(unique_labels)}
    idx_to_label = {idx: label for label, idx in label_to_idx.items()}
    
    # Lưu label mapping
    label_map_path = LOG_PATH / "label_map.json"
    with open(label_map_path, 'w', encoding='utf-8') as f:
        json.dump(label_to_idx, f, ensure_ascii=False, indent=2)
    print(f"\n✅ Đã lưu label mapping: {len(unique_labels)} classes")
    print(f"   File: {label_map_path}")
    
    # Khởi tạo MediaPipe Holistic
    holistic = mp_holistic.Holistic(
        static_image_mode=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
    
    # Danh sách các hàm augmentation
    augmentations = [
        scale_keypoints_sequence,
        rotate_keypoints_sequence,
        translate_keypoints_sequence,
        time_stretch_keypoints_sequence,
        inter_hand_distance
    ]
    
    print(f"\n📊 Sử dụng {len(augmentations)} hàm augmentation")
    
    # Xử lý từng folder
    time_tracker = GetTime()
    total_videos = 0
    total_processed = 0
    total_failed = 0
    
    for folder in tqdm(source_folders, desc="Xử lý folders"):
        folder_name = folder.name
        
        # Tạo folder tương ứng trong output
        output_folder = OUTPUT_DIR / folder_name
        output_folder.mkdir(parents=True, exist_ok=True)
        
        # CHỈ tìm file video gốc (.webm)
        video_files = list(folder.glob("*.webm"))
        
        if not video_files:
            continue
        
        for video_file in video_files:
            total_videos += 1
            video_name = video_file.stem
            
            try:
                # Trích keypoint từ video gốc
                frame_lists = sequence_frames(str(video_file), holistic)
                
                if not frame_lists or len(frame_lists) == 0:
                    print(f"⚠️  Không trích được keypoint từ: {video_file.name}")
                    total_failed += 1
                    continue
                
                idx = 0
                
                # Tạo 1000 augmented samples với tối đa 5 augmentations mỗi sample
                augmenteds = generate_augmented_samples(frame_lists, augmentations, 1000, 5)
                
                # Thêm sequence gốc vào danh sách
                augmenteds.append(frame_lists)
                
                # Nội suy và lưu từng sample
                for aug in augmenteds:
                    seq = interpolate_keypoints(aug, target_len=SEQUENCE_LENGTH)
                    if seq is not None:
                        file_path = output_folder / f'{idx}.npz'
                        label_idx = label_to_idx[folder_name]
                        np.savez(
                            file_path,
                            sequence=seq,
                            label=label_idx
                        )
                        idx += 1
                
                total_processed += 1
            
            except Exception as e:
                print(f"❌ Lỗi khi xử lý {video_file.name}: {e}")
                total_failed += 1
    
    # Giải phóng tài nguyên
    holistic.close()
    
    print("-" * 50)
    print(f"\n📊 Tổng kết bước 1:")
    print(f"   - Số video gốc đã xử lý: {total_processed}")
    print(f"   - Số video lỗi: {total_failed}")
    print(f"   - Tổng số video gốc: {total_videos}")
    print(f"   - Keypoint đã lưu tại: {OUTPUT_DIR}")
    
    # ============================================================================
    # CELL 8: LOAD DATA VÀ CHUẨN BỊ CHO TRAINING
    # ============================================================================
    # Cell này thực hiện bước 2: Load dữ liệu và chia train/val/test
    # - Load tất cả file .npz
    # - Nhóm theo video gốc (tránh data leakage)
    # - Chia train/val/test theo video (80/10/10)
    # - Tạo tf.data.Dataset
    # ============================================================================
    print("\n🔍 Bước 2: Load dữ liệu và chuẩn bị cho training...")
    
    # Tạo danh sách tất cả các file .npz
    file_pattern = os.path.join(OUTPUT_DIR, '**', '*.npz')
    all_files = glob.glob(file_pattern, recursive=True)
    print(f"📊 Tìm thấy {len(all_files)} file .npz")
    
    # Nhóm các file .npz theo video gốc (tránh data leakage)
    video_groups = {}
    for npz_file in all_files:
        video_name, label_folder = extract_video_name(npz_file)
        key = (video_name, label_folder)
        if key not in video_groups:
            video_groups[key] = []
        video_groups[key].append(npz_file)
    
    print(f"📹 Tìm thấy {len(video_groups)} video gốc (mỗi video có nhiều file .npz)")
    print(f"   - Trung bình {len(all_files) / len(video_groups):.1f} file .npz mỗi video")
    
    # Chia các video gốc thành train/val/test (80/10/10)
    video_keys = list(video_groups.keys())
    video_labels = [label for _, label in video_keys]
    
    train_videos, temp_videos = train_test_split(
        video_keys,
        test_size=VAL_SPLIT + TEST_SPLIT,
        shuffle=True,
        random_state=42,
        stratify=video_labels
    )
    
    val_videos, test_videos = train_test_split(
        temp_videos,
        test_size=TEST_SPLIT / (VAL_SPLIT + TEST_SPLIT),
        shuffle=True,
        random_state=42,
        stratify=[label for _, label in temp_videos]
    )
    
    # Gom tất cả file .npz từ các video trong mỗi set
    train_files = []
    for video_key in train_videos:
        train_files.extend(video_groups[video_key])
    
    val_files = []
    for video_key in val_videos:
        val_files.extend(video_groups[video_key])
    
    test_files = []
    for video_key in test_videos:
        test_files.extend(video_groups[video_key])
    
    print(f"\n✅ Đã chia dataset theo VIDEO GỐC (tránh data leakage):")
    print(f"   - Train: {len(train_videos)} videos -> {len(train_files)} samples")
    print(f"   - Val: {len(val_videos)} videos -> {len(val_files)} samples")
    print(f"   - Test: {len(test_videos)} videos -> {len(test_files)} samples")
    
    # Tạo tf.data.Dataset
    train_ds = make_dataset(train_files, shuffle=True, repeat=True)
    val_ds = make_dataset(val_files, shuffle=False, repeat=False)
    test_ds = make_dataset(test_files, shuffle=False, repeat=False)
    
    # Compute steps
    steps_per_epoch = len(train_files) // BATCH_SIZE
    validation_steps = len(val_files) // BATCH_SIZE
    
    print(f"\n📊 Dataset info:")
    print(f"   - Steps per epoch: {steps_per_epoch}")
    print(f"   - Validation steps: {validation_steps}")
    print(f"   - Batch size: {BATCH_SIZE}")
    
    # ============================================================================
    # CELL 9: TẠO VÀ TRAINING MODEL
    # ============================================================================
    # Cell này thực hiện bước 3: Tạo và training model
    # - Tạo model Bidirectional LSTM
    # - Compile model
    # - Training với callbacks (ModelCheckpoint, EarlyStopping)
    # - Vẽ đồ thị training history
    # ============================================================================
    print("\n🔍 Bước 3: Tạo và training model...")
    
    num_classes = len(unique_labels)
    
    # Tạo model
    model = create_model(num_classes, SEQUENCE_LENGTH, 201)
    
    # Compile model
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=5e-4),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print("\n" + "=" * 50)
    print("MODEL ARCHITECTURE:")
    print("=" * 50)
    model.summary()
    
    # Tạo callbacks
    checkpoint_path = MODEL_PATH / "final_model.keras"
    callbacks = [
        ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor='val_loss',
            save_best_only=True,
            save_weights_only=False,
            verbose=1
        ),
        EarlyStopping(
            monitor='val_loss',
            patience=7,
            restore_best_weights=True,
            verbose=1
        )
    ]
    
    print(f"\n✅ Model đã được tạo và compile!")
    print(f"   - Checkpoint sẽ lưu tại: {checkpoint_path}")
    
    # Training
    print("\n🚀 Bắt đầu training...")
    print("-" * 50)
    
    history = model.fit(
        train_ds,
        epochs=EPOCHS,
        steps_per_epoch=steps_per_epoch,
        validation_data=val_ds,
        validation_steps=validation_steps,
        callbacks=callbacks,
        verbose=1
    )
    
    print("\n" + "=" * 50)
    print("✅ Training hoàn thành!")
    print("=" * 50)
    
    # Vẽ đồ thị training history
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Train Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(LOG_PATH / "training_history.png")
    print(f"✅ Đã lưu đồ thị training history tại: {LOG_PATH / 'training_history.png'}")
    
    # ============================================================================
    # CELL 10: ĐÁNH GIÁ MODEL (EVALUATION)
    # ============================================================================
    # Cell này thực hiện bước 4: Đánh giá model trên test set
    # - Tính test accuracy
    # - Classification report
    # - Confusion matrix
    # ============================================================================
    print("\n🔍 Bước 4: Đánh giá model...")
    
    # Thu thập predictions và labels từ test_ds
    y_true_list = []
    y_pred_list = []
    
    for batch_seq, batch_labels in test_ds:
        batch_pred = model.predict(batch_seq, verbose=0)
        y_pred_list.extend(np.argmax(batch_pred, axis=1))
        y_true_list.extend(batch_labels.numpy())
    
    y_test = np.array(y_true_list)
    y_pred = np.array(y_pred_list)
    
    # Tính accuracy
    test_accuracy = np.mean(y_pred == y_test)
    print(f"✅ Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
    
    # Classification report
    print("\n" + "=" * 50)
    print("CLASSIFICATION REPORT:")
    print("=" * 50)
    class_names = [idx_to_label[i] for i in range(len(unique_labels))]
    print(classification_report(y_test, y_pred, target_names=class_names))
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(LOG_PATH / "confusion_matrix.png")
    print(f"✅ Đã lưu confusion matrix tại: {LOG_PATH / 'confusion_matrix.png'}")
    
    # ============================================================================
    # CELL 11: TÓM TẮT KẾT QUẢ
    # ============================================================================
    # Cell này hiển thị tóm tắt kết quả cuối cùng
    # ============================================================================
    print("\n" + "=" * 50)
    print("📋 TÓM TẮT DỰ ÁN:")
    print("=" * 50)
    print(f"✅ Đã hoàn thành pipeline nhận diện ngôn ngữ ký hiệu:")
    print(f"   1. Trích keypoint từ video (67 landmarks)")
    print(f"   2. Data augmentation keypoint (1000 samples/video)")
    print(f"   3. Training model LSTM")
    print(f"   4. Đánh giá model")
    print(f"\n📊 Kết quả:")
    print(f"   - Số classes: {len(unique_labels)}")
    print(f"   - Tổng số samples: {len(all_files)}")
    print(f"   - Train samples: {len(train_files)}")
    print(f"   - Val samples: {len(val_files)}")
    print(f"   - Test samples: {len(test_files)}")
    print(f"   - Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
    print(f"\n💾 Files đã lưu:")
    print(f"   - Model: {checkpoint_path}")
    print(f"   - Label mapping: {label_map_path}")
    print(f"   - Training history: {LOG_PATH / 'training_history.png'}")
    print(f"   - Confusion matrix: {LOG_PATH / 'confusion_matrix.png'}")
    print("\n✅ Hoàn thành!")


# ============================================================================
# CELL 12: CHẠY MAIN FUNCTION
# ============================================================================
# Cell này chạy hàm main() để thực thi toàn bộ pipeline
# ============================================================================

if __name__ == "__main__":
    main()

