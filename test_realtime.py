"""
File test realtime với camera cho Vietnamese Sign Language Recognition
Sử dụng webcam để capture và dự đoán ký hiệu realtime
"""

import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
from scipy.interpolate import interp1d
import json
import os
from pathlib import Path
import time

# ============================================================================
# CẤU HÌNH
# ============================================================================
# Đường dẫn đến model và label_map
# Script sẽ tự động tìm từ thư mục hiện tại hoặc thư mục cha

# Đường dẫn mặc định (từ thư mục hiện tại)
DEFAULT_MODEL_PATH = "VSL_Data/Hao_zone/Models/final_model.keras"
DEFAULT_LABEL_MAP_PATH = "VSL_Data/Hao_zone/label_map.json"

# Đường dẫn tuyệt đối (thay đổi theo máy của bạn nếu cần)
# MODEL_PATH = "D:/Project/NCKH/giomoibatdau/VSL_Data/Hao_zone/Models/final_model.keras"
# LABEL_MAP_PATH = "D:/Project/NCKH/giomoibatdau/VSL_Data/Hao_zone/label_map.json"

# Nếu chạy từ Google Drive (Colab), sử dụng:
# DEFAULT_MODEL_PATH = "/content/drive/MyDrive/VSL_Data/Hao_zone/Models/final_model.keras"
# DEFAULT_LABEL_MAP_PATH = "/content/drive/MyDrive/VSL_Data/Hao_zone/label_map.json"

# Thời gian thu thập keypoints (giây)
COLLECTION_TIME = 3.0  # Thu thập trong 3 giây
TARGET_SEQUENCE_LENGTH = 60  # Độ dài sequence sau khi nội suy
COUNTDOWN_SECONDS = 3  # Đếm ngược 3 giây trước khi bắt đầu thu thập

# Cấu hình tối ưu FPS và độ chính xác
CAMERA_WIDTH = 640   # Giảm độ phân giải để tăng FPS
CAMERA_HEIGHT = 480
SHOW_LANDMARKS = True  # Tắt vẽ landmarks để tăng FPS (False = nhanh hơn)
MEDIAPIPE_MODEL_COMPLEXITY = 1  # Tăng lên 1 để tăng độ chính xác (0 = nhẹ nhất, 1 = trung bình, 2 = nặng nhất)
MIN_DETECTION_CONFIDENCE = 0.7  # Tăng từ 0.5 lên 0.7 để tăng độ chính xác
MIN_TRACKING_CONFIDENCE = 0.7  # Tăng từ 0.5 lên 0.7 để tăng độ chính xác
MIN_PREDICTION_CONFIDENCE = 0.5  # Ngưỡng confidence tối thiểu để hiển thị kết quả

# MediaPipe constants
mp_holistic = mp.solutions.holistic
N_UPPER_BODY_POSE_LANDMARKS = 25
N_HAND_LANDMARKS = 21
N_TOTAL_LANDMARKS = N_UPPER_BODY_POSE_LANDMARKS + N_HAND_LANDMARKS + N_HAND_LANDMARKS

# ============================================================================
# HÀM XỬ LÝ KEYPOINT
# ============================================================================

def mediapipe_detection(image, model):
    """Mediapipe dùng RGB, cv2 dùng BGR"""
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image.flags.writeable = False
    results = model.process(image)
    image.flags.writeable = True
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    return image, results

def extract_keypoints(results):
    """Trích keypoint từ MediaPipe Holistic results (giống test_video.py)"""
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
    return keypoints.flatten()  # Flatten thành array 1D (67*3 = 201 features)

def normalize_keypoints(keypoints_flat, num_total_landmarks=N_TOTAL_LANDMARKS):
    """
    Chuẩn hóa keypoints để xử lý góc quay và khoảng cách khác nhau:
    1. Zero-center theo cổ (neck) - trung điểm của 2 shoulders
    2. Normalize theo torso - scale dựa trên khoảng cách giữa shoulders
    3. Scale về [0,1] - normalize lại sau khi đã zero-center và scale
    """
    if keypoints_flat is None:
        return None
    
    try:
        keypoints = keypoints_flat.copy().reshape(num_total_landmarks, 3)
    except:
        return keypoints_flat
    
    # MediaPipe Pose landmarks indices
    LEFT_SHOULDER = 11
    RIGHT_SHOULDER = 12
    
    # Lấy keypoints của pose (25 landmarks đầu)
    pose_kps = keypoints[:N_UPPER_BODY_POSE_LANDMARKS]
    
    # 1. Zero-center theo cổ (neck) - trung điểm của 2 shoulders
    left_shoulder = pose_kps[LEFT_SHOULDER, :2]
    right_shoulder = pose_kps[RIGHT_SHOULDER, :2]
    
    # Tính cổ (neck) - trung điểm của 2 shoulders
    neck_center = np.array([0.0, 0.0])
    has_neck = False
    
    if np.any(left_shoulder != 0) and np.any(right_shoulder != 0):
        neck_center = (left_shoulder + right_shoulder) / 2.0
        has_neck = True
    elif np.any(left_shoulder != 0):
        neck_center = left_shoulder.copy()
        has_neck = True
    elif np.any(right_shoulder != 0):
        neck_center = right_shoulder.copy()
        has_neck = True
    
    # Zero-center: trừ tất cả keypoints đi neck_center
    if has_neck:
        valid_mask = np.any(keypoints[:, :2] != 0, axis=1)
        if np.any(valid_mask):
            keypoints[valid_mask, 0] -= neck_center[0]
            keypoints[valid_mask, 1] -= neck_center[1]
    
    # 2. Normalize theo torso - scale dựa trên khoảng cách giữa shoulders
    if np.any(left_shoulder != 0) and np.any(right_shoulder != 0):
        # Tính khoảng cách giữa 2 shoulders (sau khi đã zero-center)
        shoulder_distance = np.linalg.norm(right_shoulder - left_shoulder)
        
        if shoulder_distance > 1e-7:
            # Scale factor: normalize theo shoulder distance (giả sử shoulder distance chuẩn = 0.1)
            reference_shoulder_dist = 0.1  # Khoảng cách chuẩn giữa 2 shoulders
            scale_factor = reference_shoulder_dist / shoulder_distance
            
            # Áp dụng scale cho tất cả keypoints
            valid_mask = np.any(keypoints[:, :2] != 0, axis=1)
            if np.any(valid_mask):
                keypoints[valid_mask, 0] *= scale_factor
                keypoints[valid_mask, 1] *= scale_factor
    
    # 3. Scale về [0,1] - normalize lại sau khi đã zero-center và scale theo torso
    valid_mask = np.any(keypoints[:, :2] != 0, axis=1)
    if np.any(valid_mask):
        x_coords = keypoints[valid_mask, 0]
        y_coords = keypoints[valid_mask, 1]
        
        min_x, max_x = np.min(x_coords), np.max(x_coords)
        min_y, max_y = np.min(y_coords), np.max(y_coords)
        
        # Normalize về [0, 1]
        if (max_x - min_x) > 1e-7:
            keypoints[valid_mask, 0] = (x_coords - min_x) / (max_x - min_x)
        elif x_coords.size > 0:
            keypoints[valid_mask, 0] = 0.5
        
        if (max_y - min_y) > 1e-7:
            keypoints[valid_mask, 1] = (y_coords - min_y) / (max_y - min_y)
        elif y_coords.size > 0:
            keypoints[valid_mask, 1] = 0.5
    
    return keypoints.flatten()

def interpolate_keypoints(keypoints_sequence, target_len=60):
    """Nội suy chuỗi keypoints về 60 frames (giống test_video.py)"""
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

def draw_styled_landmarks(image, results):
    """Vẽ landmarks lên frame để hiển thị"""
    # Vẽ pose landmarks
    if results.pose_landmarks:
        mp.solutions.drawing_utils.draw_landmarks(
            image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS,
            mp.solutions.drawing_utils.DrawingSpec(color=(80, 22, 10), thickness=2, circle_radius=2),
            mp.solutions.drawing_utils.DrawingSpec(color=(80, 44, 121), thickness=2)
        )
    
    # Vẽ left hand landmarks
    if results.left_hand_landmarks:
        mp.solutions.drawing_utils.draw_landmarks(
            image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
            mp.solutions.drawing_utils.DrawingSpec(color=(121, 22, 76), thickness=2, circle_radius=2),
            mp.solutions.drawing_utils.DrawingSpec(color=(121, 44, 250), thickness=2)
        )
    
    # Vẽ right hand landmarks
    if results.right_hand_landmarks:
        mp.solutions.drawing_utils.draw_landmarks(
            image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
            mp.solutions.drawing_utils.DrawingSpec(color=(245, 117, 66), thickness=2, circle_radius=2),
            mp.solutions.drawing_utils.DrawingSpec(color=(245, 66, 230), thickness=2)
        )
    
    return image

# ============================================================================
# LOAD MODEL VÀ LABEL MAP
# ============================================================================

print("🔄 Đang load model và label map...")

# Tự động tìm model từ thư mục hiện tại hoặc thư mục cha
model_path_found = None
current_dir = Path.cwd()

# Thử các đường dẫn có thể có (từ thư mục hiện tại, thư mục cha, và đường dẫn tuyệt đối)
possible_model_paths = [
    "./final_model.keras",  # Trực tiếp trong thư mục hiện tại
    "final_model.keras",  # Trong thư mục hiện tại (không cần ./)
    DEFAULT_MODEL_PATH,  # Từ thư mục hiện tại
    current_dir / DEFAULT_MODEL_PATH,  # Đường dẫn tuyệt đối từ thư mục hiện tại
    current_dir.parent / DEFAULT_MODEL_PATH,  # Từ thư mục cha
    Path("../") / DEFAULT_MODEL_PATH,  # Tương đối từ thư mục cha
    Path("./") / DEFAULT_MODEL_PATH,  # Tương đối từ thư mục hiện tại
    "VSL_Data/Hao_zone/Models/checkpoints/final_model.keras",  # Thử checkpoints
]

for path in possible_model_paths:
    try:
        path_obj = Path(path)
        if path_obj.exists():
            model_path_found = str(path_obj.resolve())
            print(f"✅ Tìm thấy model tại: {model_path_found}")
            break
    except (OSError, IOError):
        continue

if model_path_found is None:
    print("❌ Không tìm thấy model tại các đường dẫn sau:")
    for path in possible_model_paths:
        print(f"   - {path}")
    print(f"\n💡 Thư mục hiện tại: {current_dir}")
    print("💡 Hãy kiểm tra:")
    print("   1. Model có nằm trong folder Models không?")
    print("   2. Chạy script từ thư mục chứa VSL_Data hoặc cập nhật đường dẫn trong file")
    exit(1)

# Tự động tìm label_map
label_map_path_found = None
possible_label_paths = [
    "./label_map.json",  # Trực tiếp trong thư mục hiện tại
    "label_map.json",  # Trong thư mục hiện tại (không cần ./)
    DEFAULT_LABEL_MAP_PATH,  # Từ thư mục hiện tại
    current_dir / DEFAULT_LABEL_MAP_PATH,  # Đường dẫn tuyệt đối
    current_dir.parent / DEFAULT_LABEL_MAP_PATH,  # Từ thư mục cha
    Path("../") / DEFAULT_LABEL_MAP_PATH,  # Tương đối từ thư mục cha
    Path("./") / DEFAULT_LABEL_MAP_PATH,  # Tương đối từ thư mục hiện tại
]

for path in possible_label_paths:
    try:
        path_obj = Path(path)
        if path_obj.exists():
            label_map_path_found = str(path_obj.resolve())
            print(f"✅ Tìm thấy label_map tại: {label_map_path_found}")
            break
    except (OSError, IOError):
        continue

if label_map_path_found is None:
    print("❌ Không tìm thấy label_map tại các đường dẫn sau:")
    for path in possible_label_paths:
        print(f"   - {path}")
    print(f"\n💡 Thư mục hiện tại: {current_dir}")
    print("💡 Hãy kiểm tra đường dẫn LABEL_MAP_PATH trong file")
    exit(1)

# Load model
try:
    model = tf.keras.models.load_model(model_path_found)
    print(f"✅ Đã load model: {model_path_found}")
    
    # Kiểm tra số lượng classes của model
    try:
        # Lấy từ output layer (cách an toàn nhất)
        output_layer = model.layers[-1]
        if hasattr(output_layer, 'units'):
            model_num_classes = int(output_layer.units)
            print(f"📊 Model có {model_num_classes} classes (từ output layer: {output_layer.name})")
        else:
            # Thử cách khác: tạo dummy input và xem output shape
            try:
                dummy_input = np.zeros((1, 60, 201))  # (batch, sequence_length, num_features)
                dummy_output = model.predict(dummy_input, verbose=0)
                model_num_classes = int(dummy_output.shape[-1])
                print(f"📊 Model có {model_num_classes} classes (từ dummy prediction)")
            except Exception as e2:
                print(f"⚠️  Không thể xác định số classes: {e2}")
                model_num_classes = None
    except Exception as e:
        print(f"⚠️  Lỗi khi kiểm tra số classes: {e}")
        model_num_classes = None
except Exception as e:
    print(f"❌ Lỗi khi load model: {e}")
    exit(1)

# Load label map
try:
    with open(label_map_path_found, 'r', encoding='utf-8') as f:
        label_map = json.load(f)
    inv_label_map = {v: k for k, v in label_map.items()}
    label_map_num_classes = len(label_map)
    print(f"✅ Đã load label map: {label_map_num_classes} classes")
    print(f"   Classes: {list(label_map.keys())}")
    
    # Kiểm tra xem số lượng classes có khớp không
    if model_num_classes is not None:
        if model_num_classes != label_map_num_classes:
            print(f"\n⚠️  CẢNH BÁO: Số lượng classes không khớp!")
            print(f"   - Model có: {model_num_classes} classes")
            print(f"   - Label map có: {label_map_num_classes} classes")
            print(f"   - Label map indices: {sorted(inv_label_map.keys())}")
            print(f"\n💡 Có thể gây ra lỗi 'Unknown' khi pred_idx >= {label_map_num_classes}")
            print(f"💡 Hãy đảm bảo label_map.json khớp với model đã train!")
        else:
            print(f"✅ Số lượng classes khớp: {model_num_classes}")
except Exception as e:
    print(f"❌ Lỗi khi load label map: {e}")
    exit(1)

# ============================================================================
# REALTIME PREDICTION
# ============================================================================

def collect_keypoints_realtime(cap, holistic, collection_time=3.0):
    """Thu thập keypoints từ webcam trong khoảng thời gian nhất định"""
    sequence = []
    start_time = time.time()
    frame_count = 0
    target_frames = 90  # Tăng từ 100 xuống 90 để phù hợp với 3 giây, nhưng vẫn đủ frames
    
    print(f"\n🎥 Bắt đầu thu thập keypoints trong {collection_time} giây...")
    print("   Nhấn 'q' để dừng sớm")
    
    # Ước tính số frames sẽ thu thập được (giả sử ~30 FPS)
    estimated_fps = 30
    estimated_total_frames = int(collection_time * estimated_fps)
    step = max(1, estimated_total_frames // target_frames)  # Lấy mẫu tương tự test_video.py
    
    print(f"   📊 Ước tính: {estimated_total_frames} frames, lấy mẫu mỗi {step} frames")
    
    # Lọc keypoints để chỉ lấy những frame có đủ landmarks
    valid_keypoints_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        elapsed_time = time.time() - start_time
        frame_count += 1
        
        # Lấy mẫu frames tương tự test_video.py (chỉ lấy mỗi step frames)
        if frame_count % step != 0:
            # Vẫn hiển thị frame nhưng không xử lý
            image_skip, results_skip = mediapipe_detection(frame, holistic)
            if SHOW_LANDMARKS:
                image_skip = draw_styled_landmarks(image_skip, results_skip)
            
            cv2.putText(image_skip, f"Time: {elapsed_time:.1f}s / {collection_time}s", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(image_skip, f"Valid Frames: {len(sequence)}", 
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(image_skip, f"Valid Rate: {valid_keypoints_count}/{frame_count}", 
                       (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            cv2.imshow('Vietnamese Sign Language Recognition', image_skip)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("   ⚠️  Dừng sớm theo yêu cầu")
                break
            if elapsed_time >= collection_time:
                break
            continue
        
        # Xử lý frame
        image, results = mediapipe_detection(frame, holistic)
        keypoints = extract_keypoints(results)
        
        # Giống create_data_augment.py: KHÔNG normalize keypoints ở đây
        # Keypoints được sử dụng trực tiếp từ extract_keypoints() (không normalize)
        
        # Chỉ append nếu keypoints hợp lệ và có đủ landmarks (tăng độ chính xác)
        if keypoints is not None:
            # Đảm bảo keypoints là numpy array
            if not isinstance(keypoints, np.ndarray):
                keypoints = np.array(keypoints)
            
            # Kiểm tra xem có đủ landmarks không (ít nhất một số keypoints không phải 0)
            # Đếm số keypoints hợp lệ (không phải 0,0,0)
            keypoints_2d = keypoints.reshape(-1, 3)
            valid_points = np.any(keypoints_2d[:, :2] != 0, axis=1)
            valid_count = np.sum(valid_points)
            
            # Chỉ thêm nếu có ít nhất 30% keypoints hợp lệ (tăng độ chính xác)
            min_valid_points = int(N_TOTAL_LANDMARKS * 0.3)
            if valid_count >= min_valid_points:
                sequence.append(keypoints)
                valid_keypoints_count += 1
        
        # Chỉ vẽ landmarks nếu bật (tắt để tăng FPS khi collect)
        if SHOW_LANDMARKS:
            image = draw_styled_landmarks(image, results)
        else:
            image = frame.copy()
        
        # Hiển thị thông tin
        cv2.putText(image, f"Time: {elapsed_time:.1f}s / {collection_time}s", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(image, f"Valid Frames: {len(sequence)}", 
                   (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(image, f"Valid Rate: {valid_keypoints_count}/{frame_count}", 
                   (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        cv2.putText(image, "Press 'q' to stop", 
                   (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        
        cv2.imshow('Vietnamese Sign Language Recognition', image)
        
        # Kiểm tra điều kiện dừng
        if elapsed_time >= collection_time:
            break
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("   ⚠️  Dừng sớm theo yêu cầu")
            break
    
    return sequence

def predict_sign(sequence, model, inv_label_map, min_confidence=0.5):
    """Dự đoán ký hiệu từ sequence keypoints (giống test_video.py)"""
    if len(sequence) == 0:
        return None, 0.0
    
    # Nội suy về 60 frames
    interpolated = interpolate_keypoints(sequence, target_len=TARGET_SEQUENCE_LENGTH)
    
    if interpolated is None:
        return None, 0.0
    
    # Dự đoán
    prediction = model.predict(np.expand_dims(interpolated, axis=0), verbose=0)
    pred_idx = np.argmax(prediction, axis=1)[0]
    confidence = float(np.max(prediction))
    
    # Debug: In thông tin prediction
    print(f"   🔍 Debug: pred_idx={pred_idx}, confidence={confidence:.4f}, label_map_size={len(inv_label_map)}")
    
    # Kiểm tra xem pred_idx có hợp lệ không
    if pred_idx not in inv_label_map:
        print(f"   ⚠️  Cảnh báo: pred_idx={pred_idx} không có trong label_map!")
        print(f"   📋 Label_map có các index: {sorted(inv_label_map.keys())}")
        return None, confidence
    
    # Chỉ trả về kết quả nếu confidence đủ cao (tăng độ chính xác)
    if confidence < min_confidence:
        print(f"   ⚠️  Confidence quá thấp: {confidence:.4f} < {min_confidence}")
        return None, confidence
    
    pred_label = inv_label_map.get(pred_idx, "Unknown")
    
    # Nếu vẫn là "Unknown" (không nên xảy ra nếu đã check ở trên)
    if pred_label == "Unknown":
        print(f"   ⚠️  Lỗi: pred_idx={pred_idx} không tìm thấy trong label_map!")
        return None, confidence
    
    return pred_label, confidence

# ============================================================================
# MAIN LOOP
# ============================================================================

def main():
    print("\n💻 Đang chạy trên máy local")
    print(f"📁 Model: {model_path_found}")
    print(f"📄 Label map: {label_map_path_found}")
    
    # Khởi tạo MediaPipe Holistic với cấu hình tối ưu độ chính xác
    holistic = mp_holistic.Holistic(
        static_image_mode=False,
        model_complexity=MEDIAPIPE_MODEL_COMPLEXITY,  # Tăng lên 1 để tăng độ chính xác
        min_detection_confidence=MIN_DETECTION_CONFIDENCE,  # Tăng từ 0.5 lên 0.7
        min_tracking_confidence=MIN_TRACKING_CONFIDENCE,  # Tăng từ 0.5 lên 0.7
        smooth_landmarks=True,  # Bật smoothing để tăng độ chính xác
        enable_segmentation=False,  # Tắt segmentation để tăng FPS
        smooth_segmentation=False
    )
    
    # Khởi tạo webcam - tự động thử các camera khác nhau nếu camera hiện tại không khả dụng
    print("\n🎥 Đang khởi tạo webcam...")
    
    # Thử các camera index (bắt đầu từ 0, 1, 2, ...)
    cap = None
    camera_index = None
    max_cameras_to_try = 5  # Thử tối đa 5 camera
    
    for idx in range(max_cameras_to_try):
        print(f"   Đang thử camera {idx}...", end=" ")
        test_cap = cv2.VideoCapture(idx)
        
        if test_cap.isOpened():
            # Kiểm tra xem camera có thực sự hoạt động không (thử đọc 1 frame)
            ret, frame = test_cap.read()
            if ret and frame is not None:
                cap = test_cap
                camera_index = idx
                print(f"✅ Thành công!")
                break
            else:
                test_cap.release()
                print(f"❌ Không đọc được frame")
        else:
            print(f"❌ Không mở được")
            test_cap.release()
    
    if cap is None or camera_index is None:
        print(f"\n❌ Không thể mở webcam từ bất kỳ camera nào (đã thử 0-{max_cameras_to_try-1})!")
        print("💡 Hãy kiểm tra:")
        print("   1. Webcam có được kết nối không?")
        print("   2. Webcam có đang được sử dụng bởi ứng dụng khác không?")
        print("   3. Driver webcam đã được cài đặt đúng chưa?")
        return
    
    print(f"✅ Đã chọn camera {camera_index}")
    
    # Thiết lập độ phân giải để tăng FPS
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, 30)  # Giới hạn FPS để ổn định
    
    # Lấy thông tin webcam
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"✅ Đã mở webcam (Camera {camera_index}): {width}x{height} @ {fps:.1f} FPS")
    print(f"⚙️  Cấu hình: Model complexity={MEDIAPIPE_MODEL_COMPLEXITY}, Show landmarks={SHOW_LANDMARKS}")
    print(f"⚙️  Độ chính xác: Detection={MIN_DETECTION_CONFIDENCE}, Tracking={MIN_TRACKING_CONFIDENCE}")
    
    print("\n" + "="*60)
    print("🇻🇳 VIETNAMESE SIGN LANGUAGE RECOGNITION - REALTIME TEST")
    print("="*60)
    print("\n📋 Hướng dẫn:")
    print("   - Nhấn SPACE để bắt đầu (sẽ đếm ngược 3 giây)")
    print("   - Nhấn 'q' để thoát")
    print("   - Nhấn 'r' để reset")
    print(f"   - Mỗi lần thu thập: {COLLECTION_TIME} giây")
    print("="*60)
    
    collecting = False
    
    # Đo FPS
    fps_counter = 0
    fps_start_time = time.time()
    current_fps = 0
    
    try:
        while True:
            frame_start = time.time()
            ret, frame = cap.read()
            if not ret:
                break
            
            # Hiển thị frame với landmarks
            image, results = mediapipe_detection(frame, holistic)
            
            # Chỉ vẽ landmarks nếu bật (tắt để tăng FPS)
            if SHOW_LANDMARKS:
                image = draw_styled_landmarks(image, results)
            
            # Tính FPS
            fps_counter += 1
            if time.time() - fps_start_time >= 1.0:  # Cập nhật FPS mỗi giây
                current_fps = fps_counter
                fps_counter = 0
                fps_start_time = time.time()
            
            # Hiển thị trạng thái và FPS
            if collecting:
                cv2.putText(image, "COLLECTING...", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
            else:
                cv2.putText(image, "Press SPACE to start", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(image, "Press 'q' to quit", 
                           (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
            
            # Hiển thị FPS
            cv2.putText(image, f"FPS: {current_fps}", 
                       (CAMERA_WIDTH - 120, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            cv2.imshow('Vietnamese Sign Language Recognition', image)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                print("\n👋 Thoát chương trình")
                break
            
            elif key == ord(' '):  # SPACE
                if not collecting:
                    collecting = True
                    
                    # Đếm ngược trước khi bắt đầu thu thập
                    print(f"\n⏱️  Đếm ngược {COUNTDOWN_SECONDS} giây...")
                    countdown_start = time.time()
                    
                    while True:
                        ret, frame = cap.read()
                        if not ret:
                            break
                        
                        elapsed_countdown = time.time() - countdown_start
                        remaining = COUNTDOWN_SECONDS - elapsed_countdown
                        
                        if remaining <= 0:
                            break
                        
                        # Hiển thị đếm ngược
                        image_countdown, results_countdown = mediapipe_detection(frame, holistic)
                        if SHOW_LANDMARKS:
                            image_countdown = draw_styled_landmarks(image_countdown, results_countdown)
                        
                        countdown_text = f"Bắt đầu sau: {int(remaining) + 1}"
                        text_size = cv2.getTextSize(countdown_text, cv2.FONT_HERSHEY_SIMPLEX, 2, 5)[0]
                        text_x = (CAMERA_WIDTH - text_size[0]) // 2
                        text_y = CAMERA_HEIGHT // 2
                        
                        cv2.putText(image_countdown, countdown_text, 
                                   (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 5)
                        cv2.putText(image_countdown, "Chuẩn bị tư thế!", 
                                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
                        
                        cv2.imshow('Vietnamese Sign Language Recognition', image_countdown)
                        
                        if cv2.waitKey(1) & 0xFF == ord('q'):
                            collecting = False
                            break
                    
                    if collecting:  # Chỉ thu thập nếu không bị hủy
                        # Thu thập keypoints
                        sequence = collect_keypoints_realtime(cap, holistic, COLLECTION_TIME)
                        collecting = False
                        
                        # Dự đoán
                        if len(sequence) > 0:
                            print(f"\n🔍 Đang dự đoán từ {len(sequence)} frames...")
                            pred_label, confidence = predict_sign(sequence, model, inv_label_map, MIN_PREDICTION_CONFIDENCE)
                            
                            if pred_label:
                                print(f"\n{'='*60}")
                                print(f"✅ KẾT QUẢ DỰ ĐOÁN:")
                                print(f"   Ký hiệu: {pred_label}")
                                print(f"   Độ tin cậy: {confidence*100:.2f}%")
                                print(f"{'='*60}\n")
                                
                                # Hiển thị kết quả trên frame
                                ret, result_frame = cap.read()
                                if ret:
                                    image_result, _ = mediapipe_detection(result_frame, holistic)
                                    if SHOW_LANDMARKS:
                                        image_result = draw_styled_landmarks(image_result, _)
                                    
                                    result_text = f"Ký hiệu: {pred_label}"
                                    confidence_text = f"Tin cậy: {confidence*100:.1f}%"
                                    
                                    cv2.putText(image_result, result_text, 
                                               (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)
                                    cv2.putText(image_result, confidence_text, 
                                               (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                                    cv2.putText(image_result, "Press any key to continue", 
                                               (10, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                                    
                                    cv2.imshow('Vietnamese Sign Language Recognition', image_result)
                                    cv2.waitKey(2000)  # Hiển thị kết quả 2 giây
                            else:
                                print(f"⚠️  Không thể dự đoán (confidence quá thấp: {confidence*100:.2f}% < {MIN_PREDICTION_CONFIDENCE*100:.0f}%)")
                        else:
                            print("⚠️  Không thu thập được keypoints hợp lệ")
            
            elif key == ord('r'):
                print("🔄 Reset...")
                collecting = False
    
    except KeyboardInterrupt:
        print("\n\n⚠️  Dừng chương trình (Ctrl+C)")
    
    finally:
        cap.release()
        cv2.destroyAllWindows()
        holistic.close()
        print("\n✅ Đã đóng webcam và giải phóng tài nguyên")

if __name__ == "__main__":
    main()

