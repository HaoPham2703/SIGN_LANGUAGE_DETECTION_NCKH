"""
File test model với video .webm cho Vietnamese Sign Language Recognition
Có thể chạy trên Colab hoặc local
"""

# Cài đặt thư viện cần thiết (chạy lần đầu trên Colab)
try:
    import cv2
    import numpy as np
    import tensorflow as tf
    import mediapipe as mp
    from scipy.interpolate import interp1d
except ImportError as e:
    print("⚠️  Thiếu thư viện, đang cài đặt...")
    import subprocess
    import sys
    
    # Cài đặt các thư viện cần thiết
    packages = ['opencv-python', 'tensorflow', 'mediapipe', 'scipy', 'numpy']
    for package in packages:
        try:
            subprocess.check_call([sys.executable, '-m', 'pip', 'install', package, '-q'])
            print(f"✅ Đã cài đặt {package}")
        except:
            print(f"⚠️  Không thể cài đặt {package}, vui lòng cài thủ công: pip install {package}")
    
    # Import lại sau khi cài đặt
    import cv2
    import numpy as np
    import tensorflow as tf
    import mediapipe as mp
    from scipy.interpolate import interp1d

from pathlib import Path
import json
import sys
import argparse
from collections import Counter
import random

# ============================================================================
# CẤU HÌNH
# ============================================================================
# Đường dẫn mặc định (cho Colab)
# CHỈ SỬ DỤNG MODEL TẠI ĐƯỜNG DẪN NÀY:
DEFAULT_MODEL_PATH = "/content/drive/MyDrive/VSL_Data/Hao_zone/Models/final_model.keras"
DEFAULT_LABEL_MAP_PATH = "/content/drive/MyDrive/VSL_Data/Hao_zone/label_map.json"

# Đường dẫn cho local (thay đổi theo máy của bạn)
LOCAL_MODEL_PATH = "VSL_Data/Hao_zone/Models/final_model.keras"
LOCAL_LABEL_MAP_PATH = "VSL_Data/Hao_zone/label_map.json"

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
    """Trích keypoint từ MediaPipe Holistic results"""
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

def show_video_with_keypoints(video_path, holistic, delay=30):
    """Hiển thị video với keypoints được vẽ lên"""
    cap = cv2.VideoCapture(str(video_path))
    
    if not cap.isOpened():
        print(f"❌ Không thể mở video: {video_path}")
        return
    
    print(f"\n🎬 Đang hiển thị video với keypoints...")
    print(f"   Nhấn 'q' để thoát, 'p' để tạm dừng")
    
    paused = False
    
    while cap.isOpened():
        if not paused:
            ret, frame = cap.read()
            if not ret:
                break
        
        if frame is not None:
            # Xử lý frame với MediaPipe
            image, results = mediapipe_detection(frame, holistic)
            
            # Vẽ landmarks lên frame
            image = draw_styled_landmarks(image, results)
            
            # Hiển thị thông tin
            frame_num = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            
            cv2.putText(image, f"Frame: {frame_num}/{total_frames}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(image, f"FPS: {fps:.1f}", 
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            if paused:
                cv2.putText(image, "PAUSED - Press 'p' to resume", 
                           (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            cv2.imshow('Video with Keypoints', image)
        
        key = cv2.waitKey(delay) & 0xFF
        
        if key == ord('q'):
            break
        elif key == ord('p'):
            paused = not paused
            if paused:
                print("⏸️  Tạm dừng")
            else:
                print("▶️  Tiếp tục")
    
    cap.release()
    cv2.destroyAllWindows()
    print("✅ Đã đóng video")

def sequence_frames(video_path, holistic):
    """Trích keypoint từ video"""
    sequence_frames = []
    cap = cv2.VideoCapture(str(video_path))
    
    if not cap.isOpened():
        print(f"❌ Không thể mở video: {video_path}")
        return sequence_frames
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, total_frames // 100)  # Lấy mẫu frames
    
    print(f"   📊 Video có {total_frames} frames, lấy mẫu mỗi {step} frames")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # Chỉ lấy frame theo step
        if int(cap.get(cv2.CAP_PROP_POS_FRAMES)) % step != 0:
            continue
        
        try:
            image, results = mediapipe_detection(frame, holistic)
            keypoints = extract_keypoints(results)
            
            # Chuẩn hóa keypoints (zero-center theo cổ, normalize theo torso, scale về [0,1])
            if keypoints is not None:
                keypoints = normalize_keypoints(keypoints)
            if keypoints is not None:
                sequence_frames.append(keypoints)
        except Exception as e:
            continue
    
    cap.release()
    return sequence_frames

def interpolate_keypoints(keypoints_sequence, target_len=60):
    """Nội suy chuỗi keypoints về 60 frames"""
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

# ============================================================================
# LOAD MODEL VÀ LABEL MAP
# ============================================================================

def load_model_and_label_map(model_path=None, label_map_path=None, is_colab=None):
    """Load model và label map"""
    # Tự động phát hiện Colab nếu chưa chỉ định
    if is_colab is None:
        is_colab = Path("/content/drive").exists()
    
    print("🔄 Đang load model và label map...")
    
    # Tự động tìm model từ nhiều vị trí
    if model_path:
        # Nếu người dùng chỉ định đường dẫn, sử dụng đường dẫn đó
        model_path_found = model_path
        if not Path(model_path_found).exists():
            raise FileNotFoundError(f"Model not found at: {model_path_found}")
    else:
        # Tự động tìm model từ nhiều vị trí
        current_dir = Path.cwd()
        possible_model_paths = []
        
        if is_colab:
            # Đường dẫn cho Colab
            possible_model_paths = [
                DEFAULT_MODEL_PATH,
                "/content/drive/MyDrive/VSL_Data/Hao_zone/Models/final_model.keras",
                "/content/drive/My Drive/VSL_Data/Hao_zone/Models/final_model.keras",
                "/content/drive/MyDrive/VSL_Data/Hao_zone/Models/checkpoints/final_model.keras",
            ]
        else:
            # Đường dẫn cho local - tìm từ nhiều vị trí
            possible_model_paths = [
                "./final_model.keras",  # Trực tiếp trong thư mục hiện tại
                "final_model.keras",  # Trong thư mục hiện tại (không cần ./)
                LOCAL_MODEL_PATH,  # VSL_Data/Hao_zone/Models/final_model.keras
                current_dir / LOCAL_MODEL_PATH,  # Đường dẫn tuyệt đối từ thư mục hiện tại
                current_dir.parent / LOCAL_MODEL_PATH,  # Từ thư mục cha
                Path("../") / LOCAL_MODEL_PATH,  # Tương đối từ thư mục cha
                Path("./") / LOCAL_MODEL_PATH,  # Tương đối từ thư mục hiện tại
                "VSL_Data/Hao_zone/Models/checkpoints/final_model.keras",  # Thử checkpoints
            ]
        
        # Tìm model
        model_path_found = None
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
            print("   3. Hoặc chỉ định đường dẫn model bằng: --model <đường_dẫn>")
            raise FileNotFoundError("Model not found")
    
    model_path = model_path_found
    
    try:
        model = tf.keras.models.load_model(model_path)
        print(f"✅ Đã load model: {model_path}")
    except Exception as e:
        print(f"❌ Lỗi khi load model: {e}")
        raise
    
    # Tự động tìm label_map từ nhiều vị trí
    if label_map_path:
        # Nếu người dùng chỉ định đường dẫn, sử dụng đường dẫn đó
        label_map_path_found = label_map_path
        if not Path(label_map_path_found).exists():
            raise FileNotFoundError(f"Label map not found at: {label_map_path_found}")
    else:
        # Tự động tìm label_map từ nhiều vị trí
        current_dir = Path.cwd()
        possible_label_paths = []
        
        if is_colab:
            # Đường dẫn cho Colab
            possible_label_paths = [
                DEFAULT_LABEL_MAP_PATH,
                "/content/drive/MyDrive/VSL_Data/Hao_zone/label_map.json",
                "/content/drive/My Drive/VSL_Data/Hao_zone/label_map.json",
            ]
        else:
            # Đường dẫn cho local - tìm từ nhiều vị trí
            possible_label_paths = [
                "./label_map.json",  # Trực tiếp trong thư mục hiện tại
                "label_map.json",  # Trong thư mục hiện tại (không cần ./)
                LOCAL_LABEL_MAP_PATH,  # VSL_Data/Hao_zone/label_map.json
                current_dir / LOCAL_LABEL_MAP_PATH,  # Đường dẫn tuyệt đối
                current_dir.parent / LOCAL_LABEL_MAP_PATH,  # Từ thư mục cha
                Path("../") / LOCAL_LABEL_MAP_PATH,  # Tương đối từ thư mục cha
                Path("./") / LOCAL_LABEL_MAP_PATH,  # Tương đối từ thư mục hiện tại
            ]
        
        # Tìm label map
        label_map_path_found = None
        for path in possible_label_paths:
            try:
                path_obj = Path(path)
                if path_obj.exists():
                    label_map_path_found = str(path_obj.resolve())
                    print(f"✅ Tìm thấy label map tại: {label_map_path_found}")
                    break
            except (OSError, IOError):
                continue
        
        if label_map_path_found is None:
            print("❌ Không tìm thấy label_map tại các đường dẫn sau:")
            for path in possible_label_paths:
                print(f"   - {path}")
            print(f"\n💡 Thư mục hiện tại: {current_dir}")
            print("💡 Hãy kiểm tra đường dẫn LABEL_MAP_PATH trong file")
            raise FileNotFoundError("Label map not found")
    
    label_map_path = label_map_path_found
    
    try:
        with open(label_map_path, 'r', encoding='utf-8') as f:
            label_map = json.load(f)
        inv_label_map = {v: k for k, v in label_map.items()}
        print(f"✅ Đã load label map: {len(label_map)} classes")
        return model, label_map, inv_label_map
    except Exception as e:
        print(f"❌ Lỗi khi load label map: {e}")
        raise

# ============================================================================
# TEST VIDEO
# ============================================================================

def test_video(video_path, model, inv_label_map, show_folders=False):
    """Test model với video"""
    # Kiểm tra video
    if not Path(video_path).exists():
        print(f"\n⚠️  Không tìm thấy video tại: {video_path}")
        
        if show_folders:
            print("\n💡 Để tìm video, hãy:")
            print("   1. Mở Google Drive (hoặc thư mục Dataset)")
            print("   2. Tìm video .webm trong folder Dataset")
            print("   3. Copy đường dẫn và cập nhật VIDEO_PATH")
            print("\n📂 Các folder có sẵn trong Dataset:")
            dataset_dir = Path("/content/drive/MyDrive/VSL_Data/Hao_zone/Dataset")
            if not dataset_dir.exists():
                dataset_dir = Path("VSL_Data/Hao_zone/Dataset")
            
            if dataset_dir.exists():
                folders = [f.name for f in dataset_dir.iterdir() if f.is_dir()]
                for folder in folders[:10]:  # Hiển thị 10 folder đầu
                    print(f"   - {folder}")
                if len(folders) > 10:
                    print(f"   ... và {len(folders) - 10} folder khác")
        
        return None
    
    print(f"\n📹 Đang xử lý video: {video_path}")
    print("-" * 60)
    
    # Khởi tạo MediaPipe Holistic
    holistic = mp_holistic.Holistic(
        static_image_mode=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
    
    try:
        # Trích keypoint từ video
        print("🔄 Đang trích keypoint từ video...")
        sequence = sequence_frames(video_path, holistic)
        
        if len(sequence) == 0:
            print("❌ Không trích được keypoint từ video!")
            print("   Có thể video không có người hoặc MediaPipe không phát hiện được")
            return None
        
        print(f"✅ Đã trích được {len(sequence)} frames")
        
        # Nội suy về 60 frames
        print("🔄 Đang nội suy về 60 frames...")
        interpolated = interpolate_keypoints(sequence, target_len=60)
        
        if interpolated is None:
            print("❌ Không thể nội suy keypoint!")
            return None
        
        # Dự đoán
        print("🔍 Đang dự đoán...")
        prediction = model.predict(np.expand_dims(interpolated, axis=0), verbose=0)
        pred_idx = np.argmax(prediction, axis=1)[0]
        confidence = float(np.max(prediction))
        pred_label = inv_label_map.get(pred_idx, "Unknown")
        
        # Hiển thị kết quả
        print("\n" + "="*60)
        print("🎯 KẾT QUẢ DỰ ĐOÁN:")
        print("="*60)
        print(f"📹 Video: {Path(video_path).name}")
        print(f"✅ Ký hiệu dự đoán: {pred_label}")
        print(f"📊 Độ tin cậy: {confidence*100:.2f}%")
        print("="*60)
        
        # Hiển thị top 3 predictions
        top3_indices = np.argsort(prediction[0])[-3:][::-1]
        print("\n📋 Top 3 dự đoán:")
        for i, idx in enumerate(top3_indices, 1):
            label = inv_label_map.get(idx, "Unknown")
            conf = float(prediction[0][idx])
            print(f"   {i}. {label}: {conf*100:.2f}%")
        
        return {
            'predicted_label': pred_label,
            'confidence': confidence,
            'top3': [(inv_label_map.get(idx, "Unknown"), float(prediction[0][idx])) 
                     for idx in top3_indices]
        }
    
    finally:
        # Giải phóng tài nguyên
        holistic.close()
        print("\n✅ Hoàn thành!")

# ============================================================================
# MAIN
# ============================================================================

def test_multiple_videos(video_paths, model, inv_label_map):
    """Test nhiều video cùng lúc"""
    results = []
    total = len(video_paths)
    
    print(f"\n📹 Đang test {total} video...")
    print("=" * 60)
    
    for i, video_path in enumerate(video_paths, 1):
        print(f"\n[{i}/{total}] Đang xử lý: {Path(video_path).name}")
        print("-" * 60)
        
        result = test_video(video_path, model, inv_label_map, show_folders=False)
        if result:
            results.append({
                'video': str(video_path),
                'predicted': result['predicted_label'],
                'confidence': result['confidence'],
                'top3': result['top3']
            })
    
    # Tóm tắt kết quả
    print("\n" + "=" * 60)
    print("📊 TÓM TẮT KẾT QUẢ:")
    print("=" * 60)
    
    if results:
        # Thống kê theo class
        predictions = [r['predicted'] for r in results]
        pred_counts = Counter(predictions)
        
        print(f"\n✅ Đã test thành công: {len(results)}/{total} video")
        print(f"\n📈 Phân bố dự đoán:")
        for label, count in pred_counts.most_common():
            percentage = (count / len(results)) * 100
            print(f"   - {label}: {count} video ({percentage:.1f}%)")
        
        print(f"\n📋 Chi tiết từng video:")
        for i, result in enumerate(results, 1):
            print(f"\n   {i}. {Path(result['video']).name}")
            print(f"      → Dự đoán: {result['predicted']} ({result['confidence']*100:.2f}%)")
            print(f"      → Top 3: {', '.join([f'{l}({c*100:.1f}%)' for l, c in result['top3']])})")
    else:
        print("❌ Không có video nào được test thành công")
    
    return results

def main():
    parser = argparse.ArgumentParser(description='Test Vietnamese Sign Language Recognition với video')
    parser.add_argument('--video', type=str, nargs='+', help='Đường dẫn đến video .webm (có thể chỉ định nhiều video)')
    parser.add_argument('--video-dir', type=str, help='Test tất cả video trong thư mục này')
    parser.add_argument('--test-all', action='store_true', help='Test tất cả video trong Dataset')
    parser.add_argument('--test-random', type=int, metavar='N', nargs='?', const=7, default=None, 
                        help='Test N video ngẫu nhiên từ Dataset (mặc định: 7 nếu không chỉ định)')
    parser.add_argument('--model', type=str, help='Đường dẫn đến model (tùy chọn)')
    parser.add_argument('--label-map', type=str, help='Đường dẫn đến label_map.json (tùy chọn)')
    parser.add_argument('--colab', action='store_true', help='Chạy trên Colab (sử dụng đường dẫn Google Drive)')
    parser.add_argument('--list-folders', action='store_true', help='Liệt kê các folder có sẵn')
    parser.add_argument('--show-keypoints', action='store_true', help='Hiển thị video với keypoints được vẽ lên (không dự đoán)')
    
    # Sử dụng parse_known_args() để bỏ qua các tham số không nhận dạng (như -f từ Jupyter)
    args, unknown = parser.parse_known_args()
    
    # Cảnh báo nếu có tham số không nhận dạng (trừ khi là -f từ Jupyter)
    if unknown:
        filtered_unknown = [u for u in unknown if not (u == '-f' or u.endswith('.json'))]
        if filtered_unknown:
            print(f"⚠️  Các tham số không nhận dạng đã được bỏ qua: {filtered_unknown}")
    
    # Tự động phát hiện Colab (hoặc dùng flag --colab)
    is_colab = args.colab or Path("/content/drive").exists()
    if is_colab:
        print("🌐 Đang chạy trên Google Colab")
    else:
        print("💻 Đang chạy trên máy local")
    
    # Load model và label map (tự động phát hiện Colab trong hàm)
    try:
        model, label_map, inv_label_map = load_model_and_label_map(
            model_path=args.model,
            label_map_path=args.label_map,
            is_colab=is_colab
        )
    except Exception as e:
        print(f"❌ Lỗi: {e}")
        return 1
    
    # Nếu chỉ muốn list folders
    if args.list_folders:
        dataset_dir = Path("/content/drive/MyDrive/VSL_Data/Hao_zone/Dataset") if is_colab else Path("VSL_Data/Hao_zone/Dataset")
        if dataset_dir.exists():
            folders = [f.name for f in dataset_dir.iterdir() if f.is_dir()]
            print(f"\n📂 Các folder có sẵn trong Dataset ({len(folders)} folders):")
            for folder in folders:
                print(f"   - {folder}")
        else:
            print(f"❌ Không tìm thấy thư mục Dataset tại: {dataset_dir}")
        return 0
    
    # Hàm helper để tìm thư mục Dataset
    def find_dataset_dir():
        possible_dataset_paths = []
        if is_colab:
            possible_dataset_paths.extend([
                "/content/drive/MyDrive/VSL_Data/Hao_zone/Dataset",
                "/content/drive/My Drive/VSL_Data/Hao_zone/Dataset",
            ])
        else:
            possible_dataset_paths.extend([
                "VSL_Data/Hao_zone/Dataset",
            ])
        
        for path in possible_dataset_paths:
            try:
                if Path(path).exists():
                    return Path(path)
            except (OSError, IOError):
                continue
        return None
    
    # Xác định danh sách video cần test
    video_paths = []
    
    if args.test_random is not None:
        # Test N video ngẫu nhiên từ Dataset (mặc định: 7)
        num_random = args.test_random
        print(f"\n🎲 Đang tìm {num_random} video ngẫu nhiên từ Dataset...")
        dataset_dir = find_dataset_dir()
        if dataset_dir and dataset_dir.exists():
            webm_files = list(dataset_dir.glob("**/*.webm"))
            if webm_files:
                if len(webm_files) < num_random:
                    print(f"⚠️  Chỉ có {len(webm_files)} video, sẽ test tất cả")
                    video_paths = [str(f) for f in webm_files]
                else:
                    # Chọn ngẫu nhiên N video
                    selected_videos = random.sample(webm_files, num_random)
                    video_paths = [str(f) for f in selected_videos]
                    print(f"✅ Đã chọn ngẫu nhiên {len(video_paths)} video từ {len(webm_files)} video có sẵn")
                    print(f"\n📋 Danh sách video được chọn:")
                    for i, video_file in enumerate(video_paths, 1):
                        rel_path = Path(video_file).relative_to(dataset_dir)
                        print(f"   {i}. {rel_path}")
            else:
                print(f"❌ Không tìm thấy video .webm trong Dataset")
                return 1
        else:
            print(f"❌ Không tìm thấy thư mục Dataset")
            return 1
    
    elif args.test_all:
        # Test tất cả video trong Dataset
        print(f"\n🔍 Đang tìm tất cả video trong Dataset...")
        dataset_dir = find_dataset_dir()
        if dataset_dir and dataset_dir.exists():
            webm_files = list(dataset_dir.glob("**/*.webm"))
            if webm_files:
                video_paths = [str(f) for f in webm_files]
                print(f"✅ Tìm thấy {len(video_paths)} video .webm")
            else:
                print(f"❌ Không tìm thấy video .webm trong Dataset")
                return 1
        else:
            print(f"❌ Không tìm thấy thư mục Dataset")
            return 1
    
    elif args.video_dir:
        # Test tất cả video trong thư mục chỉ định
        video_dir = Path(args.video_dir)
        if not video_dir.exists():
            print(f"❌ Không tìm thấy thư mục: {video_dir}")
            return 1
        
        webm_files = list(video_dir.glob("**/*.webm"))
        if webm_files:
            video_paths = [str(f) for f in webm_files]
            print(f"✅ Tìm thấy {len(video_paths)} video .webm trong {video_dir}")
        else:
            print(f"❌ Không tìm thấy video .webm trong {video_dir}")
            return 1
    
    elif args.video:
        # Test các video được chỉ định
        video_paths = args.video
        # Kiểm tra các video có tồn tại không
        valid_paths = []
        for vp in video_paths:
            if Path(vp).exists():
                valid_paths.append(vp)
            else:
                print(f"⚠️  Video không tồn tại: {vp}")
        
        if not valid_paths:
            print(f"❌ Không có video hợp lệ nào!")
            return 1
        video_paths = valid_paths
        print(f"✅ Sẽ test {len(video_paths)} video")
    
    else:
        # Tự động test 7 video ngẫu nhiên (mặc định)
        print(f"\n⚠️  Chưa chỉ định video!")
        print(f"🎲 Tự động test 7 video ngẫu nhiên từ Dataset...")
        
        dataset_dir = find_dataset_dir()
        if dataset_dir and dataset_dir.exists():
            webm_files = list(dataset_dir.glob("**/*.webm"))
            
            if webm_files:
                num_random = 7
                if len(webm_files) < num_random:
                    print(f"⚠️  Chỉ có {len(webm_files)} video, sẽ test tất cả")
                    video_paths = [str(f) for f in webm_files]
                else:
                    # Chọn ngẫu nhiên 7 video
                    selected_videos = random.sample(webm_files, num_random)
                    video_paths = [str(f) for f in selected_videos]
                    print(f"✅ Đã chọn ngẫu nhiên {len(video_paths)} video từ {len(webm_files)} video có sẵn")
                    print(f"\n📋 Danh sách video được chọn:")
                    for i, video_file in enumerate(video_paths, 1):
                        rel_path = Path(video_file).relative_to(dataset_dir)
                        print(f"   {i}. {rel_path}")
                
                print(f"\n💡 Để test số lượng khác, sử dụng:")
                print(f"   --test-random N (test N video ngẫu nhiên)")
                print(f"   --test-all (tất cả video trong Dataset)")
                print(f"   --video <video1> <video2> ... (nhiều video cụ thể)")
            else:
                print(f"❌ Không tìm thấy video .webm trong Dataset")
                print(f"\n💡 Hướng dẫn:")
                print(f"   python test_video.py --video <đường_dẫn_video>")
                print(f"   python test_video.py --test-random N")
                print(f"   python test_video.py --test-all")
                return 1
        else:
            print(f"❌ Không tìm thấy thư mục Dataset")
            print(f"\n💡 Hướng dẫn:")
            print(f"   python test_video.py --video <đường_dẫn_video>")
            return 1
    
    # Nếu flag --show-keypoints được bật, chỉ hiển thị video với keypoints (không dự đoán)
    if args.show_keypoints:
        print("\n" + "="*60)
        print("🎬 HIỂN THỊ VIDEO VỚI KEYPOINTS")
        print("="*60)
        
        # Khởi tạo MediaPipe Holistic
        holistic = mp_holistic.Holistic(
            static_image_mode=False,
            model_complexity=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Hiển thị video đầu tiên nếu có nhiều video
        video_to_show = video_paths[0] if video_paths else None
        if video_to_show:
            print(f"\n📹 Video: {video_to_show}")
            show_video_with_keypoints(video_to_show, holistic, delay=30)
        else:
            print("❌ Không có video để hiển thị")
            return 1
        
        holistic.close()
        return 0
    
    # Test video(s) với dự đoán
    if len(video_paths) == 1:
        # Test 1 video (hiển thị đầy đủ)
        result = test_video(video_paths[0], model, inv_label_map, show_folders=True)
        return 0 if result else 1
    else:
        # Test nhiều video
        results = test_multiple_videos(video_paths, model, inv_label_map)
        return 0 if results else 1

if __name__ == "__main__":
    # Trong Colab, không dùng sys.exit() vì sẽ gây exception
    # Chỉ return code để script có thể chạy trong notebook
    try:
        exit_code = main()
        if exit_code != 0:
            # Chỉ exit nếu không phải trong notebook environment
            import os
            if 'COLAB_GPU' not in os.environ and 'IPYTHON' not in os.environ:
                sys.exit(exit_code)
    except KeyboardInterrupt:
        print("\n⚠️  Đã dừng bởi người dùng")
    except Exception as e:
        print(f"\n❌ Lỗi không mong đợi: {e}")
        import traceback
        traceback.print_exc()

