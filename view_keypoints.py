"""
Script để xem và so sánh keypoints của ký hiệu từ dataset
Giúp debug khi ký hiệu bị dự đoán sai
"""

import cv2
import numpy as np
import mediapipe as mp
from pathlib import Path
import json
import argparse
from scipy.interpolate import interp1d
import matplotlib.pyplot as plt

# MediaPipe constants
mp_holistic = mp.solutions.holistic
N_UPPER_BODY_POSE_LANDMARKS = 25
N_HAND_LANDMARKS = 21
N_TOTAL_LANDMARKS = N_UPPER_BODY_POSE_LANDMARKS + N_HAND_LANDMARKS + N_HAND_LANDMARKS

# Đường dẫn mặc định
DEFAULT_DATASET_PATH = "VSL_Data/Hao_zone/Dataset"
DEFAULT_LABEL_MAP_PATH = "VSL_Data/Hao_zone/label_map.json"
DEFAULT_DATASET_KP_PATH = "VSL_Data/Hao_zone/Dataset_KP"  # Nếu có keypoints đã lưu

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

def draw_styled_landmarks(image, results):
    """Vẽ landmarks lên frame"""
    if results.pose_landmarks:
        mp.solutions.drawing_utils.draw_landmarks(
            image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS,
            mp.solutions.drawing_utils.DrawingSpec(color=(80, 22, 10), thickness=2, circle_radius=2),
            mp.solutions.drawing_utils.DrawingSpec(color=(80, 44, 121), thickness=2)
        )
    
    if results.left_hand_landmarks:
        mp.solutions.drawing_utils.draw_landmarks(
            image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
            mp.solutions.drawing_utils.DrawingSpec(color=(121, 22, 76), thickness=2, circle_radius=2),
            mp.solutions.drawing_utils.DrawingSpec(color=(121, 44, 250), thickness=2)
        )
    
    if results.right_hand_landmarks:
        mp.solutions.drawing_utils.draw_landmarks(
            image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
            mp.solutions.drawing_utils.DrawingSpec(color=(245, 117, 66), thickness=2, circle_radius=2),
            mp.solutions.drawing_utils.DrawingSpec(color=(245, 66, 230), thickness=2)
        )
    
    return image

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
            
            if keypoints is not None:
                sequence_frames.append(keypoints)
        except Exception as e:
            print(f"   ⚠️  Lỗi khi xử lý frame: {e}")
            continue
    
    cap.release()
    return sequence_frames

def interpolate_keypoints(keypoints_sequence, target_len=60):
    """Nội suy chuỗi keypoints về 60 frames"""
    if len(keypoints_sequence) == 0:
        return None
    
    original_times = np.linspace(0, 1, len(keypoints_sequence))
    target_times = np.linspace(0, 1, target_len)
    
    num_features = keypoints_sequence[0].shape[0] if hasattr(keypoints_sequence[0], 'shape') else len(keypoints_sequence[0])
    interpolated_sequence = np.zeros((target_len, num_features))
    
    for feature_idx in range(num_features):
        feature_values = [frame[feature_idx] if isinstance(frame, np.ndarray) else frame for frame in keypoints_sequence]
        
        interpolator = interp1d(
            original_times, feature_values,
            kind='cubic',
            bounds_error=False,
            fill_value="extrapolate"
        )
        interpolated_sequence[:, feature_idx] = interpolator(target_times)
    
    return interpolated_sequence

def load_keypoints_from_npz(npz_path):
    """Load keypoints từ file .npz đã lưu"""
    try:
        data = np.load(npz_path)
        sequence = data['sequence']
        return sequence
    except Exception as e:
        print(f"   ⚠️  Không thể load từ .npz: {e}")
        return None

def visualize_keypoints_sequence(video_path, keypoints_sequence, holistic, label_name):
    """Hiển thị video với keypoints được vẽ lên"""
    cap = cv2.VideoCapture(str(video_path))
    
    if not cap.isOpened():
        print(f"❌ Không thể mở video: {video_path}")
        return
    
    print(f"\n🎬 Đang hiển thị video với keypoints: {Path(video_path).name}")
    print("   Nhấn SPACE để pause/play, 'q' để thoát")
    
    paused = False
    frame_idx = 0
    
    while cap.isOpened():
        if not paused:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Xử lý frame để vẽ landmarks
            image, results = mediapipe_detection(frame, holistic)
            image = draw_styled_landmarks(image, results)
            
            # Hiển thị thông tin
            cv2.putText(image, f"Label: {label_name}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(image, f"Frame: {frame_idx}", 
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            if frame_idx < len(keypoints_sequence):
                kp = keypoints_sequence[frame_idx]
                valid_count = np.sum(np.any(kp.reshape(-1, 3)[:, :2] != 0, axis=1))
                cv2.putText(image, f"Valid keypoints: {valid_count}/{N_TOTAL_LANDMARKS}", 
                           (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            cv2.imshow(f'Keypoints - {label_name}', image)
            frame_idx += 1
        
        key = cv2.waitKey(30) & 0xFF
        if key == ord('q'):
            break
        elif key == ord(' '):
            paused = not paused
    
    cap.release()
    cv2.destroyAllWindows()

def plot_keypoints_statistics(keypoints_sequence, label_name):
    """Vẽ đồ thị thống kê keypoints"""
    if len(keypoints_sequence) == 0:
        print("⚠️  Không có keypoints để vẽ")
        return
    
    # Reshape keypoints
    all_keypoints = np.array([kp.reshape(-1, 3) if isinstance(kp, np.ndarray) else np.array(kp).reshape(-1, 3) 
                              for kp in keypoints_sequence])
    
    # Tính số keypoints hợp lệ theo thời gian
    valid_counts = []
    for kp in keypoints_sequence:
        kp_2d = kp.reshape(-1, 3) if isinstance(kp, np.ndarray) else np.array(kp).reshape(-1, 3)
        valid = np.sum(np.any(kp_2d[:, :2] != 0, axis=1))
        valid_counts.append(valid)
    
    # Tính trung bình vị trí của các keypoints chính
    pose_center_x = []
    pose_center_y = []
    left_hand_x = []
    left_hand_y = []
    right_hand_x = []
    right_hand_y = []
    
    for kp in keypoints_sequence:
        kp_2d = kp.reshape(-1, 3) if isinstance(kp, np.ndarray) else np.array(kp).reshape(-1, 3)
        
        # Pose center (shoulder)
        pose_kps = kp_2d[:N_UPPER_BODY_POSE_LANDMARKS]
        valid_pose = np.any(pose_kps[:, :2] != 0, axis=1)
        if np.any(valid_pose):
            pose_center_x.append(np.mean(pose_kps[valid_pose, 0]))
            pose_center_y.append(np.mean(pose_kps[valid_pose, 1]))
        else:
            pose_center_x.append(0)
            pose_center_y.append(0)
        
        # Left hand
        left_hand_kps = kp_2d[N_UPPER_BODY_POSE_LANDMARKS:N_UPPER_BODY_POSE_LANDMARKS+N_HAND_LANDMARKS]
        valid_left = np.any(left_hand_kps[:, :2] != 0, axis=1)
        if np.any(valid_left):
            left_hand_x.append(np.mean(left_hand_kps[valid_left, 0]))
            left_hand_y.append(np.mean(left_hand_kps[valid_left, 1]))
        else:
            left_hand_x.append(0)
            left_hand_y.append(0)
        
        # Right hand
        right_hand_kps = kp_2d[N_UPPER_BODY_POSE_LANDMARKS+N_HAND_LANDMARKS:]
        valid_right = np.any(right_hand_kps[:, :2] != 0, axis=1)
        if np.any(valid_right):
            right_hand_x.append(np.mean(right_hand_kps[valid_right, 0]))
            right_hand_y.append(np.mean(right_hand_kps[valid_right, 1]))
        else:
            right_hand_x.append(0)
            right_hand_y.append(0)
    
    # Vẽ đồ thị
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(f'Keypoints Statistics - {label_name}', fontsize=16)
    
    # 1. Số keypoints hợp lệ theo thời gian
    axes[0, 0].plot(valid_counts, 'b-', linewidth=2)
    axes[0, 0].set_title('Số keypoints hợp lệ theo thời gian')
    axes[0, 0].set_xlabel('Frame')
    axes[0, 0].set_ylabel('Số keypoints hợp lệ')
    axes[0, 0].grid(True)
    axes[0, 0].set_ylim([0, N_TOTAL_LANDMARKS + 5])
    
    # 2. Vị trí trung bình của pose
    axes[0, 1].plot(pose_center_x, pose_center_y, 'r-', linewidth=2, label='Pose center')
    axes[0, 1].set_title('Vị trí trung bình của Pose')
    axes[0, 1].set_xlabel('X')
    axes[0, 1].set_ylabel('Y')
    axes[0, 1].grid(True)
    axes[0, 1].legend()
    axes[0, 1].set_xlim([0, 1])
    axes[0, 1].set_ylim([0, 1])
    
    # 3. Vị trí của tay trái và tay phải
    axes[1, 0].plot(left_hand_x, left_hand_y, 'b-', linewidth=2, label='Left hand', alpha=0.7)
    axes[1, 0].plot(right_hand_x, right_hand_y, 'r-', linewidth=2, label='Right hand', alpha=0.7)
    axes[1, 0].set_title('Vị trí của tay trái và tay phải')
    axes[1, 0].set_xlabel('X')
    axes[1, 0].set_ylabel('Y')
    axes[1, 0].grid(True)
    axes[1, 0].legend()
    axes[1, 0].set_xlim([0, 1])
    axes[1, 0].set_ylim([0, 1])
    
    # 4. Phân bố keypoints hợp lệ
    axes[1, 1].hist(valid_counts, bins=20, color='green', alpha=0.7, edgecolor='black')
    axes[1, 1].set_title('Phân bố số keypoints hợp lệ')
    axes[1, 1].set_xlabel('Số keypoints hợp lệ')
    axes[1, 1].set_ylabel('Tần suất')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # In thống kê
    print(f"\n📊 Thống kê keypoints cho '{label_name}':")
    print(f"   - Tổng số frames: {len(keypoints_sequence)}")
    print(f"   - Số keypoints hợp lệ trung bình: {np.mean(valid_counts):.1f}")
    print(f"   - Số keypoints hợp lệ min: {np.min(valid_counts)}")
    print(f"   - Số keypoints hợp lệ max: {np.max(valid_counts)}")
    print(f"   - Tỷ lệ keypoints hợp lệ: {np.mean(valid_counts)/N_TOTAL_LANDMARKS*100:.1f}%")

def find_videos_by_label(dataset_path, label_name):
    """Tìm các video của một label cụ thể"""
    dataset_dir = Path(dataset_path)
    if not dataset_dir.exists():
        return []
    
    # Tìm folder có tên trùng với label
    label_folder = dataset_dir / label_name
    if label_folder.exists() and label_folder.is_dir():
        videos = list(label_folder.glob("*.webm")) + list(label_folder.glob("*.mp4"))
        return videos
    
    return []

def find_keypoints_by_label(dataset_kp_path, label_name):
    """Tìm các file keypoints (.npz) của một label cụ thể"""
    dataset_kp_dir = Path(dataset_kp_path)
    if not dataset_kp_dir.exists():
        return []
    
    # Tìm folder có tên trùng với label
    label_folder = dataset_kp_dir / label_name
    if label_folder.exists() and label_folder.is_dir():
        npz_files = list(label_folder.glob("*.npz"))
        return npz_files
    
    return []

def main():
    parser = argparse.ArgumentParser(description='Xem và so sánh keypoints của ký hiệu từ dataset')
    parser.add_argument('--label', type=str, required=True, help='Tên ký hiệu cần xem (ví dụ: "bạn", "cao_tầng")')
    parser.add_argument('--dataset', type=str, default=DEFAULT_DATASET_PATH, help='Đường dẫn đến dataset')
    parser.add_argument('--dataset-kp', type=str, default=DEFAULT_DATASET_KP_PATH, help='Đường dẫn đến Dataset_KP (nếu có)')
    parser.add_argument('--label-map', type=str, default=DEFAULT_LABEL_MAP_PATH, help='Đường dẫn đến label_map.json')
    parser.add_argument('--video-index', type=int, default=0, help='Chọn video thứ mấy (mặc định: 0 - video đầu tiên)')
    parser.add_argument('--use-npz', action='store_true', help='Sử dụng file .npz đã lưu thay vì trích từ video')
    parser.add_argument('--plot', action='store_true', help='Vẽ đồ thị thống kê keypoints')
    parser.add_argument('--show-video', action='store_true', help='Hiển thị video với keypoints')
    
    args = parser.parse_args()
    
    # Load label map
    label_map_path = Path(args.label_map)
    if not label_map_path.exists():
        print(f"❌ Không tìm thấy label_map tại: {label_map_path}")
        print("💡 Hãy kiểm tra đường dẫn --label-map")
        return 1
    
    with open(label_map_path, 'r', encoding='utf-8') as f:
        label_map = json.load(f)
    
    if args.label not in label_map:
        print(f"❌ Không tìm thấy label '{args.label}' trong label_map")
        print(f"\n📋 Các label có sẵn:")
        for label in sorted(label_map.keys()):
            print(f"   - {label}")
        return 1
    
    print(f"✅ Tìm thấy label: '{args.label}' (index: {label_map[args.label]})")
    
    # Tìm video hoặc keypoints
    if args.use_npz:
        # Tìm file .npz
        npz_files = find_keypoints_by_label(args.dataset_kp, args.label)
        if not npz_files:
            print(f"❌ Không tìm thấy file keypoints (.npz) cho label '{args.label}'")
            print(f"💡 Thử bỏ flag --use-npz để trích keypoints từ video")
            return 1
        
        print(f"✅ Tìm thấy {len(npz_files)} file keypoints")
        
        # Chọn file
        if args.video_index >= len(npz_files):
            print(f"⚠️  Index {args.video_index} vượt quá số file. Chọn file đầu tiên.")
            args.video_index = 0
        
        selected_npz = npz_files[args.video_index]
        print(f"📄 Đang load keypoints từ: {selected_npz.name}")
        
        keypoints_sequence = load_keypoints_from_npz(selected_npz)
        if keypoints_sequence is None:
            return 1
        
        # Nếu là array 2D, chuyển thành list
        if isinstance(keypoints_sequence, np.ndarray) and len(keypoints_sequence.shape) == 2:
            keypoints_sequence = [keypoints_sequence[i] for i in range(len(keypoints_sequence))]
        
        print(f"✅ Đã load {len(keypoints_sequence)} frames keypoints")
        
    else:
        # Tìm video
        videos = find_videos_by_label(args.dataset, args.label)
        if not videos:
            print(f"❌ Không tìm thấy video cho label '{args.label}' tại: {args.dataset}")
            print(f"💡 Hãy kiểm tra:")
            print(f"   1. Đường dẫn dataset có đúng không?")
            print(f"   2. Có folder '{args.label}' trong dataset không?")
            return 1
        
        print(f"✅ Tìm thấy {len(videos)} video cho label '{args.label}'")
        
        # Chọn video
        if args.video_index >= len(videos):
            print(f"⚠️  Index {args.video_index} vượt quá số video. Chọn video đầu tiên.")
            args.video_index = 0
        
        selected_video = videos[args.video_index]
        print(f"📹 Đang trích keypoints từ: {selected_video.name}")
        
        # Khởi tạo MediaPipe
        holistic = mp_holistic.Holistic(
            static_image_mode=False,
            model_complexity=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Trích keypoints
        keypoints_sequence = sequence_frames(selected_video, holistic)
        holistic.close()
        
        if len(keypoints_sequence) == 0:
            print("❌ Không trích được keypoints từ video")
            return 1
        
        print(f"✅ Đã trích {len(keypoints_sequence)} frames keypoints")
        
        # Nếu cần hiển thị video
        if args.show_video:
            holistic = mp_holistic.Holistic(
                static_image_mode=False,
                model_complexity=1,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )
            visualize_keypoints_sequence(selected_video, keypoints_sequence, holistic, args.label)
            holistic.close()
    
    # Vẽ đồ thị nếu được yêu cầu
    if args.plot:
        plot_keypoints_statistics(keypoints_sequence, args.label)
    
    # In thông tin keypoints
    print(f"\n📊 Thông tin keypoints cho '{args.label}':")
    print(f"   - Số frames: {len(keypoints_sequence)}")
    
    # Tính số keypoints hợp lệ
    valid_counts = []
    for kp in keypoints_sequence[:10]:  # Chỉ kiểm tra 10 frames đầu
        kp_2d = kp.reshape(-1, 3) if isinstance(kp, np.ndarray) else np.array(kp).reshape(-1, 3)
        valid = np.sum(np.any(kp_2d[:, :2] != 0, axis=1))
        valid_counts.append(valid)
    
    if valid_counts:
        print(f"   - Số keypoints hợp lệ (10 frames đầu): {np.mean(valid_counts):.1f} ± {np.std(valid_counts):.1f}")
    
    # Nội suy về 60 frames (giống training)
    interpolated = interpolate_keypoints(keypoints_sequence, target_len=60)
    if interpolated is not None:
        print(f"   - Sau nội suy: {interpolated.shape[0]} frames, {interpolated.shape[1]} features")
    
    print(f"\n💡 Sử dụng:")
    print(f"   --plot để vẽ đồ thị thống kê")
    print(f"   --show-video để xem video với keypoints (chỉ khi dùng video, không dùng --use-npz)")
    print(f"   --video-index N để chọn video/file thứ N")
    
    return 0

if __name__ == "__main__":
    try:
        exit_code = main()
        if exit_code != 0:
            import sys
            sys.exit(exit_code)
    except KeyboardInterrupt:
        print("\n⚠️  Đã dừng bởi người dùng")
    except Exception as e:
        print(f"\n❌ Lỗi: {e}")
        import traceback
        traceback.print_exc()
