import os
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
# --- CẤU HÌNH ĐƯỜNG DẪN ---
DATA_PATH = './data_testing' 
# Lấy danh sách các ký hiệu (tên các thư mục con: A, B, Calling, ...)
actions = np.array([action for action in os.listdir(DATA_PATH) if os.path.isdir(os.path.join(DATA_PATH, action))])

no_sequences = 30 # Bạn có thể điều chỉnh hoặc để code tự đếm
sequence_length = 30 # 30 frames mỗi mẫu

label_map = {label:num for num, label in enumerate(actions)}

sequences, labels = [], []

print("--- Đang bắt đầu tải dữ liệu ---")

for action in actions:
    # Đếm số lượng mẫu thực tế trong mỗi thư mục ký hiệu
    action_path = os.path.join(DATA_PATH, action)
    sequence_folders = [f for f in os.listdir(action_path) if os.path.isdir(os.path.join(action_path, f))]
    
    for sequence in sequence_folders:
        window = []
        # Load đủ 30 frames cho mỗi mẫu
        for frame_num in range(sequence_length):
            res = np.load(os.path.join(DATA_PATH, action, str(sequence), "{}.npy".format(frame_num)))
            window.append(res)
        
        sequences.append(window)
        labels.append(label_map[action])
    
    print(f"Đã load xong ký hiệu: {action} ({len(sequence_folders)} mẫu)")

# Chuyển thành mảng NumPy
X = np.array(sequences)
y = np.array(labels)

# --- PHẦN 1.5: EDA (KHÁM PHÁ DỮ LIỆU) ---
print("\n--- KẾT QUẢ EDA ---")
print(f"Hình dáng của X (Samples, Time_steps, Features): {X.shape}")
print(f"Hình dáng của y (Labels): {y.shape}")

# 1. Kiểm tra sự cân bằng dữ liệu
unique, counts = np.unique(y, return_counts=True)
label_counts = dict(zip(actions[unique], counts))

plt.figure(figsize=(12, 5))
plt.bar(label_counts.keys(), label_counts.values(), color='skyblue')
plt.title('Phân bổ số lượng mẫu trên mỗi ký hiệu (Class Distribution)')
plt.xlabel('Tên ký hiệu')
plt.ylabel('Số lượng mẫu')
plt.xticks(rotation=45)
plt.show()

# 2. Kiểm tra giá trị Max/Min (Kiểm tra nhiễu)
print(f"Giá trị tọa độ lớn nhất: {np.max(X)}")
print(f"Giá trị tọa độ nhỏ nhất: {np.min(X)}")

# --- PHẦN 1.6: TRỰC QUAN HÓA NÂNG CAO ---

def visualize_gesture_skeleton(X_data, sample_idx=0, frame_idx=15):
    """Vẽ khung xương tay tại một frame cụ thể"""
    sample = X_data[sample_idx, frame_idx, :]
    
    # Tách tay trái (0-62) và tay phải (63-125)
    lh = sample[:63].reshape(21, 3)
    rh = sample[63:].reshape(21, 3)
    
    fig = plt.figure(figsize=(10, 5))
    ax = fig.add_subplot(111, projection='3d')
    
    # Hàm vẽ các điểm và nối dây (tổng quát)
    def plot_hand(landmarks, color, label):
        if np.all(landmarks == 0): return # Không vẽ nếu tay không xuất hiện
        ax.scatter(landmarks[:, 0], landmarks[:, 1], landmarks[:, 2], c=color, label=label)
        # Các cặp điểm nối xương (MediaPipe Standard)
        connections = [[0,1], [1,2], [2,3], [3,4], [0,5], [5,6], [6,7], [7,8], 
                       [5,9], [9,10], [10,11], [11,12], [9,13], [13,14], [14,15], 
                       [15,16], [13,17], [17,18], [18,19], [19,20], [0,17]]
        for conn in connections:
            ax.plot([landmarks[conn[0], 0], landmarks[conn[1], 0]],
                    [landmarks[conn[0], 1], landmarks[conn[1], 1]],
                    [landmarks[conn[0], 2], landmarks[conn[1], 2]], c=color, alpha=0.5)

    plot_hand(lh, 'red', 'Tay trái')
    plot_hand(rh, 'blue', 'Tay phải')
    
    ax.set_title(f"Khung xương mẫu số {sample_idx} tại Frame {frame_idx}")
    ax.legend()
    plt.show()

def visualize_trajectory(X_data, sample_idx=0):
    """Vẽ quỹ đạo của đầu ngón trỏ (Landmark số 8) qua 30 frames"""
    # Landmark 8 của tay phải là indices: 63 + 8*3 = 87 (x), 88 (y), 89 (z)
    # Nếu dùng tay trái thì là 8*3 = 24, 25, 26
    traj_x = X_data[sample_idx, :, 87]
    traj_y = X_data[sample_idx, :, 88]
    traj_z = X_data[sample_idx, :, 89]
    
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')
    ax.plot(traj_x, traj_y, traj_z, marker='o', color='purple', label='Đầu ngón trỏ')
    
    # Đánh dấu điểm bắt đầu và kết thúc
    ax.scatter(traj_x[0], traj_y[0], traj_z[0], c='green', s=100, label='Bắt đầu')
    ax.scatter(traj_x[-1], traj_y[-1], traj_z[-1], c='red', s=100, label='Kết thúc')
    
    ax.set_title(f"Quỹ đạo chuyển động mẫu số {sample_idx}")
    ax.legend()
    plt.show()

# --- GỌI CÁC HÀM TRỰC QUAN HÓA ---
print("\n--- Đang tạo các biểu đồ trực quan hóa không gian ---")
# Vẽ thử mẫu đầu tiên, frame giữa chừng
visualize_gesture_skeleton(X, sample_idx=0, frame_idx=15)

# Vẽ quỹ đạo chuyển động của mẫu đó
visualize_trajectory(X, sample_idx=0)