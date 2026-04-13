import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.utils import resample
import joblib

# --- 1. CẤU HÌNH & LOAD DATA ---
DATA_PATH = './data_testing'
actions = np.array(sorted([action for action in os.listdir(DATA_PATH) if os.path.isdir(os.path.join(DATA_PATH, action))]))
sequence_length = 30
features = 126

def load_raw_data():
    sequences, labels = [], []
    for action in actions:
        action_path = os.path.join(DATA_PATH, action)
        seq_folders = [f for f in os.listdir(action_path) if os.path.isdir(os.path.join(action_path, f))]
        for seq in seq_folders:
            window = [np.load(os.path.join(action_path, seq, f"{i}.npy")) for i in range(sequence_length)]
            sequences.append(window)
            labels.append(action)
    return np.array(sequences), np.array(labels)

X_raw, y_raw = load_raw_data()

# --- 2. AUGMENTATION (TĂNG CƯỜNG DỮ LIỆU) ---
# Hàm tạo thêm dữ liệu bằng cách thêm nhiễu Gaussian
def augment_sequence(sequence):
    noise = np.random.normal(0, 0.005, sequence.shape) # Nhiễu cực nhỏ
    return sequence + noise

# --- 3. CÂN BẰNG DỮ LIỆU (BALANCING) ---
# Chúng ta sẽ đưa tất cả các lớp về cùng một số lượng mẫu (ví dụ: 200 mẫu/lớp)
TARGET_SAMPLES = 200 
X_balanced, y_balanced = [], []

for action in actions:
    action_idx = np.where(y_raw == action)[0]
    action_samples = X_raw[action_idx]
    
    # Nếu thiếu thì dùng Augmentation để bù vào cho đủ TARGET_SAMPLES
    if len(action_samples) < TARGET_SAMPLES:
        upsampled_samples = resample(action_samples, replace=True, n_samples=TARGET_SAMPLES)
        # Áp dụng Augment cho các mẫu nhân bản để tránh trùng lặp hoàn toàn
        for i in range(len(upsampled_samples)):
            upsampled_samples[i] = augment_sequence(upsampled_samples[i])
        X_balanced.extend(upsampled_samples)
    else:
        X_balanced.extend(action_samples[:TARGET_SAMPLES])
    
    y_balanced.extend([action] * TARGET_SAMPLES)

X_balanced = np.array(X_balanced)
y_balanced = np.array(y_balanced)

# --- 4. LÀM SẠCH & CHUẨN HÓA (CLEANING & PREPROCESSING) ---
# 4.1 Làm mượt
for i in range(len(X_balanced)):
    for j in range(features):
        if not np.all(X_balanced[i, :, j] == 0):
            X_balanced[i, :, j] = savgol_filter(X_balanced[i, :, j], 5, 2)

# 4.2 Chuẩn hóa tọa độ
scaler = StandardScaler()
X_reshaped = X_balanced.reshape(-1, features)
X_scaled = scaler.fit_transform(X_reshaped).reshape(X_balanced.shape)
joblib.dump(scaler, 'scaler.pkl')

# 4.3 Mã hóa nhãn (Chuyển tên A, B... thành số 0, 1...)
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y_balanced)
joblib.dump(label_encoder, 'label_encoder.pkl')

# --- 5. LƯU KẾT QUẢ CUỐI CÙNG ---
np.save('X_testing_final.npy', X_scaled)
np.save('y_testing_final.npy', y_encoded)

print(f"Hoàn thành! Tổng số mẫu sau cân bằng: {X_scaled.shape[0]}")
print(f"Mỗi ký hiệu hiện có đúng {TARGET_SAMPLES} mẫu.")

# --- 6. TRỰC QUAN HÓA ---
plt.figure(figsize=(10, 4))
unique, counts = np.unique(y_balanced, return_counts=True)
plt.bar(unique, counts, color='green')
plt.title("Biểu đồ sau khi Cân bằng & Augmentation")
plt.xticks(rotation=45)
plt.show()