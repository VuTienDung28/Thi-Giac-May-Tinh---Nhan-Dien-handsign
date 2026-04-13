import os
# Ép hệ thống dùng bộ chuyển đổi Protobuf bằng Python thuần túy
os.environ['PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION'] = 'python'
import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import joblib

# --- 1. CẤU HÌNH & NẠP MODEL ---
model = load_model('baseline_5_classes.h5')
scaler = joblib.load('scaler.pkl')
label_encoder = joblib.load('label_encoder.pkl')

actions = label_encoder.classes_[:5] # Lấy 5 nhãn đầu tiên

# Khởi tạo MediaPipe
mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

# --- 2. BIẾN HỖ TRỢ REAL-TIME ---
sequence = []        # Buffer chứa 30 frames
sentence = []        # Lưu lịch sử các từ đã nhận diện
threshold = 0.8      # Ngưỡng tin cậy (chỉ hiện kết quả nếu > 80%)

def extract_landmarks(results):
    """Trích xuất 126 tọa độ giống hệt lúc quay Data"""
    lh = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark]).flatten() if results.left_hand_landmarks else np.zeros(21*3)
    rh = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark]).flatten() if results.right_hand_landmarks else np.zeros(21*3)
    return np.concatenate([lh, rh])

# --- 3. VÒNG LẶP CAMERA ---
# THIẾT LẬP QUY CHUẨN 640x480
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        # Xử lý ảnh
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False
        results = holistic.process(image)
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        # Vẽ khung xương lên màn hình
        mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
        mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)

        # Logic dự đoán
        keypoints = extract_landmarks(results)
        
        # Chuẩn hóa tọa độ mới bằng scaler đã dùng lúc train
        keypoints_scaled = scaler.transform(keypoints.reshape(1, -1))
        sequence.append(keypoints_scaled[0])
        sequence = sequence[-30:] # Chỉ giữ lại 30 frames gần nhất

        if len(sequence) == 30:
            # Predict
            res = model.predict(np.expand_dims(sequence, axis=0), verbose=0)[0]
            action_idx = np.argmax(res)
            confidence = res[action_idx]

            # Hiển thị kết quả nếu vượt ngưỡng tin cậy
            if confidence > threshold:
                action_name = actions[action_idx]
                
                # Hiển thị text lên màn hình
                cv2.rectangle(image, (0,0), (640, 40), (245, 117, 16), -1)
                cv2.putText(image, f"{action_name} - {confidence:.2f}", (15, 30), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)

        # Hiển thị cửa sổ
        cv2.imshow('Live Test - Hand Gesture Recognition', image)

        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()