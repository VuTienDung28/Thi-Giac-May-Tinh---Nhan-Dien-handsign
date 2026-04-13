import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers import Adam
import joblib

# --- 1. NẠP VÀ LỌC DỮ LIỆU ---
X = np.load('X_final.npy')
y = np.load('y_final.npy')
label_encoder = joblib.load('label_encoder.pkl')

# Lấy 5 lớp đầu tiên để test baseline
mask = y < 5
X_subset, y_subset = X[mask], y[mask]
actions_subset = label_encoder.classes_[:5]

y_one_hot = to_categorical(y_subset, num_classes=5)
X_train, X_test, y_train, y_test = train_test_split(
    X_subset, y_one_hot, test_size=0.2, random_state=42, stratify=y_subset
)

# --- 2. XÂY DỰNG MÔ HÌNH (Đã sửa Tanh & Optimizer) ---
model = Sequential([
    LSTM(64, return_sequences=True, activation='tanh', input_shape=(30, 126)),
    Dropout(0.2),
    LSTM(128, return_sequences=False, activation='tanh'),
    Dropout(0.2),
    Dense(64, activation='relu'),
    Dense(5, activation='softmax')
])

# Thêm Gradient Clipping để tránh lỗi "vực thẳm"
opt = Adam(learning_rate=0.0001, clipvalue=1.0)
model.compile(optimizer=opt, loss='categorical_crossentropy', metrics=['categorical_accuracy'])

# --- 3. HUẤN LUYỆN ---
print(f"\n--- Đang luyện tập với các lớp: {actions_subset} ---")
history = model.fit(X_train, y_train, epochs=100, batch_size=32, 
                    validation_data=(X_test, y_test), verbose=1)

# --- 4. ĐÁNH GIÁ CHI TIẾT (PHẦN THÊM MỚI) ---
print("\n" + "="*50)
print("KẾT QUẢ ĐÁNH GIÁ CHI TIẾT")
print("="*50)

# Dự đoán trên tập Test
y_pred_prob = model.predict(X_test)
y_pred = np.argmax(y_pred_prob, axis=1)
y_true = np.argmax(y_test, axis=1)

# In báo cáo phân loại (Precision, Recall, F1)
report = classification_report(y_true, y_pred, target_names=actions_subset)
print(report)

# In Ma trận nhầm lẫn (Confusion Matrix)
print("\nMa trận nhầm lẫn:")
print(confusion_matrix(y_true, y_pred))

# --- 5. VẼ BIỂU ĐỒ ---
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['categorical_accuracy'], label='Train Acc')
plt.plot(history.history['val_categorical_accuracy'], label='Val Acc')
plt.title('Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title('Loss')
plt.legend()
plt.show()

model.save('baseline_5_classes.h5')