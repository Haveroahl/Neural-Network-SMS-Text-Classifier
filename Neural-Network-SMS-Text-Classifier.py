# --- Cell 1: Import thư viện và tải dữ liệu ---
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import numpy as np

# Dữ liệu mẫu: dataset SMS Spam Collection (đã có sẵn trên nguồn)
url = "https://raw.githubusercontent.com/aniketmaurya/sms-spam-classification/master/spam.csv"
df = pd.read_csv(url, encoding='latin-1')[['v1', 'v2']]
df.columns = ['label', 'message']
df.head()

# Chuyển đổi nhãn
encoder = LabelEncoder()
df['label_num'] = encoder.fit_transform(df['label'])  # ham=0, spam=1

# Chia dữ liệu
train_msg, test_msg, train_label, test_label = train_test_split(
    df['message'], df['label_num'], test_size=0.2, random_state=42)

# --- Cell 2: Tiền xử lý và tạo mô hình ---
# Giới hạn số lượng từ và độ dài chuỗi
vocab_size = 10000
max_length = 100
trunc_type = 'post'
padding_type = 'post'
oov_tok = "<OOV>"

tokenizer = Tokenizer(num_words=vocab_size, oov_token=oov_tok)
tokenizer.fit_on_texts(train_msg)

train_sequences = tokenizer.texts_to_sequences(train_msg)
train_padded = pad_sequences(train_sequences, maxlen=max_length, padding=padding_type, truncating=trunc_type)

test_sequences = tokenizer.texts_to_sequences(test_msg)
test_padded = pad_sequences(test_sequences, maxlen=max_length, padding=padding_type, truncating=trunc_type)

# Xây dựng mô hình mạng nơ-ron
model = keras.Sequential([
    keras.layers.Embedding(vocab_size, 16, input_length=max_length),
    keras.layers.GlobalAveragePooling1D(),
    keras.layers.Dense(16, activation='relu'),
    keras.layers.Dense(1, activation='sigmoid')
])

model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])

# Huấn luyện
history = model.fit(train_padded, train_label, epochs=10,
                    validation_data=(test_padded, test_label), verbose=2)

# --- Cell 3: Định nghĩa hàm dự đoán ---
def predict_message(msg):
    seq = tokenizer.texts_to_sequences([msg])
    padded = pad_sequences(seq, maxlen=max_length, padding=padding_type, truncating=trunc_type)
    pred = model.predict(padded)[0][0]
    label = "spam" if pred > 0.5 else "ham"
    return [float(pred), label]

# --- Cell 3: Định nghĩa hàm dự đoán ---
def predict_message(msg):
    seq = tokenizer.texts_to_sequences([msg])
    padded = pad_sequences(seq, maxlen=max_length, padding=padding_type, truncating=trunc_type)
    pred = model.predict(padded)[0][0]
    label = "spam" if pred > 0.5 else "ham"
    return [float(pred), label]

# --- Cell 4: Kiểm tra mô hình ---
test_messages = [
    "Congratulations! You've won a $1,000 Walmart gift card. Go to http://bit.ly/123456 to claim now.",
    "Hey, are we still meeting for dinner tonight?",
    "URGENT! You have been selected for a free cruise to the Bahamas. Reply YES to claim.",
    "I'll call you when I get home from work."
]

for msg in test_messages:
    print(f"Message: {msg}")
    print(f"Prediction: {predict_message(msg)}\n")
