import os
import sys
import glob
import random
import uuid
from datetime import datetime

# Configure UTF-8 encoding for Windows stdout
sys.stdout.reconfigure(encoding='utf-8')

import numpy as np
import scipy.signal
import librosa
import psycopg2
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import tensorflow as tf
from tensorflow.keras import layers, models

# --- Database Configuration ---
DB_CREDENTIALS = {
    'dbname': 'vit_ind_03_db',
    'user': 'postgres',
    'password': 'password',
    'host': 'localhost',
    'port': 5432
}

TARGET_TIME_STEPS = 400

def bandpass_filter(data, sr, lowcut=100.0, highcut=5000.0, order=5):
    """5th-order Butterworth bandpass filter (100 Hz - 5000 Hz) to eliminate industrial shop-floor noise."""
    nyq = 0.5 * sr
    low = lowcut / nyq
    high = highcut / nyq
    b, a = scipy.signal.butter(order, [low, high], btype='band')
    return scipy.signal.lfilter(b, a, data)

def extract_mel_spectrogram(file_path):
    """Loads audio, applies bandpass filter, and computes standardized 128x400 log-Mel spectrogram."""
    y, sr = librosa.load(file_path, sr=None)
    y_filtered = bandpass_filter(y, sr)
    
    spectrogram = librosa.feature.melspectrogram(y=y_filtered, sr=sr, n_mels=128)
    spectrogram_db = librosa.power_to_db(spectrogram, ref=np.max)
    
    current_time_steps = spectrogram_db.shape[1]
    if current_time_steps < TARGET_TIME_STEPS:
        pad_width = TARGET_TIME_STEPS - current_time_steps
        spectrogram_db = np.pad(spectrogram_db, ((0, 0), (0, pad_width)), mode='constant')
    elif current_time_steps > TARGET_TIME_STEPS:
        spectrogram_db = spectrogram_db[:, :TARGET_TIME_STEPS]
        
    return spectrogram_db

def build_pump_cnn(input_shape=(128, 400, 1)):
    """Lightweight 2D CNN optimized for edge inference on industrial machinery."""
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

def log_model_to_db(model_name, dataset_size, acc, prec, rec, f1):
    """Persists model metadata and training KPI metrics into PostgreSQL."""
    try:
        conn = psycopg2.connect(**DB_CREDENTIALS)
        cur = conn.cursor()
        
        model_id = str(uuid.uuid4())
        cur.execute("""
            INSERT INTO TBL_AI_MODEL_MASTER 
            (Model_ID, Model_Name, Algorithm_Type, Framework, Version, Deployment_Type) 
            VALUES (%s, %s, %s, %s, %s, %s);
        """, (model_id, model_name, '2D CNN', 'TensorFlow/Keras', '1.0', 'Edge AI Ready'))
        
        training_id = str(uuid.uuid4())
        cur.execute("""
            INSERT INTO TBL_MODEL_TRAINING_HISTORY 
            (Training_ID, Model_ID, Dataset_Size, Training_Date, Accuracy, Precision, Recall, F1_Score)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s);
        """, (training_id, model_id, dataset_size, datetime.now().date(), acc, prec, rec, f1))
        
        conn.commit()
        cur.close()
        conn.close()
        print("[SUCCESS] Model registration and KPI metrics logged to PostgreSQL.")
    except Exception as e:
        print(f"[WARNING] Database logging failed: {e}")

def main():
    print("=" * 60)
    print("🚀 STARTING TRAINING PIPELINE: Centrifugal Pump (6_dB_pump)")
    print("=" * 60)
    
    # 1. Collect files
    abnormal_files = glob.glob('6_dB_pump/**/abnormal/*.wav', recursive=True)
    all_normal_files = glob.glob('6_dB_pump/**/normal/*.wav', recursive=True)
    
    print(f"[DATA] Found {len(abnormal_files)} abnormal audio recordings.")
    print(f"[DATA] Found {len(all_normal_files)} normal audio recordings.")
    
    if not abnormal_files or not all_normal_files:
        print("[ERROR] 6_dB_pump directory does not contain required files.")
        return
        
    # Balance the dataset: Take all abnormal files and equal or balanced normal files
    random.seed(42)
    sample_normal_count = min(len(all_normal_files), len(abnormal_files) + 50)
    selected_normal_files = random.sample(all_normal_files, sample_normal_count)
    
    print(f"[DATA] Selected balanced set: {len(abnormal_files)} Abnormal + {len(selected_normal_files)} Normal")
    
    dataset_records = [(f, 1) for f in abnormal_files] + [(f, 0) for f in selected_normal_files]
    random.shuffle(dataset_records)
    
    # 2. Extract features
    print(f"[DSP] Extracting 2D Log-Mel Spectrograms ({len(dataset_records)} samples)...")
    X = []
    y = []
    for idx, (f_path, lbl) in enumerate(dataset_records):
        try:
            spec = extract_mel_spectrogram(f_path)
            X.append(spec)
            y.append(lbl)
            if (idx + 1) % 100 == 0:
                print(f"  Processed {idx + 1}/{len(dataset_records)} audio files...")
        except Exception as e:
            print(f"Error processing {f_path}: {e}")
            
    X = np.array(X)
    y = np.array(y)
    X = X.reshape(X.shape[0], X.shape[1], X.shape[2], 1)
    
    print(f"[SUCCESS] Feature extraction complete. Input shape: {X.shape}, Labels: {len(y)}")
    
    # 3. Train-Test Split (75% Train, 25% Blind Test)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    print(f"[SPLIT] Training Set: {len(y_train)} samples | Testing Set: {len(y_test)} samples")
    
    # 4. Build Model
    model = build_pump_cnn(input_shape=(128, 400, 1))
    
    # 5. Train Model
    print("\n[TRAINING] Training 2D CNN on Pump Acoustic Spectrograms...")
    model.fit(
        X_train, y_train,
        epochs=10,
        batch_size=32,
        validation_split=0.2,
        verbose=1
    )
    
    # 6. Blind Evaluation
    print("\n[EVALUATION] Running Blind Test on Unseen Validation Data...")
    preds_prob = model.predict(X_test, verbose=0)
    preds = (preds_prob > 0.5).astype(int).flatten()
    
    acc = float(accuracy_score(y_test, preds))
    prec = float(precision_score(y_test, preds, zero_division=0))
    rec = float(recall_score(y_test, preds, zero_division=0))
    f1 = float(f1_score(y_test, preds, zero_division=0))
    
    print("\n" + "=" * 40)
    print("🎯 CENTRIFUGAL PUMP MODEL RESULTS")
    print("=" * 40)
    print(f"Accuracy:  {acc * 100:.2f}%")
    print(f"Precision: {prec * 100:.2f}%")
    print(f"Recall:    {rec * 100:.2f}%")
    print(f"F1-Score:  {f1 * 100:.2f}%")
    print("=" * 40 + "\n")
    
    # 7. Save Model & Log to DB
    model_output_filename = "acoustic_cnn_model_pump.h5"
    model.save(model_output_filename)
    print(f"[SAVED] Trained model saved locally as: {model_output_filename}")
    
    log_model_to_db("Acoustic Defect CNN - Centrifugal Pump", len(y), acc, prec, rec, f1)
    print("\n🎉 Centrifugal Pump AI Model is fully trained and ready for live edge inference!")

if __name__ == "__main__":
    main()
