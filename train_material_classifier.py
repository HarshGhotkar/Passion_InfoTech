import os
import json
import psycopg2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
import uuid
from datetime import datetime
import sys

# --- Configuration ---
DB_CREDENTIALS = {
    'dbname': 'vit_ind_03_db',
    'user': 'postgres',
    'password': 'password',
    'host': 'localhost',
    'port': 5432
}

TARGET_TIME_STEPS = 400

def fetch_material_data():
    print("[INFO] Fetching Material Acoustic Data from Database...")
    conn = psycopg2.connect(**DB_CREDENTIALS)
    cursor = conn.cursor()
    
    # Fetch Spectrograms that have a material_type assigned
    cursor.execute("""
        SELECT Feature_Vector 
        FROM TBL_SIGNAL_FEATURE_STORE 
        WHERE Feature_Type = 'Spectrogram' 
        AND Feature_Vector->>'material_type' IS NOT NULL
    """)
    rows = cursor.fetchall()
    
    X = []
    y_materials = []
    
    print(f"[PROCESS] Parsing {len(rows)} material audio samples...")
    for row in rows:
        payload = row[0]
        material = payload['material_type']
        data_matrix = np.array(payload['data']) # Shape: (128, time_steps)
        
        current_time_steps = data_matrix.shape[1]
        
        if current_time_steps < TARGET_TIME_STEPS:
            pad_width = TARGET_TIME_STEPS - current_time_steps
            data_matrix = np.pad(data_matrix, ((0, 0), (0, pad_width)), mode='constant')
        elif current_time_steps > TARGET_TIME_STEPS:
            data_matrix = data_matrix[:, :TARGET_TIME_STEPS]
            
        X.append(data_matrix)
        y_materials.append(material)
        
    cursor.close()
    conn.close()
    
    X = np.array(X)
    
    # Reshape for CNN input: (Samples, Height, Width, Channels)
    if len(X) > 0:
        X = X.reshape(X.shape[0], X.shape[1], X.shape[2], 1)
    
    return X, y_materials

def build_material_classifier(input_shape, num_classes):
    """Builds a Multi-Class CNN for Material Identification from Audio."""
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        layers.MaxPooling2D((2, 2)),
        
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3), # Prevent overfitting
        
        # Multi-class output (e.g., Steel, Aluminum, Cast Iron)
        layers.Dense(num_classes, activation='softmax') 
    ])
    
    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    
    return model

if __name__ == "__main__":
    print("="*50)
    print("[START] Starting Material Classification AI Training")
    print("="*50)
    
    X, y_raw = fetch_material_data()
    
    if len(X) == 0:
        print("[ERROR] No material-labeled acoustic data found in the database.")
        print("Please run mock_material_data.py to generate sample training data.")
        sys.exit(1)
        
    # Encode material labels (e.g., 'steel' -> 0, 'aluminum' -> 1)
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_raw)
    num_classes = len(label_encoder.classes_)
    
    print(f"[SUCCESS] Data Ready! Shape: {X.shape}, Total Samples: {len(y)}")
    print(f"[INFO] Detected Material Classes: {label_encoder.classes_}")
    
    # Save the label mapping for inference later
    with open('material_classes.json', 'w') as f:
        json.dump(list(label_encoder.classes_), f)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    input_shape = (X.shape[1], X.shape[2], 1)
    model = build_material_classifier(input_shape, num_classes)
    
    print("[PROCESS] Training Material Classifier Model...")
    model.fit(X_train, y_train, epochs=15, batch_size=32, validation_split=0.2, verbose=1)
    
    print("[TEST] Running evaluation on unseen test data...")
    predictions_prob = model.predict(X_test)
    predictions = np.argmax(predictions_prob, axis=1)
    
    acc = accuracy_score(y_test, predictions)
    print("\n--- [RESULTS] MATERIAL CLASSIFIER ---")
    print(f"Accuracy: {acc*100:.2f}%")
    print("Classification Report:")
    print(classification_report(y_test, predictions, target_names=label_encoder.classes_))
    print("--------------------------------------\n")
    
    model_filename = "material_classifier_cnn.h5"
    model.save(model_filename)
    print(f"[SAVED] Model fully trained and saved locally to {model_filename}!")
    print(f"[LABEL] Class labels saved to material_classes.json")
