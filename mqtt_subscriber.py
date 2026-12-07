import paho.mqtt.client as mqtt
import json
import psycopg2
from datetime import datetime
import numpy as np
import tensorflow as tf
import os
import sys

# --- Configuration ---
BROKER = "test.mosquitto.org" 
PORT = 1883
TOPIC = "vit-ind-03/sensor/telemetry"

DB_CREDENTIALS = {
    'dbname': 'vit_ind_03_db',
    'user': 'postgres',
    'password': 'password',
    'host': 'localhost',
    'port': 5432
}

# --- Load AI Models ---
print("[PROCESS] Initializing AI Models for Live Inference...")
try:
    # 1. Material Classifier
    material_model = tf.keras.models.load_model("material_classifier_cnn.h5")
    with open('material_classes.json', 'r') as f:
        material_classes = json.load(f)
    print(f"[SUCCESS] Material Model Loaded. Classes: {material_classes}")

    # 2. Defect Classifier (Assuming acoustic_cnn_model.h5 is the main crack detector)
    # If a specific machine model is needed, change the filename here.
    if os.path.exists("acoustic_cnn_model.h5"):
        crack_model = tf.keras.models.load_model("acoustic_cnn_model.h5")
        print("[SUCCESS] Crack Detection Model Loaded.")
    else:
        crack_model = None
        print("[WARNING] acoustic_cnn_model.h5 not found! Crack detection will be skipped.")
except Exception as e:
    print(f"[ERROR] Failed to load AI models: {e}")
    sys.exit(1)

def insert_telemetry_to_db(data):
    """Insert standard continuous telemetry (e.g., dB noise level)"""
    conn = None
    try:
        conn = psycopg2.connect(**DB_CREDENTIALS)
        cursor = conn.cursor()
        
        insert_query = """
            INSERT INTO TBL_SENSOR_READING_LOG 
            (Sensor_ID, Timestamp, Signal_Value, Unit, Sampling_Rate, Data_Quality) 
            VALUES (%s, %s, %s, %s, %s, %s)
        """
        cursor.execute(insert_query, (
            data.get('sensor_id'), data.get('timestamp'), data.get('signal_value'),
            data.get('unit'), data.get('sampling_rate'), data.get('data_quality')
        ))
        conn.commit()
        cursor.close()
    except Exception as e:
        print(f"[ERROR] Telemetry DB insert failed: {e}")
    finally:
        if conn: conn.close()

def insert_inference_to_db(audio_id, material, mat_conf, is_crack, crack_conf):
    """Insert the dual AI predictions into the new inference table."""
    conn = None
    try:
        conn = psycopg2.connect(**DB_CREDENTIALS)
        cursor = conn.cursor()
        
        insert_query = """
            INSERT INTO TBL_AI_INFERENCE_RESULTS 
            (Audio_ID, Predicted_Material, Material_Confidence, Crack_Detected, Crack_Confidence) 
            VALUES (%s, %s, %s, %s, %s)
        """
        cursor.execute(insert_query, (audio_id, material, float(mat_conf), is_crack, float(crack_conf)))
        conn.commit()
        cursor.close()
        print(f"[SAVED] AI Inference logged to database for Audio {audio_id[:8]}...")
    except Exception as e:
        print(f"[ERROR] Inference DB insert failed: {e}")
    finally:
        if conn: conn.close()

def on_connect(client, userdata, flags, rc):
    if rc == 0:
        print(f"[SUCCESS] Connected to MQTT Broker! Subscribing to '{TOPIC}'...")
        client.subscribe(TOPIC)
    else:
        print(f"[ERROR] Failed to connect, return code {rc}")

def on_message(client, userdata, msg):
    try:
        data = json.loads(msg.payload.decode('utf-8'))
        
        # Scenario A: Standard Telemetry
        if 'signal_value' in data:
            print(f"[DATA] Telemetry received: {data['signal_value']} {data['unit']}")
            insert_telemetry_to_db(data)
            
        # Scenario B: High-Fidelity Audio Event (Spectrogram)
        elif 'spectrogram' in data:
            print(f"\n[ALERT] Acoustic Event Received! Running Dual AI Inference...")
            
            # Reshape spectrogram payload for CNN: (1, 128, 400, 1)
            spec_array = np.array(data['spectrogram']).reshape(1, 128, 400, 1)
            
            # 1. Identify the Material
            mat_pred = material_model.predict(spec_array, verbose=0)
            mat_idx = np.argmax(mat_pred[0])
            material = material_classes[mat_idx]
            mat_conf = mat_pred[0][mat_idx]
            
            print(f"   -> [PREDICTION 1] Material: {material} ({mat_conf*100:.1f}%)")
            
            # 2. Identify the Crack
            is_crack = False
            crack_conf = 0.0
            if crack_model:
                crack_pred = crack_model.predict(spec_array, verbose=0)
                crack_conf = crack_pred[0][0]
                is_crack = bool(crack_conf > 0.5)
                status_str = "CRACK DETECTED" if is_crack else "HEALTHY"
                print(f"   -> [PREDICTION 2] Status: {status_str} ({crack_conf*100:.1f}%)")
            
            # Log results to DB
            insert_inference_to_db(data['audio_id'], material, mat_conf, is_crack, crack_conf)
            print("-" * 50)
            
    except Exception as e:
        print(f"[ERROR] Processing message: {e}")

# Initialize MQTT Client
client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION1, "AI_Inference_Engine_001")
client.on_connect = on_connect
client.on_message = on_message

print(f"[INFO] Starting Dual AI Pipeline on {BROKER}:{PORT}...")
client.connect(BROKER, PORT, 60)

try:
    print("[INFO] Listening for telemetry and audio events... (Press Ctrl+C to stop)")
    client.loop_forever()
except KeyboardInterrupt:
    print("\n[INFO] AI Inference Engine stopped.")
    client.disconnect()
