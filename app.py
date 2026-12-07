import os
import random
import time
import threading
from flask import Flask, request, jsonify, render_template, url_for
from flask_socketio import SocketIO
import tensorflow as tf
import librosa
import librosa.display
import numpy as np
import scipy.signal
import glob
import uuid
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pickle
import psycopg2
from psycopg2.extras import RealDictCursor
from prognostic_engine import get_or_create_tracker
from alert_dispatcher import dispatch_failure_alert

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
socketio = SocketIO(app, cors_allowed_origins="*")

# Database Configuration (PostgreSQL Master Data)
DB_CREDENTIALS = {
    'dbname': os.environ.get('DATABASE_NAME', 'vit_ind_03_db'),
    'user': os.environ.get('DATABASE_USER', 'postgres'),
    'password': os.environ.get('DATABASE_PASSWORD', 'password'),
    'host': os.environ.get('DATABASE_HOST', 'localhost'),
    'port': int(os.environ.get('DATABASE_PORT', 5432))
}

def get_db_connection():
    """Returns an active PostgreSQL database connection."""
    try:
        return psycopg2.connect(**DB_CREDENTIALS)
    except Exception as e:
        print(f"Warning: Database connection failed: {e}")
        return None

# --- Physics-Informed Thresholds ---
# Adjusting AI sensitivity based on material properties (ductility/brittleness)
# Lower threshold = more sensitive (used for softer metals that fail quietly)
MATERIAL_THRESHOLDS = {
    'Aluminum': 0.40,  # High sensitivity (ductile, cracks propagate fast once started)
    'Brass': 0.45,
    'Steel': 0.55,     # Standard sensitivity (hard, distinct acoustic crack signatures)
    'Cast_Iron': 0.60, # Low sensitivity (brittle, cracks are loud and obvious)
    'Unknown': 0.50
}

# Load all trained models globally when the server starts
print("Loading AI Models into Memory...")
models_dict = {}
try:
    model_files = glob.glob('acoustic_cnn_model_*.h5')
    # Fallback to the old generic model if no new ones exist yet
    if not model_files and os.path.exists('acoustic_cnn_model.h5'):
        model_files = ['acoustic_cnn_model.h5']
        
    for m_file in model_files:
        try:
            loaded_model = tf.keras.models.load_model(m_file)
            # Extract machine type from filename (e.g. acoustic_cnn_model_valve.h5 -> valve)
            if m_file == 'acoustic_cnn_model.h5':
                m_type = 'default'
            else:
                m_type = m_file.replace('acoustic_cnn_model_', '').replace('.h5', '').lower()
            models_dict[m_type] = loaded_model
            print(f"Model loaded for type '{m_type}': {m_file}")
        except Exception as e:
            print(f"Error loading {m_file}: {e}")
            
    if not models_dict:
        print("Warning: No models were successfully loaded!")
except Exception as e:
    print(f"Error searching for models: {e}")

# Load Diagnostic KMeans Model
kmeans_model = None
try:
    if os.path.exists('kmeans_diagnostic.pkl'):
        with open('kmeans_diagnostic.pkl', 'rb') as f:
            kmeans_model = pickle.load(f)
        print("Diagnostic KMeans model loaded.")
    else:
        print("Diagnostic KMeans model not found.")
except Exception as e:
    print(f"Error loading KMeans model: {e}")

# Load Material Classifier
material_model = None
material_classes = []
try:
    if os.path.exists('material_classifier_cnn.h5'):
        material_model = tf.keras.models.load_model('material_classifier_cnn.h5')
        import json
        with open('material_classes.json', 'r') as f:
            material_classes = json.load(f)
        print(f"Material Classifier loaded. Classes: {material_classes}")
    else:
        print("Material Classifier not found.")
except Exception as e:
    print(f"Error loading Material Classifier: {e}")

import threading

background_thread = None
thread_lock = threading.Lock()

total_tested = 0
healthy_count = 0
faulty_count = 0
diagnostic_counts = {
    "Normal Pattern Detection": 0,
    "Micro Crack Signature": 0,
    "Material Fatigue": 0,
    "Pressure/Seal Leak": 0,
    "Material Defect": 0
}

# --- Background Factory Simulator ---
def factory_simulation_thread():
    """Simulates real-time acoustic IoT sensor data and AI predictions streaming in."""
    global total_tested, healthy_count, faulty_count, diagnostic_counts
    print("DEBUG: factory_simulation_thread started!", flush=True)
    
    # Get all available wav files in the dataset (6_dB_valve)
    dataset_files = glob.glob('6_dB_valve/**/*.wav', recursive=True)
    print(f"DEBUG: found {len(dataset_files)} dataset files", flush=True)
    if not dataset_files:
        print("Warning: No .wav files found in 6_dB_valve directory for simulation.")
        
    while True:
        if dataset_files and ('valve' in models_dict or 'default' in models_dict):
            random_file = random.choice(dataset_files)
            print(f"DEBUG: Processing {random_file}", flush=True)
            try:
                X, img_url, mean_mfcc = process_audio(random_file)
                
                # Material Prediction
                detected_material = "Unknown"
                if material_model and material_classes:
                    mat_pred = material_model.predict(X, verbose=0)
                    mat_idx = np.argmax(mat_pred[0])
                    detected_material = material_classes[mat_idx]
                
                # Defect Prediction
                model_key = 'valve' if 'valve' in models_dict else 'default'
                selected_model = models_dict[model_key]
                prediction_prob = selected_model.predict(X, verbose=0)[0][0]
                
                # Apply Physics-Informed Threshold
                threshold = MATERIAL_THRESHOLDS.get(detected_material, 0.50)
                is_defective = prediction_prob > threshold
                
                total_tested += 1
                diagnostic_label = "Normal Pattern Detection"
                
                tag_id = uuid.uuid4().hex[:4].upper()
                
                if is_defective:
                    faulty_count += 1
                    part_tag = f"VLV-ERR-{tag_id}"
                    
                    if kmeans_model:
                        cluster_id = kmeans_model.predict([mean_mfcc])[0]
                        if cluster_id == 0:
                            diagnostic_label = "Micro Crack Signature"
                        elif cluster_id == 1:
                            diagnostic_label = "Material Fatigue"
                        else:
                            diagnostic_label = "Pressure/Seal Leak"
                    else:
                        diagnostic_label = "Material Defect"
                else:
                    healthy_count += 1
                    part_tag = f"VLV-OK-{tag_id}"
                    diagnostic_label = "Normal Pattern Detection"

                # --- PRD Feature F04: True Prognostic Degradation Engine ---
                tracker = get_or_create_tracker("Live Valve Stream")
                prog = tracker.add_inspection(
                    probability_defective=prediction_prob,
                    detected_material=detected_material,
                    fault_label=diagnostic_label,
                    mean_mfcc=mean_mfcc
                )
                
                rul = prog['rul_display']
                rul_hours = prog['rul_hours']
                status_text = prog['severity_status']
                rec_text = diagnostic_label if is_defective else "Healthy"
                health_val = int(prog['current_health'])
                degradation_index = prog['degradation_index']
                pf_curve = prog['pf_curve']

                # Increment specific diagnostic counter
                if diagnostic_label in diagnostic_counts:
                    diagnostic_counts[diagnostic_label] += 1
                else:
                    diagnostic_counts[diagnostic_label] = 1
                    
                karma = int((healthy_count / max(1, total_tested)) * 100)
                
                payload = {
                    "karma_score": karma,
                    "total_tested": total_tested,
                    "healthy_count": healthy_count,
                    "faulty_count": faulty_count,
                    "diagnostic_counts": diagnostic_counts,
                    "latest_spectrogram": img_url,
                    "diagnostic_log": {
                        "part_tag": part_tag,
                        "rul": rul,
                        "rul_hours": rul_hours,
                        "degradation_index": degradation_index,
                        "signal_source": "Live Valve Audio",
                        "material": detected_material,
                        "analysis_type": "KMeans Feature Clustering" if is_defective else "CNN Classification",
                        "result": diagnostic_label,
                        "status": status_text,
                        "pf_curve": pf_curve
                    },
                    "machines": [
                        {
                            "name": "Live Valve Stream",
                            "health": health_val,
                            "fail_prob": int(prediction_prob * 100),
                            "rec": rec_text,
                            "status": status_text,
                            "degradation_index": degradation_index,
                            "rul": rul
                        }
                    ],
                    "pf_curve": pf_curve
                }

                # --- PRD Feature F07: Failure Alert Dispatcher ---
                alert_info = dispatch_failure_alert(
                    asset_name="Live Valve Stream",
                    fault_type=diagnostic_label,
                    health=prog['current_health'],
                    rul=rul,
                    rul_hours=prog['rul_hours'],
                    degradation_index=prog['degradation_index'],
                    material=detected_material
                )
                if alert_info:
                    payload['critical_alert'] = alert_info

                socketio.emit('factory_update', payload)
            except Exception as e:
                print(f"Simulation error processing {random_file}: {e}")
        else:
            print("DEBUG: Going to else block! Emitting 100 karma and 0 machines.", flush=True)
            payload = {
                "karma_score": 100,
                "total_tested": total_tested,
                "healthy_count": healthy_count,
                "faulty_count": faulty_count,
                "machines": []
            }
            socketio.emit('factory_update', payload)
            
        socketio.sleep(5) # Wait 5 seconds before testing the next file

@socketio.on('connect')
def handle_connect():
    print("DEBUG: handle_connect triggered!")
    global background_thread
    with thread_lock:
        if background_thread is None:
            background_thread = socketio.start_background_task(factory_simulation_thread)
    print("Live Dashboard Connected!")


# --- Audio Processing Logic ---
TARGET_TIME_STEPS = 400
TARGET_SAMPLE_RATE = 16000

def bandpass_filter(data, sr, lowcut=100.0, highcut=5000.0, order=5):
    nyq = 0.5 * sr
    effective_high = min(highcut, nyq * 0.95)
    effective_low = min(lowcut, effective_high * 0.5)
    if effective_low <= 0 or effective_high >= nyq or effective_low >= effective_high:
        return data
    low = effective_low / nyq
    high = effective_high / nyq
    b, a = scipy.signal.butter(order, [low, high], btype='band')
    return scipy.signal.lfilter(b, a, data)

def process_audio(file_path):
    """Loads audio, normalizes sample rate to 16kHz, extracts spectrogram, and formats for CNN."""
    y, sr = librosa.load(file_path, sr=TARGET_SAMPLE_RATE)
    y_filtered = bandpass_filter(y, sr)
    
    spectrogram = librosa.feature.melspectrogram(y=y_filtered, sr=sr)
    spectrogram_db = librosa.power_to_db(spectrogram, ref=np.max)
    
    # Save spectrogram image
    img_name = f"spec_{uuid.uuid4().hex}.png"
    img_path = os.path.join('static', 'spectrograms', img_name)
    plt.figure(figsize=(10, 4))
    librosa.display.specshow(spectrogram_db, sr=sr, x_axis='time', y_axis='mel')
    plt.colorbar(format='%+2.0f dB')
    plt.title('Mel-frequency spectrogram')
    plt.tight_layout()
    plt.savefig(img_path)
    plt.close()
    
    current_time_steps = spectrogram_db.shape[1]
    if current_time_steps < TARGET_TIME_STEPS:
        pad_width = TARGET_TIME_STEPS - current_time_steps
        spectrogram_db = np.pad(spectrogram_db, ((0, 0), (0, pad_width)), mode='constant')
    elif current_time_steps > TARGET_TIME_STEPS:
        spectrogram_db = spectrogram_db[:, :TARGET_TIME_STEPS]
        
    X = spectrogram_db.reshape(1, spectrogram_db.shape[0], spectrogram_db.shape[1], 1)
    
    # Extract mean MFCC for diagnostic clustering
    mfccs = librosa.feature.mfcc(y=y_filtered, sr=sr, n_mfcc=13)
    mean_mfcc = np.mean(mfccs, axis=1)
    
    return X, f"/static/spectrograms/{img_name}", mean_mfcc

# --- API Routes ---
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if not models_dict:
        return jsonify({'error': 'No AI Models are loaded. Check server logs.'}), 500
        
    machine_type = request.form.get('machine_type', '').lower()
    
    if not machine_type:
        # If no specific type provided, try to use 'default' or just pick the first one
        if 'default' in models_dict:
            machine_type = 'default'
        else:
            return jsonify({'error': 'machine_type parameter is required (e.g. valve, pump).'}), 400
            
    if machine_type not in models_dict:
        available = list(models_dict.keys())
        return jsonify({'error': f"Model for '{machine_type}' not found. Available models: {available}"}), 404
        
    selected_model = models_dict[machine_type]
        
    if 'audio' not in request.files:
        return jsonify({'error': 'No audio file uploaded.'}), 400
        
    file = request.files['audio']
    if file.filename == '':
        return jsonify({'error': 'No audio file selected.'}), 400
        
    if file:
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(filepath)
        
        try:
            X, img_url, mean_mfcc = process_audio(filepath)
            
            # Predict Material
            detected_material = "Unknown"
            if material_model and material_classes:
                mat_pred = material_model.predict(X, verbose=0)
                mat_idx = np.argmax(mat_pred[0])
                detected_material = material_classes[mat_idx]
                
            # Predict Defect
            prediction_prob = selected_model.predict(X, verbose=0)[0][0]
            
            # Apply Physics-Informed Threshold
            threshold = MATERIAL_THRESHOLDS.get(detected_material, 0.50)
            is_defective = prediction_prob > threshold
            
            diagnostic_label = "Normal Pattern Detection"
            if is_defective:
                if kmeans_model:
                    cluster_id = kmeans_model.predict([mean_mfcc])[0]
                    if cluster_id == 0:
                        diagnostic_label = "Micro Crack Signature"
                    elif cluster_id == 1:
                        diagnostic_label = "Material Fatigue"
                    else:
                        diagnostic_label = "Pressure/Seal Leak"
                else:
                    diagnostic_label = "Material Defect"

            # --- PRD Feature F04: True Prognostic Degradation Engine ---
            tracker = get_or_create_tracker(f"upload_{machine_type}")
            prog = tracker.add_inspection(
                probability_defective=prediction_prob,
                detected_material=detected_material,
                fault_label=diagnostic_label,
                mean_mfcc=mean_mfcc
            )

            status = f"Defective ({diagnostic_label})" if is_defective else 'Healthy'
            
            # Persist AI Inference Result to PostgreSQL with Prognostic Tracking
            conn = get_db_connection()
            if conn:
                try:
                    with conn.cursor() as cur:
                        cur.execute("""
                            INSERT INTO TBL_AI_INFERENCE_RESULTS 
                            (Audio_ID, Predicted_Material, Material_Confidence, Crack_Detected, Crack_Confidence, Degradation_Index, Estimated_RUL_Hours, Fault_Category) 
                            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                        """, (str(uuid.uuid4()), detected_material, 0.95, bool(is_defective), float(prediction_prob),
                              float(prog['degradation_index']), float(prog['rul_hours']), diagnostic_label))
                        conn.commit()
                except Exception as dbe:
                    print(f"Inference DB log failed: {dbe}")
                finally:
                    conn.close()

            # --- PRD Feature F07: Failure Alert Dispatcher ---
            alert_info = dispatch_failure_alert(
                asset_name=f"{machine_type.capitalize()} Inspection Unit",
                fault_type=diagnostic_label,
                health=prog['current_health'],
                rul=prog['rul_display'],
                rul_hours=prog['rul_hours'],
                degradation_index=prog['degradation_index'],
                material=detected_material
            )

            return jsonify({
                'status': 'success',
                'prediction': status,
                'detected_material': detected_material,
                'applied_threshold': float(threshold),
                'probability_defective': float(prediction_prob),
                'probability_healthy': float(1.0 - prediction_prob),
                'spectrogram_url': img_url,
                'critical_alert': alert_info,
                'prognostics': {
                    'health': prog['current_health'],
                    'degradation_index': prog['degradation_index'],
                    'rul': prog['rul_display'],
                    'rul_hours': prog['rul_hours'],
                    'severity_status': prog['severity_status'],
                    'wear_velocity': prog['wear_velocity'],
                    'pf_curve': prog['pf_curve']
                }
            })
            
        except Exception as e:
            return jsonify({'error': str(e)}), 500
        finally:
            if os.path.exists(filepath):
                os.remove(filepath)

# --- Feature F05: Digital Maintenance History APIs ---
@app.route('/api/maintenance-logs', methods=['GET'])
def get_maintenance_logs():
    conn = get_db_connection()
    if not conn:
        return jsonify({'error': 'Database unavailable'}), 503
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute("""
                SELECT Log_ID, Machine_Name, Component_Name, Action_Taken, 
                       Technician_Name, Notes, Operational_Status, 
                       to_char(Logged_At, 'YYYY-MM-DD HH24:MI:SS') as Logged_At
                FROM TBL_MAINTENANCE_LOG 
                ORDER BY Logged_At DESC LIMIT 25;
            """)
            logs = cur.fetchall()
            return jsonify({'status': 'success', 'logs': logs})
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        conn.close()

@app.route('/api/maintenance-logs', methods=['POST'])
def add_maintenance_log():
    data = request.get_json(silent=True) or request.form.to_dict()
    machine_name = data.get('machine_name', '').strip()
    action_taken = data.get('action_taken', '').strip()
    technician_name = data.get('technician_name', '').strip()
    component_name = data.get('component_name', '').strip()
    notes = data.get('notes', '').strip()
    operational_status = data.get('operational_status', 'Resolved').strip()

    if not machine_name or not action_taken or not technician_name:
        return jsonify({'error': 'Machine Name, Action Taken, and Technician Name are required.'}), 400

    conn = get_db_connection()
    if not conn:
        return jsonify({'error': 'Database unavailable'}), 503
    try:
        with conn.cursor() as cur:
            cur.execute("""
                INSERT INTO TBL_MAINTENANCE_LOG 
                (Machine_Name, Component_Name, Action_Taken, Technician_Name, Notes, Operational_Status)
                VALUES (%s, %s, %s, %s, %s, %s)
                RETURNING Log_ID;
            """, (machine_name, component_name, action_taken, technician_name, notes, operational_status))
            new_id = cur.fetchone()[0]
            conn.commit()
            return jsonify({
                'status': 'success', 
                'log_id': new_id, 
                'message': 'Maintenance action recorded successfully in PostgreSQL.'
            })
    except Exception as e:
        conn.rollback()
        return jsonify({'error': str(e)}), 500
    finally:
        conn.close()

if __name__ == '__main__':
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    # Use socketio.run instead of app.run
    socketio.run(app, debug=True, use_reloader=False, host='0.0.0.0', port=5000, allow_unsafe_werkzeug=True)
