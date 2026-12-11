import csv
import glob
import io
import json
import os
import pickle
import random
import threading
import time
import uuid

import librosa
import librosa.display
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import psycopg2
from psycopg2.extras import RealDictCursor
import scipy.signal
import tensorflow as tf
from flask import Flask, Response, jsonify, render_template, request, session
from flask_socketio import SocketIO
from werkzeug.utils import secure_filename

from alert_dispatcher import adapt_and_verify_stream, dispatch_failure_alert
from auth import authenticate_user, get_current_actor, require_roles
from first_shot_asd import extract_multispectral_vector
from material_physics import classify_metal_physics
from prognostic_engine import get_or_create_tracker, reset_tracker
from tinyml_wavegram_attention import extract_dual_time_freq, save_attention_heatmap

app = Flask(__name__)
app.secret_key = os.environ.get('FLASK_SECRET_KEY', 'vit-ind-03-industrial-secret-2026')
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB max WAV upload
socketio = SocketIO(app, cors_allowed_origins="*")

os.makedirs('uploads', exist_ok=True)
os.makedirs(os.path.join('static', 'spectrograms'), exist_ok=True)
os.makedirs(os.path.join('static', 'attentions'), exist_ok=True)

DB_CREDENTIALS = {
    'dbname': os.environ.get('DATABASE_NAME', 'vit_ind_03_db'),
    'user': os.environ.get('DATABASE_USER', 'postgres'),
    'password': os.environ.get('DATABASE_PASSWORD', 'password'),
    'host': os.environ.get('DATABASE_HOST', 'localhost'),
    'port': int(os.environ.get('DATABASE_PORT', 5432)),
}


def get_db_connection():
    try:
        return psycopg2.connect(**DB_CREDENTIALS)
    except Exception as e:
        print(f"Warning: Database connection failed: {e}")
        return None


@app.after_request
def apply_security_headers(resp):
    resp.headers['X-Content-Type-Options'] = 'nosniff'
    resp.headers['X-Frame-Options'] = 'SAMEORIGIN'
    resp.headers['Referrer-Policy'] = 'strict-origin-when-cross-origin'
    return resp


# Physics-Informed Material Thresholds (adjusted to ductility/brittleness)
MATERIAL_THRESHOLDS = {
    'Aluminum': 0.40,
    'Brass': 0.45,
    'Steel': 0.55,
    'Cast_Iron': 0.60,
    'Unknown': 0.50,
}

print("Loading Upgraded AI Intelligence Engines...")
wavemel_models = {}       # machine -> Keras WaveMelAttNet
wavemel_xai_models = {}   # machine -> Keras [prob, att_map]
legacy_models = {}        # machine -> fallback legacy CNN
first_shot_models = {}    # machine -> FirstShotMahalanobisASD
whitened_clusterers = {}  # machine -> WhitenedRootCauseClusterer
legacy_kmeans = None

for m_file in glob.glob('wavemel_att_*.keras'):
    m_type = m_file.replace('wavemel_att_', '').replace('.keras', '').lower()
    try:
        clf = tf.keras.models.load_model(m_file, compile=False)
        wavemel_models[m_type] = clf
        try:
            att_layer = clf.get_layer('att_map').output
            wavemel_xai_models[m_type] = tf.keras.Model(inputs=clf.input, outputs=[clf.output, att_layer])
        except Exception:
            pass
        print(f"[TinyML] Loaded WaveMelAttNet ({clf.count_params():,} params) for '{m_type}': {m_file}")
    except Exception as e:
        print(f"Error loading {m_file}: {e}")

for m_file in glob.glob('acoustic_cnn_model*.h5'):
    try:
        loaded = tf.keras.models.load_model(m_file, compile=False)
        m_type = 'default' if m_file == 'acoustic_cnn_model.h5' else m_file.replace('acoustic_cnn_model_', '').replace('.h5', '').lower()
        legacy_models[m_type] = loaded
    except Exception as e:
        print(f"Error loading legacy {m_file}: {e}")

for fs_file in glob.glob('first_shot_asd_*.pkl'):
    m_type = fs_file.replace('first_shot_asd_', '').replace('.pkl', '').lower()
    try:
        with open(fs_file, 'rb') as f:
            first_shot_models[m_type] = pickle.load(f)
        print(f"[First-Shot ASD] Loaded Normal-Only Mahalanobis detector for '{m_type}'")
    except Exception as e:
        print(f"Error loading {fs_file}: {e}")

for wc_file in glob.glob('whitened_diagnostic_*.pkl'):
    m_type = wc_file.replace('whitened_diagnostic_', '').replace('.pkl', '').lower()
    try:
        with open(wc_file, 'rb') as f:
            whitened_clusterers[m_type] = pickle.load(f)
        print(f"[Whitened Clustering] Loaded 42D standardized fault clusterer for '{m_type}'")
    except Exception as e:
        print(f"Error loading {wc_file}: {e}")

if os.path.exists('kmeans_diagnostic.pkl'):
    try:
        with open('kmeans_diagnostic.pkl', 'rb') as f:
            legacy_kmeans = pickle.load(f)
    except Exception:
        pass

TARGET_SAMPLE_RATE = 16000
LEGACY_TIME_STEPS = 400


def bandpass_filter(data, sr, lowcut=100.0, highcut=5000.0, order=5):
    nyq = 0.5 * sr
    effective_high = min(highcut, nyq * 0.95)
    effective_low = min(lowcut, effective_high * 0.5)
    if effective_low <= 0 or effective_high >= nyq or effective_low >= effective_high:
        return data
    b, a = scipy.signal.butter(order, [effective_low / nyq, effective_high / nyq], btype='band')
    return scipy.signal.lfilter(b, a, data)


def process_audio_features(file_path, save_tag=None):
    y, sr = librosa.load(file_path, sr=TARGET_SAMPLE_RATE)
    dual_tf, log_mel = extract_dual_time_freq(y, sr)
    X_dual = np.expand_dims(dual_tf, axis=0)
    ms_vec = extract_multispectral_vector(y, sr)

    y_filtered = bandpass_filter(y, sr)
    mfccs = librosa.feature.mfcc(y=y_filtered, sr=sr, n_mfcc=13)
    mean_mfcc = np.mean(mfccs, axis=1)

    spec_400 = log_mel
    if spec_400.shape[1] < LEGACY_TIME_STEPS:
        spec_400 = np.pad(spec_400, ((0, 0), (0, LEGACY_TIME_STEPS - spec_400.shape[1])), mode='constant')
    else:
        spec_400 = spec_400[:, :LEGACY_TIME_STEPS]
    X_legacy = spec_400.reshape(1, spec_400.shape[0], spec_400.shape[1], 1)

    img_name = f"spec_{save_tag}.png" if save_tag else f"spec_{uuid.uuid4().hex}.png"
    img_path = os.path.join('static', 'spectrograms', img_name)
    plt.figure(figsize=(9, 3.6))
    librosa.display.specshow(log_mel, sr=sr, x_axis='time', y_axis='mel')
    plt.colorbar(format='%+2.0f dB')
    plt.title('Bandpass Log-Mel Spectrogram')
    plt.tight_layout()
    plt.savefig(img_path)
    plt.close()

    return {
        'y_raw': y,
        'sr': sr,
        'X_dual': X_dual,
        'log_mel': log_mel,
        'ms_vec': ms_vec,
        'X_legacy': X_legacy,
        'mean_mfcc': mean_mfcc,
        'spec_url': f"/static/spectrograms/{img_name}",
    }


def _recommended_action_for_fault(fault_label):
    if "Crack" in fault_label:
        return "Immediate shutdown & structural crack/housing replacement"
    if "Leak" in fault_label:
        return "Seal replacement and hydraulic pressure re-calibration"
    if "Fatigue" in fault_label:
        return "Bearing lubrication, alignment, and ultrasonic NDT audit"
    return "Continue autonomous monitoring"


def persist_inference_to_db(file_path, asset_name, res):
    """Persists full audit trail across 6 PostgreSQL tables (fixing Audio_ID FK order)."""
    conn = get_db_connection()
    if not conn:
        return None
    inserted_alert_id = None
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT Machine_ID FROM TBL_MACHINE_MASTER WHERE Machine_Name = %s;", (asset_name,))
            m_row = cur.fetchone()
            if not m_row:
                cur.execute("SELECT Machine_ID FROM TBL_MACHINE_MASTER LIMIT 1;")
                m_row = cur.fetchone()
            machine_id = m_row[0] if m_row else None

            sensor_id = None
            if machine_id:
                cur.execute("SELECT Sensor_ID FROM TBL_SENSOR_MASTER WHERE Machine_ID = %s LIMIT 1;", (machine_id,))
                s_row = cur.fetchone()
                sensor_id = s_row[0] if s_row else None
            if not sensor_id:
                cur.execute("SELECT Sensor_ID FROM TBL_SENSOR_MASTER LIMIT 1;")
                s_row = cur.fetchone()
                sensor_id = s_row[0] if s_row else None

            audio_id = None
            if sensor_id:
                dur = round(float(len(res['feats']['y_raw']) / max(1, res['feats']['sr'])), 2)
                cur.execute(
                    """
                    INSERT INTO TBL_AUDIO_SIGNAL_DATA
                    (Sensor_ID, File_Path, Duration_Seconds, Frequency_Range, Noise_Level)
                    VALUES (%s, %s, %s, '100-5000 Hz', 6.0)
                    RETURNING Audio_ID;
                    """,
                    (sensor_id, str(file_path)[:490], dur),
                )
                audio_id = cur.fetchone()[0]

                cur.execute(
                    """
                    INSERT INTO TBL_AI_INFERENCE_RESULTS
                    (Audio_ID, Predicted_Material, Material_Confidence, Crack_Detected, Crack_Confidence)
                    VALUES (%s, %s, %s, %s, %s);
                    """,
                    (
                        audio_id,
                        res['detected_material'],
                        float(res['material_confidence']),
                        bool(res['is_defective']),
                        float(res['effective_prob']),
                    ),
                )

            prog = res['prog']
            if machine_id:
                cur.execute(
                    """
                    INSERT INTO TBL_MACHINE_HEALTH_SCORE
                    (Machine_ID, Asset_Name, Health_Score, Remaining_Life_Percentage, Degradation_Index, Risk_Level)
                    VALUES (%s, %s, %s, %s, %s, %s);
                    """,
                    (
                        machine_id,
                        asset_name,
                        float(prog['current_health']),
                        float(prog['current_health']),
                        float(prog['degradation_index']),
                        prog['severity_status'],
                    ),
                )

                cur.execute(
                    """
                    INSERT INTO TBL_FAILURE_PREDICTION_RESULT
                    (Machine_ID, Asset_Name, Failure_Probability, Diagnosed_Fault, RUL_Hours, RUL_Lower, RUL_Upper, Recommended_Action)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s);
                    """,
                    (
                        machine_id,
                        asset_name,
                        float(res['effective_prob']),
                        res['diagnostic_label'],
                        float(prog['rul_hours']),
                        float(prog['rul_lower']),
                        float(prog['rul_upper']),
                        _recommended_action_for_fault(res['diagnostic_label']),
                    ),
                )

                cur.execute(
                    """
                    INSERT INTO TBL_QUALITY_METRIC
                    (Machine_ID, Asset_Name, Production_Count, Defect_Count, Quality_Rate, Defect_Type)
                    VALUES (%s, %s, 1, %s, %s, %s);
                    """,
                    (
                        machine_id,
                        asset_name,
                        1 if res['is_defective'] else 0,
                        0.0 if res['is_defective'] else 100.0,
                        res['diagnostic_label'],
                    ),
                )

                if res['alert_info']:
                    al = res['alert_info']
                    cur.execute(
                        """
                        INSERT INTO TBL_ALERT_MASTER
                        (Machine_ID, Asset_Name, Alert_Type, Severity, Alert_Message, SPRT_LLR, Status)
                        VALUES (%s, %s, %s, %s, %s, %s, 'Active')
                        RETURNING Alert_ID;
                        """,
                        (
                            machine_id,
                            asset_name,
                            al.get('diagnosed_fault', 'Critical Anomaly'),
                            al.get('severity', 'CRITICAL'),
                            al.get('rationale', 'Threshold exceeded'),
                            float(res['tta_sprt']['sprt_llr']),
                        ),
                    )
                    inserted_alert_id = str(cur.fetchone()[0])

            conn.commit()
    except Exception as exc:
        conn.rollback()
        print(f"[DB Persist Warning] {exc}")
    finally:
        conn.close()
    return inserted_alert_id


def run_unified_inference(file_path, machine_type="valve", asset_name="Live Valve Stream", live_mode=False, persist_db=True):
    tag_suffix = f"live_{machine_type}" if live_mode else uuid.uuid4().hex
    feats = process_audio_features(file_path, save_tag=tag_suffix)

    # Physics-Based Acoustic Material Resonance Classification (replaces fake mock_material_data CNN)
    detected_material, material_confidence, material_meta = classify_metal_physics(
        feats['y_raw'], sr=feats['sr']
    )

    att_url = None
    model_used = "Legacy CNN"
    if machine_type in wavemel_models:
        model_used = "TinyML WaveMelAttNet"
        if machine_type in wavemel_xai_models:
            prob_arr, att_arr = wavemel_xai_models[machine_type].predict(feats['X_dual'], verbose=0)
            raw_prob = float(prob_arr[0][0])
            att_name = f"att_{tag_suffix}.png"
            att_path = os.path.join('static', 'attentions', att_name)
            save_attention_heatmap(
                feats['log_mel'],
                att_arr[0],
                att_path,
                title=f"XAI Attention ({machine_type.capitalize()}, P={raw_prob:.2f})",
            )
            att_url = f"/static/attentions/{att_name}"
        else:
            raw_prob = float(wavemel_models[machine_type].predict(feats['X_dual'], verbose=0)[0][0])
    else:
        key = machine_type if machine_type in legacy_models else 'default'
        raw_prob = float(legacy_models[key].predict(feats['X_legacy'], verbose=0)[0][0])

    first_shot_prob = None
    if machine_type in first_shot_models:
        first_shot_prob = float(first_shot_models[machine_type].predict_anomaly_prob(np.atleast_2d(feats['ms_vec']))[0])

    tta_sprt = adapt_and_verify_stream(asset_name, raw_prob)
    effective_prob = tta_sprt['adapted_prob']

    threshold = MATERIAL_THRESHOLDS.get(detected_material, 0.50)
    is_defective = effective_prob > threshold

    diagnostic_label = "Normal Pattern Detection"
    analysis_type = model_used
    if is_defective:
        if machine_type in whitened_clusterers:
            diagnostic_label, _ = whitened_clusterers[machine_type].predict(feats['ms_vec'])
            analysis_type = "Whitened 42D Clustering + XAI"
        elif legacy_kmeans is not None:
            cid = int(legacy_kmeans.predict([feats['mean_mfcc']])[0])
            diagnostic_label = ["Micro Crack Signature", "Material Fatigue", "Pressure/Seal Leak"][min(cid, 2)]
            analysis_type = "KMeans Feature Clustering"
        else:
            diagnostic_label = "Material Defect"

    tracker = get_or_create_tracker(asset_name)
    prog = tracker.add_inspection(
        probability_defective=effective_prob,
        detected_material=detected_material,
        fault_label=diagnostic_label,
        mean_mfcc=feats['mean_mfcc'],
        is_defective=is_defective,
    )

    alert_info = dispatch_failure_alert(
        asset_name=asset_name,
        fault_type=diagnostic_label,
        health=prog['current_health'],
        rul=prog['rul_display'],
        rul_hours=prog['rul_hours'],
        degradation_index=prog['degradation_index'],
        material=detected_material,
        sprt_confirmed=tta_sprt['sprt_confirmed'],
        sprt_llr=tta_sprt['sprt_llr'],
    )

    res = {
        'feats': feats,
        'detected_material': detected_material,
        'material_confidence': material_confidence,
        'material_physics': material_meta,
        'threshold': threshold,
        'raw_prob': raw_prob,
        'effective_prob': effective_prob,
        'first_shot_prob': first_shot_prob,
        'is_defective': is_defective,
        'diagnostic_label': diagnostic_label,
        'analysis_type': analysis_type,
        'model_used': model_used,
        'att_url': att_url,
        'tta_sprt': tta_sprt,
        'prog': prog,
        'alert_info': alert_info,
    }

    if persist_db:
        alert_id = persist_inference_to_db(file_path, asset_name, res)
        if alert_id and res['alert_info']:
            res['alert_info']['alert_id'] = alert_id

    return res


background_thread = None
mqtt_thread_started = False
thread_lock = threading.Lock()

total_tested = 0
healthy_count = 0
faulty_count = 0
diagnostic_counts = {
    "Normal Pattern Detection": 0,
    "Micro Crack Signature": 0,
    "Material Fatigue": 0,
    "Pressure/Seal Leak": 0,
    "Material Defect": 0,
}
live_machine_snapshots = {}
system_runtime_state = {
    "mqtt_status": "Checking broker...",
    "mqtt_broker": f"{os.environ.get('MQTT_BROKER', 'localhost')}:{os.environ.get('MQTT_PORT', 1883)}",
    "mqtt_messages_rx": 0,
    "edge_telemetry_latest": None,
}


def bootstrap_metrics_from_db():
    """Restores persisted inspection & defect tallies from PostgreSQL on startup."""
    global total_tested, healthy_count, faulty_count, diagnostic_counts
    conn = get_db_connection()
    if not conn:
        return
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT COALESCE(SUM(Production_Count), 0), COALESCE(SUM(Defect_Count), 0) FROM TBL_QUALITY_METRIC;")
            tot, def_cnt = cur.fetchone()
            if tot and tot > 0:
                total_tested = int(tot)
                faulty_count = int(def_cnt or 0)
                healthy_count = max(0, total_tested - faulty_count)
            cur.execute("SELECT Defect_Type, COUNT(*) FROM TBL_QUALITY_METRIC GROUP BY Defect_Type;")
            for dtype, cnt in cur.fetchall():
                if dtype:
                    diagnostic_counts[dtype] = int(cnt)
    except Exception as exc:
        print(f"DB bootstrap skipped: {exc}")
    finally:
        conn.close()


bootstrap_metrics_from_db()


def start_mqtt_bridge_background():
    """Non-blocking optional MQTT client inside Flask hub (graceful offline fallback)."""
    global mqtt_thread_started
    if mqtt_thread_started or os.environ.get("ENABLE_MQTT_BRIDGE", "true").lower() == "false":
        return
    mqtt_thread_started = True

    def _mqtt_worker():
        try:
            import paho.mqtt.client as mqtt
        except Exception:
            system_runtime_state["mqtt_status"] = "Unavailable (paho-mqtt missing)"
            return

        broker = os.environ.get("MQTT_BROKER", "localhost")
        port = int(os.environ.get("MQTT_PORT", 1883))
        topic = os.environ.get("MQTT_TOPIC", "vit-ind-03/sensor/telemetry")

        def _on_connect(client, userdata, flags, rc):
            if rc == 0:
                system_runtime_state["mqtt_status"] = f"Connected ({broker}:{port})"
                client.subscribe(topic)
            else:
                system_runtime_state["mqtt_status"] = f"Disconnected (rc={rc})"

        def _on_message(client, userdata, msg):
            try:
                payload = json.loads(msg.payload.decode("utf-8"))
                system_runtime_state["mqtt_messages_rx"] += 1
                system_runtime_state["edge_telemetry_latest"] = payload
                _ingest_iot_payload(payload)
            except Exception:
                pass

        try:
            client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION1, f"Flask_Hub_{uuid.uuid4().hex[:6]}")
            client.on_connect = _on_connect
            client.on_message = _on_message
            client.connect(broker, port, 60)
            client.loop_forever()
        except Exception as exc:
            system_runtime_state["mqtt_status"] = f"Standby (No broker at {broker}:{port})"
            print(f"[MQTT Bridge] Running without local broker ({exc}); HTTP/Serial bridge active.")

    threading.Thread(target=_mqtt_worker, daemon=True).start()


def _ingest_iot_payload(data):
    """Stores incoming MQTT/ESP32/Arduino telemetry in PostgreSQL & updates Digital Twin."""
    asset_name = data.get("asset_name", "Edge MQTT/Serial Node")
    sig_val = float(data.get("signal_value", 0.0))
    unit = str(data.get("unit", "dB"))
    sample_rate = float(data.get("sampling_rate", 1.0))
    quality = float(data.get("data_quality", 1.0))

    conn = get_db_connection()
    if conn:
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT s.Sensor_ID FROM TBL_SENSOR_MASTER s
                    JOIN TBL_MACHINE_MASTER m ON s.Machine_ID = m.Machine_ID
                    WHERE m.Machine_Name = %s LIMIT 1;
                    """,
                    (asset_name,),
                )
                s_row = cur.fetchone()
                if not s_row:
                    cur.execute("SELECT Sensor_ID FROM TBL_SENSOR_MASTER LIMIT 1;")
                    s_row = cur.fetchone()
                if s_row:
                    cur.execute(
                        """
                        INSERT INTO TBL_SENSOR_READING_LOG (Sensor_ID, Signal_Value, Unit, Sampling_Rate, Data_Quality)
                        VALUES (%s, %s, %s, %s, %s);
                        """,
                        (s_row[0], sig_val, unit, sample_rate, quality),
                    )
                    conn.commit()
        except Exception as exc:
            conn.rollback()
            print(f"IoT DB insert error: {exc}")
        finally:
            conn.close()

    status = "Safe" if sig_val < 70 else ("Warning" if sig_val < 85 else "Critical")
    live_machine_snapshots[asset_name] = {
        "name": asset_name,
        "health": max(20, int(100 - min(80, sig_val * 0.4))),
        "fail_prob": min(99, int(sig_val)) if "%" in unit else min(95, max(5, int((sig_val - 40) * 1.2))),
        "first_shot_prob": 0,
        "rec": f"Telemetry {sig_val:.1f} {unit}",
        "status": status,
        "degradation_index": round(min(0.95, sig_val / 120.0), 3),
        "rul": "> 2,500 Hrs" if status == "Safe" else "48 Hrs",
        "rul_interval": "> 1,800 – 3,400 Hrs" if status == "Safe" else "48 Hrs [29–67h @ 90%]",
    }


def factory_simulation_thread():
    global total_tested, healthy_count, faulty_count, diagnostic_counts
    print("DEBUG: factory_simulation_thread started (Upgraded TinyML + First-Shot + Conformal RUL)!", flush=True)

    valve_files = glob.glob('6_dB_valve/**/*.wav', recursive=True)
    pump_files = glob.glob('6_dB_pump/**/*.wav', recursive=True)
    streams = []
    if valve_files and ('valve' in wavemel_models or 'valve' in legacy_models or 'default' in legacy_models):
        streams.append(('valve', 'Live Valve Stream', 'VLV', valve_files))
    if pump_files and ('pump' in wavemel_models or 'pump' in legacy_models):
        streams.append(('pump', 'Live Pump Stream', 'PMP', pump_files))

    cycle_idx = 0
    while True:
        if streams:
            m_type, asset_name, prefix, files_pool = streams[cycle_idx % len(streams)]
            cycle_idx += 1
            random_file = random.choice(files_pool)
            try:
                res = run_unified_inference(random_file, machine_type=m_type, asset_name=asset_name, live_mode=True)
                prog = res['prog']
                tta_sprt = res['tta_sprt']
                total_tested += 1
                tag_id = uuid.uuid4().hex[:4].upper()

                if res['is_defective']:
                    faulty_count += 1
                    part_tag = f"{prefix}-ERR-{tag_id}"
                else:
                    healthy_count += 1
                    part_tag = f"{prefix}-OK-{tag_id}"

                diag_lbl = res['diagnostic_label']
                diagnostic_counts[diag_lbl] = diagnostic_counts.get(diag_lbl, 0) + 1
                karma = int((healthy_count / max(1, total_tested)) * 100)

                live_machine_snapshots[asset_name] = {
                    "name": asset_name,
                    "health": int(prog['current_health']),
                    "fail_prob": int(res['effective_prob'] * 100),
                    "first_shot_prob": int((res['first_shot_prob'] or 0.0) * 100),
                    "rec": diag_lbl if res['is_defective'] else "Healthy",
                    "status": prog['severity_status'],
                    "degradation_index": prog['degradation_index'],
                    "rul": prog['rul_display'],
                    "rul_interval": prog['rul_interval_display'],
                }

                payload = {
                    "karma_score": karma,
                    "total_tested": total_tested,
                    "healthy_count": healthy_count,
                    "faulty_count": faulty_count,
                    "diagnostic_counts": diagnostic_counts,
                    "latest_spectrogram": res['feats']['spec_url'],
                    "latest_attention": res['att_url'],
                    "diagnostic_log": {
                        "part_tag": part_tag,
                        "current_health": prog['current_health'],
                        "rul": prog['rul_display'],
                        "rul_interval": prog['rul_interval_display'],
                        "rul_hours": prog['rul_hours'],
                        "degradation_index": prog['degradation_index'],
                        "health_lower": prog['health_lower'],
                        "health_upper": prog['health_upper'],
                        "signal_source": asset_name,
                        "material": res['detected_material'],
                        "material_confidence": round(res['material_confidence'] * 100, 1),
                        "analysis_type": res['analysis_type'],
                        "model_used": res['model_used'],
                        "first_shot_score": round((res['first_shot_prob'] or 0.0) * 100, 1),
                        "sprt_llr": tta_sprt['sprt_llr'],
                        "sprt_bound": tta_sprt['sprt_bound'],
                        "sprt_confirmed": tta_sprt['sprt_confirmed'],
                        "result": diag_lbl,
                        "status": prog['severity_status'],
                        "pf_curve": prog['pf_curve'],
                    },
                    "machines": list(live_machine_snapshots.values()),
                    "pf_curve": prog['pf_curve'],
                }
                if res['alert_info']:
                    payload['critical_alert'] = res['alert_info']

                socketio.emit('factory_update', payload)
            except Exception as e:
                print(f"Simulation error processing {random_file}: {e}")
        else:
            socketio.emit('factory_update', {
                "karma_score": 100,
                "total_tested": total_tested,
                "healthy_count": healthy_count,
                "faulty_count": faulty_count,
                "machines": [],
            })
        socketio.sleep(5)


@socketio.on('connect')
def handle_connect():
    global background_thread
    start_mqtt_bridge_background()
    with thread_lock:
        if background_thread is None:
            background_thread = socketio.start_background_task(factory_simulation_thread)


@app.route('/')
def index():
    return render_template('index.html')


# --- Security & RBAC Auth Routes (FF_180 Compliance) ---

@app.route('/api/auth/login', methods=['POST'])
def api_login():
    data = request.get_json(silent=True) or request.form.to_dict()
    user = authenticate_user(data.get('username'), data.get('password'))
    if not user:
        return jsonify({'status': 'error', 'error': 'Invalid username or password.'}), 401
    session['user'] = user
    return jsonify({'status': 'success', 'user': user})


@app.route('/api/auth/logout', methods=['POST'])
def api_logout():
    session.pop('user', None)
    return jsonify({'status': 'success'})


@app.route('/api/auth/me', methods=['GET'])
def api_me():
    actor = get_current_actor()
    return jsonify({'authenticated': actor is not None, 'user': actor})


# --- Industry Platform Intelligence APIs ---

@app.route('/api/benchmarks', methods=['GET'])
def get_benchmarks():
    if os.path.exists('ieee_benchmark_results.json'):
        with open('ieee_benchmark_results.json', 'r') as f:
            return jsonify(json.load(f))
    return jsonify({'status': 'pending'}), 404


@app.route('/api/system-status', methods=['GET'])
def api_system_status():
    pg_ok = False
    pg_tables = 0
    conn = get_db_connection()
    if conn:
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) FROM information_schema.tables WHERE table_schema='public';")
                pg_tables = int(cur.fetchone()[0])
                pg_ok = True
        except Exception:
            pass
        finally:
            conn.close()
    return jsonify({
        'status': 'operational',
        'postgresql': {'connected': pg_ok, 'table_count': pg_tables},
        'mqtt': {
            'status': system_runtime_state['mqtt_status'],
            'broker': system_runtime_state['mqtt_broker'],
            'messages_rx': system_runtime_state['mqtt_messages_rx'],
        },
        'ai_pipeline': {
            'tinyml_models': sorted(list(wavemel_models.keys())),
            'first_shot_models': sorted(list(first_shot_models.keys())),
            'whitened_clusterers': sorted(list(whitened_clusterers.keys())),
            'metal_classifier': 'Physics Resonance & Damping Model',
            'dsp_bandpass': '5th-Order Butterworth (100-5000 Hz @ 16 kHz)',
        },
    })


@app.route('/api/iot/telemetry', methods=['GET', 'POST'])
def api_iot_telemetry():
    if request.method == 'POST':
        actor = get_current_actor()
        if not actor or actor.get('role') not in ('manager', 'technician', 'edge'):
            return jsonify({'error': 'Authentication or valid X-API-Key required for telemetry ingest.'}), 401
        data = request.get_json(silent=True) or {}
        if 'signal_value' not in data:
            return jsonify({'error': 'signal_value is required.'}), 400
        _ingest_iot_payload(data)
        return jsonify({'status': 'success', 'asset': data.get('asset_name', 'Edge MQTT/Serial Node')})

    conn = get_db_connection()
    rows = []
    if conn:
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(
                    """
                    SELECT l.Signal_Value, l.Unit, l.Sampling_Rate, l.Data_Quality,
                           to_char(l.Timestamp, 'YYYY-MM-DD HH24:MI:SS') as ts,
                           m.Machine_Name
                    FROM TBL_SENSOR_READING_LOG l
                    JOIN TBL_SENSOR_MASTER s ON l.Sensor_ID = s.Sensor_ID
                    JOIN TBL_MACHINE_MASTER m ON s.Machine_ID = m.Machine_ID
                    ORDER BY l.Timestamp DESC LIMIT 20;
                    """
                )
                rows = cur.fetchall()
        finally:
            conn.close()
    return jsonify({'status': 'success', 'readings': rows, 'mqtt_status': system_runtime_state['mqtt_status']})


@app.route('/api/quality-analytics', methods=['GET'])
def api_quality_analytics():
    """PRD Feature F06: Production quality yield, defect reduction & historical trend."""
    conn = get_db_connection()
    total_prod = total_tested
    total_def = faulty_count
    by_defect = dict(diagnostic_counts)
    trend = []

    if conn:
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(
                    """
                    SELECT COALESCE(SUM(Production_Count), 0) AS total_prod,
                           COALESCE(SUM(Defect_Count), 0) AS total_def
                    FROM TBL_QUALITY_METRIC;
                    """
                )
                agg = cur.fetchone()
                if agg and int(agg['total_prod']) > 0:
                    total_prod = int(agg['total_prod'])
                    total_def = int(agg['total_def'])

                cur.execute("SELECT Defect_Type, COUNT(*) AS cnt FROM TBL_QUALITY_METRIC GROUP BY Defect_Type;")
                db_defects = {r['defect_type']: int(r['cnt']) for r in cur.fetchall() if r['defect_type']}
                if db_defects:
                    by_defect = db_defects

                cur.execute(
                    """
                    SELECT Asset_Name, Quality_Rate, Defect_Type,
                           to_char(Generated_Time, 'HH24:MI:SS') as tlabel
                    FROM TBL_QUALITY_METRIC
                    ORDER BY Generated_Time DESC LIMIT 16;
                    """
                )
                trend = list(reversed(cur.fetchall()))
        except Exception as exc:
            print(f"Quality analytics DB read skipped: {exc}")
        finally:
            conn.close()

    defect_rate = round((total_def / max(1, total_prod)) * 100.0, 2)
    quality_yield = round(100.0 - defect_rate, 2)
    return jsonify({
        'status': 'success',
        'total_inspected': total_prod,
        'healthy_count': max(0, total_prod - total_def),
        'defect_count': total_def,
        'defect_rate_pct': defect_rate,
        'quality_yield_pct': quality_yield,
        'by_defect_type': by_defect,
        'recent_trend': trend,
    })


@app.route('/api/maintenance-schedule', methods=['GET'])
def api_maintenance_schedule():
    """PRD Feature F04: Dynamic Conformal RUL-prioritized maintenance scheduler."""
    conn = get_db_connection()
    schedule_items = []
    if conn:
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(
                    """
                    SELECT DISTINCT ON (Asset_Name)
                           Asset_Name, Failure_Probability, Diagnosed_Fault,
                           RUL_Hours, RUL_Lower, RUL_Upper, Recommended_Action,
                           to_char(Predicted_At, 'YYYY-MM-DD HH24:MI:SS') as updated_at
                    FROM TBL_FAILURE_PREDICTION_RESULT
                    ORDER BY Asset_Name, Predicted_At DESC;
                    """
                )
                rows = cur.fetchall()
                for r in rows:
                    rul_h = float(r['rul_hours'] or 5000.0)
                    window = (
                        "Immediate (< 12 Hrs)" if rul_h < 12.0 else
                        "Urgent (Within 48 Hrs)" if rul_h < 72.0 else
                        "Planned Preventive (> 30 Days)"
                    )
                    priority = "CRITICAL" if rul_h < 12.0 else ("HIGH" if rul_h < 72.0 else "NORMAL")
                    schedule_items.append({
                        'asset_name': r['asset_name'],
                        'diagnosed_fault': r['diagnosed_fault'],
                        'failure_prob_pct': round(float(r['failure_probability']) * 100.0, 1),
                        'rul_hours': round(rul_h, 1),
                        'rul_interval': f"{round(float(r['rul_lower'] or rul_h), 1)}–{round(float(r['rul_upper'] or rul_h), 1)} Hrs",
                        'recommended_window': window,
                        'priority': priority,
                        'recommended_action': r['recommended_action'],
                        'updated_at': r['updated_at'],
                    })
        except Exception as exc:
            print(f"Maintenance schedule query warning: {exc}")
        finally:
            conn.close()

    # Fallback to live in-memory snapshot if DB has no predictions yet
    if not schedule_items and live_machine_snapshots:
        for snap in live_machine_snapshots.values():
            schedule_items.append({
                'asset_name': snap['name'],
                'diagnosed_fault': snap['rec'],
                'failure_prob_pct': snap['fail_prob'],
                'rul_hours': 9999.0 if '>' in str(snap['rul']) else 24.0,
                'rul_interval': snap.get('rul_interval', snap['rul']),
                'recommended_window': 'Planned Preventive' if snap['status'] == 'Safe' else 'Immediate Inspection',
                'priority': 'NORMAL' if snap['status'] == 'Safe' else 'HIGH',
                'recommended_action': _recommended_action_for_fault(snap['rec']),
                'updated_at': 'Live Stream',
            })

    schedule_items.sort(key=lambda x: x['rul_hours'])
    return jsonify({'status': 'success', 'schedule': schedule_items})


@app.route('/api/alerts', methods=['GET'])
def api_get_alerts():
    conn = get_db_connection()
    if not conn:
        return jsonify({'status': 'error', 'alerts': []}), 503
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                """
                SELECT Alert_ID::text as alert_id, Asset_Name as asset_name,
                       Alert_Type as alert_type, Severity as severity,
                       Alert_Message as alert_message, SPRT_LLR as sprt_llr,
                       Status as status, Acknowledged_By as acknowledged_by,
                       to_char(Alert_Time, 'YYYY-MM-DD HH24:MI:SS') as alert_time
                FROM TBL_ALERT_MASTER
                ORDER BY Alert_Time DESC LIMIT 20;
                """
            )
            return jsonify({'status': 'success', 'alerts': cur.fetchall()})
    finally:
        conn.close()


@app.route('/api/alerts/<alert_id>/ack', methods=['POST'])
@require_roles('manager', 'technician')
def api_ack_alert(alert_id):
    actor = get_current_actor()
    conn = get_db_connection()
    if not conn:
        return jsonify({'error': 'Database unavailable'}), 503
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE TBL_ALERT_MASTER
                SET Status = 'Acknowledged', Acknowledged_By = %s
                WHERE Alert_ID = %s::uuid
                RETURNING Alert_ID::text;
                """,
                (actor.get('full_name', actor.get('username')), alert_id),
            )
            row = cur.fetchone()
            conn.commit()
            if not row:
                return jsonify({'error': 'Alert not found'}), 404
        return jsonify({'status': 'success', 'alert_id': alert_id, 'acknowledged_by': actor.get('full_name')})
    except Exception as e:
        conn.rollback()
        return jsonify({'error': str(e)}), 400
    finally:
        conn.close()


@app.route('/api/export/quality-report.csv', methods=['GET'])
def export_quality_csv():
    """PRD Feature F06: Downloadable CSV report for Quality Audits & Power BI."""
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["Timestamp", "Asset_Name", "Failure_Probability", "Diagnosed_Fault", "RUL_Hours", "RUL_Lower_90", "RUL_Upper_90", "Recommended_Action"])
    conn = get_db_connection()
    if conn:
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT to_char(Predicted_At, 'YYYY-MM-DD HH24:MI:SS'),
                           Asset_Name, Failure_Probability, Diagnosed_Fault,
                           RUL_Hours, RUL_Lower, RUL_Upper, Recommended_Action
                    FROM TBL_FAILURE_PREDICTION_RESULT
                    ORDER BY Predicted_At DESC LIMIT 200;
                    """
                )
                for row in cur.fetchall():
                    writer.writerow(row)
        finally:
            conn.close()
    return Response(
        output.getvalue(),
        mimetype='text/csv',
        headers={'Content-Disposition': 'attachment; filename=vit_ind_03_quality_report.csv'},
    )


@app.route('/api/export/quality-report.json', methods=['GET'])
def export_quality_json():
    """Power BI / REST compatible JSON export combining quality analytics & schedules."""
    qa = api_quality_analytics().get_json()
    sch = api_maintenance_schedule().get_json()
    return Response(
        json.dumps({'quality_analytics': qa, 'maintenance_schedule': sch}, indent=2),
        mimetype='application/json',
        headers={'Content-Disposition': 'attachment; filename=vit_ind_03_powerbi_feed.json'},
    )


@app.route('/predict', methods=['POST'])
def predict():
    machine_type = request.form.get('machine_type', '').lower() or 'valve'
    if machine_type not in wavemel_models and machine_type not in legacy_models and 'default' not in legacy_models:
        available = sorted(set(list(wavemel_models.keys()) + list(legacy_models.keys())))
        return jsonify({'error': f"Model for '{machine_type}' not found. Available: {available}"}), 404

    if 'audio' not in request.files or request.files['audio'].filename == '':
        return jsonify({'error': 'No audio file uploaded.'}), 400

    file = request.files['audio']
    safe_name = secure_filename(file.filename) or 'upload.wav'
    if not safe_name.lower().endswith('.wav'):
        return jsonify({'error': 'Security check: Only .wav PCM files are accepted.'}), 400

    filepath = os.path.join(app.config['UPLOAD_FOLDER'], f"{uuid.uuid4().hex}_{safe_name}")
    file.save(filepath)

    try:
        res = run_unified_inference(filepath, machine_type=machine_type, asset_name=f"upload_{machine_type}", live_mode=False)
        prog = res['prog']
        tta_sprt = res['tta_sprt']
        status = f"Defective ({res['diagnostic_label']})" if res['is_defective'] else 'Healthy'

        return jsonify({
            'status': 'success',
            'prediction': status,
            'model_used': res['model_used'],
            'detected_material': res['detected_material'],
            'material_confidence': res['material_confidence'],
            'material_physics': res['material_physics'],
            'applied_threshold': float(res['threshold']),
            'probability_defective': float(res['effective_prob']),
            'probability_healthy': float(1.0 - res['effective_prob']),
            'first_shot_anomaly_prob': res['first_shot_prob'],
            'tta_sprt': tta_sprt,
            'spectrogram_url': res['feats']['spec_url'],
            'attention_url': res['att_url'],
            'critical_alert': res['alert_info'],
            'prognostics': {
                'health': prog['current_health'],
                'health_lower': prog['health_lower'],
                'health_upper': prog['health_upper'],
                'degradation_index': prog['degradation_index'],
                'rul': prog['rul_display'],
                'rul_interval': prog['rul_interval_display'],
                'rul_hours': prog['rul_hours'],
                'rul_lower': prog['rul_lower'],
                'rul_upper': prog['rul_upper'],
                'severity_status': prog['severity_status'],
                'wear_velocity': prog['wear_velocity'],
                'pf_curve': prog['pf_curve'],
            },
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        if os.path.exists(filepath):
            os.remove(filepath)


@app.route('/api/maintenance-logs', methods=['GET'])
def get_maintenance_logs():
    conn = get_db_connection()
    if not conn:
        return jsonify({'error': 'Database unavailable'}), 503
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                """
                SELECT Log_ID, Machine_Name, Component_Name, Action_Taken,
                       Technician_Name, Notes, Operational_Status,
                       to_char(Logged_At, 'YYYY-MM-DD HH24:MI:SS') as Logged_At
                FROM TBL_MAINTENANCE_LOG
                ORDER BY Logged_At DESC LIMIT 25;
                """
            )
            return jsonify({'status': 'success', 'logs': cur.fetchall()})
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        conn.close()


@app.route('/api/maintenance-logs', methods=['POST'])
@require_roles('manager', 'technician')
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
            cur.execute(
                """
                INSERT INTO TBL_MAINTENANCE_LOG
                (Machine_Name, Component_Name, Action_Taken, Technician_Name, Notes, Operational_Status)
                VALUES (%s, %s, %s, %s, %s, %s)
                RETURNING Log_ID;
                """,
                (machine_name, component_name, action_taken, technician_name, notes, operational_status),
            )
            new_id = cur.fetchone()[0]
            conn.commit()

        if operational_status.lower() == 'resolved':
            if 'valve' in machine_name.lower():
                reset_tracker('Live Valve Stream')
                reset_tracker('upload_valve')
            if 'pump' in machine_name.lower():
                reset_tracker('Live Pump Stream')
                reset_tracker('upload_pump')

        return jsonify({
            'status': 'success',
            'log_id': new_id,
            'message': 'Maintenance action recorded successfully in PostgreSQL.',
        })
    except Exception as e:
        conn.rollback()
        return jsonify({'error': str(e)}), 500
    finally:
        conn.close()


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    socketio.run(app, debug=True, use_reloader=False, host='0.0.0.0', port=port, allow_unsafe_werkzeug=True)
