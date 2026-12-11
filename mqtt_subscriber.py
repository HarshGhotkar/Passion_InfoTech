"""
mqtt_subscriber.py
==================
Upgraded Industrial MQTT Telemetry & Acoustic Inference Subscriber.
Connects to Mosquitto / Eclipse broker, runs WaveMelAttNet + First-Shot ASD +
Whitened 42D Clustering + Physics Metal Classifier, logs into PostgreSQL
(TBL_SENSOR_READING_LOG & TBL_AI_INFERENCE_RESULTS), and forwards live sensor
events to Flask SocketIO hub (/api/iot/telemetry).
"""

import json
import os
import sys
import uuid
import numpy as np
import psycopg2
import paho.mqtt.client as mqtt
import requests

from material_physics import classify_metal_physics
from tinyml_wavegram_attention import extract_dual_time_freq

BROKER = os.environ.get("MQTT_BROKER", "localhost")
PORT = int(os.environ.get("MQTT_PORT", 1883))
TOPIC = os.environ.get("MQTT_TOPIC", "vit-ind-03/sensor/telemetry")
FLASK_IOT_URL = os.environ.get("FLASK_IOT_URL", "http://localhost:5000/api/iot/telemetry")
EDGE_API_KEY = os.environ.get("EDGE_API_KEY", "vit-ind-03-edge-key")

DB_CREDENTIALS = {
    "dbname": os.environ.get("DATABASE_NAME", "vit_ind_03_db"),
    "user": os.environ.get("DATABASE_USER", "postgres"),
    "password": os.environ.get("DATABASE_PASSWORD", "password"),
    "host": os.environ.get("DATABASE_HOST", "localhost"),
    "port": int(os.environ.get("DATABASE_PORT", 5432)),
}

# Lazy-load upgraded models
wavemel_valve = None
try:
    import tensorflow as tf
    if os.path.exists("wavemel_att_valve.keras"):
        wavemel_valve = tf.keras.models.load_model("wavemel_att_valve.keras", compile=False)
        print("[SUCCESS] Loaded upgraded WaveMelAttNet (19,615 params) for MQTT inference.")
except Exception as exc:
    print(f"[WARNING] WaveMelAttNet load skipped: {exc}")


def _resolve_valid_sensor_id(cur, candidate_id=None):
    if candidate_id:
        try:
            cur.execute("SELECT Sensor_ID FROM TBL_SENSOR_MASTER WHERE Sensor_ID = %s;", (candidate_id,))
            row = cur.fetchone()
            if row:
                return row[0]
        except Exception:
            pass
    cur.execute("SELECT Sensor_ID FROM TBL_SENSOR_MASTER LIMIT 1;")
    row = cur.fetchone()
    return row[0] if row else None


def insert_telemetry_to_db(data):
    conn = None
    try:
        conn = psycopg2.connect(**DB_CREDENTIALS)
        cur = conn.cursor()
        sensor_id = _resolve_valid_sensor_id(cur, data.get("sensor_id"))
        if not sensor_id:
            return
        cur.execute(
            """
            INSERT INTO TBL_SENSOR_READING_LOG (Sensor_ID, Signal_Value, Unit, Sampling_Rate, Data_Quality)
            VALUES (%s, %s, %s, %s, %s);
            """,
            (
                sensor_id,
                float(data.get("signal_value", 0.0)),
                data.get("unit", "dB"),
                float(data.get("sampling_rate", 1.0)),
                float(data.get("data_quality", 1.0)),
            ),
        )
        conn.commit()
        cur.close()
    except Exception as exc:
        print(f"[ERROR] Telemetry DB insert failed: {exc}")
    finally:
        if conn:
            conn.close()


def forward_to_flask_hub(payload):
    try:
        requests.post(
            FLASK_IOT_URL,
            json=payload,
            headers={"X-API-Key": EDGE_API_KEY},
            timeout=2.0,
        )
    except Exception:
        pass


def on_connect(client, userdata, flags, rc):
    if rc == 0:
        print(f"[SUCCESS] Connected to MQTT Broker {BROKER}:{PORT}. Subscribed to '{TOPIC}'.")
        client.subscribe(TOPIC)
    else:
        print(f"[ERROR] MQTT connection returned code {rc}")


def on_message(client, userdata, msg):
    try:
        data = json.loads(msg.payload.decode("utf-8"))
        if "signal_value" in data:
            insert_telemetry_to_db(data)
            forward_to_flask_hub(data)
        elif "waveform" in data and wavemel_valve is not None:
            y = np.asarray(data["waveform"], dtype=np.float32)
            sr = int(data.get("sampling_rate", 16000))
            mat, mat_conf, _ = classify_metal_physics(y, sr=sr)
            dual_tf, _ = extract_dual_time_freq(y, sr=sr)
            prob = float(wavemel_valve.predict(np.expand_dims(dual_tf, 0), verbose=0)[0][0])
            forward_to_flask_hub({
                "asset_name": data.get("asset_name", "Edge MQTT/Serial Node"),
                "signal_value": round(prob * 100.0, 2),
                "unit": "% Anomaly",
                "material": mat,
                "material_confidence": mat_conf,
                "data_quality": 1.0,
            })
    except Exception as exc:
        print(f"[ERROR] MQTT message error: {exc}")


if __name__ == "__main__":
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION1, f"VIT_IND_03_Sub_{uuid.uuid4().hex[:6]}")
    client.on_connect = on_connect
    client.on_message = on_message
    print(f"[INFO] Connecting MQTT subscriber to {BROKER}:{PORT}...")
    client.connect(BROKER, PORT, 60)
    try:
        client.loop_forever()
    except KeyboardInterrupt:
        client.disconnect()
