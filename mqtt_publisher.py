import paho.mqtt.client as mqtt
import time
import json
import random
import uuid
import numpy as np
from datetime import datetime

BROKER = "test.mosquitto.org" 
PORT = 1883
TOPIC = "vit-ind-03/sensor/telemetry"

def generate_telemetry(sensor_id):
    """Standard continuous dB readings"""
    return {
        "sensor_id": sensor_id,
        "timestamp": datetime.utcnow().isoformat(),
        "signal_value": round(random.uniform(40.0, 85.0), 2), 
        "unit": "dB",
        "sampling_rate": 1.0,
        "data_quality": round(random.uniform(0.95, 1.0), 3)
    }

def generate_acoustic_event(audio_id):
    """Simulates a heavy spectrogram payload being sent from the edge device when an impact occurs."""
    # Create a synthetic 128x400 spectrogram
    base_spectrogram = np.random.rand(128, 400).astype(float).tolist()
    
    return {
        "audio_id": audio_id,
        "timestamp": datetime.utcnow().isoformat(),
        "event_type": "impact_detected",
        "spectrogram": base_spectrogram
    }

def on_connect(client, userdata, flags, rc):
    if rc == 0:
        print("[SUCCESS] Successfully connected to MQTT Broker!")
    else:
        print(f"[ERROR] Failed to connect, return code {rc}")

client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION1, "IoT_Sensor_Edge_Sim_002")
client.on_connect = on_connect
client.connect(BROKER, PORT)
client.loop_start()

MOCK_SENSOR_ID = str(uuid.uuid4())
print(f"[INFO] Starting simulated telemetry stream for Sensor ID: {MOCK_SENSOR_ID}")

counter = 0
try:
    while True:
        # Every 5 loops (~10 seconds), simulate a major acoustic event!
        if counter % 5 == 0:
            print("\n[ALERT] Simulating an acoustic impact event (Sending spectrogram to AI Engine)...")
            mock_audio_id = str(uuid.uuid4())
            payload = generate_acoustic_event(mock_audio_id)
            client.publish(TOPIC, json.dumps(payload))
            print(f"[SENT] Acoustic Event Audio_ID: {mock_audio_id[:8]}...")
        else:
            # Otherwise, just send normal noise telemetry
            payload = generate_telemetry(MOCK_SENSOR_ID)
            client.publish(TOPIC, json.dumps(payload))
            print(f"[SENT] Telemetry: {payload['signal_value']} {payload['unit']}")
            
        counter += 1
        time.sleep(2) 
except KeyboardInterrupt:
    print("\n[INFO] Simulation stopped.")
finally:
    client.loop_stop()
    client.disconnect()
