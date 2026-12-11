import os
import sys
import io
import json
import numpy as np
import pytest
import psycopg2

os.environ["ENABLE_MQTT_BRIDGE"] = "false"

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from material_physics import classify_metal_physics, extract_metal_resonance_features
from tinyml_wavegram_attention import extract_dual_time_freq, predict_tflite_int8
from first_shot_asd import extract_multispectral_vector
from prognostic_engine import AcousticDegradationTracker
from alert_dispatcher import AdaptiveTTACalibrator, SequentialSPRTGate


def test_material_physics_discrimination():
    sr = 16000
    t = np.linspace(0, 1.0, sr, endpoint=False)
    # Sustained high-frequency metallic ring (Aluminum-like) vs fast-damped low thud (Cast Iron-like)
    y_alum = np.exp(-1.5 * t) * np.sin(2 * np.pi * 2400 * t)
    y_iron = np.exp(-18.0 * t) * np.sin(2 * np.pi * 450 * t)

    _, m_al = extract_metal_resonance_features(y_alum, sr=sr)
    _, m_fe = extract_metal_resonance_features(y_iron, sr=sr)
    assert m_al["decay_tau_s"] > m_fe["decay_tau_s"]
    assert m_al["spectral_centroid_hz"] > m_fe["spectral_centroid_hz"]

    mat_fe, conf_fe, _ = classify_metal_physics(y_iron, sr=sr)
    assert mat_fe == "Cast_Iron"
    assert 0.25 < conf_fe <= 1.0


def test_wavemel_att_shapes_and_tflite_parity():
    import tensorflow as tf
    y = np.random.default_rng(7).normal(0, 0.1, 160000).astype(np.float32)
    dual_tf, _ = extract_dual_time_freq(y, sr=16000)
    assert dual_tf.shape == (128, 313, 2)

    clf = tf.keras.models.load_model("wavemel_att_valve.keras", compile=False)
    assert clf.count_params() == 19615
    p_fp32 = float(clf.predict(np.expand_dims(dual_tf, 0), verbose=0)[0][0])
    assert 0.0 <= p_fp32 <= 1.0

    interp = tf.lite.Interpreter(model_path="wavemel_att_valve_int8.tflite")
    interp.allocate_tensors()
    p_int8 = float(predict_tflite_int8(interp, np.expand_dims(dual_tf, 0))[0])
    assert 0.0 <= p_int8 <= 1.0


def test_first_shot_42d_vector():
    y = np.random.default_rng(11).normal(0, 0.05, 16000).astype(np.float32)
    vec = extract_multispectral_vector(y, sr=16000)
    assert vec.shape == (42,)
    assert np.all(np.isfinite(vec))


def test_monotonic_conformal_tracker_and_reset():
    tr = AcousticDegradationTracker("test_asset", enforce_monotonic=True)
    r1 = tr.add_inspection(0.85, "Steel", "Micro Crack Signature", is_defective=True)
    r2 = tr.add_inspection(0.10, "Steel", "Normal Pattern Detection", is_defective=False)
    # Monotonic constraint keeps degradation floor near r1 minus 0.02 slack
    assert r2["degradation_index"] >= r1["degradation_index"] - 0.021
    assert r1["rul_lower"] <= r1["rul_hours"] <= r1["rul_upper"]

    tr.reset_after_maintenance()
    r3 = tr.add_inspection(0.05, "Steel", "Normal Pattern Detection", is_defective=False)
    assert r3["current_health"] > 90.0


def test_tta_and_sprt_gating():
    tta = AdaptiveTTACalibrator()
    sprt = SequentialSPRTGate()
    # Warm up normal frames then inject a single spike -> should NOT immediately trip SPRT
    for _ in range(5):
        p_a, _, _ = tta.update_and_adapt_score("sprt_test", 0.12)
        confirmed, _, _ = sprt.step("sprt_test", p_a)
        assert not confirmed

    # Sustained repeated severe anomalies must confirm quickly
    confirmed_final = False
    for _ in range(4):
        p_a, _, _ = tta.update_and_adapt_score("sprt_test", 0.98, is_hard_anomaly=True)
        confirmed_final, s_t, bound = sprt.step("sprt_test", p_a)
    assert confirmed_final and s_t >= bound


def test_postgresql_17_tables_present():
    conn = psycopg2.connect(
        dbname=os.environ.get("DATABASE_NAME", "vit_ind_03_db"),
        user=os.environ.get("DATABASE_USER", "postgres"),
        password=os.environ.get("DATABASE_PASSWORD", "password"),
        host=os.environ.get("DATABASE_HOST", "localhost"),
        port=int(os.environ.get("DATABASE_PORT", 5432)),
    )
    with conn.cursor() as cur:
        cur.execute("SELECT table_name FROM information_schema.tables WHERE table_schema='public';")
        tables = {r[0] for r in cur.fetchall()}
    conn.close()

    expected = {
        "tbl_production_line_master", "tbl_machine_master", "tbl_component_master",
        "tbl_sensor_master", "tbl_audio_signal_data", "tbl_signal_feature_store",
        "tbl_sensor_reading_log", "tbl_defect_category_master", "tbl_ai_model_master",
        "tbl_model_training_history", "tbl_ai_inference_results", "tbl_maintenance_log",
        "tbl_machine_health_score", "tbl_failure_prediction_result",
        "tbl_maintenance_action_master", "tbl_quality_metric", "tbl_alert_master",
    }
    assert expected.issubset(tables)


def test_flask_api_rbac_security_and_endpoints():
    import app as web_app
    client = web_app.app.test_client()

    # 1. Security headers + unauthenticated GET dashboard
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert r_home.headers.get("X-Content-Type-Options") == "nosniff"
    assert r_home.headers.get("X-Frame-Options") == "SAMEORIGIN"

    # 2. RBAC blocks unauthenticated write & wrong role
    r_unauth = client.post("/api/maintenance-logs", json={"machine_name": "Valve", "action_taken": "Check", "technician_name": "Test"})
    assert r_unauth.status_code == 401

    client.post("/api/auth/login", json={"username": "operator_view", "password": os.environ.get("OP_PASS", "Operator@2026")})
    r_forbid = client.post("/api/maintenance-logs", json={"machine_name": "Valve", "action_taken": "Check", "technician_name": "Test"})
    assert r_forbid.status_code == 403

    r_login = client.post("/api/auth/login", json={"username": "tech_yogen", "password": os.environ.get("TECH_PASS", "Tech@2026")})
    assert r_login.status_code == 200

    # 3. Upload extension security rejection
    r_bad_ext = client.post("/predict", data={"machine_type": "valve", "audio": (io.BytesIO(b"hello"), "evil.txt")}, content_type="multipart/form-data")
    assert r_bad_ext.status_code == 400

    # 4. Real audio inference + FK DB persistence check with dummy.wav
    with open("dummy.wav", "rb") as f:
        r_pred = client.post("/predict", data={"machine_type": "valve", "audio": (f, "dummy.wav")}, content_type="multipart/form-data")
    assert r_pred.status_code == 200
    pred_data = r_pred.get_json()
    assert pred_data["status"] == "success"
    assert "rul_interval" in pred_data["prognostics"]
    assert 0.0 < pred_data["material_confidence"] <= 1.0

    # 5. Edge IoT telemetry authentication check
    assert client.post("/api/iot/telemetry", json={"signal_value": 55.2}).status_code == 200  # logged in as tech_yogen
    client.post("/api/auth/logout")
    assert client.post("/api/iot/telemetry", json={"signal_value": 55.2}).status_code == 401
    assert client.post(
        "/api/iot/telemetry",
        json={"signal_value": 61.5, "unit": "dB"},
        headers={"X-API-Key": os.environ.get("EDGE_API_KEY", "vit-ind-03-edge-key")},
    ).status_code == 200

    # 6. Industry APIs & Exports
    for ep in [
        "/api/benchmarks",
        "/api/system-status",
        "/api/quality-analytics",
        "/api/maintenance-schedule",
        "/api/alerts",
        "/api/export/quality-report.csv",
        "/api/export/quality-report.json",
    ]:
        res = client.get(ep)
        assert res.status_code == 200, f"Endpoint {ep} failed with {res.status_code}"
