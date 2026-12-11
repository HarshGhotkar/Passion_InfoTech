"""
run_ieee_experiments.py
=======================
End-to-end training, quantization, and IEEE benchmarking suite for the 4
hardware-independent software upgrades across MIMII (6_dB_valve, 6_dB_pump):
  - Upgrade #2: TinyML WaveMelAttNet (FP32 + TFLite FP16/INT8) vs Legacy 12M CNN
  - Upgrade #4: First-Shot Normal-Only Mahalanobis ASD + Whitened Root-Cause Clustering
  - Upgrade #5: Split Conformal RUL Calibration & Empirical Coverage
  - Upgrade #6: Gradient-Free TTA + Sequential SPRT False-Alarm Suppression under SNR Shift
"""

import os
import sys
import glob
import json
import time
import pickle
import random
import numpy as np
import librosa
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import silhouette_score, davies_bouldin_score

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from tinyml_wavegram_attention import (
    TARGET_SAMPLE_RATE,
    extract_dual_time_freq,
    build_wavemel_att_net,
    build_legacy_cnn,
    export_tflite_models,
    predict_tflite_int8,
    save_attention_heatmap,
)
from first_shot_asd import (
    add_factory_noise_snr,
    extract_multispectral_vector,
    FirstShotMahalanobisASD,
    WhitenedRootCauseClusterer,
    evaluate_binary_asd,
)
from prognostic_engine import calibrate_conformal_rul
from alert_dispatcher import AdaptiveTTACalibrator, SequentialSPRTGate

SEED = 42
np.random.seed(SEED)
random.seed(SEED)
tf.random.set_seed(SEED)

RESULTS_DIR = "benchmark_artifacts"
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(os.path.join("static", "attentions"), exist_ok=True)


def collect_machine_files(machine_dir, max_normal=700):
    """Collects all abnormal files and a stratified balanced set of normal files across all machine IDs."""
    rng = random.Random(SEED)
    ab_files = sorted(glob.glob(f"{machine_dir}/**/abnormal/*.wav", recursive=True))
    norm_all = sorted(glob.glob(f"{machine_dir}/**/normal/*.wav", recursive=True))

    # Sample normal files proportionally per machine ID
    by_id = {}
    for p in norm_all:
        parts = p.replace("\\", "/").split("/")
        mid = next((x for x in parts if x.startswith("id_")), "id_00")
        by_id.setdefault(mid, []).append(p)

    per_id = max(50, max_normal // max(1, len(by_id)))
    norm_sel = []
    for mid, files in sorted(by_id.items()):
        rng.shuffle(files)
        norm_sel.extend(files[:per_id])

    records = []
    for p in norm_sel:
        mid = next((x for x in p.replace("\\", "/").split("/") if x.startswith("id_")), "id_00")
        records.append((p, 0, mid))
    for p in ab_files:
        mid = next((x for x in p.replace("\\", "/").split("/") if x.startswith("id_")), "id_00")
        records.append((p, 1, mid))

    rng.shuffle(records)
    return records


def _process_one_record(args):
    idx, path, label, mid, snr_shift_db = args
    rng = np.random.default_rng(SEED + idx)
    sig, sr = librosa.load(path, sr=TARGET_SAMPLE_RATE)
    if snr_shift_db is not None:
        sig = add_factory_noise_snr(sig, snr_shift_db, rng=rng)
    dual_tf, log_mel = extract_dual_time_freq(sig, sr)
    ms_vec = extract_multispectral_vector(sig, sr)
    mfcc_13 = np.mean(librosa.feature.mfcc(y=sig, sr=sr, n_mfcc=13), axis=1)
    return dual_tf, ms_vec, mfcc_13, label, mid, log_mel


def extract_dataset_features(records, snr_shift_db=None, cache_tag=None):
    """Extracts features in parallel and optionally caches to .npz for fast reproducibility."""
    from concurrent.futures import ThreadPoolExecutor

    if cache_tag:
        cache_path = os.path.join(RESULTS_DIR, f"cache_{cache_tag}.npz")
        if os.path.exists(cache_path):
            print(f"[CACHE] Loading cached features from {cache_path}")
            d = np.load(cache_path, allow_pickle=False)
            return d["X_tf"], d["X_ms"], d["X_mfcc13"], d["y"], d["mids"], d["log_mels"]

    tasks = [(idx, path, label, mid, snr_shift_db) for idx, (path, label, mid) in enumerate(records)]
    X_tf, X_ms, X_mfcc13, y, mids, raw_log_mels = [], [], [], [], [], []
    with ThreadPoolExecutor(max_workers=6) as ex:
        for idx, res in enumerate(ex.map(_process_one_record, tasks)):
            dual_tf, ms_vec, mfcc_13, label, mid, log_mel = res
            X_tf.append(dual_tf)
            X_ms.append(ms_vec)
            X_mfcc13.append(mfcc_13)
            y.append(label)
            mids.append(mid)
            raw_log_mels.append(log_mel[:, :313].astype(np.float32))
            if (idx + 1) % 300 == 0:
                print(f"  Processed {idx + 1}/{len(records)} files...", flush=True)

    arr_tf = np.array(X_tf, dtype=np.float32)
    arr_ms = np.array(X_ms, dtype=np.float32)
    arr_m13 = np.array(X_mfcc13, dtype=np.float32)
    arr_y = np.array(y, dtype=np.int32)
    arr_mids = np.array(mids)
    arr_lm = np.array(raw_log_mels, dtype=np.float32)

    if cache_tag:
        cache_path = os.path.join(RESULTS_DIR, f"cache_{cache_tag}.npz")
        np.savez_compressed(cache_path, X_tf=arr_tf, X_ms=arr_ms, X_mfcc13=arr_m13, y=arr_y, mids=arr_mids, log_mels=arr_lm)
        print(f"[CACHE] Saved {cache_path}")

    return arr_tf, arr_ms, arr_m13, arr_y, arr_mids, arr_lm


def benchmark_legacy_cnn_footprint():
    """Measures exact parameter count & saved size of the legacy Flatten() CNN."""
    legacy = build_legacy_cnn(input_shape=(128, 400, 1))
    params = int(legacy.count_params())
    tmp_path = os.path.join(RESULTS_DIR, "_tmp_legacy_check.h5")
    legacy.save(tmp_path)
    size_bytes = os.path.getsize(tmp_path)
    os.remove(tmp_path)
    return params, size_bytes


def run_sprt_false_alarm_benchmark(probs_normal_noisy, probs_abnormal_noisy):
    """Compares raw static thresholding (0.50) vs TTA+SPRT sequential confirmation under noisy streams."""
    # Stream 1: 120 noisy normal samples (check False Alarm Rate)
    raw_fp = int(np.sum(probs_normal_noisy >= 0.50))
    far_raw = raw_fp / max(1, len(probs_normal_noisy))

    tta = AdaptiveTTACalibrator()
    sprt = SequentialSPRTGate()
    sprt_fp = 0
    for p in probs_normal_noisy:
        adapted, _, _ = tta.update_and_adapt_score("stream_norm", float(p), is_hard_anomaly=(p > 0.85))
        confirmed, _, _ = sprt.step("stream_norm", adapted)
        if confirmed:
            sprt_fp += 1
            sprt.reset("stream_norm")
    far_sprt = sprt_fp / max(1, len(probs_normal_noisy))

    # Stream 2: Fault onset after 20 normal samples -> measure detection delay (samples to confirm)
    tta2 = AdaptiveTTACalibrator()
    sprt2 = SequentialSPRTGate()
    for p in probs_normal_noisy[:20]:
        ad, _, _ = tta2.update_and_adapt_score("stream_onset", float(p))
        sprt2.step("stream_onset", ad)
    delay = None
    for idx, p in enumerate(probs_abnormal_noisy[:20]):
        ad, _, _ = tta2.update_and_adapt_score("stream_onset", float(p), is_hard_anomaly=(p > 0.85))
        confirmed, _, _ = sprt2.step("stream_onset", ad)
        if confirmed:
            delay = idx + 1
            break

    return {
        "static_threshold_far": round(far_raw, 4),
        "tta_sprt_far": round(far_sprt, 4),
        "sprt_detection_delay_frames": delay if delay is not None else -1,
    }


def run_machine_suite(machine_name, machine_dir):
    print(f"\n{'=' * 70}\nRUNNING IEEE BENCHMARK SUITE: {machine_name.upper()} ({machine_dir})\n{'=' * 70}")
    records = collect_machine_files(machine_dir, max_normal=700)
    print(f"[DATA] Selected {len(records)} balanced files across machine IDs.")

    t0 = time.perf_counter()
    X_tf, X_ms, X_mfcc13, y, mids, log_mels = extract_dataset_features(records, cache_tag=f"{machine_name}_6db")
    print(f"[DSP] Feature extraction finished in {time.perf_counter() - t0:.1f}s | Tensor shape: {X_tf.shape}", flush=True)

    indices = np.arange(len(y))
    idx_train, idx_test = train_test_split(indices, test_size=0.25, random_state=SEED, stratify=y)

    # ------------------------------------------------------------------
    # 1. TinyML WaveMelAttNet (FP32 + FP16/INT8 TFLite)
    # ------------------------------------------------------------------
    clf_model, att_model = build_wavemel_att_net(input_shape=X_tf.shape[1:])
    clf_model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1.5e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    n_params = int(clf_model.count_params())
    print(f"[MODEL] WaveMelAttNet parameters: {n_params:,}", flush=True)

    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5),
    ]
    t_train = time.perf_counter()
    clf_model.fit(
        X_tf[idx_train],
        y[idx_train],
        epochs=22,
        batch_size=24,
        validation_split=0.15,
        callbacks=callbacks,
        verbose=1,
    )
    train_sec = round(time.perf_counter() - t_train, 2)

    keras_path = f"wavemel_att_{machine_name}.keras"
    clf_model.save(keras_path)
    keras_size = os.path.getsize(keras_path)

    # Measure FP32 latency and predictions
    t_inf0 = time.perf_counter()
    probs_fp32 = clf_model.predict(X_tf[idx_test], batch_size=1, verbose=0).flatten()
    fp32_latency_ms = round(((time.perf_counter() - t_inf0) * 1000.0) / len(idx_test), 2)
    fp32_metrics = evaluate_binary_asd(y[idx_test], probs_fp32, threshold=0.50)

    # Export & benchmark TFLite FP16 + INT8
    tflite_info = export_tflite_models(clf_model, X_tf[idx_train], f"wavemel_att_{machine_name}")
    interp = tf.lite.Interpreter(model_path=tflite_info["int8_path"])
    interp.allocate_tensors()
    probs_int8, int8_latency_ms = predict_tflite_int8(interp, X_tf[idx_test])
    int8_metrics = evaluate_binary_asd(y[idx_test], probs_int8, threshold=0.50)

    # Save 1 normal and 1 abnormal Attention Heatmap for XAI verification
    ab_test_idxs = [i for i in idx_test if y[i] == 1]
    norm_test_idxs = [i for i in idx_test if y[i] == 0]
    if ab_test_idxs:
        i_ab = ab_test_idxs[0]
        p_ab, att_ab = att_model.predict(X_tf[i_ab : i_ab + 1], verbose=0)
        save_attention_heatmap(
            log_mels[i_ab],
            att_ab[0],
            os.path.join("static", "attentions", f"xai_{machine_name}_abnormal.png"),
            title=f"XAI Attention ({machine_name} Anomaly, P={float(p_ab[0][0]):.2f})",
        )
    if norm_test_idxs:
        i_nm = norm_test_idxs[0]
        p_nm, att_nm = att_model.predict(X_tf[i_nm : i_nm + 1], verbose=0)
        save_attention_heatmap(
            log_mels[i_nm],
            att_nm[0],
            os.path.join("static", "attentions", f"xai_{machine_name}_normal.png"),
            title=f"XAI Attention ({machine_name} Normal, P={float(p_nm[0][0]):.2f})",
        )

    # ------------------------------------------------------------------
    # 2. First-Shot Unsupervised ASD (Normal-Only Training!)
    # ------------------------------------------------------------------
    train_norm_mask = y[idx_train] == 0
    fs_asd = FirstShotMahalanobisASD(pca_variance=0.95)
    fs_asd.fit(X_ms[idx_train][train_norm_mask], domain_ids=mids[idx_train][train_norm_mask])
    fs_probs_test = fs_asd.predict_anomaly_prob(X_ms[idx_test])
    fs_metrics = evaluate_binary_asd(y[idx_test], fs_probs_test, threshold=0.50)

    fs_path = f"first_shot_asd_{machine_name}.pkl"
    with open(fs_path, "wb") as f:
        pickle.dump(fs_asd, f)

    # Cross-ID Leave-One-Machine-ID-Out Generalization (Train on id_00,02,04 -> Blind Test unseen id_06)
    unseen_id = "id_06"
    seen_norm_mask = (y == 0) & (mids != unseen_id)
    unseen_mask = mids == unseen_id
    fs_cross = FirstShotMahalanobisASD(pca_variance=0.95).fit(
        X_ms[seen_norm_mask], domain_ids=mids[seen_norm_mask]
    )
    cross_id_metrics = evaluate_binary_asd(y[unseen_mask], fs_cross.predict_anomaly_prob(X_ms[unseen_mask]))

    # ------------------------------------------------------------------
    # 3. Whitened Root-Cause Clustering vs Legacy Unstandardized MFCC[0..12]
    # ------------------------------------------------------------------
    ab_all_mask = y == 1
    from sklearn.cluster import KMeans
    legacy_km = KMeans(n_clusters=3, random_state=SEED, n_init=10).fit(X_mfcc13[ab_all_mask])
    legacy_sil = float(silhouette_score(X_mfcc13[ab_all_mask], legacy_km.labels_))
    legacy_dbi = float(davies_bouldin_score(X_mfcc13[ab_all_mask], legacy_km.labels_))

    whitened_clusterer = WhitenedRootCauseClusterer(n_clusters=3, pca_dims=12).fit(X_ms[ab_all_mask])
    whitened_clusterer.save(f"whitened_diagnostic_{machine_name}.pkl")

    # ------------------------------------------------------------------
    # 4. SNR Stress Test (+6 dB clean -> 0 dB -> -6 dB) on Test Subset
    # ------------------------------------------------------------------
    snr_stress = {"+6dB_clean": {"wavemel": fp32_metrics, "first_shot": fs_metrics}}
    test_records = [records[i] for i in idx_test]
    sprt_summary = {}

    for snr_db in [0, -6]:
        print(f"  [STRESS] Evaluating {machine_name} at {snr_db} dB SNR...", flush=True)
        X_tf_s, X_ms_s, _, y_s, _, _ = extract_dataset_features(test_records, snr_shift_db=snr_db, cache_tag=f"{machine_name}_test_{snr_db}db")
        p_wm_s = clf_model.predict(X_tf_s, batch_size=32, verbose=0).flatten()
        p_fs_s = fs_asd.predict_anomaly_prob(X_ms_s)
        snr_stress[f"{snr_db}dB"] = {
            "wavemel": evaluate_binary_asd(y_s, p_wm_s, threshold=0.50),
            "first_shot": evaluate_binary_asd(y_s, p_fs_s, threshold=0.50),
        }
        if snr_db == -6:
            sprt_summary = run_sprt_false_alarm_benchmark(p_wm_s[y_s == 0], p_wm_s[y_s == 1])

    return {
        "dataset_counts": {
            "total_selected": len(records),
            "train_samples": len(idx_train),
            "test_samples": len(idx_test),
            "abnormal_samples": int(np.sum(y == 1)),
        },
        "wavemel_att_fp32": {
            "params": n_params,
            "model_bytes": keras_size,
            "train_seconds": train_sec,
            "latency_ms": fp32_latency_ms,
            "metrics": fp32_metrics,
        },
        "wavemel_att_int8_tflite": {
            "model_bytes": tflite_info["int8_bytes"],
            "fp16_bytes": tflite_info["fp16_bytes"],
            "latency_ms": round(int8_latency_ms, 2),
            "metrics": int8_metrics,
        },
        "first_shot_mahalanobis_asd": {
            "in_distribution_metrics": fs_metrics,
            "unseen_id06_generalization": cross_id_metrics,
        },
        "clustering_comparison": {
            "legacy_unstandardized_mfcc_silhouette": round(legacy_sil, 4),
            "legacy_unstandardized_mfcc_davies_bouldin": round(legacy_dbi, 4),
            "whitened_multispectral": whitened_clusterer.metrics,
            "cluster_to_fault_mapping": whitened_clusterer.cluster_to_fault,
        },
        "snr_stress_test": snr_stress,
        "sprt_tta_at_minus6dB": sprt_summary,
    }


def main():
    legacy_params, legacy_bytes = benchmark_legacy_cnn_footprint()
    conformal_calib = calibrate_conformal_rul()

    report = {
        "legacy_cnn_footprint": {
            "params": legacy_params,
            "model_bytes": legacy_bytes,
        },
        "conformal_rul_calibration": conformal_calib,
        "machines": {},
    }

    for m_name, m_dir in [("valve", "6_dB_valve"), ("pump", "6_dB_pump")]:
        if os.path.exists(m_dir):
            report["machines"][m_name] = run_machine_suite(m_name, m_dir)

    out_json = "ieee_benchmark_results.json"
    with open(out_json, "w") as f:
        json.dump(report, f, indent=2)

    print("\n" + "=" * 70)
    print("ALL IEEE BENCHMARK EXPERIMENTS COMPLETE! Saved:", out_json)
    print("=" * 70)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
