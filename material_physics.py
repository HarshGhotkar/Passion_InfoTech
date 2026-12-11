"""
material_physics.py
===================
Physics-Informed Acoustic Resonance & Damping Metal Classifier.
Replaces mock_material_data.py random-noise classifier with deterministic
structural acoustics descriptors (Q-factor / exponential envelope decay tau,
fundamental spectral centroid, brass mid-band cluster 1.2-3.5 kHz, and high-band
ring energy 2.5-5.0 kHz) mapped via calibrated prototype softmax.
"""

import numpy as np
import scipy.signal
import librosa

METAL_CLASSES = ["Aluminum", "Brass", "Steel", "Cast_Iron"]

# Dimensionless acoustic resonance prototype vectors:
# [norm_centroid, mid_band_ratio, high_ring_ratio, decay_sustain, damping_q_norm]
METAL_PROTOTYPES = {
    "Aluminum": np.array([0.52, 0.36, 0.44, 0.72, 0.75], dtype=np.float32),   # Sustained light alloy ring
    "Brass": np.array([0.46, 0.58, 0.30, 0.62, 0.60], dtype=np.float32),      # Strong 1.2-3.5 kHz harmonic richness
    "Steel": np.array([0.62, 0.38, 0.54, 0.58, 0.68], dtype=np.float32),      # Crisp high-stiffness modal ring
    "Cast_Iron": np.array([0.28, 0.25, 0.18, 0.22, 0.24], dtype=np.float32),  # Graphite-damped low thud
}


def extract_metal_resonance_features(y, sr=16000):
    """Extracts 5 physics-grounded resonance & damping features from a waveform."""
    y = np.asarray(y, dtype=np.float32)
    if len(y) < 256 or np.max(np.abs(y)) < 1e-7:
        return np.array([0.45, 0.35, 0.40, 0.50, 0.50], dtype=np.float32), {
            "spectral_centroid_hz": 0.0,
            "decay_tau_s": 0.0,
            "q_factor_est": 1.0,
        }

    nyq = 0.5 * sr
    hi_cut = min(5000.0, nyq * 0.95)
    lo_cut = min(100.0, hi_cut * 0.4)
    b, a = scipy.signal.butter(4, [lo_cut / nyq, hi_cut / nyq], btype="band")
    y_f = scipy.signal.lfilter(b, a, y)
    y_norm = y_f / (np.max(np.abs(y_f)) + 1e-8)

    # 1. Power Spectrum (FFT) across modal bands
    n_fft = min(4096, max(512, 2 ** int(np.floor(np.log2(len(y_norm))))))
    freqs, psd = scipy.signal.welch(y_norm, fs=sr, nperseg=min(len(y_norm), 1024), nfft=n_fft)
    total_power = float(np.sum(psd) + 1e-12)
    centroid_hz = float(np.sum(freqs * psd) / total_power)
    norm_centroid = float(np.clip(centroid_hz / 4000.0, 0.0, 1.0))

    mid_mask = (freqs >= 1200.0) & (freqs <= 3500.0)
    high_mask = (freqs >= 2500.0) & (freqs <= 5000.0)
    mid_ratio = float(np.sum(psd[mid_mask]) / total_power)
    high_ratio = float(np.sum(psd[high_mask]) / total_power)

    # 2. Envelope Decay Sustain & Effective Q-Factor
    analytic = scipy.signal.hilbert(y_norm)
    env = np.abs(analytic)
    # Smooth envelope (~20 ms window)
    win = max(5, int(0.02 * sr))
    kernel = np.ones(win, dtype=np.float32) / win
    smooth_env = np.convolve(env, kernel, mode="same")

    peak_idx = int(np.argmax(smooth_env))
    post_peak = smooth_env[peak_idx:]
    if len(post_peak) > 10:
        half_thresh = 0.368 * float(post_peak[0] + 1e-8)  # 1/e decay constant tau
        below = np.where(post_peak <= half_thresh)[0]
        tau_samples = int(below[0]) if len(below) > 0 else len(post_peak)
        decay_tau_s = float(tau_samples / sr)
    else:
        decay_tau_s = 0.05

    # Ratio of ring tail energy to peak envelope (sustain)
    sustain = float(np.clip(np.mean(smooth_env) / (np.max(smooth_env) + 1e-8), 0.0, 1.0))
    # Approximate mechanical quality factor Q = pi * f0 * tau
    q_factor = float(np.clip(np.pi * max(200.0, centroid_hz) * decay_tau_s, 1.0, 400.0))
    q_norm = float(np.clip(np.log10(q_factor) / 2.6, 0.0, 1.0))

    feat_vec = np.array([norm_centroid, mid_ratio, high_ratio, sustain, q_norm], dtype=np.float32)
    return feat_vec, {
        "spectral_centroid_hz": round(centroid_hz, 1),
        "decay_tau_s": round(decay_tau_s, 4),
        "q_factor_est": round(q_factor, 2),
    }


def classify_metal_physics(y, sr=16000, temperature=0.14):
    """
    Classifies structural metal signature into (material, confidence, metrics)
    using resonance prototype distances and calibrated softmax.
    """
    vec, meta = extract_metal_resonance_features(y, sr=sr)
    dists = {m: float(np.linalg.norm(vec - proto)) for m, proto in METAL_PROTOTYPES.items()}
    logits = np.array([-dists[m] / temperature for m in METAL_CLASSES], dtype=np.float64)
    logits -= np.max(logits)
    probs = np.exp(logits)
    probs /= np.sum(probs)

    best_idx = int(np.argmax(probs))
    best_mat = METAL_CLASSES[best_idx]
    confidence = round(float(probs[best_idx]), 4)
    meta["method"] = "Physics Resonance & Damping Model"
    meta["class_probabilities"] = {m: round(float(p), 4) for m, p in zip(METAL_CLASSES, probs)}
    return best_mat, confidence, meta
