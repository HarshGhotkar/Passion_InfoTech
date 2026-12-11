"""
tinyml_wavegram_attention.py
============================
Software Upgrade #2: Lightweight Dual-View Time-Frequency Attention TinyML Backbone
(WaveMelAttNet) + TFLite FP16/INT8 Quantization + Explainable Attention Attribution.

Addresses:
- 12.06M-parameter Flatten()+Dense bloat in legacy train_model.py / train_pump_model.py
- Lack of explainable time-frequency fault localization
- Real-world edge deployment memory & latency budgets
"""

import os
import time
import numpy as np
import scipy.signal
import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models

TARGET_SAMPLE_RATE = 16000
TARGET_TIME_STEPS = 313  # Exact STFT frame count for 10s @ 16kHz, hop=512
N_MELS = 128


def bandpass_filter(data, sr=TARGET_SAMPLE_RATE, lowcut=100.0, highcut=5000.0, order=5):
    nyq = 0.5 * sr
    eff_high = min(highcut, nyq * 0.95)
    eff_low = min(lowcut, eff_high * 0.5)
    if eff_low <= 0 or eff_high >= nyq or eff_low >= eff_high:
        return data
    b, a = scipy.signal.butter(order, [eff_low / nyq, eff_high / nyq], btype="band")
    return scipy.signal.lfilter(b, a, data)


def extract_dual_time_freq(y, sr=TARGET_SAMPLE_RATE, target_steps=TARGET_TIME_STEPS):
    """
    Extracts a standardized 2-channel Time-Frequency tensor (128, 313, 2):
      - Channel 0: Normalized 128-band Log-Mel Spectrogram (captures steady tonal/harmonic structure)
      - Channel 1: Normalized Spectral-Temporal Delta / Transient Energy Map (captures micro-crack impulses)
    """
    y_filt = bandpass_filter(y, sr)
    mel = librosa.feature.melspectrogram(
        y=y_filt, sr=sr, n_mels=N_MELS, n_fft=1024, hop_length=512, window="hann"
    )
    log_mel = librosa.power_to_db(mel, ref=np.max)

    # Temporal first-difference (transient impulse / flux cue across time frames)
    delta_mel = librosa.feature.delta(log_mel, width=5)

    def _pad_or_crop(mat):
        t = mat.shape[1]
        if t < target_steps:
            mat = np.pad(mat, ((0, 0), (0, target_steps - t)), mode="constant", constant_values=np.min(mat))
        elif t > target_steps:
            mat = mat[:, :target_steps]
        # Per-sample zero-mean unit-variance normalization for domain-shift robustness
        mu = np.mean(mat)
        sigma = np.std(mat) + 1e-6
        return ((mat - mu) / sigma).astype(np.float32)

    ch0 = _pad_or_crop(log_mel)
    ch1 = _pad_or_crop(delta_mel)
    return np.stack([ch0, ch1], axis=-1), log_mel


def build_wavemel_att_net(input_shape=(N_MELS, TARGET_TIME_STEPS, 2)):
    """
    Lightweight Dual-View Separable-Conv + Time-Frequency Attention TinyML Network.
    Target footprint: ~48k parameters (< 200 KB in INT8 TFLite) vs 12.06M in legacy CNN.
    Returns:
      - clf_model: predicts defect probability [0, 1]
      - att_model: outputs spatial time-frequency attention map H_att (128, 313, 2) for XAI
    """
    inputs = layers.Input(shape=input_shape, name="tf_dual_input")

    # 1. Explainable Time-Frequency Attention Module f_ATT (inspired by Neri & Carli, 2024)
    att = layers.SeparableConv2D(16, (3, 3), padding="same", activation="relu", name="att_sep1")(inputs)
    att = layers.SeparableConv2D(32, (3, 3), padding="same", activation="relu", name="att_sep2")(att)
    att_map = layers.Conv2D(input_shape[-1], (1, 1), padding="same", activation="sigmoid", name="att_map")(att)

    weighted = layers.Multiply(name="att_weighted")([inputs, att_map])

    # 2. Compact Depthwise-Separable Feature Pyramid (TinyML friendly)
    x = layers.SeparableConv2D(24, (3, 3), padding="same", use_bias=False, name="sep_b1")(weighted)
    x = layers.BatchNormalization(momentum=0.8)(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D((2, 2))(x)

    x = layers.SeparableConv2D(48, (3, 3), padding="same", use_bias=False, name="sep_b2")(x)
    x = layers.BatchNormalization(momentum=0.8)(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D((2, 2))(x)

    x = layers.SeparableConv2D(64, (3, 3), padding="same", use_bias=False, name="sep_b3")(x)
    x = layers.BatchNormalization(momentum=0.8)(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D((2, 2))(x)

    x = layers.SeparableConv2D(96, (3, 3), padding="same", use_bias=False, name="sep_b4")(x)
    x = layers.BatchNormalization(momentum=0.8)(x)
    x = layers.ReLU()(x)

    # Global Average + Global Max pooling preserves both sustained energy and localized crack spikes
    gap = layers.GlobalAveragePooling2D()(x)
    gmp = layers.GlobalMaxPooling2D()(x)
    feat = layers.Concatenate()([gap, gmp])

    feat = layers.Dropout(0.25)(feat)
    feat = layers.Dense(32, activation="relu", name="head_dense")(feat)
    outputs = layers.Dense(1, activation="sigmoid", name="defect_prob")(feat)

    clf_model = models.Model(inputs=inputs, outputs=outputs, name="WaveMelAttNet")
    att_model = models.Model(inputs=inputs, outputs=[outputs, att_map], name="WaveMelAttNet_XAI")
    return clf_model, att_model


def build_legacy_cnn(input_shape=(128, 400, 1)):
    """Exact legacy CNN architecture from train_pump_model.py for fair parameter/latency comparison."""
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation="relu", input_shape=input_shape),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(1, activation="sigmoid"),
    ])
    return model


def export_tflite_models(keras_model, X_calib, base_path):
    """
    Exports both FP16 and Full-Integer INT8 TFLite models and returns their byte sizes.
    """
    results = {}

    # FP16
    conv_fp16 = tf.lite.TFLiteConverter.from_keras_model(keras_model)
    conv_fp16.optimizations = [tf.lite.Optimize.DEFAULT]
    conv_fp16.target_spec.supported_types = [tf.float16]
    tflite_fp16 = conv_fp16.convert()
    fp16_path = f"{base_path}_fp16.tflite"
    with open(fp16_path, "wb") as f:
        f.write(tflite_fp16)
    results["fp16_path"] = fp16_path
    results["fp16_bytes"] = len(tflite_fp16)

    # Full INT8
    def representative_dataset():
        for i in range(min(100, len(X_calib))):
            yield [X_calib[i : i + 1].astype(np.float32)]

    conv_int8 = tf.lite.TFLiteConverter.from_keras_model(keras_model)
    conv_int8.optimizations = [tf.lite.Optimize.DEFAULT]
    conv_int8.representative_dataset = representative_dataset
    conv_int8.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv_int8.inference_input_type = tf.int8
    conv_int8.inference_output_type = tf.int8
    tflite_int8 = conv_int8.convert()
    int8_path = f"{base_path}_int8.tflite"
    with open(int8_path, "wb") as f:
        f.write(tflite_int8)
    results["int8_path"] = int8_path
    results["int8_bytes"] = len(tflite_int8)
    return results


def predict_tflite_int8(interpreter, X):
    """Runs quantized INT8 inference using an already-allocated TFLite interpreter."""
    in_det = interpreter.get_input_details()[0]
    out_det = interpreter.get_output_details()[0]
    in_scale, in_zero = in_det["quantization"]
    out_scale, out_zero = out_det["quantization"]

    preds = []
    latencies_ms = []
    for i in range(len(X)):
        sample = X[i : i + 1].astype(np.float32)
        q_in = np.clip(np.round(sample / in_scale + in_zero), -128, 127).astype(np.int8)
        t0 = time.perf_counter()
        interpreter.set_tensor(in_det["index"], q_in)
        interpreter.invoke()
        q_out = interpreter.get_tensor(out_det["index"])
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        val = (float(q_out[0][0]) - out_zero) * out_scale
        preds.append(np.clip(val, 0.0, 1.0))
    return np.array(preds, dtype=np.float32), float(np.mean(latencies_ms))


def save_attention_heatmap(log_mel, att_map, out_path, title="Log-Mel + Time-Frequency Attention"):
    """Saves side-by-side Log-Mel spectrogram and learned Attention attribution map."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    # att_map shape: (128, 313, 2) -> average over 2 channels
    att_2d = np.mean(att_map, axis=-1)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    im0 = axes[0].imshow(log_mel[:, :TARGET_TIME_STEPS], aspect="auto", origin="lower", cmap="magma")
    axes[0].set_title("Bandpass Log-Mel Spectrogram")
    axes[0].set_xlabel("Time Frame (512-hop)")
    axes[0].set_ylabel("Mel Frequency Bin")
    fig.colorbar(im0, ax=axes[0], format="%+2.0f dB")

    im1 = axes[1].imshow(att_2d, aspect="auto", origin="lower", cmap="viridis", vmin=0.0, vmax=1.0)
    axes[1].set_title(title)
    axes[1].set_xlabel("Time Frame (512-hop)")
    axes[1].set_ylabel("Mel Frequency Bin")
    fig.colorbar(im1, ax=axes[1], label="Attention Weight")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
