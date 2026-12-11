"""
alert_dispatcher.py
===================
Software Upgrade #6: Gradient-Free Test-Time Adaptation (TTA) + Sequential
Probability Ratio Test (SPRT) Drift & False-Alarm Suppression Gate.

Addresses:
- Non-stationary factory noise shifts (+6 dB -> 0 dB -> -6 dB) causing false alarms
- Single-frame outlier spikes triggering spurious E-Stop advisories
"""

import os
import sys
import time
import math
import json
from datetime import datetime, timezone
from collections import deque
import requests

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ALERT_COOLDOWN_SECONDS = 45
_last_alert_timestamps = {}
ALERT_WEBHOOK_URL = os.environ.get("ALERT_WEBHOOK_URL", "")


class AdaptiveTTACalibrator:
    """
    Gradient-Free Test-Time Adaptation (TTA):
    Tracks running baseline mean & std of anomaly scores per asset using an
    Exponential Moving Average over non-critical frames, adapting thresholds
    when ambient shop-floor SNR drifts.
    """

    def __init__(self, momentum=0.08, warmup=5):
        self.momentum = momentum
        self.warmup = warmup
        self.states = {}  # asset -> {'mean': float, 'var': float, 'count': int}

    def update_and_adapt_score(self, asset_name, raw_prob, is_hard_anomaly=False):
        st = self.states.setdefault(asset_name, {"mean": 0.15, "var": 0.02, "count": 0})
        st["count"] += 1

        # Only adapt baseline statistics on frames below hard anomaly saturation
        if not is_hard_anomaly and raw_prob < 0.70:
            m = self.momentum if st["count"] > self.warmup else 0.25
            delta = raw_prob - st["mean"]
            st["mean"] = (1.0 - m) * st["mean"] + m * raw_prob
            st["var"] = (1.0 - m) * st["var"] + m * (delta ** 2)

        std = math.sqrt(max(st["var"], 1e-4))
        z_score = (raw_prob - st["mean"]) / std
        # Mild adaptive centering: keeps raw prob anchored while penalizing persistent noise floor shift
        adapted_prob = float(max(0.0, min(1.0, 0.75 * raw_prob + 0.25 * (1.0 / (1.0 + math.exp(-0.9 * (z_score - 2.0)))))))
        return adapted_prob, round(st["mean"], 4), round(z_score, 3)


class SequentialSPRTGate:
    """
    Wald's Sequential Probability Ratio Test (SPRT) / Cumulative Log-Likelihood Gate.
    Suppresses isolated noisy spikes while rapidly confirming persistent faults.
    """

    def __init__(self, p0=0.20, p1=0.78, alpha_fp=0.02, beta_fn=0.05):
        self.p0 = p0
        self.p1 = p1
        self.upper_bound = math.log((1.0 - beta_fn) / alpha_fp)
        self.llr_states = {}  # asset -> cumulative log-likelihood ratio S_t

    def step(self, asset_name, prob):
        p = max(1e-4, min(1.0 - 1e-4, float(prob)))
        # Bernoulli-smoothed log-likelihood increment between H1 (faulty) and H0 (healthy)
        llr_inc = p * math.log(self.p1 / self.p0) + (1.0 - p) * math.log((1.0 - self.p1) / (1.0 - self.p0))
        prev = self.llr_states.get(asset_name, 0.0)
        s_t = max(0.0, min(self.upper_bound * 1.5, prev + llr_inc))
        self.llr_states[asset_name] = s_t
        confirmed = s_t >= self.upper_bound
        return confirmed, round(s_t, 3), round(self.upper_bound, 3)

    def reset(self, asset_name):
        self.llr_states[asset_name] = 0.0


_tta_calibrator = AdaptiveTTACalibrator()
_sprt_gate = SequentialSPRTGate()


def adapt_and_verify_stream(asset_name, raw_prob):
    """Applies TTA score normalization + SPRT sequential confirmation."""
    adapted_prob, baseline_mu, z_score = _tta_calibrator.update_and_adapt_score(
        asset_name, raw_prob, is_hard_anomaly=(raw_prob > 0.85)
    )
    sprt_confirmed, sprt_llr, sprt_bound = _sprt_gate.step(asset_name, adapted_prob)
    return {
        "raw_prob": float(raw_prob),
        "adapted_prob": adapted_prob,
        "tta_baseline_mean": baseline_mu,
        "tta_z_score": z_score,
        "sprt_confirmed": sprt_confirmed,
        "sprt_llr": sprt_llr,
        "sprt_bound": sprt_bound,
    }


def should_trigger_alert(fault_type, health, rul_hours, degradation_index, sprt_confirmed=True):
    """
    Determines if an anomaly breaches critical threshold limits, gated by SPRT
    sequential confirmation (except extreme catastrophic crack signature > 0.90).
    """
    extreme_crack = ("Crack" in fault_type) and (degradation_index >= 0.90)
    if not sprt_confirmed and not extreme_crack:
        return False, ""

    if "Crack" in fault_type:
        return True, "CRITICAL: SPRT-confirmed acoustic micro-fissure detected. Immediate structural fracture risk."
    if "Leak" in fault_type and degradation_index > 0.60:
        return True, "HIGH RISK: SPRT-confirmed pressure seal breach. Cavitation and fluid loss imminent."
    if rul_hours is not None and rul_hours < 12.0:
        return True, f"CRITICAL COUNTDOWN: Remaining Useful Life under 12 hours ({rul_hours:.1f}h remaining)."
    if health < 25.0:
        return True, f"CRITICAL HEALTH DEFICIT: Health index dropped to {health:.1f}%."

    return False, ""


def dispatch_failure_alert(
    asset_name,
    fault_type,
    health,
    rul,
    rul_hours,
    degradation_index,
    material="Steel",
    sprt_confirmed=True,
    sprt_llr=0.0,
):
    is_critical, rationale = should_trigger_alert(
        fault_type, health, rul_hours, degradation_index, sprt_confirmed=sprt_confirmed
    )
    if not is_critical:
        return None

    now = time.time()
    last_sent = _last_alert_timestamps.get(asset_name, 0.0)
    if (now - last_sent) < ALERT_COOLDOWN_SECONDS:
        return None

    _last_alert_timestamps[asset_name] = now
    timestamp_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    alert_payload = {
        "event_type": "INDUSTRIAL_ACOUSTIC_ANOMALY_ALERT",
        "severity": "CRITICAL",
        "timestamp": timestamp_str,
        "asset_name": asset_name,
        "detected_material": material,
        "diagnosed_fault": fault_type,
        "health_index": round(health, 1),
        "degradation_index": round(degradation_index, 3),
        "remaining_useful_life": rul,
        "sprt_llr": sprt_llr,
        "sprt_confirmed": bool(sprt_confirmed),
        "rationale": rationale,
        "advisory_action": "EXECUTE EMERGENCY INSPECTION (E-STOP ADVISORY)",
        "protocol": "ISO-13374 + SPRT Condition Monitoring Trigger",
    }

    print("\n" + "!" * 70)
    print(f"🚨 [AI INDUSTRIAL ALERT (SPRT LLR={sprt_llr}) - {timestamp_str}]")
    print(f"   ASSET: {asset_name} | MATERIAL: {material} | DIAGNOSIS: {fault_type.upper()}")
    print(f"   HEALTH: {health:.1f}% | D(t): {degradation_index:.3f} | RUL: {rul}")
    print("!" * 70 + "\n")

    if ALERT_WEBHOOK_URL:
        try:
            requests.post(ALERT_WEBHOOK_URL, json=alert_payload, timeout=3.0)
        except Exception as e:
            print(f"[WARNING] Webhook delivery failed: {e}")

    return alert_payload
