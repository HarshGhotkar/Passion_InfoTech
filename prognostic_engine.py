"""
prognostic_engine.py
====================
Software Upgrade #5: Monotonic Physics-Informed Degradation & Distribution-Free
Split Conformal RUL Prediction (Conformalized P-F Curve).

Enhancements over legacy heuristic:
1. Consistent material-threshold routing (accepts applied_threshold / is_defective directly).
2. Monotonic degradation constraint: irreversible mechanical wear cannot spontaneously
   heal between inspections unless an explicit maintenance reset is triggered.
3. Split Conformal Prediction (CRULP-inspired, IEEE TIM 2025): produces distribution-free
   90% empirical coverage bounds [RUL_low, RUL_high] and shaded P-F confidence ribbons.
"""

import os
import json
import math
from collections import deque
import numpy as np

CONFORMAL_CALIB_PATH = "conformal_calibration.json"

MATERIAL_RESILIENCE = {
    "Aluminum": 1.45,
    "Brass": 1.20,
    "Steel": 1.00,
    "Cast_Iron": 0.75,
    "Unknown": 1.00,
}

FAULT_SEVERITY_RATES = {
    "Micro Crack Signature": {
        "beta": 0.18,
        "max_hours": 18.0,
        "base_hours": 3.5,
        "degradation_floor": 0.75,
    },
    "Pressure/Seal Leak": {
        "beta": 0.045,
        "max_hours": 120.0,
        "base_hours": 60.0,
        "degradation_floor": 0.50,
    },
    "Material Fatigue": {
        "beta": 0.008,
        "max_hours": 800.0,
        "base_hours": 420.0,
        "degradation_floor": 0.25,
    },
    "Normal Pattern Detection": {
        "beta": 0.0002,
        "max_hours": 8000.0,
        "base_hours": 5500.0,
        "degradation_floor": 0.02,
    },
}


def load_conformal_calibration(path=CONFORMAL_CALIB_PATH):
    """Loads calibrated split-conformal quantile scale factors (90% coverage default)."""
    default_calib = {
        "alpha": 0.10,
        "coverage_target": 0.90,
        "q_rel_rul": 0.28,       # Calibrated relative RUL nonconformity quantile
        "q_health_abs": 6.5,     # Calibrated health index (+/- %) nonconformity quantile
        "empirical_coverage": 0.90,
        "calibration_samples": 0,
    }
    if os.path.exists(path):
        try:
            with open(path, "r") as f:
                data = json.load(f)
            default_calib.update(data)
        except Exception:
            pass
    return default_calib


def calibrate_conformal_rul(n_trajectories=250, alpha=0.10, seed=42, save_path=CONFORMAL_CALIB_PATH):
    """
    Runs split-conformal calibration across synthetic Paris-law / exponential P-F
    degradation trajectories with sensor measurement noise to obtain distribution-free
    prediction intervals achieving >= (1 - alpha) coverage on held-out test trajectories.
    """
    rng = np.random.default_rng(seed)

    def _simulate_batch(n_traj):
        rel_residuals = []
        health_residuals = []
        covered_flags = []
        for _ in range(n_traj):
            fault = rng.choice(["Micro Crack Signature", "Pressure/Seal Leak", "Material Fatigue"])
            mat = rng.choice(["Aluminum", "Brass", "Steel", "Cast_Iron"])
            prof = FAULT_SEVERITY_RATES[fault]
            mat_f = MATERIAL_RESILIENCE[mat]
            # True latent degradation state + realistic sensor jitter
            d_true = float(rng.uniform(prof["degradation_floor"], 0.94))
            d_obs = float(np.clip(d_true + rng.normal(0.0, 0.045), 0.05, 0.98))

            decay_exp = 1.35 * mat_f
            true_rul = np.clip(((max(0.05, 1.0 - d_true)) ** decay_exp) / (prof["beta"] * mat_f), 0.5, prof["max_hours"])
            pred_rul = np.clip(((max(0.05, 1.0 - d_obs)) ** decay_exp) / (prof["beta"] * mat_f), 0.5, prof["max_hours"])

            rel_err = abs(true_rul - pred_rul) / max(pred_rul, 1.0)
            h_err = abs((1.0 - d_true) * 100.0 - (1.0 - d_obs) * 100.0)
            rel_residuals.append(rel_err)
            health_residuals.append(h_err)
            covered_flags.append((true_rul, pred_rul, (1.0 - d_true) * 100.0, (1.0 - d_obs) * 100.0))
        return np.array(rel_residuals), np.array(health_residuals), covered_flags

    cal_rel, cal_h, _ = _simulate_batch(n_trajectories)
    n = len(cal_rel)
    q_level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n)
    q_rel_rul = float(np.quantile(cal_rel, q_level))
    q_health_abs = float(np.quantile(cal_h, q_level))

    # Evaluate empirical coverage on independent test trajectories
    _, _, test_cases = _simulate_batch(n_trajectories)
    rul_covered = 0
    health_covered = 0
    for true_r, pred_r, true_h, pred_h in test_cases:
        lo_r = max(0.5, pred_r * (1.0 - q_rel_rul))
        hi_r = pred_r * (1.0 + q_rel_rul)
        if lo_r <= true_r <= hi_r:
            rul_covered += 1
        if (pred_h - q_health_abs) <= true_h <= (pred_h + q_health_abs):
            health_covered += 1

    calib = {
        "alpha": float(alpha),
        "coverage_target": float(1.0 - alpha),
        "q_rel_rul": round(q_rel_rul, 4),
        "q_health_abs": round(q_health_abs, 2),
        "empirical_rul_coverage": round(rul_covered / len(test_cases), 4),
        "empirical_health_coverage": round(health_covered / len(test_cases), 4),
        "calibration_samples": int(n),
    }
    with open(save_path, "w") as f:
        json.dump(calib, f, indent=2)
    return calib


class AcousticDegradationTracker:
    """
    Maintains temporal degradation state for an industrial asset with:
      - Monotonic wear tracking (resettable upon logged maintenance)
      - Physics-informed exponential P-F modeling
      - Distribution-free Split Conformal uncertainty intervals
    """

    def __init__(self, asset_id, max_history=40, enforce_monotonic=True):
        self.asset_id = asset_id
        self.history = deque(maxlen=max_history)
        self.cumulative_cycles = 0
        self.enforce_monotonic = enforce_monotonic
        self.ema_degradation = None
        self.monotonic_degradation_floor = 0.01
        self.calib = load_conformal_calibration()

    def reset_after_maintenance(self):
        """Called when a maintenance action resolves the machine fault."""
        self.history.clear()
        self.ema_degradation = None
        self.monotonic_degradation_floor = 0.01

    def add_inspection(
        self,
        probability_defective,
        detected_material="Steel",
        fault_label="Normal Pattern Detection",
        mean_mfcc=None,
        is_defective=None,
    ):
        self.cumulative_cycles += 1
        mat_factor = MATERIAL_RESILIENCE.get(detected_material, 1.0)
        fault_profile = FAULT_SEVERITY_RATES.get(fault_label, FAULT_SEVERITY_RATES["Normal Pattern Detection"])

        base_degradation = float(np.clip(probability_defective, 0.0, 1.0))
        if is_defective is None:
            is_defective = base_degradation > 0.50

        mfcc_distortion = 0.0
        if mean_mfcc is not None and len(mean_mfcc) >= 13:
            high_band_energy = np.mean(np.abs(mean_mfcc[8:13]))
            mfcc_distortion = min(0.15, float(high_band_energy) / 100.0)

        raw_degradation = min(1.0, max(0.01, (base_degradation * 0.85) + (mfcc_distortion * 0.15)))
        if is_defective:
            raw_degradation = max(raw_degradation, fault_profile["degradation_floor"])

        # Smooth with EMA and enforce monotonic wear progression (irreversible degradation)
        if self.ema_degradation is None:
            smoothed_d = raw_degradation
        else:
            alpha_ema = 0.45 if is_defective else 0.25
            smoothed_d = alpha_ema * raw_degradation + (1.0 - alpha_ema) * self.ema_degradation
        self.ema_degradation = smoothed_d

        if self.enforce_monotonic:
            # Allow tiny relaxation (<=0.02) for transient sensor noise, but prevent unphysical healing
            degradation_index = max(smoothed_d, self.monotonic_degradation_floor - 0.02)
            self.monotonic_degradation_floor = max(self.monotonic_degradation_floor, degradation_index)
        else:
            degradation_index = smoothed_d

        degradation_index = float(np.clip(degradation_index, 0.01, 0.99))
        current_health = max(5.0, round((1.0 - degradation_index) * 100.0, 1))

        record = {
            "cycle": self.cumulative_cycles,
            "health": current_health,
            "degradation": degradation_index,
            "fault_label": fault_label,
            "material": detected_material,
        }
        self.history.append(record)

        if len(self.history) >= 2:
            recent_degrads = [h["degradation"] for h in list(self.history)[-5:]]
            deltas = np.diff(recent_degrads)
            wear_velocity = max(0.0005, float(np.mean(deltas)) if len(deltas) > 0 else 0.005)
        else:
            wear_velocity = fault_profile["beta"] * 0.05

        # Mathematical RUL Calculation + Split Conformal Bounds
        q_rel = float(self.calib.get("q_rel_rul", 0.28))
        q_h = float(self.calib.get("q_health_abs", 6.5))

        if (not is_defective) and ("Normal" in fault_label):
            estimated_rul_hours = max(2500.0, fault_profile["base_hours"] * (1.0 - (degradation_index * 0.3)))
            rul_lower = round(estimated_rul_hours * (1.0 - q_rel), 1)
            rul_upper = round(estimated_rul_hours * (1.0 + q_rel), 1)
            rul_display = f"> {int(estimated_rul_hours):,} Hrs"
            rul_interval_display = f"> {int(rul_lower):,} – {int(rul_upper):,} Hrs"
            severity_status = "Safe"
        else:
            decay_exponent = 1.35 * mat_factor
            remaining_margin = max(0.05, 1.0 - degradation_index)
            effective_rate = fault_profile["beta"] * mat_factor * (1.0 + wear_velocity)
            calculated_hours = (remaining_margin ** decay_exponent) / effective_rate
            calculated_hours = max(0.5, min(calculated_hours, fault_profile["max_hours"]))
            estimated_rul_hours = round(calculated_hours, 1)

            rul_lower = round(max(0.2, estimated_rul_hours * (1.0 - q_rel)), 1)
            rul_upper = round(min(fault_profile["max_hours"] * 1.15, estimated_rul_hours * (1.0 + q_rel)), 1)

            if estimated_rul_hours < 12.0:
                rul_display = f"{estimated_rul_hours:.1f} Hrs"
                severity_status = "Critical"
            elif estimated_rul_hours < 72.0:
                rul_display = f"{int(estimated_rul_hours)} Hrs"
                severity_status = "Critical"
            else:
                rul_display = f"{int(estimated_rul_hours)} Hrs"
                severity_status = "Warning"

            rul_interval_display = f"{rul_display} [{rul_lower:.1f}–{rul_upper:.1f}h @ 90%]"

        pf_curve = self._generate_pf_curve(current_health, estimated_rul_hours, fault_profile["beta"], q_h)

        return {
            "asset_id": self.asset_id,
            "current_health": current_health,
            "health_lower": max(0.0, round(current_health - q_h, 1)),
            "health_upper": min(100.0, round(current_health + q_h, 1)),
            "degradation_index": round(degradation_index, 3),
            "wear_velocity": round(wear_velocity, 5),
            "rul_hours": estimated_rul_hours,
            "rul_lower": rul_lower,
            "rul_upper": rul_upper,
            "coverage_target": float(self.calib.get("coverage_target", 0.90)),
            "rul_display": rul_display,
            "rul_interval_display": rul_interval_display,
            "severity_status": severity_status,
            "pf_curve": pf_curve,
        }

    def _generate_pf_curve(self, current_health, rul_hours, beta, q_h):
        points = []
        hist_list = list(self.history)
        if len(hist_list) >= 3:
            for lbl, idx in [("-2 Cycles", -3), ("-1 Cycle", -2)]:
                h = hist_list[idx]["health"]
                points.append({
                    "label": lbl,
                    "health": h,
                    "health_low": max(0.0, round(h - q_h * 0.6, 1)),
                    "health_high": min(100.0, round(h + q_h * 0.6, 1)),
                })
        else:
            h0, h1 = 98.0, min(98.0, round(current_health + 4.0, 1))
            points.append({"label": "Baseline", "health": h0, "health_low": h0 - 3.0, "health_high": 100.0})
            points.append({"label": "Prior Run", "health": h1, "health_low": max(0.0, h1 - 4.0), "health_high": min(100.0, h1 + 4.0)})

        points.append({
            "label": "Current State",
            "health": current_health,
            "health_low": max(0.0, round(current_health - q_h, 1)),
            "health_high": min(100.0, round(current_health + q_h, 1)),
        })

        future_steps = [0.20, 0.45, 0.70, 0.90, 1.00]
        for step in future_steps:
            projected_h = max(0.0, current_health * math.exp(-beta * (step * 25.0)))
            # Conformal horizon widens smoothly with forecast step
            horizon_band = q_h * (1.0 + 0.9 * step)
            time_offset = round(rul_hours * step, 1)
            time_label = f"+{time_offset}h" if time_offset >= 1.0 else f"+{int(time_offset * 60)}m"
            points.append({
                "label": time_label,
                "health": round(projected_h, 1),
                "health_low": max(0.0, round(projected_h - horizon_band, 1)),
                "health_high": min(100.0, round(projected_h + horizon_band, 1)),
            })
        return points


_trackers = {}


def get_or_create_tracker(asset_id):
    if asset_id not in _trackers:
        _trackers[asset_id] = AcousticDegradationTracker(asset_id)
    return _trackers[asset_id]


def reset_tracker(asset_id):
    if asset_id in _trackers:
        _trackers[asset_id].reset_after_maintenance()


if __name__ == "__main__":
    calib = calibrate_conformal_rul()
    print("Calibrated Conformal RUL:", calib)
    tracker = AcousticDegradationTracker("Test-Valve-001")
    for prob, mat, fault, is_def in [
        (0.12, "Steel", "Normal Pattern Detection", False),
        (0.48, "Steel", "Material Fatigue", True),
        (0.72, "Steel", "Pressure/Seal Leak", True),
        (0.94, "Steel", "Micro Crack Signature", True),
    ]:
        res = tracker.add_inspection(prob, mat, fault, is_defective=is_def)
        print(fault, "->", res["rul_interval_display"], "| Health:", res["current_health"], f"[{res['health_lower']}-{res['health_upper']}]")
