"""
prognostic_engine.py
====================
PRD Feature F04: True Prognostic RUL / Degradation Engine
Implements physics-informed progressive wear degradation modeling,
acoustic health index (HI) tracking, and mathematical Remaining Useful Life (RUL) estimation
based on the P-F (Potential-to-Failure) degradation law.
"""

import numpy as np
from collections import deque
import math

# Material Resilience Factors (Higher = faster crack propagation / lower ductility)
MATERIAL_RESILIENCE = {
    'Aluminum': 1.45,  # High crack propagation rate
    'Brass': 1.20,
    'Steel': 1.00,     # Standard baseline
    'Cast_Iron': 0.75, # High stiffness/brittle
    'Unknown': 1.00
}

# Fault Topology Severity Multipliers (Beta)
FAULT_SEVERITY_RATES = {
    "Micro Crack Signature": {
        'beta': 0.18,          # Severe exponential wear rate
        'max_hours': 18.0,      # Critical failure window
        'base_hours': 3.5,
        'degradation_floor': 0.75
    },
    "Pressure/Seal Leak": {
        'beta': 0.045,         # Moderate linear-exponential wear
        'max_hours': 120.0,
        'base_hours': 60.0,
        'degradation_floor': 0.50
    },
    "Material Fatigue": {
        'beta': 0.008,         # Slow progressive cyclic wear
        'max_hours': 800.0,
        'base_hours': 420.0,
        'degradation_floor': 0.25
    },
    "Normal Pattern Detection": {
        'beta': 0.0002,        # Standard operational aging
        'max_hours': 8000.0,
        'base_hours': 5500.0,
        'degradation_floor': 0.02
    }
}

class AcousticDegradationTracker:
    """
    Maintains a temporal degradation state for an industrial asset,
    tracking consecutive acoustic health indicator (HI) scores to construct
    a mathematical P-F (Potential to Failure) curve.
    """
    def __init__(self, asset_id, max_history=40):
        self.asset_id = asset_id
        self.history = deque(maxlen=max_history)
        self.cumulative_cycles = 0
        self.baseline_health = 100.0
        
    def add_inspection(self, probability_defective, detected_material="Steel", fault_label="Normal Pattern Detection", mean_mfcc=None):
        """
        Ingests a new acoustic inspection, updates the degradation trajectory,
        and computes the prognostic RUL and P-F curve coordinates.
        """
        self.cumulative_cycles += 1
        mat_factor = MATERIAL_RESILIENCE.get(detected_material, 1.0)
        fault_profile = FAULT_SEVERITY_RATES.get(fault_label, FAULT_SEVERITY_RATES["Normal Pattern Detection"])
        
        # 1. Compute Acoustic Degradation Index (ADI) between 0.0 (pristine) and 1.0 (terminal failure)
        base_degradation = float(probability_defective)
        
        # Adjust degradation by high-order MFCC variance if available (indicates structural harmonic distortion)
        mfcc_distortion = 0.0
        if mean_mfcc is not None and len(mean_mfcc) >= 13:
            # High-frequency cepstral energy (coefficients 8-12) correlate with high-frequency micro-frictional noise
            high_band_energy = np.mean(np.abs(mean_mfcc[8:13]))
            mfcc_distortion = min(0.15, float(high_band_energy) / 100.0)
            
        degradation_index = min(1.0, max(0.01, (base_degradation * 0.85) + (mfcc_distortion * 0.15)))
        
        # Ensure degradation reflects diagnosed floor
        if base_degradation > 0.50:
            degradation_index = max(degradation_index, fault_profile['degradation_floor'])
            
        current_health = max(5.0, round((1.0 - degradation_index) * 100.0, 1))
        
        # 2. Record historical inspection entry
        record = {
            'cycle': self.cumulative_cycles,
            'health': current_health,
            'degradation': degradation_index,
            'fault_label': fault_label,
            'material': detected_material
        }
        self.history.append(record)
        
        # 3. Compute Degradation Velocity (Wear rate dD/dt over sliding window)
        if len(self.history) >= 2:
            recent_degrads = [h['degradation'] for h in list(self.history)[-5:]]
            deltas = np.diff(recent_degrads)
            wear_velocity = float(np.mean(deltas)) if len(deltas) > 0 else 0.005
            wear_velocity = max(0.0005, wear_velocity)
        else:
            wear_velocity = fault_profile['beta'] * 0.05
            
        # 4. Mathematical RUL Calculation via Exponential P-F Progression
        # Formula: RUL = Base_Profile_Hours * (1 - D)^gamma / (Material_Factor * Velocity_Adjustment)
        if base_degradation <= 0.50 and "Normal" in fault_label:
            # Machine is healthy: RUL spans thousands of operating hours with slow linear countdown
            estimated_rul_hours = max(2500.0, fault_profile['base_hours'] * (1.0 - (degradation_index * 0.3)))
            rul_display = f"> {int(estimated_rul_hours):,} Hrs"
            severity_status = "Safe"
        else:
            # Machine is anomalous: Progressive degradation law
            decay_exponent = 1.35 * mat_factor
            remaining_margin = max(0.05, 1.0 - degradation_index)
            effective_rate = fault_profile['beta'] * mat_factor * (1.0 + wear_velocity)
            
            calculated_hours = (remaining_margin ** decay_exponent) / effective_rate
            # Clamp within physical limits for the specific fault topology
            calculated_hours = max(0.5, min(calculated_hours, fault_profile['max_hours']))
            estimated_rul_hours = round(calculated_hours, 1)
            
            if estimated_rul_hours < 12.0:
                rul_display = f"{estimated_rul_hours:.1f} Hrs"
                severity_status = "Critical"
            elif estimated_rul_hours < 72.0:
                rul_display = f"{int(estimated_rul_hours)} Hrs"
                severity_status = "Critical"
            else:
                rul_display = f"{int(estimated_rul_hours)} Hrs"
                severity_status = "Warning"
                
        # 5. Generate P-F Degradation Curve Data (Past Wear + Future Wear Trajectory)
        pf_curve = self._generate_pf_curve(current_health, estimated_rul_hours, fault_profile['beta'])
        
        return {
            'asset_id': self.asset_id,
            'current_health': current_health,
            'degradation_index': round(degradation_index, 3),
            'wear_velocity': round(wear_velocity, 5),
            'rul_hours': estimated_rul_hours,
            'rul_display': rul_display,
            'severity_status': severity_status,
            'pf_curve': pf_curve
        }
        
    def _generate_pf_curve(self, current_health, rul_hours, beta):
        """
        Computes 8 time-series points modeling the machine's Potential-to-Failure degradation path:
        Past states -> Current Operating Point -> Projected Terminal Breakdown.
        """
        points = []
        
        # 3 points representing past degradation up to present
        hist_list = list(self.history)
        if len(hist_list) >= 3:
            points.append({'label': '-2 Cycles', 'health': hist_list[-3]['health']})
            points.append({'label': '-1 Cycle', 'health': hist_list[-2]['health']})
        else:
            points.append({'label': 'Baseline', 'health': 98.0})
            points.append({'label': 'Prior Run', 'health': min(98.0, current_health + 4.0)})
            
        # Current Point
        points.append({'label': 'Current State', 'health': current_health})
        
        # 5 projected future coordinates along the exponential wear trajectory
        future_steps = [0.20, 0.45, 0.70, 0.90, 1.00]
        for step in future_steps:
            projected_h = max(0.0, current_health * math.exp(-beta * (step * 25.0)))
            time_offset = round(rul_hours * step, 1)
            time_label = f"+{time_offset}h" if time_offset >= 1.0 else f"+{int(time_offset * 60)}m"
            points.append({
                'label': time_label,
                'health': round(projected_h, 1)
            })
            
        return points

# Global in-memory dictionary of degradation trackers for live assets
_trackers = {}

def get_or_create_tracker(asset_id):
    """Factory helper to maintain continuous degradation state per machine."""
    if asset_id not in _trackers:
        _trackers[asset_id] = AcousticDegradationTracker(asset_id)
    return _trackers[asset_id]

if __name__ == "__main__":
    print("Testing Prognostic RUL Engine...")
    tracker = AcousticDegradationTracker("Test-Valve-001")
    
    # Simulate a machine degrading over 4 consecutive inspections
    scenarios = [
        (0.12, "Steel", "Normal Pattern Detection"),
        (0.48, "Steel", "Material Fatigue"),
        (0.72, "Steel", "Pressure/Seal Leak"),
        (0.94, "Steel", "Micro Crack Signature")
    ]
    
    for prob, mat, fault in scenarios:
        res = tracker.add_inspection(prob, mat, fault)
        print(f"\n[INSPECTION] Fault: {fault} | Prob: {prob*100:.1f}%")
        print(f"  -> Health: {res['current_health']}% | Degradation Index: {res['degradation_index']}")
        print(f"  -> Dynamic RUL: {res['rul_display']} ({res['rul_hours']} hrs) | Status: {res['severity_status']}")
        print(f"  -> P-F Curve Projection Points: {len(res['pf_curve'])} coordinates calculated.")
