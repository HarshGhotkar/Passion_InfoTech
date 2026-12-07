"""
alert_dispatcher.py
===================
PRD Feature F07: AI-Based Failure Alerts & Automated Emergency Advisories
Implements real-time threshold-based alerting to notify maintenance personnel,
plant managers, and industrial gateways when critical anomalies (e.g. Micro-Cracks,
rapid fatigue propagation, pressure blowouts) are diagnosed.
"""

import os
import sys
import time
import json
from datetime import datetime, timezone
import requests

# Enable UTF-8 for Windows console
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

# Cooldown window in seconds to prevent alert floods on streaming data
ALERT_COOLDOWN_SECONDS = 45
_last_alert_timestamps = {}

# Configurable endpoints (via environment or defaults)
ALERT_WEBHOOK_URL = os.environ.get("ALERT_WEBHOOK_URL", "")

def should_trigger_alert(fault_type, health, rul_hours, degradation_index):
    """
    Determines if an anomaly breaches critical threshold limits.
    Fires on micro-cracks, high wear velocity, or RUL < 12 hours.
    """
    if "Crack" in fault_type:
        return True, "CRITICAL: Acoustic micro-fissure detected. Immediate structural fracture risk."
    if "Leak" in fault_type and degradation_index > 0.60:
        return True, "HIGH RISK: Severe pressure seal breach. Cavitation and fluid loss imminent."
    if rul_hours is not None and rul_hours < 12.0:
        return True, f"CRITICAL COUNTDOWN: Remaining Useful Life under 12 hours ({rul_hours:.1f}h remaining)."
    if health < 25.0:
        return True, f"CRITICAL HEALTH DEFICIT: Health index dropped to {health:.1f}%."
        
    return False, ""

def dispatch_failure_alert(asset_name, fault_type, health, rul, rul_hours, degradation_index, material="Steel"):
    """
    Dispatches automated multi-channel alerts (Webhook, Edge Telemetry, System Log)
    with a mandatory rate-limiting cooldown per machine.
    """
    is_critical, rationale = should_trigger_alert(fault_type, health, rul_hours, degradation_index)
    if not is_critical:
        return None
        
    now = time.time()
    last_sent = _last_alert_timestamps.get(asset_name, 0.0)
    if (now - last_sent) < ALERT_COOLDOWN_SECONDS:
        # Cooldown active; suppress spam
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
        "rationale": rationale,
        "advisory_action": "EXECUTE EMERGENCY INSPECTION (E-STOP ADVISORY)",
        "protocol": "ISO-13374 Condition Monitoring Trigger"
    }
    
    # 1. Edge Console Dispatch (High-visibility terminal output)
    print("\n" + "!" * 70)
    print(f"🚨 [AI INDUSTRIAL ALERT - {timestamp_str}]")
    print(f"   ASSET: {asset_name} | MATERIAL: {material}")
    print(f"   DIAGNOSIS: {fault_type.upper()}")
    print(f"   HEALTH: {health:.1f}% | DEGRADATION INDEX: {degradation_index:.3f}")
    print(f"   RUL COUNTDOWN: {rul}")
    print(f"   ACTION REQUIRED: {alert_payload['advisory_action']}")
    print("!" * 70 + "\n")
    
    # 2. Outbound Webhook Dispatch (e.g. Slack / Teams / Factory Gateway)
    if ALERT_WEBHOOK_URL:
        try:
            requests.post(ALERT_WEBHOOK_URL, json=alert_payload, timeout=3.0)
            print(f"[DISPATCH] Webhook alert successfully delivered to: {ALERT_WEBHOOK_URL}")
        except Exception as e:
            print(f"[WARNING] Webhook delivery failed: {e}")
            
    return alert_payload

if __name__ == "__main__":
    print("Testing Alert Dispatcher Engine...")
    test_alert = dispatch_failure_alert(
        asset_name="Industrial Valve VLV-01",
        fault_type="Micro Crack Signature",
        health=18.5,
        rul="1.8 Hrs",
        rul_hours=1.8,
        degradation_index=0.815,
        material="Aluminum"
    )
    print("Generated Alert Record:", json.dumps(test_alert, indent=2))
