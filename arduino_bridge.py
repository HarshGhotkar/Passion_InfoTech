"""
===============================================================================
SMART MANUFACTURING ACOUSTIC INSPECTION & CRACK DETECTION (VIT-IND-03)
ARDUINO HIGH-SPEED SERIAL INGESTION BRIDGE
===============================================================================
Bridges hardware sensor streams (Microphone Tap or Piezo Surface Transducer)
from Arduino to the AI Deep Learning Platform.

Usage:
    python arduino_bridge.py --port COM3 --baud 115200 --machine valve
    python arduino_bridge.py --auto --machine valve
    python arduino_bridge.py --simulate --machine valve
===============================================================================
"""

import sys
import os
import time
import argparse
import io
import wave
import numpy as np
import requests

# Fix Windows console utf-8 encoding
if sys.platform.startswith('win'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

try:
    import serial
    import serial.tools.list_ports
except ImportError:
    serial = None

DEFAULT_BAUD = 115200
DEFAULT_API_URL = "http://localhost:5000/predict"
SAMPLE_RATE = 9600  # Matched to Arduino Uno/Nano prescaler ADC rate

def find_arduino_port():
    """Auto-detect available USB serial COM port for Arduino/USB-Serial."""
    if not serial:
        return None
    ports = serial.tools.list_ports.comports()
    for port in ports:
        desc = (port.description or "").lower()
        mfg = (port.manufacturer or "").lower()
        if "arduino" in desc or "ch340" in desc or "cp210" in desc or "ftdi" in desc or "usb-serial" in desc or "arduino" in mfg:
            return port.device
    if ports:
        return ports[0].device
    return None

def samples_to_wav_bytes(samples, sample_rate=9600):
    """
    Converts a 1D numpy array of normalized audio samples [-1.0, 1.0] 
    into an in-memory 16-bit PCM WAV byte stream.
    """
    # Scale to 16-bit integer range [-32767, 32767]
    int_samples = np.int16(np.clip(samples, -1.0, 1.0) * 32767)
    
    buffer = io.BytesIO()
    with wave.open(buffer, 'wb') as wav_file:
        wav_file.setnchannels(1)      # Mono
        wav_file.setsampwidth(2)      # 16-bit
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(int_samples.tobytes())
    
    buffer.seek(0)
    return buffer.getvalue()

def send_burst_to_ai(wav_bytes, machine_type="valve", api_url=DEFAULT_API_URL):
    """Posts captured acoustic sensor burst to Flask AI inference engine."""
    files = {
        'audio': ('sensor_burst.wav', wav_bytes, 'audio/wav')
    }
    data = {
        'machine_type': machine_type
    }
    headers = {
        'X-API-Key': os.environ.get('EDGE_API_KEY', 'vit-ind-03-edge-key')
    }
    try:
        response = requests.post(api_url, files=files, data=data, headers=headers, timeout=5)
        if response.status_code == 200:
            res = response.json()
            pred = res.get('prediction', 'Unknown')
            mat = res.get('detected_material', 'Unknown')
            prognostics = res.get('prognostics', {})
            rul = prognostics.get('rul', 'N/A')
            deg_idx = prognostics.get('degradation_index', 0.0)
            
            print(f"\n[AI RESULT] Material: {mat} | Prediction: {pred}")
            print(f"            Degradation Index: {deg_idx:.3f} | Estimated RUL: {rul}")
            if "Defective" in pred:
                print("            🚨 CRACK/DEFECT DETECTED IN METAL PART!")
            else:
                print("            ✅ PART INTEGRITY VERIFIED (HEALTHY)")
            return res
        else:
            print(f"[API ERROR] HTTP {response.status_code}: {response.text}")
    except Exception as e:
        print(f"[API ERROR] Could not reach AI server at {api_url}: {e}")
    return None

def run_simulation(machine_type="valve", api_url=DEFAULT_API_URL):
    """Simulates realistic acoustic sensor impact bursts for testing without hardware."""
    print("====================================================================")
    print(" RUNNING HARDWARE SENSOR BRIDGE IN SIMULATION MODE")
    print(f" Target Machine: {machine_type} | Target Endpoint: {api_url}")
    print("====================================================================")
    print("Simulating manual tap ring bursts on metal specimens every 4 seconds...\n")
    
    t = np.linspace(0, 0.25, int(SAMPLE_RATE * 0.25)) # 250ms burst
    while True:
        try:
            # Simulate natural ring resonance (decaying sine wave + harmonics + impact noise)
            is_cracked_sample = np.random.rand() > 0.6
            
            if is_cracked_sample:
                # Cracked piece: lower split frequencies, rapid damping (dull thud)
                ring_freq = 1250.0 # Hz
                decay = np.exp(-t * 45.0)
                signal = 0.8 * np.sin(2 * np.pi * ring_freq * t) * decay
                signal += 0.4 * np.sin(2 * np.pi * 850 * t) * np.exp(-t * 60.0)
                signal += 0.1 * np.random.randn(len(t))
            else:
                # Healthy piece: clear high harmonic chime, sustained ring (high Q)
                ring_freq = 2850.0 # Hz
                decay = np.exp(-t * 12.0)
                signal = 0.9 * np.sin(2 * np.pi * ring_freq * t) * decay
                signal += 0.3 * np.sin(2 * np.pi * 5700 * t) * np.exp(-t * 18.0)
                signal += 0.05 * np.random.randn(len(t))
                
            signal = np.clip(signal, -1.0, 1.0)
            wav_bytes = samples_to_wav_bytes(signal, SAMPLE_RATE)
            
            print(f"[{time.strftime('%H:%M:%S')}] Simulated Tap Impact Detected. Sending {len(wav_bytes)} bytes to AI...")
            send_burst_to_ai(wav_bytes, machine_type, api_url)
            time.sleep(4.0)
        except KeyboardInterrupt:
            print("\nSimulation stopped by user.")
            break

def run_serial_listener(port, baud=DEFAULT_BAUD, machine_type="valve", api_url=DEFAULT_API_URL):
    """Connects to physical Arduino and processes live high-speed ADC bursts."""
    if not serial:
        print("[ERROR] 'pyserial' package is not installed. Run: pip install pyserial")
        return
        
    print("====================================================================")
    print(" SMART MANUFACTURING HARDWARE SENSOR BRIDGE (VIT-IND-03)")
    print(f" Port: {port} | Baud: {baud} | Machine: {machine_type}")
    print("====================================================================")
    
    try:
        ser = serial.Serial(port, baud, timeout=2.0)
        time.sleep(2.0) # Allow Arduino bootloader to initialize
        ser.reset_input_buffer()
        print(f"[CONNECTED] Successfully connected to Arduino on {port}!")
        print("Waiting for tap/vibration events on sensor...")
    except Exception as e:
        print(f"[ERROR] Failed to open serial port {port}: {e}")
        return

    collecting = False
    raw_buffer = []

    try:
        while True:
            line = ser.readline().decode('utf-8', errors='ignore').strip()
            if not line:
                continue
                
            if "STATUS:READY" in line:
                print(f"[FIRMWARE] {line}")
            elif line == "START_BURST":
                collecting = True
                raw_buffer = []
            elif line == "END_BURST":
                collecting = False
                if len(raw_buffer) > 100:
                    print(f"[{time.strftime('%H:%M:%S')}] Captured {len(raw_buffer)} raw sensor samples from {port}.")
                    # Convert raw ADC (0 - 1023) to zero-mean normalized audio [-1.0, 1.0]
                    adc_array = np.array(raw_buffer, dtype=np.float32)
                    mean_val = np.mean(adc_array)
                    normalized = (adc_array - mean_val) / 512.0
                    normalized = np.clip(normalized, -1.0, 1.0)
                    
                    wav_bytes = samples_to_wav_bytes(normalized, SAMPLE_RATE)
                    send_burst_to_ai(wav_bytes, machine_type, api_url)
            elif collecting:
                try:
                    val = int(line)
                    raw_buffer.append(val)
                except ValueError:
                    pass
    except KeyboardInterrupt:
        print("\nStopping sensor listener...")
    finally:
        ser.close()
        print("[DISCONNECTED] Serial port closed.")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="VIT-IND-03 Arduino Acoustic Sensor Bridge")
    parser.add_argument('--port', type=str, default=None, help="Serial COM port (e.g. COM3, /dev/ttyUSB0)")
    parser.add_argument('--baud', type=int, default=DEFAULT_BAUD, help="Serial baud rate (default: 115200)")
    parser.add_argument('--auto', action='store_true', help="Auto-detect connected Arduino port")
    parser.add_argument('--machine', type=str, default="valve", help="Machine type: valve or pump")
    parser.add_argument('--api', type=str, default=DEFAULT_API_URL, help="AI server /predict API URL")
    parser.add_argument('--simulate', action='store_true', help="Run software-in-the-loop sensor simulation")
    
    args = parser.parse_args()
    
    if args.simulate:
        run_simulation(machine_type=args.machine, api_url=args.api)
    else:
        target_port = args.port
        if args.auto or not target_port:
            detected = find_arduino_port()
            if detected:
                print(f"[AUTO-DETECT] Found potential sensor device on: {detected}")
                target_port = detected
            else:
                print("[WARNING] No physical Arduino detected on USB ports.")
                print("Tip: Run with '--simulate' to test software without hardware tonight!")
                sys.exit(1)
        run_serial_listener(target_port, args.baud, args.machine, args.api)
