import psycopg2
import uuid
import numpy as np
import json
import random

# --- Configuration ---
DB_CREDENTIALS = {
    'dbname': 'vit_ind_03_db',
    'user': 'postgres',
    'password': 'password',
    'host': 'localhost',
    'port': 5432
}

MATERIALS = ['Steel', 'Aluminum', 'Cast_Iron', 'Brass']
NUM_SAMPLES = 200  # Generate 200 mock audio recordings

def generate_mock_material_data():
    print(f"Generating {NUM_SAMPLES} mock acoustic samples for materials...")
    conn = psycopg2.connect(**DB_CREDENTIALS)
    cursor = conn.cursor()
    
    # Create a dummy sensor just for this mock data
    machine_id = str(uuid.uuid4())
    sensor_id = str(uuid.uuid4())
    
    cursor.execute("""
        INSERT INTO TBL_MACHINE_MASTER (Machine_ID, Machine_Name, Machine_Type) 
        VALUES (%s, 'Mock Machine', 'Testing')
    """, (machine_id,))
    
    cursor.execute("""
        INSERT INTO TBL_SENSOR_MASTER (Sensor_ID, Machine_ID, Sensor_Type) 
        VALUES (%s, %s, 'Acoustic Sensor')
    """, (sensor_id, machine_id))
    
    for _ in range(NUM_SAMPLES):
        audio_id = str(uuid.uuid4())
        material = random.choice(MATERIALS)
        
        # Insert into audio table
        cursor.execute("""
            INSERT INTO TBL_AUDIO_SIGNAL_DATA (Audio_ID, Sensor_ID, File_Path)
            VALUES (%s, %s, %s)
        """, (audio_id, sensor_id, f'/mock/path/{material}_{uuid.uuid4()}.wav'))
        
        # Generate dummy 128x400 spectrogram data
        # We add different "noise" patterns to simulate different material acoustics
        base_spectrogram = np.random.rand(128, 400).astype(float)
        
        if material == 'Steel':
            base_spectrogram += 0.5  # Simulate higher frequency resonance
        elif material == 'Aluminum':
            base_spectrogram *= 0.8  # Simulate different damping
        elif material == 'Brass':
            base_spectrogram[60:80, :] += 0.4 # Simulate mid-band peak
        
        feature_payload = {
            'material_type': material,
            'machine_type': 'Testing',
            'data': base_spectrogram.tolist()
        }
        
        cursor.execute("""
            INSERT INTO TBL_SIGNAL_FEATURE_STORE (Audio_ID, Feature_Type, Feature_Vector)
            VALUES (%s, 'Spectrogram', %s)
        """, (audio_id, json.dumps(feature_payload)))
        
    conn.commit()
    cursor.close()
    conn.close()
    print("[SUCCESS] Mock data generation complete! You can now run train_material_classifier.py")

if __name__ == "__main__":
    generate_mock_material_data()
