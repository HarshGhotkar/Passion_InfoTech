"""
migrate_db.py
=============
Applies the complete 17-table VIT-IND-03 PostgreSQL schema (preserving existing data)
and idempotently seeds lookup catalogs (Production Line, Machines, Sensors,
Components, Defect Categories, AI Models, Maintenance Actions, and Sample Logs).
"""

import os
import psycopg2

DB_CREDENTIALS = {
    "dbname": os.environ.get("DATABASE_NAME", "vit_ind_03_db"),
    "user": os.environ.get("DATABASE_USER", "postgres"),
    "password": os.environ.get("DATABASE_PASSWORD", "password"),
    "host": os.environ.get("DATABASE_HOST", "localhost"),
    "port": int(os.environ.get("DATABASE_PORT", 5432)),
}


def migrate():
    conn = psycopg2.connect(**DB_CREDENTIALS)
    cur = conn.cursor()

    with open(os.path.join(os.path.dirname(__file__), "schema.sql"), "r", encoding="utf-8") as f:
        schema_sql = f.read()
    cur.execute(schema_sql)
    conn.commit()
    print("[SUCCESS] Applied 17-table schema.sql safely.")

    # 1. Seed Production Line
    cur.execute("SELECT Production_Line_ID FROM TBL_PRODUCTION_LINE_MASTER WHERE Line_Name = 'Shop-Floor Bay A';")
    row = cur.fetchone()
    if row:
        line_id = row[0]
    else:
        cur.execute(
            """
            INSERT INTO TBL_PRODUCTION_LINE_MASTER (Line_Name, Factory_Name, Location, Status)
            VALUES ('Shop-Floor Bay A', 'Passion InfoTech Smart Plant', 'Pune, India', 'Active')
            RETURNING Production_Line_ID;
            """
        )
        line_id = cur.fetchone()[0]

    # 2. Seed Machines, Components, Sensors
    assets = [
        ("Live Valve Stream", "Industrial Valve", "Emerson Process", "VLV-101", "High-Pressure Valve Seat", "Steel"),
        ("Live Pump Stream", "Centrifugal Pump", "Grundfos", "PMP-204", "Impeller Bearing Assembly", "Cast_Iron"),
        ("Edge MQTT/Serial Node", "Acoustic Tap Bench", "VIT-IND-03 Rig", "EDGE-01", "Metal Test Specimen", "Aluminum"),
    ]
    for m_name, m_type, mfg, model_no, comp_name, mat_type in assets:
        cur.execute("SELECT Machine_ID FROM TBL_MACHINE_MASTER WHERE Machine_Name = %s;", (m_name,))
        m_row = cur.fetchone()
        if m_row:
            m_id = m_row[0]
        else:
            cur.execute(
                """
                INSERT INTO TBL_MACHINE_MASTER
                (Machine_Name, Machine_Type, Manufacturer, Model_Number, Installation_Date, Production_Line_ID, Criticality_Level, Machine_Status)
                VALUES (%s, %s, %s, %s, CURRENT_DATE, %s, 'High', 'Active')
                RETURNING Machine_ID;
                """,
                (m_name, m_type, mfg, model_no, line_id),
            )
            m_id = cur.fetchone()[0]

        cur.execute("SELECT Component_ID FROM TBL_COMPONENT_MASTER WHERE Machine_ID = %s;", (m_id,))
        if not cur.fetchone():
            cur.execute(
                """
                INSERT INTO TBL_COMPONENT_MASTER (Machine_ID, Component_Name, Material_Type, Batch_Number, Manufacturing_Date, Expected_Life_Cycle)
                VALUES (%s, %s, %s, 'BATCH-2026-01', CURRENT_DATE, 5000);
                """,
                (m_id, comp_name, mat_type),
            )

        cur.execute("SELECT Sensor_ID FROM TBL_SENSOR_MASTER WHERE Machine_ID = %s;", (m_id,))
        if not cur.fetchone():
            cur.execute(
                """
                INSERT INTO TBL_SENSOR_MASTER (Machine_ID, Sensor_Type, Manufacturer, Installation_Date, Calibration_Date, Status)
                VALUES (%s, 'Acoustic Sensor', 'MAX4466 / MEMS', CURRENT_DATE, CURRENT_DATE, 'Active');
                """,
                (m_id,),
            )

    # 3. Seed Defect Categories
    defects = [
        ("Micro Crack Signature", "High-frequency impulsive structural crack ringing (2-5 kHz kurtosis spike).", "High"),
        ("Pressure/Seal Leak", "Broadband turbulent spectral flatness hiss from pressurized seal failure.", "High"),
        ("Material Fatigue", "Cyclic harmonic sub-surface wear modulated across MFCC bands.", "Medium"),
    ]
    for d_name, d_desc, d_sev in defects:
        cur.execute("SELECT 1 FROM TBL_DEFECT_CATEGORY_MASTER WHERE Defect_Name = %s;", (d_name,))
        if not cur.fetchone():
            cur.execute(
                """
                INSERT INTO TBL_DEFECT_CATEGORY_MASTER (Defect_Name, Description, Severity_Level)
                VALUES (%s, %s, %s);
                """,
                (d_name, d_desc, d_sev),
            )

    # 4. Seed Maintenance Actions Master
    actions = [
        ("Component Replacement", "Replace worn seals, cracked housings, or fractured shafts.", 250.0),
        ("Lubrication", "Apply high-temperature synthetic bearing grease and flush housing.", 45.0),
        ("Calibration", "Recalibrate acoustic/vibration baseline and torque alignment.", 80.0),
        ("Inspection", "Perform detailed NDT ultrasonic and resonance tap inspection.", 60.0),
    ]
    for a_name, a_desc, a_cost in actions:
        cur.execute("SELECT 1 FROM TBL_MAINTENANCE_ACTION_MASTER WHERE Action_Name = %s;", (a_name,))
        if not cur.fetchone():
            cur.execute(
                """
                INSERT INTO TBL_MAINTENANCE_ACTION_MASTER (Action_Name, Description, Estimated_Cost)
                VALUES (%s, %s, %s);
                """,
                (a_name, a_desc, a_cost),
            )

    # 5. Seed AI Models Master
    cur.execute("SELECT COUNT(*) FROM TBL_AI_MODEL_MASTER WHERE Model_Name LIKE 'WaveMelAttNet%';")
    if cur.fetchone()[0] == 0:
        cur.execute(
            """
            INSERT INTO TBL_AI_MODEL_MASTER (Model_Name, Algorithm_Type, Framework, Version, Deployment_Type)
            VALUES
            ('WaveMelAttNet TinyML', 'Separable CNN + Attention XAI', 'TensorFlow Lite INT8', '2.0', 'Edge'),
            ('FirstShotMahalanobisASD', 'Normal-Only PCA Mahalanobis', 'Scikit-Learn', '2.0', 'Edge'),
            ('WhitenedRootCauseClusterer', '42D PCA-Whitened K-Means', 'Scikit-Learn', '2.0', 'Cloud/Edge');
            """
        )

    # 6. Seed Sample Maintenance Logs if empty
    cur.execute("SELECT COUNT(*) FROM TBL_MAINTENANCE_LOG;")
    if cur.fetchone()[0] == 0:
        cur.execute(
            """
            INSERT INTO TBL_MAINTENANCE_LOG (Machine_Name, Component_Name, Action_Taken, Technician_Name, Notes, Operational_Status)
            VALUES
            ('Live Valve Stream', 'High-Pressure Seal', 'Seal replacement and hydraulic pressure test', 'Yogen Gharge', 'Replaced degraded buna-n o-ring after acoustic micro-leak alert. Post-test pressure holding steady at 120 PSI.', 'Resolved'),
            ('Live Pump Stream', 'Impeller Bearing Assembly', 'Bearing lubrication and ultrasonic alignment', 'Harsh Ghotkar', 'Acoustic fatigue signature detected. Regreased bearing housing with synthetic polyurea grease.', 'Resolved'),
            ('Edge MQTT/Serial Node', 'Metal Test Specimen', 'Micro-crack inspection and vibration dampening', 'Pradnyan Dongre', 'Verified resonance damping calibration across Aluminum and Steel test specimens.', 'Resolved');
            """
        )

    conn.commit()
    cur.execute("SELECT table_name FROM information_schema.tables WHERE table_schema='public' ORDER BY table_name;")
    tables = [t[0] for t in cur.fetchall()]
    print(f"[INFO] Total public tables in vit_ind_03_db: {len(tables)}")
    for t in tables:
        cur.execute(f"SELECT COUNT(*) FROM {t};")
        print(f"   - {t}: {cur.fetchone()[0]} rows")

    cur.close()
    conn.close()


if __name__ == "__main__":
    migrate()
