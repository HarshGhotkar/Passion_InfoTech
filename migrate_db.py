import psycopg2

DB_CREDENTIALS = {
    'dbname': 'vit_ind_03_db',
    'user': 'postgres',
    'password': 'password',
    'host': 'localhost',
    'port': 5432
}

def migrate():
    conn = psycopg2.connect(**DB_CREDENTIALS)
    cur = conn.cursor()

    migration_sql = """
    -- Enable uuid extension
    CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

    -- 10. TBL_AI_INFERENCE_RESULTS
    CREATE TABLE IF NOT EXISTS TBL_AI_INFERENCE_RESULTS (
        Inference_ID UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
        Audio_ID UUID,
        Predicted_Material VARCHAR(100),
        Material_Confidence REAL,
        Crack_Detected BOOLEAN,
        Crack_Confidence REAL,
        Timestamp TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
    );

    CREATE INDEX IF NOT EXISTS idx_inference_audio ON TBL_AI_INFERENCE_RESULTS(Audio_ID);

    -- 11. TBL_MAINTENANCE_LOG (Feature F05: Digital Maintenance History)
    CREATE TABLE IF NOT EXISTS TBL_MAINTENANCE_LOG (
        Log_ID UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
        Machine_ID UUID,
        Machine_Name VARCHAR(255) NOT NULL,
        Component_Name VARCHAR(255),
        Action_Taken VARCHAR(255) NOT NULL,
        Technician_Name VARCHAR(255) NOT NULL,
        Notes TEXT,
        Operational_Status VARCHAR(50) DEFAULT 'Resolved',
        Logged_At TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
    );

    CREATE INDEX IF NOT EXISTS idx_maint_machine ON TBL_MAINTENANCE_LOG(Machine_ID);
    CREATE INDEX IF NOT EXISTS idx_maint_date ON TBL_MAINTENANCE_LOG(Logged_At);
    """

    cur.execute(migration_sql)
    conn.commit()
    print("[SUCCESS] Migration executed successfully.")

    cur.execute("SELECT table_name FROM information_schema.tables WHERE table_schema='public';")
    tables = [t[0] for t in cur.fetchall()]
    print("[INFO] Current public tables in vit_ind_03_db:", tables)

    # Insert sample seed maintenance logs if empty
    cur.execute("SELECT COUNT(*) FROM TBL_MAINTENANCE_LOG;")
    count = cur.fetchone()[0]
    if count == 0:
        seed_sql = """
        INSERT INTO TBL_MAINTENANCE_LOG (Machine_Name, Component_Name, Action_Taken, Technician_Name, Notes, Operational_Status)
        VALUES 
        ('Industrial Valve V-101', 'High-Pressure Seal', 'Seal replacement and hydraulic pressure test', 'Yogen Gharge', 'Replaced degraded buna-n o-ring after acoustic micro-leak alert. Post-test pressure holding steady at 120 PSI.', 'Resolved'),
        ('Centrifugal Pump P-204', 'Impeller Bearing Assembly', 'Bearing lubrication and ultrasonic alignment', 'Harsh Ghotkar', 'Acoustic fatigue signature detected. Regreased bearing housing with synthetic polyurea grease.', 'Resolved'),
        ('CNC Milling Workbench', 'Spindle Drive Chuck', 'Micro-crack inspection and vibration dampening', 'Pradnyan Dongre', 'Visual and acoustic inspection verified surface micro-fissure. Replaced chuck mount and recalibrated spindle.', 'Resolved');
        """
        cur.execute(seed_sql)
        conn.commit()
        print("[SUCCESS] Seeded initial maintenance history records into TBL_MAINTENANCE_LOG.")

    cur.close()
    conn.close()

if __name__ == "__main__":
    migrate()
