# =============================================================================
# HOSPITAL READMISSION RISK ANALYSIS PLATFORM
# Phase 1: ETL Pipeline — Extract, Transform, Load
# =============================================================================
# OVERVIEW OF WHAT THIS FILE DOES:
#   1. EXTRACT  — Load raw CSVs into Pandas DataFrames
#   2. TRANSFORM — Clean, decode, engineer features, normalize into 4 tables
#   3. LOAD      — Write all 4 normalized tables into a SQL database
#   4. VERIFY    — Run inspection queries so you can confirm everything is correct
#
# LOCAL TESTING:  Uses SQLite  (zero setup, built into Python)
# PRODUCTION:     Swap the 3 lines under "DATABASE CONNECTION" to use PostgreSQL
# =============================================================================

import pandas as pd          # DataFrames — our primary data manipulation tool
import numpy as np           # Numerical operations and NaN handling
import sqlite3               # Built-in SQL database for local testing
import os                    # File path utilities
import warnings
warnings.filterwarnings('ignore')  # Suppress minor pandas version warnings

# =============================================================================
# SECTION 0: CONFIGURATION
# All file paths and settings live here so nothing is hardcoded deeper in the
# script. If you move files, you only need to change this section.
# =============================================================================

# Resolve paths relative to this script's location so it works anywhere
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))

# Input raw data files
RAW_DATA    = os.path.join(BASE_DIR, "diabetic_data.csv")
IDS_MAP     = os.path.join(BASE_DIR, "IDS_mapping.csv")

# Output: the SQLite database file (created automatically if it doesn't exist)
DB_PATH     = os.path.join(BASE_DIR, "readmission.db")

# Output: cleaned CSVs for Tableau (written at end of script)
OUTPUT_DIR  = BASE_DIR

print("=" * 65)
print("  HOSPITAL READMISSION RISK ANALYSIS — PHASE 1: ETL PIPELINE")
print("=" * 65)


# =============================================================================
# SECTION 1: EXTRACT — Load Raw Data
# =============================================================================
# pd.read_csv() reads the CSV file and returns a DataFrame — a 2D table with
# labeled rows (index) and columns. Think of it as an in-memory spreadsheet.
# =============================================================================

print("\n[1/6] EXTRACTING RAW DATA...")
print("-" * 45)

# Load the main encounters dataset
# na_values=['?'] tells Pandas to treat every '?' it finds as a proper NaN
# (Not a Number) — Python's universal missing value marker. This is critical
# because the raw data uses '?' as its missing placeholder, not blank cells.
df_raw = pd.read_csv(RAW_DATA, na_values=['?'])

print(f"  ✓ diabetic_data.csv loaded")
print(f"    Rows: {df_raw.shape[0]:,}  |  Columns: {df_raw.shape[1]}")

# Load the ID mapping file — this decodes integer codes into human-readable
# labels (e.g., admission_type_id=1 → "Emergency")
df_map = pd.read_csv(IDS_MAP)

print(f"  ✓ IDS_mapping.csv loaded")
print(f"    Rows: {df_map.shape[0]}  |  Columns: {df_map.shape[1]}")


# =============================================================================
# SECTION 2: PARSE THE ID MAPPING FILE
# =============================================================================
# The IDS_mapping.csv stores 3 different lookup tables stacked vertically in
# one file, separated by blank rows. We need to split them apart.
#
# Strategy: We detect the "section headers" by finding rows where the first
# column equals the column name itself (i.e., a header row was repeated).
# =============================================================================

print("\n[2/6] PARSING ID MAPPING TABLES...")
print("-" * 45)

# dropna(how='all') removes completely blank rows (the separators between
# the 3 lookup tables). This leaves us only real data rows.
df_map_clean = df_map.dropna(how='all').reset_index(drop=True)

# We'll build 3 separate lookup dictionaries: {int_id: "description"}
# A dictionary gives us O(1) lookup speed — ideal for mapping millions of rows.
admission_type_map       = {}
discharge_disposition_map = {}
admission_source_map     = {}

# State machine: track which section we're currently reading
current_section = None

for _, row in df_map_clean.iterrows():
    # row[0] is the first column value; row[1] is the description
    key = str(row.iloc[0]).strip()
    val = str(row.iloc[1]).strip() if pd.notna(row.iloc[1]) else None

    # Detect section header rows — these are rows where the key matches
    # the column name exactly, meaning the CSV repeated its header mid-file
    if key == 'admission_type_id':
        current_section = 'admission_type'
        continue
    elif key == 'discharge_disposition_id':
        current_section = 'discharge_disposition'
        continue
    elif key == 'admission_source_id':
        current_section = 'admission_source'
        continue

    # Skip if we somehow get a non-numeric key or no value
    if not key.isdigit() or val is None:
        continue

    # Store int(key) → description in the right dictionary
    if current_section == 'admission_type':
        admission_type_map[int(key)] = val
    elif current_section == 'discharge_disposition':
        discharge_disposition_map[int(key)] = val
    elif current_section == 'admission_source':
        admission_source_map[int(key)] = val

print(f"  ✓ admission_type_map:        {len(admission_type_map)} entries")
print(f"  ✓ discharge_disposition_map: {len(discharge_disposition_map)} entries")
print(f"  ✓ admission_source_map:      {len(admission_source_map)} entries")


# =============================================================================
# SECTION 3: TRANSFORM — Clean & Engineer Features
# =============================================================================
# This is the heart of the ETL. We perform 6 cleaning steps on df_raw before
# splitting it into normalized tables.
# =============================================================================

print("\n[3/6] TRANSFORMING DATA...")
print("-" * 45)

df = df_raw.copy()  # Always work on a copy — preserve the original for auditing

# ── STEP 3A: DROP COLUMNS WITH EXTREME MISSINGNESS ──────────────────────────
# 'weight' is missing in 97% of rows (98,569 / 101,766). Imputing or keeping
# a column that's nearly entirely null introduces more noise than signal.
# 'payer_code' is missing in ~40% of rows and is not clinically relevant
# to readmission risk — it's a billing artifact.

cols_to_drop = ['weight', 'payer_code']
df.drop(columns=cols_to_drop, inplace=True)
# inplace=True modifies df directly instead of returning a new DataFrame

print(f"  ✓ Step 3A: Dropped high-missingness columns: {cols_to_drop}")

# ── STEP 3B: REMOVE DECEASED / NON-RETURNING PATIENTS ───────────────────────
# discharge_disposition_id = 11 means the patient "Expired" (died) during
# the encounter. It makes no clinical sense to predict their readmission.
# Similarly, IDs 13/14 = Hospice patients who are not expected to return.
# Keeping them would bias our model's readmission rates downward artificially.

rows_before = len(df)
df = df[~df['discharge_disposition_id'].isin([11, 13, 14])]
# ~ is the bitwise NOT operator — it inverts the boolean mask, so we KEEP
# all rows where discharge_disposition_id is NOT in [11, 13, 14]
rows_removed = rows_before - len(df)
print(f"  ✓ Step 3B: Removed {rows_removed:,} expired/hospice encounters → {len(df):,} rows remain")

# ── STEP 3C: DEDUPLICATE PATIENTS ───────────────────────────────────────────
# Some patients appear multiple times across different hospital visits.
# For the patient-level dimension table, we only want one row per patient.
# We keep the FIRST encounter (earliest encounter_id) per patient.
# (The full encounter history is preserved in the encounters table.)

df_patients_dedup = (
    df.sort_values('encounter_id')           # Sort so earliest encounter comes first
      .drop_duplicates(subset='patient_nbr', keep='first')  # Keep first row per patient
      .reset_index(drop=True)                # Reset index to 0,1,2,... after dedup
)
print(f"  ✓ Step 3C: Deduplicated to {len(df_patients_dedup):,} unique patients")

# ── STEP 3D: DECODE ID COLUMNS ───────────────────────────────────────────────
# Replace integer codes with human-readable strings using our lookup dicts.
# .map(dictionary) replaces each value in a Series using the dict as a lookup.
# If a value isn't in the dict, .map() returns NaN — handled by fillna below.

df['admission_type']        = df['admission_type_id'].map(admission_type_map).fillna('Unknown')
df['discharge_disposition'] = df['discharge_disposition_id'].map(discharge_disposition_map).fillna('Unknown')
df['admission_source']      = df['admission_source_id'].map(admission_source_map).fillna('Unknown')

print(f"  ✓ Step 3D: Decoded 3 ID columns to human-readable labels")

# ── STEP 3E: ENGINEER THE TARGET VARIABLE ───────────────────────────────────
# The raw 'readmitted' column has 3 values: 'NO', '<30', '>30'
# For our predictive model (Phase 4), we need a BINARY target:
#   - readmitted_30d = 1  if readmitted within 30 days ('<30') — HIGH RISK
#   - readmitted_30d = 0  for all other cases (no readmission or >30 days)
#
# Why <30 days specifically? The CMS Hospital Readmissions Reduction Program
# penalizes hospitals financially for readmissions within 30 days. This is
# the industry-standard clinical threshold.

df['readmitted_30d'] = (df['readmitted'] == '<30').astype(int)
# .astype(int) converts True/False booleans to 1/0 integers

readmit_rate = df['readmitted_30d'].mean() * 100
print(f"  ✓ Step 3E: Engineered binary target 'readmitted_30d'")
print(f"             30-day readmission rate: {readmit_rate:.2f}%")

# ── STEP 3F: ENGINEER MEDICATION INTENSITY SCORE ────────────────────────────
# The 23 individual medication columns each have values: No/Steady/Up/Down
# Rather than one-hot encoding all 23 (explosion of columns), we engineer
# a single numeric 'medication_intensity' score:
#   - 'No'     → 0  (not prescribed)
#   - 'Steady' → 1  (prescribed, dose unchanged)
#   - 'Up'     → 2  (dose increased — clinically more significant)
#   - 'Down'   → 1  (dose decreased)
#
# Summing across all 23 gives a single score representing overall medication
# burden. Higher scores = more complex/intensive medication regimens.

MED_COLS = [
    'metformin', 'repaglinide', 'nateglinide', 'chlorpropamide',
    'glimepiride', 'acetohexamide', 'glipizide', 'glyburide',
    'tolbutamide', 'pioglitazone', 'rosiglitazone', 'acarbose',
    'miglitol', 'troglitazone', 'tolazamide', 'examide',
    'citoglipton', 'insulin', 'glyburide-metformin',
    'glipizide-metformin', 'glimepiride-pioglitazone',
    'metformin-rosiglitazone', 'metformin-pioglitazone'
]

# Map text → numeric score for each medication column
med_score_map = {'No': 0, 'Steady': 1, 'Up': 2, 'Down': 1}

for col in MED_COLS:
    # fillna('No') treats missing medication data as "not prescribed"
    df[col + '_score'] = df[col].fillna('No').map(med_score_map).fillna(0)

# Sum all 23 score columns into one composite score per encounter
score_cols = [c + '_score' for c in MED_COLS]
df['medication_intensity'] = df[score_cols].sum(axis=1)
# axis=1 means sum across columns (row-wise), not down rows (column-wise)

print(f"  ✓ Step 3F: Engineered 'medication_intensity' score")
print(f"             Range: {df['medication_intensity'].min()} – {df['medication_intensity'].max()}")
print(f"             Mean:  {df['medication_intensity'].mean():.2f}")


# =============================================================================
# SECTION 4: NORMALIZE — Split into 4 Relational Tables
# =============================================================================
# "Normalization" means organizing data to reduce redundancy by splitting one
# big flat table into smaller, related tables. This follows 3NF (Third Normal
# Form) design principles.
#
# Our schema:
#
#   patients (1 row per patient)
#       └── encounters (1 row per hospital visit)
#               └── medications (1 row per medication per encounter)
#               └── diagnoses   (1 row per diagnosis per encounter)
#
# Primary keys (PK) uniquely identify each row.
# Foreign keys (FK) link child tables back to their parent tables.
# =============================================================================

print("\n[4/6] NORMALIZING INTO RELATIONAL TABLES...")
print("-" * 45)

# ── TABLE 1: patients ────────────────────────────────────────────────────────
# One row per unique patient. Stores demographic information that doesn't
# change between hospital visits.
# PK: patient_nbr

dim_patients = df_patients_dedup[[
    'patient_nbr',  # PK — unique patient identifier
    'race',
    'gender',
    'age'           # Age bracket string e.g. '[40-50)'
]].copy()

dim_patients.rename(columns={'patient_nbr': 'patient_id'}, inplace=True)

print(f"  ✓ dim_patients:   {len(dim_patients):>7,} rows × {dim_patients.shape[1]} cols  (PK: patient_id)")

# ── TABLE 2: encounters ──────────────────────────────────────────────────────
# One row per hospital visit. This is the central fact table — it links to
# patients via patient_id (FK) and contains all visit-level clinical data.
# PK: encounter_id  |  FK: patient_id → patients.patient_id

fact_encounters = df[[
    'encounter_id',            # PK
    'patient_nbr',             # FK → patients
    'admission_type',          # Decoded: 'Emergency', 'Elective', etc.
    'discharge_disposition',   # Decoded: 'Discharged to home', etc.
    'admission_source',        # Decoded: 'Emergency Room', etc.
    'time_in_hospital',        # Length of stay in days (integer)
    'num_lab_procedures',      # Number of lab tests performed
    'num_procedures',          # Number of non-lab procedures
    'num_medications',         # Number of distinct medications administered
    'number_outpatient',       # Outpatient visits in prior year
    'number_emergency',        # Emergency visits in prior year
    'number_inpatient',        # Inpatient visits in prior year
    'number_diagnoses',        # Total number of diagnoses entered
    'max_glu_serum',           # Max glucose serum test result
    'A1Cresult',               # HbA1c test result category
    'change',                  # Was diabetes medication changed? Ch/No
    'diabetesMed',             # Was any diabetes medication prescribed? Yes/No
    'medication_intensity',    # Our engineered composite score
    'readmitted',              # Raw: 'NO', '<30', '>30'
    'readmitted_30d'           # Engineered binary target: 0 or 1
]].copy()

fact_encounters.rename(columns={'patient_nbr': 'patient_id'}, inplace=True)

print(f"  ✓ fact_encounters: {len(fact_encounters):>7,} rows × {fact_encounters.shape[1]} cols  (PK: encounter_id, FK: patient_id)")

# ── TABLE 3: medications ─────────────────────────────────────────────────────
# One row per medication per encounter — this is called a "long format" table.
# Instead of 23 wide columns, we have (encounter_id, drug_name, dosage_change).
# This makes SQL queries like "find all patients on insulin" vastly simpler.
# PK: composite (encounter_id + drug_name)  |  FK: encounter_id → encounters

med_rows = []  # We'll accumulate rows here, then build DataFrame at once

for col in MED_COLS:
    # For each medication column, select encounter_id + that med's value
    temp = df[['encounter_id', col]].copy()
    temp.columns = ['encounter_id', 'dosage_status']   # Standardize column name
    temp['drug_name'] = col                             # Add the drug name as a column
    temp = temp[temp['dosage_status'] != 'No']          # Drop rows where med not prescribed
    temp = temp[temp['dosage_status'].notna()]          # Drop NaN rows
    med_rows.append(temp)

# pd.concat() stacks all the individual medication DataFrames vertically
bridge_medications = pd.concat(med_rows, ignore_index=True)[
    ['encounter_id', 'drug_name', 'dosage_status']
]

print(f"  ✓ bridge_medications: {len(bridge_medications):>6,} rows × {bridge_medications.shape[1]} cols  (FK: encounter_id)")

# ── TABLE 4: diagnoses ───────────────────────────────────────────────────────
# Each encounter can have up to 3 diagnosis codes (diag_1, diag_2, diag_3).
# We "melt" these wide columns into long format: one row per diagnosis.
# This makes it easy to query "all encounters with a cardiovascular diagnosis."
# PK: composite (encounter_id + diagnosis_position)  |  FK: encounter_id

# pd.melt() pivots columns into rows — the inverse of pd.pivot()
# id_vars: columns to keep as-is (identifiers)
# value_vars: columns to melt (diag_1, diag_2, diag_3)
# var_name: name for the new column that stores 'diag_1'/'diag_2'/'diag_3'
# value_name: name for the new column that stores the actual ICD code

bridge_diagnoses = df[['encounter_id', 'diag_1', 'diag_2', 'diag_3']].melt(
    id_vars='encounter_id',
    value_vars=['diag_1', 'diag_2', 'diag_3'],
    var_name='diagnosis_position',
    value_name='icd_code'
)

# Remove rows with no diagnosis code (NaN) — not every encounter has 3 diagnoses
bridge_diagnoses = bridge_diagnoses.dropna(subset=['icd_code']).reset_index(drop=True)

# Clean up the position label: 'diag_1' → '1', 'diag_2' → '2', etc.
bridge_diagnoses['diagnosis_position'] = (
    bridge_diagnoses['diagnosis_position'].str.replace('diag_', '', regex=False)
)

print(f"  ✓ bridge_diagnoses:   {len(bridge_diagnoses):>6,} rows × {bridge_diagnoses.shape[1]} cols  (FK: encounter_id)")


# =============================================================================
# SECTION 5: LOAD — Write to SQL Database
# =============================================================================
# We use SQLite locally (zero install, built into Python).
# The connection and SQL syntax below is 100% compatible with PostgreSQL.
#
# TO SWITCH TO POSTGRESQL on your machine, replace the 3 lines marked
# "SQLITE" with the 3 lines marked "POSTGRESQL" (uncomment them).
# =============================================================================

print("\n[5/6] LOADING INTO SQL DATABASE...")
print("-" * 45)

# ── DATABASE CONNECTION ──────────────────────────────────────────────────────

# SQLITE (local testing) ↓
conn = sqlite3.connect(DB_PATH)
cursor = conn.cursor()
print(f"  ✓ Connected to SQLite: {DB_PATH}")

# POSTGRESQL (production) ↓  — uncomment these 3 lines and remove the 2 above
# import psycopg2
# conn = psycopg2.connect("host=localhost dbname=readmission user=postgres password=yourpassword")
# cursor = conn.cursor()

# ── CREATE TABLES WITH SQL DDL ───────────────────────────────────────────────
# DDL = Data Definition Language — SQL commands that define table structure.
# We use DROP TABLE IF EXISTS before each CREATE so the script is idempotent:
# you can run it multiple times without errors or duplicate data.

# executescript() runs multiple SQL statements at once (SQLite-specific).
# On PostgreSQL, use cursor.execute() for each statement individually,
# or wrap them in a single multi-statement string with conn.autocommit = True.

cursor.executescript("""

    -- ── patients table ──────────────────────────────────────────────────
    -- Stores one row per unique patient with demographic data.
    -- VARCHAR(50) = variable-length string up to 50 chars.
    -- NOT NULL = the database will reject any insert that omits this field.

    DROP TABLE IF EXISTS patients;
    CREATE TABLE patients (
        patient_id  INTEGER     PRIMARY KEY,   -- Unique patient identifier
        race        VARCHAR(50),               -- Self-reported race
        gender      VARCHAR(10),               -- 'Male' / 'Female' / 'Unknown'
        age         VARCHAR(10)                -- Age bracket e.g. '[40-50)'
    );

    -- ── encounters table ─────────────────────────────────────────────────
    -- Central fact table. One row per hospital visit.
    -- REFERENCES patients(patient_id) defines the FK constraint:
    -- the database will reject any encounter whose patient_id doesn't
    -- exist in the patients table — ensuring referential integrity.

    DROP TABLE IF EXISTS encounters;
    CREATE TABLE encounters (
        encounter_id          INTEGER     PRIMARY KEY,
        patient_id            INTEGER     REFERENCES patients(patient_id),
        admission_type        VARCHAR(50),
        discharge_disposition VARCHAR(100),
        admission_source      VARCHAR(100),
        time_in_hospital      INTEGER,        -- Length of stay (days)
        num_lab_procedures    INTEGER,
        num_procedures        INTEGER,
        num_medications       INTEGER,
        number_outpatient     INTEGER,
        number_emergency      INTEGER,
        number_inpatient      INTEGER,
        number_diagnoses      INTEGER,
        max_glu_serum         VARCHAR(10),    -- '>300', '>200', 'Normal', 'None'
        A1Cresult             VARCHAR(10),    -- '>8', '>7', 'Normal', 'None'
        change                VARCHAR(5),     -- 'Ch' (changed) or 'No'
        diabetesMed           VARCHAR(5),     -- 'Yes' or 'No'
        medication_intensity  INTEGER,        -- Our engineered composite score
        readmitted            VARCHAR(5),     -- Raw: 'NO', '<30', '>30'
        readmitted_30d        INTEGER         -- Binary target: 0 or 1
    );

    -- ── medications table ─────────────────────────────────────────────────
    -- One row per prescribed medication per encounter (long format).
    -- Composite PK prevents duplicate (encounter, drug) combinations.

    DROP TABLE IF EXISTS medications;
    CREATE TABLE medications (
        encounter_id    INTEGER     REFERENCES encounters(encounter_id),
        drug_name       VARCHAR(50) NOT NULL,
        dosage_status   VARCHAR(10),           -- 'Steady', 'Up', or 'Down'
        PRIMARY KEY (encounter_id, drug_name)  -- Composite primary key
    );

    -- ── diagnoses table ───────────────────────────────────────────────────
    -- One row per diagnosis code per encounter.
    -- icd_code stores ICD-9 codes (e.g., '250.01' = Type 2 Diabetes).

    DROP TABLE IF EXISTS diagnoses;
    CREATE TABLE diagnoses (
        encounter_id        INTEGER     REFERENCES encounters(encounter_id),
        diagnosis_position  VARCHAR(5)  NOT NULL,   -- '1', '2', or '3'
        icd_code            VARCHAR(10) NOT NULL,
        PRIMARY KEY (encounter_id, diagnosis_position)
    );

""")

print("  ✓ SQL schema created (4 tables with PK/FK constraints)")

# ── INSERT DATA USING PANDAS to_sql() ────────────────────────────────────────
# .to_sql() writes a DataFrame directly into a SQL table.
# if_exists='append' adds rows without dropping the table structure we just
# created. if_exists='replace' would drop and recreate the table (losing FKs).
# index=False prevents Pandas from writing its 0,1,2... row index as a column.

dim_patients.to_sql('patients', conn, if_exists='append', index=False)
print(f"  ✓ Loaded patients:    {len(dim_patients):>7,} rows")

fact_encounters.to_sql('encounters', conn, if_exists='append', index=False)
print(f"  ✓ Loaded encounters:  {len(fact_encounters):>7,} rows")

# For large tables, insert in chunks to avoid memory issues.
# chunksize=10000 sends 10,000 rows per INSERT batch instead of all at once.
bridge_medications.to_sql('medications', conn, if_exists='append', index=False, chunksize=10000)
print(f"  ✓ Loaded medications: {len(bridge_medications):>7,} rows")

bridge_diagnoses.to_sql('diagnoses', conn, if_exists='append', index=False, chunksize=10000)
print(f"  ✓ Loaded diagnoses:   {len(bridge_diagnoses):>7,} rows")

conn.commit()  # Commit the transaction — makes all inserts permanent
print("  ✓ Transaction committed")


# =============================================================================
# SECTION 6: VERIFY — Inspect Every Table
# =============================================================================
# This section runs 10 SQL queries so you can visually confirm:
#   - Row counts match expectations
#   - FK relationships are intact
#   - Data looks clean (no leftover '?' placeholders, correct decoded values)
#   - Engineered columns (readmitted_30d, medication_intensity) are correct
# =============================================================================

print("\n[6/6] VERIFICATION QUERIES")
print("=" * 65)

def run_query(title, sql, limit=10):
    """
    Helper function: runs a SQL query and pretty-prints the result.
    pd.read_sql() executes SQL and returns the result as a DataFrame,
    which we then print in a nicely formatted table.
    """
    print(f"\n── {title} {'─' * max(0, 55 - len(title))}")
    result = pd.read_sql(sql, conn)
    if len(result) == 0:
        print("  (no rows returned)")
    else:
        print(result.to_string(index=False))
    return result

# ── QUERY 1: Row counts across all 4 tables ──────────────────────────────────
# UNION ALL stacks result sets vertically — each SELECT returns one row,
# giving us a single summary table of counts.
run_query("TABLE ROW COUNTS", """
    SELECT 'patients'    AS table_name, COUNT(*) AS row_count FROM patients
    UNION ALL
    SELECT 'encounters'  AS table_name, COUNT(*) AS row_count FROM encounters
    UNION ALL
    SELECT 'medications' AS table_name, COUNT(*) AS row_count FROM medications
    UNION ALL
    SELECT 'diagnoses'   AS table_name, COUNT(*) AS row_count FROM diagnoses
""")

# ── QUERY 2: Sample patient rows ─────────────────────────────────────────────
run_query("SAMPLE: patients (first 5 rows)", """
    SELECT * FROM patients LIMIT 5
""")

# ── QUERY 3: Sample encounter rows with key engineered columns ───────────────
run_query("SAMPLE: encounters — key columns (first 5 rows)", """
    SELECT encounter_id, patient_id, admission_type, time_in_hospital,
           num_medications, medication_intensity, readmitted, readmitted_30d
    FROM encounters
    LIMIT 5
""")

# ── QUERY 4: Verify readmitted_30d is correct binary ─────────────────────────
# This confirms our target engineering: '<30' should map to 1, all else to 0
run_query("VERIFY: readmitted_30d binary encoding", """
    SELECT readmitted,
           readmitted_30d,
           COUNT(*) AS encounter_count,
           ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 2) AS pct
    FROM encounters
    GROUP BY readmitted, readmitted_30d
    ORDER BY readmitted_30d DESC
""")

# ── QUERY 5: KPI — Overall 30-day readmission rate ───────────────────────────
# AVG() on a 0/1 binary column gives the proportion directly
run_query("KPI: 30-Day Readmission Rate", """
    SELECT
        COUNT(*)                                        AS total_encounters,
        SUM(readmitted_30d)                             AS readmitted_30d_count,
        ROUND(AVG(readmitted_30d) * 100, 2)            AS readmission_rate_pct,
        ROUND(AVG(time_in_hospital), 2)                AS avg_length_of_stay_days,
        ROUND(AVG(num_medications), 2)                 AS avg_medications,
        ROUND(AVG(medication_intensity), 2)            AS avg_medication_intensity,
        ROUND(AVG(num_lab_procedures), 2)              AS avg_lab_procedures
    FROM encounters
""")

# ── QUERY 6: Readmission rate by age group (joined to patients) ──────────────
# This JOIN links encounters ↔ patients using the FK patient_id.
# GROUP BY + ORDER BY age bracket gives us the demographic breakdown.
run_query("EDA: Readmission Rate by Age Group", """
    SELECT
        p.age,
        COUNT(*)                                AS encounters,
        SUM(e.readmitted_30d)                   AS readmitted_30d,
        ROUND(AVG(e.readmitted_30d) * 100, 2)  AS readmission_rate_pct
    FROM encounters e
    JOIN patients p ON e.patient_id = p.patient_id
    GROUP BY p.age
    ORDER BY p.age
""")

# ── QUERY 7: Avg length of stay for readmitted vs not ────────────────────────
# CASE WHEN is SQL's if/else — here we label our binary 0/1 column clearly
run_query("EDA: Length of Stay vs Readmission", """
    SELECT
        CASE WHEN readmitted_30d = 1 THEN 'Readmitted <30d'
             ELSE 'Not Readmitted <30d' END     AS readmission_group,
        COUNT(*)                                AS encounters,
        ROUND(AVG(time_in_hospital), 2)         AS avg_los_days,
        ROUND(AVG(num_medications), 2)          AS avg_medications,
        ROUND(AVG(num_lab_procedures), 2)       AS avg_lab_procedures
    FROM encounters
    GROUP BY readmitted_30d
""")

# ── QUERY 8: Medication intensity distribution ────────────────────────────────
# This confirms our engineered score behaves as expected (higher score = more meds)
run_query("EDA: Medication Intensity vs Readmission (high vs low)", """
    SELECT
        CASE WHEN medication_intensity >= 8 THEN 'High Intensity (8+)'
             WHEN medication_intensity >= 4 THEN 'Medium Intensity (4-7)'
             ELSE 'Low Intensity (0-3)'    END  AS intensity_group,
        COUNT(*)                                AS encounters,
        ROUND(AVG(readmitted_30d) * 100, 2)    AS readmission_rate_pct,
        ROUND(AVG(num_medications), 2)          AS avg_medications
    FROM encounters
    GROUP BY intensity_group
    ORDER BY readmission_rate_pct DESC
""")

# ── QUERY 9: Top 10 most prescribed medications ───────────────────────────────
run_query("MEDICATIONS: Top 10 Most Prescribed", """
    SELECT drug_name,
           COUNT(*)                                 AS times_prescribed,
           SUM(CASE WHEN dosage_status = 'Up'   THEN 1 ELSE 0 END) AS dose_increased,
           SUM(CASE WHEN dosage_status = 'Down' THEN 1 ELSE 0 END) AS dose_decreased,
           SUM(CASE WHEN dosage_status = 'Steady' THEN 1 ELSE 0 END) AS dose_steady
    FROM medications
    GROUP BY drug_name
    ORDER BY times_prescribed DESC
    LIMIT 10
""")

# ── QUERY 10: Verify FK integrity — no orphaned encounters ───────────────────
# A LEFT JOIN that returns NULLs in the right table means FK orphans exist.
# COUNT of NULL patient_ids should be 0 if our schema is clean.
run_query("INTEGRITY: Orphaned encounters (should be 0)", """
    SELECT COUNT(*) AS orphaned_encounters
    FROM encounters e
    LEFT JOIN patients p ON e.patient_id = p.patient_id
    WHERE p.patient_id IS NULL
""")


# =============================================================================
# SECTION 7: EXPORT CLEANED CSVs FOR TABLEAU
# =============================================================================
# Tableau Public can't connect to a local database directly, so we export
# the 4 normalized tables as CSVs. Tableau will read these flat files.

print("\n[BONUS] EXPORTING CLEANED CSVs FOR TABLEAU...")
print("-" * 45)

exports = {
    'patients_clean.csv':    dim_patients,
    'encounters_clean.csv':  fact_encounters,
    'medications_clean.csv': bridge_medications,
    'diagnoses_clean.csv':   bridge_diagnoses
}

for filename, dataframe in exports.items():
    path = os.path.join(OUTPUT_DIR, filename)
    dataframe.to_csv(path, index=False)
    print(f"  ✓ Exported {filename:<30} ({len(dataframe):,} rows)")

conn.close()  # Always close the DB connection when done

print("\n" + "=" * 65)
print("  PHASE 1 COMPLETE ✓")
print("  Files written to:", OUTPUT_DIR)
print("  Next → Phase 2: EDA, KPI SQL Views, and Visualizations")
print("=" * 65)
