# =============================================================================
# HOSPITAL READMISSION RISK ANALYSIS PLATFORM
# Phase 2: EDA, KPI SQL Views & Risk Factor Analysis
# =============================================================================
# OVERVIEW OF WHAT THIS FILE DOES:
#   1. VIEWS       — Create 4 reusable SQL views (pre-built query templates)
#   2. KPIs        — Query and print your 4 headline KPI metrics
#   3. EDA Q1      — Which patients are most likely to be readmitted?
#   4. EDA Q2      — Does hospital stay length affect readmission?
#   5. EDA Q3      — Does number of medications correlate with readmission?
#   6. RISK        — Risk factor deep-dives (medications, LOS, age segments)
#   7. STATS       — Chi-square significance tests on key risk factors
#   8. PLOTS       — Save 6 publication-quality charts for Tableau/portfolio
#   9. EXPORT      — Write analysis-ready CSVs for Tableau dashboard
# =============================================================================

import sqlite3                          # Connect to our Phase 1 database
import pandas as pd                     # DataFrames for query results
import numpy as np                      # Numerical operations
import matplotlib.pyplot as plt         # Core plotting library
import matplotlib.patches as mpatches   # For custom legend handles
from scipy.stats import chi2_contingency  # Chi-square statistical test
import os
import warnings
warnings.filterwarnings('ignore')

# ── Matplotlib style settings ─────────────────────────────────────────────────
# These settings apply globally to every chart we create below.
# rcParams is matplotlib's global configuration dictionary.
plt.rcParams.update({
    'figure.facecolor': '#0f1117',   # Dark background for the whole figure
    'axes.facecolor':   '#1a1d27',   # Slightly lighter dark for the plot area
    'axes.edgecolor':   '#3a3d4a',   # Subtle border around each plot
    'axes.labelcolor':  '#e0e0e0',   # Light grey axis labels
    'xtick.color':      '#b0b0b0',   # Light tick marks
    'ytick.color':      '#b0b0b0',
    'text.color':       '#e0e0e0',   # Default text color
    'grid.color':       '#2a2d3a',   # Subtle gridlines
    'grid.linestyle':   '--',
    'grid.alpha':       0.6,
    'font.family':      'DejaVu Sans',
    'font.size':        11,
})

# Color palette — two accent colors used consistently across all charts
COLOR_PRIMARY   = '#4f9cf9'   # Blue  — "not readmitted" / main bars
COLOR_ACCENT    = '#f97b4f'   # Orange — "readmitted <30d" / highlight bars
COLOR_HIGHLIGHT = '#a78bfa'   # Purple — for third categories

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DB_PATH    = os.path.join(BASE_DIR, 'readmission.db')
OUTPUT_DIR = BASE_DIR

print("=" * 65)
print("  HOSPITAL READMISSION RISK ANALYSIS — PHASE 2: EDA & VIEWS")
print("=" * 65)

# ── Connect to the database built in Phase 1 ──────────────────────────────────
# We use the same SQLite file — all 4 normalized tables are already loaded.
conn   = sqlite3.connect(DB_PATH)
cursor = conn.cursor()
print(f"\n  ✓ Connected to: {DB_PATH}\n")


# =============================================================================
# SECTION 1: CREATE SQL VIEWS
# =============================================================================
# A VIEW is a saved SQL query that behaves exactly like a table.
# Benefits:
#   - Write complex JOIN + GROUP BY logic once, reuse it everywhere
#   - Tableau can connect to a view just like a real table
#   - If underlying data changes, the view auto-updates
#   - Hides complexity — analysts query 'vw_readmission_by_age' not raw SQL
#
# We create 4 views, each answering one of our core analytical questions.
# =============================================================================

print("[1/9] CREATING SQL VIEWS...")
print("-" * 45)

# DROP VIEW IF EXISTS first — makes this script safely re-runnable
# (idempotent). Without this, re-running would throw "view already exists".

# ── VIEW 1: vw_kpi_summary ────────────────────────────────────────────────────
# A single-row summary of our 4 headline KPIs. This is what populates the
# KPI cards at the top of the Tableau dashboard.
cursor.execute("DROP VIEW IF EXISTS vw_kpi_summary")
cursor.execute("""
    CREATE VIEW vw_kpi_summary AS
    SELECT
        COUNT(*)                            AS total_encounters,

        -- KPI 1: 30-Day Readmission Rate
        -- AVG on a 0/1 column = proportion; multiply by 100 for percentage
        ROUND(AVG(readmitted_30d) * 100, 2) AS readmission_rate_pct,

        -- KPI 2: Average Length of Stay
        ROUND(AVG(time_in_hospital), 2)     AS avg_length_of_stay_days,

        -- KPI 3: Medication Intensity
        -- AVG of our engineered composite score across all encounters
        ROUND(AVG(medication_intensity), 2) AS avg_medication_intensity,

        -- KPI 4: Lab Test Utilization
        ROUND(AVG(num_lab_procedures), 2)   AS avg_lab_procedures

    FROM encounters
""")
print("  ✓ Created: vw_kpi_summary")

# ── VIEW 2: vw_readmission_by_demographic ────────────────────────────────────
# Joins encounters ↔ patients so we can break readmission rate down by
# age, race, and gender simultaneously. Powers "Readmission by Demographic"
# dashboard section.
cursor.execute("DROP VIEW IF EXISTS vw_readmission_by_demographic")
cursor.execute("""
    CREATE VIEW vw_readmission_by_demographic AS
    SELECT
        p.age,
        p.race,
        p.gender,
        COUNT(*)                                    AS encounters,
        SUM(e.readmitted_30d)                       AS readmitted_30d_count,
        ROUND(AVG(e.readmitted_30d) * 100, 2)      AS readmission_rate_pct,
        ROUND(AVG(e.time_in_hospital), 2)           AS avg_los,
        ROUND(AVG(e.num_medications), 2)            AS avg_medications
    FROM encounters e
    -- INNER JOIN: only keeps rows where patient_id exists in both tables
    JOIN patients p ON e.patient_id = p.patient_id
    GROUP BY p.age, p.race, p.gender
""")
print("  ✓ Created: vw_readmission_by_demographic")

# ── VIEW 3: vw_medication_risk ────────────────────────────────────────────────
# Segments encounters into medication intensity tiers and measures readmission
# rate per tier. Powers "Medication Usage Trends" dashboard section.
cursor.execute("DROP VIEW IF EXISTS vw_medication_risk")
cursor.execute("""
    CREATE VIEW vw_medication_risk AS
    SELECT
        -- CASE WHEN = SQL's if/elif/else — creates a categorical label
        CASE
            WHEN num_medications >= 16 THEN '16+ medications (Very High)'
            WHEN num_medications >= 11 THEN '11-15 medications (High)'
            WHEN num_medications >= 6  THEN '6-10 medications (Medium)'
            ELSE '1-5 medications (Low)'
        END                                         AS medication_tier,

        -- MIN() here extracts the lower bound for ORDER BY sorting later
        MIN(num_medications)                        AS tier_lower_bound,

        COUNT(*)                                    AS encounters,
        SUM(readmitted_30d)                         AS readmitted_count,
        ROUND(AVG(readmitted_30d) * 100, 2)        AS readmission_rate_pct,
        ROUND(AVG(time_in_hospital), 2)             AS avg_los,
        ROUND(AVG(num_lab_procedures), 2)           AS avg_lab_procedures

    FROM encounters
    GROUP BY medication_tier
    -- ORDER BY the numeric lower bound so tiers sort Low → Very High
    ORDER BY tier_lower_bound
""")
print("  ✓ Created: vw_medication_risk")

# ── VIEW 4: vw_los_risk ───────────────────────────────────────────────────────
# Segments encounters by length-of-stay tiers and measures readmission rate.
# "Short stay" patients readmitted quickly may indicate premature discharge.
cursor.execute("DROP VIEW IF EXISTS vw_los_risk")
cursor.execute("""
    CREATE VIEW vw_los_risk AS
    SELECT
        CASE
            WHEN time_in_hospital <= 2  THEN '1-2 days (Short)'
            WHEN time_in_hospital <= 5  THEN '3-5 days (Medium)'
            WHEN time_in_hospital <= 9  THEN '6-9 days (Long)'
            ELSE '10+ days (Extended)'
        END                                         AS los_tier,
        MIN(time_in_hospital)                       AS tier_lower_bound,
        COUNT(*)                                    AS encounters,
        SUM(readmitted_30d)                         AS readmitted_count,
        ROUND(AVG(readmitted_30d) * 100, 2)        AS readmission_rate_pct,
        ROUND(AVG(num_medications), 2)              AS avg_medications,
        ROUND(AVG(num_lab_procedures), 2)           AS avg_lab_procedures

    FROM encounters
    GROUP BY los_tier
    ORDER BY tier_lower_bound
""")
print("  ✓ Created: vw_los_risk")

conn.commit()
print("  ✓ All 4 views committed to database\n")


# =============================================================================
# SECTION 2: KPI DASHBOARD METRICS
# =============================================================================
# Query vw_kpi_summary and display your 4 headline numbers.
# These are the metrics that will populate the KPI card row in Tableau.
# =============================================================================

print("[2/9] KPI METRICS")
print("-" * 45)

# pd.read_sql() runs the SQL and returns the result as a DataFrame directly.
# Since vw_kpi_summary returns exactly 1 row, .iloc[0] extracts that row
# as a Pandas Series so we can reference columns by name.
kpi = pd.read_sql("SELECT * FROM vw_kpi_summary", conn).iloc[0]

print(f"""
  ┌─────────────────────────────────────────────┐
  │              HEADLINE KPIs                  │
  ├─────────────────────────────────────────────┤
  │  Total Encounters:        {int(kpi['total_encounters']):>10,}       │
  │  30-Day Readmission Rate: {kpi['readmission_rate_pct']:>9.2f}%       │
  │  Avg Length of Stay:      {kpi['avg_length_of_stay_days']:>9.2f} days    │
  │  Avg Medication Intensity:{kpi['avg_medication_intensity']:>9.2f}        │
  │  Avg Lab Procedures:      {kpi['avg_lab_procedures']:>9.2f}        │
  └─────────────────────────────────────────────┘
""")


# =============================================================================
# SECTION 3: EDA QUESTION 1 — Which patients are most likely to be readmitted?
# =============================================================================
# We answer this by breaking readmission rate down across 3 demographic cuts:
#   - Age bracket
#   - Race
#   - Gender
# Then we identify the highest-risk segment via a multi-dimensional query.
# =============================================================================

print("[3/9] EDA Q1 — WHICH PATIENTS ARE MOST LIKELY TO BE READMITTED?")
print("-" * 45)

# ── Q1a: By Age ───────────────────────────────────────────────────────────────
# We query vw_readmission_by_demographic and GROUP BY age only,
# summing encounters and readmissions across all races and genders.
df_age = pd.read_sql("""
    SELECT
        age,
        SUM(encounters)          AS encounters,
        SUM(readmitted_30d_count) AS readmitted,
        ROUND(SUM(readmitted_30d_count) * 100.0 / SUM(encounters), 2) AS rate_pct
    FROM vw_readmission_by_demographic
    GROUP BY age
    ORDER BY age
""", conn)

print("\n  Readmission Rate by Age Group:")
print(df_age.to_string(index=False))

# ── Q1b: By Race ──────────────────────────────────────────────────────────────
df_race = pd.read_sql("""
    SELECT
        race,
        SUM(encounters)           AS encounters,
        SUM(readmitted_30d_count)  AS readmitted,
        ROUND(SUM(readmitted_30d_count) * 100.0 / SUM(encounters), 2) AS rate_pct
    FROM vw_readmission_by_demographic
    WHERE race IS NOT NULL
    GROUP BY race
    ORDER BY rate_pct DESC
""", conn)

print("\n  Readmission Rate by Race:")
print(df_race.to_string(index=False))

# ── Q1c: By Gender ────────────────────────────────────────────────────────────
df_gender = pd.read_sql("""
    SELECT
        gender,
        SUM(encounters)           AS encounters,
        SUM(readmitted_30d_count)  AS readmitted,
        ROUND(SUM(readmitted_30d_count) * 100.0 / SUM(encounters), 2) AS rate_pct
    FROM vw_readmission_by_demographic
    WHERE gender NOT IN ('Unknown', 'Invalid')
    GROUP BY gender
    ORDER BY rate_pct DESC
""", conn)

print("\n  Readmission Rate by Gender:")
print(df_gender.to_string(index=False))

# ── Q1d: Highest-risk demographic segment ────────────────────────────────────
# Find the single age+race+gender combination with the highest readmission
# rate, filtered to segments with at least 100 encounters (statistically
# meaningful — small groups have high variance in their rates).
df_top_segment = pd.read_sql("""
    SELECT age, race, gender, encounters, readmitted_30d_count, readmission_rate_pct
    FROM vw_readmission_by_demographic
    WHERE encounters >= 100
    ORDER BY readmission_rate_pct DESC
    LIMIT 5
""", conn)

print("\n  Top 5 Highest-Risk Demographic Segments (min 100 encounters):")
print(df_top_segment.to_string(index=False))


# =============================================================================
# SECTION 4: EDA QUESTION 2 — Does hospital stay length affect readmission?
# =============================================================================
# We query vw_los_risk to compare readmission rates across LOS tiers.
# We also look at the specific "short stay + readmitted" population — these
# are patients potentially discharged too early (premature discharge risk).
# =============================================================================

print("\n[4/9] EDA Q2 — DOES HOSPITAL STAY LENGTH AFFECT READMISSION?")
print("-" * 45)

df_los = pd.read_sql("SELECT * FROM vw_los_risk", conn)
print("\n  Readmission Rate by Length-of-Stay Tier:")
print(df_los[['los_tier', 'encounters', 'readmitted_count',
              'readmission_rate_pct', 'avg_medications']].to_string(index=False))

# ── Premature discharge risk flag ─────────────────────────────────────────────
# Patients with time_in_hospital <= 2 days who were readmitted within 30 days
# are our "premature discharge" candidates — a critical quality-of-care metric.
df_premature = pd.read_sql("""
    SELECT
        COUNT(*)                                        AS short_stay_encounters,
        SUM(readmitted_30d)                             AS readmitted_within_30d,
        ROUND(AVG(readmitted_30d) * 100, 2)            AS readmission_rate_pct,
        ROUND(AVG(num_medications), 2)                  AS avg_medications,
        ROUND(AVG(num_lab_procedures), 2)               AS avg_lab_procedures
    FROM encounters
    WHERE time_in_hospital <= 2
""", conn)

print("\n  ⚠  Premature Discharge Risk (Stay ≤ 2 days):")
print(df_premature.to_string(index=False))

# Correlation coefficient: measures linear relationship between two variables.
# Value ranges from -1 (perfect negative) to +1 (perfect positive).
# We use .corr() on the full encounters DataFrame for a quick numeric check.
df_enc = pd.read_sql("SELECT time_in_hospital, readmitted_30d FROM encounters", conn)
corr_los = df_enc['time_in_hospital'].corr(df_enc['readmitted_30d'])
print(f"\n  Pearson correlation (LOS vs readmitted_30d): {corr_los:.4f}")
print(f"  Interpretation: {'Positive' if corr_los > 0 else 'Negative'} relationship "
      f"({'weak' if abs(corr_los) < 0.1 else 'moderate' if abs(corr_los) < 0.3 else 'strong'})")


# =============================================================================
# SECTION 5: EDA QUESTION 3 — Does medication count correlate with readmission?
# =============================================================================
# We use vw_medication_risk to compare rates across medication tiers,
# then calculate Pearson correlation and run group-level statistics.
# =============================================================================

print("\n[5/9] EDA Q3 — DOES MEDICATION COUNT CORRELATE WITH READMISSION?")
print("-" * 45)

df_meds = pd.read_sql("SELECT * FROM vw_medication_risk", conn)
print("\n  Readmission Rate by Medication Tier:")
print(df_meds[['medication_tier', 'encounters', 'readmitted_count',
               'readmission_rate_pct', 'avg_los']].to_string(index=False))

# Pearson correlation between raw medication count and binary readmission
df_med_corr = pd.read_sql("SELECT num_medications, readmitted_30d FROM encounters", conn)
corr_med = df_med_corr['num_medications'].corr(df_med_corr['readmitted_30d'])
print(f"\n  Pearson correlation (num_medications vs readmitted_30d): {corr_med:.4f}")

# Mean medications for readmitted vs not — practical clinical comparison
df_med_mean = pd.read_sql("""
    SELECT
        CASE WHEN readmitted_30d = 1 THEN 'Readmitted <30d'
             ELSE 'Not Readmitted'  END AS group_label,
        COUNT(*)                        AS encounters,
        ROUND(AVG(num_medications), 2)  AS avg_medications,
        ROUND(AVG(medication_intensity),2) AS avg_intensity
    FROM encounters
    GROUP BY readmitted_30d
""", conn)
print("\n  Average Medications: Readmitted vs Not:")
print(df_med_mean.to_string(index=False))


# =============================================================================
# SECTION 6: RISK FACTOR DEEP DIVES
# =============================================================================
# These are the "insight" queries — concrete statements you can put on your
# resume and defend in interviews, e.g.:
#   "Patients with 16+ medications had X% higher readmission rates"
#   "African American patients aged 70-80 had the highest readmission rate"
# =============================================================================

print("\n[6/9] RISK FACTOR ANALYSIS")
print("-" * 45)

# ── RISK 1: A1C Result vs Readmission ─────────────────────────────────────────
# A1C is a blood sugar control marker. Poorly controlled diabetes (A1C >8)
# is a known clinical predictor of complications and readmission.
df_a1c = pd.read_sql("""
    SELECT
        COALESCE(A1Cresult, 'Not Tested')           AS a1c_result,
        COUNT(*)                                     AS encounters,
        ROUND(AVG(readmitted_30d) * 100, 2)         AS readmission_rate_pct,
        ROUND(AVG(num_medications), 2)               AS avg_medications
    FROM encounters
    GROUP BY A1Cresult
    ORDER BY readmission_rate_pct DESC
""", conn)
# COALESCE(x, y) returns x if x is not NULL, otherwise returns y.
# We use it to replace SQL NULLs with the readable label 'Not Tested'.
print("\n  Risk by A1C Result:")
print(df_a1c.to_string(index=False))

# ── RISK 2: Prior Inpatient Visits vs Readmission ─────────────────────────────
# Patients with prior inpatient visits are already known high-utilizers.
# This is one of the strongest predictors in clinical readmission models.
df_prior = pd.read_sql("""
    SELECT
        CASE
            WHEN number_inpatient = 0 THEN 'No prior inpatient visits'
            WHEN number_inpatient = 1 THEN '1 prior inpatient visit'
            WHEN number_inpatient <= 3 THEN '2-3 prior inpatient visits'
            ELSE '4+ prior inpatient visits'
        END                                         AS prior_inpatient_group,
        MIN(number_inpatient)                       AS sort_key,
        COUNT(*)                                    AS encounters,
        ROUND(AVG(readmitted_30d) * 100, 2)        AS readmission_rate_pct
    FROM encounters
    GROUP BY prior_inpatient_group
    ORDER BY sort_key
""", conn)
print("\n  Risk by Prior Inpatient Visits:")
print(df_prior[['prior_inpatient_group', 'encounters', 'readmission_rate_pct']].to_string(index=False))

# ── RISK 3: Insulin usage vs Readmission ─────────────────────────────────────
# Insulin-dependent patients have more severe diabetes. Dose changes (Up/Down)
# may reflect unstable control, which could elevate readmission risk.
df_insulin = pd.read_sql("""
    SELECT
        COALESCE(ins.insulin, 'No')                 AS insulin_status,
        COUNT(*)                                     AS encounters,
        ROUND(AVG(e.readmitted_30d) * 100, 2)       AS readmission_rate_pct,
        ROUND(AVG(e.time_in_hospital), 2)            AS avg_los
    FROM encounters e
    -- LEFT JOIN keeps all encounters, including those with no insulin record
    LEFT JOIN (
        SELECT DISTINCT encounter_id,
               dosage_status AS insulin
        FROM medications
        WHERE drug_name = 'insulin'
    ) ins ON e.encounter_id = ins.encounter_id
    GROUP BY ins.insulin
    ORDER BY readmission_rate_pct DESC
""", conn)

# The subquery above (SELECT DISTINCT ... FROM medications WHERE drug_name='insulin')
# extracts insulin status from our bridge_medications table and joins it back.
# This is the benefit of our normalized schema — we can query any single drug easily.
print("\n  Risk by Insulin Usage:")
print(df_insulin.to_string(index=False))


# =============================================================================
# SECTION 7: STATISTICAL SIGNIFICANCE TESTING
# =============================================================================
# A rate difference alone doesn't tell us if it's real or due to chance.
# Chi-square test tells us: "Is the relationship between X and Y statistically
# significant, or could it have occurred randomly?"
#
# If p-value < 0.05 → result is statistically significant (95% confidence)
# Chi-square statistic → larger = stronger association
# =============================================================================

print("\n[7/9] STATISTICAL SIGNIFICANCE TESTS (Chi-Square)")
print("-" * 45)

def chi_square_test(label, df_full, group_col, target_col='readmitted_30d'):
    """
    Runs a chi-square test of independence between a categorical variable
    and our binary readmission target.

    pd.crosstab() builds a contingency table:
      rows = unique values of group_col (e.g., 'Low', 'Medium', 'High')
      cols = 0 and 1 (not readmitted / readmitted)
      cells = counts

    chi2_contingency() takes that table and returns:
      chi2  = the test statistic (larger = stronger association)
      p     = p-value (probability this result occurred by chance)
      dof   = degrees of freedom
      _     = expected frequencies (not used here)
    """
    contingency = pd.crosstab(df_full[group_col], df_full[target_col])
    chi2, p, dof, _ = chi2_contingency(contingency)
    sig = "✓ SIGNIFICANT" if p < 0.05 else "✗ NOT significant"
    print(f"  {label:<40} χ²={chi2:>10.2f}  p={p:.2e}  {sig}")

# Load the full encounters + patients joined table for tests
df_full = pd.read_sql("""
    SELECT e.*, p.age, p.race, p.gender
    FROM encounters e
    JOIN patients p ON e.patient_id = p.patient_id
""", conn)

# Bin continuous variables into categories for chi-square
# pd.cut() divides a continuous column into labeled bins
df_full['med_tier'] = pd.cut(
    df_full['num_medications'],
    bins=[0, 5, 10, 15, 100],
    labels=['1-5', '6-10', '11-15', '16+']
)
df_full['los_tier'] = pd.cut(
    df_full['time_in_hospital'],
    bins=[0, 2, 5, 9, 100],
    labels=['1-2d', '3-5d', '6-9d', '10+d']
)

print()
chi_square_test("Age group vs readmission",           df_full, 'age')
chi_square_test("Race vs readmission",                df_full, 'race')
chi_square_test("Gender vs readmission",              df_full, 'gender')
chi_square_test("Medication tier vs readmission",     df_full, 'med_tier')
chi_square_test("Length of stay vs readmission",      df_full, 'los_tier')
chi_square_test("A1C result vs readmission",          df_full, 'A1Cresult')
chi_square_test("Diabetes medication vs readmission", df_full, 'diabetesMed')
chi_square_test("Insulin change vs readmission",      df_full, 'change')

print("\n  Note: p < 0.05 means the association is unlikely due to chance")


# =============================================================================
# SECTION 8: VISUALIZATIONS — 6 Charts
# =============================================================================
# We create 6 charts, each saved as a PNG for your portfolio and Tableau.
# Each chart is built with matplotlib using our consistent dark theme.
#
# Chart design pattern:
#   fig, ax = plt.subplots()  → creates a Figure (canvas) and Axes (plot area)
#   ax.bar() / ax.plot()      → draws the data
#   ax.set_*()                → labels and formatting
#   fig.savefig()             → writes the PNG file
# =============================================================================

print("\n[8/9] GENERATING VISUALIZATIONS...")
print("-" * 45)

def save_fig(fig, filename):
    """Save figure to output directory and close it to free memory."""
    path = os.path.join(OUTPUT_DIR, filename)
    # bbox_inches='tight' prevents labels from being clipped at edges
    # dpi=150 gives crisp resolution for portfolio / presentations
    fig.savefig(path, bbox_inches='tight', dpi=150,
                facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  ✓ Saved: {filename}")

# ── CHART 1: Readmission Rate by Age Group ───────────────────────────────────
fig, ax = plt.subplots(figsize=(11, 5))

# Sort age brackets so they appear in natural order on the x-axis
df_age_sorted = df_age.sort_values('age')

bars = ax.bar(
    df_age_sorted['age'],           # x-axis: age brackets
    df_age_sorted['rate_pct'],      # y-axis: readmission rate %
    color=COLOR_PRIMARY,
    edgecolor='#2a2d3a',
    linewidth=0.8,
    width=0.65
)

# Highlight the highest bar in the accent color for visual emphasis
max_idx = df_age_sorted['rate_pct'].idxmax()
bars[df_age_sorted.index.get_loc(max_idx)].set_color(COLOR_ACCENT)

# Annotate each bar with its exact rate value
# ax.text() places text at (x, y) coordinates in data space
for bar, rate in zip(bars, df_age_sorted['rate_pct']):
    ax.text(
        bar.get_x() + bar.get_width() / 2,  # Center of the bar horizontally
        bar.get_height() + 0.15,             # Slightly above the bar top
        f'{rate:.1f}%',
        ha='center', va='bottom',
        fontsize=9, color='#e0e0e0'
    )

# Draw a horizontal dashed line at the overall average rate
ax.axhline(y=kpi['readmission_rate_pct'], color=COLOR_ACCENT,
           linestyle='--', linewidth=1.5, alpha=0.7,
           label=f"Overall avg: {kpi['readmission_rate_pct']}%")

ax.set_title('30-Day Readmission Rate by Age Group',
             fontsize=14, fontweight='bold', pad=15)
ax.set_xlabel('Age Group', fontsize=11)
ax.set_ylabel('Readmission Rate (%)', fontsize=11)
ax.legend(fontsize=9)
ax.grid(axis='y')
ax.set_ylim(0, df_age_sorted['rate_pct'].max() * 1.25)
plt.xticks(rotation=25, ha='right')
fig.tight_layout()
save_fig(fig, 'chart1_readmission_by_age.png')

# ── CHART 2: Readmission Rate by Race ────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))

df_race_plot = df_race[df_race['encounters'] >= 500].sort_values('rate_pct', ascending=True)
# Filter to races with 500+ encounters — small groups have unstable rates

colors = [COLOR_ACCENT if r == df_race_plot['rate_pct'].max()
          else COLOR_PRIMARY for r in df_race_plot['rate_pct']]

# Horizontal bar chart — easier to read long category labels
bars = ax.barh(df_race_plot['race'], df_race_plot['rate_pct'],
               color=colors, edgecolor='#2a2d3a', linewidth=0.8, height=0.55)

for bar, rate in zip(bars, df_race_plot['rate_pct']):
    ax.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height() / 2,
            f'{rate:.1f}%', va='center', fontsize=10)

ax.axvline(x=kpi['readmission_rate_pct'], color='white',
           linestyle='--', linewidth=1.2, alpha=0.5,
           label=f"Overall avg: {kpi['readmission_rate_pct']}%")

ax.set_title('30-Day Readmission Rate by Race', fontsize=14, fontweight='bold', pad=15)
ax.set_xlabel('Readmission Rate (%)', fontsize=11)
ax.legend(fontsize=9)
ax.grid(axis='x')
ax.set_xlim(0, df_race_plot['rate_pct'].max() * 1.25)
fig.tight_layout()
save_fig(fig, 'chart2_readmission_by_race.png')

# ── CHART 3: Length of Stay Distribution — Readmitted vs Not ─────────────────
# A grouped bar chart comparing LOS distributions between the two groups.
fig, ax = plt.subplots(figsize=(11, 5))

df_los_dist = pd.read_sql("""
    SELECT time_in_hospital,
           readmitted_30d,
           COUNT(*) AS count
    FROM encounters
    WHERE time_in_hospital <= 14   -- cap at 14 days for readability
    GROUP BY time_in_hospital, readmitted_30d
""", conn)

# Pivot so we have one column per readmission group
df_los_pivot = df_los_dist.pivot(
    index='time_in_hospital',
    columns='readmitted_30d',
    values='count'
).fillna(0)
# .fillna(0) replaces NaN (no observations for that cell) with 0

los_days   = df_los_pivot.index
bar_width  = 0.4
x          = np.arange(len(los_days))  # Evenly spaced x positions

ax.bar(x - bar_width/2, df_los_pivot[0], width=bar_width,
       label='Not Readmitted <30d', color=COLOR_PRIMARY,
       edgecolor='#2a2d3a', linewidth=0.6)
ax.bar(x + bar_width/2, df_los_pivot[1], width=bar_width,
       label='Readmitted <30d', color=COLOR_ACCENT,
       edgecolor='#2a2d3a', linewidth=0.6)

ax.set_title('Length of Stay Distribution: Readmitted vs Not',
             fontsize=14, fontweight='bold', pad=15)
ax.set_xlabel('Days in Hospital', fontsize=11)
ax.set_ylabel('Number of Encounters', fontsize=11)
ax.set_xticks(x)
ax.set_xticklabels(los_days)
ax.legend(fontsize=10)
ax.grid(axis='y')
fig.tight_layout()
save_fig(fig, 'chart3_los_distribution.png')

# ── CHART 4: Readmission Rate by Medication Tier ─────────────────────────────
fig, ax = plt.subplots(figsize=(9, 5))

df_meds_plot = df_meds.sort_values('tier_lower_bound')
# Use a color gradient — the higher the tier, the more saturated the color
tier_colors = [COLOR_PRIMARY, '#6fb3f9', COLOR_HIGHLIGHT, COLOR_ACCENT]

bars = ax.bar(
    df_meds_plot['medication_tier'],
    df_meds_plot['readmission_rate_pct'],
    color=tier_colors[:len(df_meds_plot)],
    edgecolor='#2a2d3a', linewidth=0.8, width=0.55
)

for bar, rate, n in zip(bars, df_meds_plot['readmission_rate_pct'],
                         df_meds_plot['encounters']):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
            f'{rate:.1f}%\n(n={n:,})', ha='center', va='bottom', fontsize=9)

ax.axhline(y=kpi['readmission_rate_pct'], color='white',
           linestyle='--', linewidth=1.2, alpha=0.5,
           label=f"Overall avg: {kpi['readmission_rate_pct']}%")

ax.set_title('Readmission Rate by Medication Count Tier',
             fontsize=14, fontweight='bold', pad=15)
ax.set_xlabel('Medication Tier', fontsize=11)
ax.set_ylabel('30-Day Readmission Rate (%)', fontsize=11)
ax.legend(fontsize=9)
ax.grid(axis='y')
ax.set_ylim(0, df_meds_plot['readmission_rate_pct'].max() * 1.3)
plt.xticks(rotation=15, ha='right')
fig.tight_layout()
save_fig(fig, 'chart4_readmission_by_medication_tier.png')

# ── CHART 5: Prior Inpatient Visits vs Readmission (strongest predictor) ─────
fig, ax = plt.subplots(figsize=(9, 5))

df_prior_plot = df_prior.sort_values('sort_key')
prior_colors  = [COLOR_PRIMARY, '#6fb3f9', COLOR_HIGHLIGHT, COLOR_ACCENT]

bars = ax.bar(
    df_prior_plot['prior_inpatient_group'],
    df_prior_plot['readmission_rate_pct'],
    color=prior_colors[:len(df_prior_plot)],
    edgecolor='#2a2d3a', linewidth=0.8, width=0.55
)

for bar, rate, n in zip(bars, df_prior_plot['readmission_rate_pct'],
                         df_prior_plot['encounters']):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
            f'{rate:.1f}%\n(n={n:,})', ha='center', va='bottom', fontsize=9)

ax.axhline(y=kpi['readmission_rate_pct'], color='white',
           linestyle='--', linewidth=1.2, alpha=0.5,
           label=f"Overall avg: {kpi['readmission_rate_pct']}%")

ax.set_title('Readmission Rate by Prior Inpatient Visits',
             fontsize=14, fontweight='bold', pad=15)
ax.set_xlabel('Prior Inpatient Visit History', fontsize=11)
ax.set_ylabel('30-Day Readmission Rate (%)', fontsize=11)
ax.legend(fontsize=9)
ax.grid(axis='y')
ax.set_ylim(0, df_prior_plot['readmission_rate_pct'].max() * 1.3)
plt.xticks(rotation=12, ha='right')
fig.tight_layout()
save_fig(fig, 'chart5_readmission_by_prior_visits.png')

# ── CHART 6: Top 10 Drugs — Dose Change Breakdown ────────────────────────────
# Stacked bar chart showing Steady/Up/Down split for each top drug.
# Dose changes (Up/Down) may signal unstable disease management.
fig, ax = plt.subplots(figsize=(11, 5))

df_drugs = pd.read_sql("""
    SELECT drug_name,
           SUM(CASE WHEN dosage_status='Steady' THEN 1 ELSE 0 END) AS steady,
           SUM(CASE WHEN dosage_status='Up'     THEN 1 ELSE 0 END) AS dose_up,
           SUM(CASE WHEN dosage_status='Down'   THEN 1 ELSE 0 END) AS dose_down,
           COUNT(*) AS total
    FROM medications
    GROUP BY drug_name
    ORDER BY total DESC
    LIMIT 10
""", conn)

x = np.arange(len(df_drugs))
w = 0.6

# Stack the 3 bars vertically: bottom = Steady, then Up on top, then Down
p1 = ax.bar(x, df_drugs['steady'],   width=w, label='Steady',
            color=COLOR_PRIMARY,   edgecolor='#2a2d3a', linewidth=0.5)
p2 = ax.bar(x, df_drugs['dose_up'], width=w, label='Dose Up',
            bottom=df_drugs['steady'],
            color=COLOR_ACCENT,    edgecolor='#2a2d3a', linewidth=0.5)
p3 = ax.bar(x, df_drugs['dose_down'], width=w, label='Dose Down',
            bottom=df_drugs['steady'] + df_drugs['dose_up'],
            color=COLOR_HIGHLIGHT, edgecolor='#2a2d3a', linewidth=0.5)

ax.set_title('Top 10 Medications — Dosage Change Breakdown',
             fontsize=14, fontweight='bold', pad=15)
ax.set_xlabel('Drug Name', fontsize=11)
ax.set_ylabel('Number of Prescriptions', fontsize=11)
ax.set_xticks(x)
ax.set_xticklabels(df_drugs['drug_name'], rotation=30, ha='right', fontsize=9)
ax.legend(fontsize=10)
ax.grid(axis='y')
fig.tight_layout()
save_fig(fig, 'chart6_top10_drugs_dosage.png')


# =============================================================================
# SECTION 9: EXPORT TABLEAU-READY CSVs
# =============================================================================
# Export the 4 SQL views as CSVs so Tableau Public can read them directly.
# We also export a combined "master" flat table that Tableau can work with
# without needing to do any joins.
# =============================================================================

print("\n[9/9] EXPORTING TABLEAU-READY CSVs...")
print("-" * 45)

exports = {
    'tableau_kpi_summary.csv':          "SELECT * FROM vw_kpi_summary",
    'tableau_readmission_demographic.csv': "SELECT * FROM vw_readmission_by_demographic",
    'tableau_medication_risk.csv':       "SELECT * FROM vw_medication_risk",
    'tableau_los_risk.csv':              "SELECT * FROM vw_los_risk",
}

for filename, query in exports.items():
    df_out = pd.read_sql(query, conn)
    df_out.to_csv(os.path.join(OUTPUT_DIR, filename), index=False)
    print(f"  ✓ {filename:<45} ({len(df_out):,} rows)")

# Master flat table: joins encounters + patients + medication_intensity
# This single file is the easiest starting point for Tableau dashboards
df_master = pd.read_sql("""
    SELECT
        e.encounter_id, e.patient_id,
        p.age, p.race, p.gender,
        e.admission_type, e.discharge_disposition, e.admission_source,
        e.time_in_hospital, e.num_lab_procedures, e.num_procedures,
        e.num_medications, e.number_outpatient, e.number_emergency,
        e.number_inpatient, e.number_diagnoses,
        e.max_glu_serum, e.A1Cresult, e.change, e.diabetesMed,
        e.medication_intensity, e.readmitted, e.readmitted_30d
    FROM encounters e
    JOIN patients p ON e.patient_id = p.patient_id
""", conn)

df_master.to_csv(os.path.join(OUTPUT_DIR, 'tableau_master.csv'), index=False)
print(f"  ✓ {'tableau_master.csv':<45} ({len(df_master):,} rows)")

conn.close()

print("\n" + "=" * 65)
print("  PHASE 2 COMPLETE ✓")
print(f"  6 charts + 5 Tableau CSVs written to: {OUTPUT_DIR}")
print("  Next → Phase 3: Predictive Modeling (Logistic Regression + Random Forest)")
print("=" * 65)
