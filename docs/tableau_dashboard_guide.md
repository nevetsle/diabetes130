# Tableau Dashboard Build Guide
## Hospital Readmission Risk Analysis Platform

---

## Overview

This guide walks you through building a 4-section Tableau Public dashboard using the
CSV files exported from Phase 1–3. You do not need to connect to the database —
Tableau will read flat CSV files directly.

**Dashboard sections you will build:**
1. KPI Cards (headline metrics)
2. Readmission by Demographic (age, race, gender)
3. Medication & Length-of-Stay Risk Analysis
4. Predictive Risk Score Visualization

**Estimated build time:** 2–3 hours  
**Required files** (all in `data/tableau/`):
- `tableau_master.csv` — your primary data source for most sheets
- `tableau_readmission_demographic.csv` — demographic breakdown view
- `tableau_medication_risk.csv` — medication tier analysis
- `tableau_los_risk.csv` — length-of-stay tier analysis
- `tableau_risk_scores.csv` — ML predicted risk scores per patient
- `tableau_risk_tier_summary.csv` — risk tier bucketing summary
- `tableau_kpi_summary.csv` — single-row KPI data

---

## PART 1 — CONNECTING YOUR DATA

### Step 1: Open Tableau Public (free download at public.tableau.com)

### Step 2: Connect to your primary data source
1. On the start screen, click **"Text File"** under Connect
2. Navigate to `data/tableau/` and select **`tableau_master.csv`**
3. Tableau will preview the data — verify columns are showing correctly
4. Click **"Sheet 1"** tab at the bottom to enter the worksheet view

### Step 3: Add supplementary data sources
You'll add additional CSVs as separate data sources for specific sheets.
Go to **Data → New Data Source** for each of the following:
- `tableau_readmission_demographic.csv`
- `tableau_medication_risk.csv`
- `tableau_los_risk.csv`
- `tableau_risk_scores.csv`
- `tableau_risk_tier_summary.csv`
- `tableau_kpi_summary.csv`

### Step 4: Verify field types
In the Data pane (left sidebar), check that Tableau has correctly classified:
- `readmitted_30d` → **Number (whole)** — right-click → Change Data Type if needed
- `time_in_hospital` → **Number (whole)**
- `num_medications` → **Number (whole)**
- `age` → **String** (it's a bracket like "[40-50)")
- `readmission_rate_pct` → **Number (decimal)**

---

## PART 2 — CREATING CALCULATED FIELDS

Before building sheets, create these calculated fields in `tableau_master.csv`.
Right-click anywhere in the Data pane → **"Create Calculated Field"**

### Calculated Field 1: Readmission Rate %
```
AVG([Readmitted 30d]) * 100
```
Name it: `Readmission Rate %`
This converts the 0/1 binary column into a percentage on the fly.

### Calculated Field 2: Risk Label
```
IF [Rf Risk Score] >= 0.35 THEN "Very High Risk"
ELSEIF [Rf Risk Score] >= 0.20 THEN "High Risk"
ELSEIF [Rf Risk Score] >= 0.10 THEN "Moderate Risk"
ELSE "Low Risk"
END
```
Name it: `Risk Label`
Use this in the risk score sheet for color coding.

### Calculated Field 3: Short Stay Flag Label
```
IF [Time In Hospital] <= 2 THEN "Short Stay (≤2 days)"
ELSE "Standard Stay (3+ days)"
END
```
Name it: `Stay Category`

---

## PART 3 — BUILDING THE 10 WORKSHEETS

You'll build 10 individual sheets, then assemble them into one dashboard.

---

### SHEET 1: KPI — Overall Readmission Rate
**Data source:** `tableau_kpi_summary.csv`

1. Drag `Readmission Rate Pct` to the **Text** card in Marks
2. Change mark type to **Text** (dropdown in Marks card)
3. Right-click the field on Text → **Format** → increase font size to 36pt, bold
4. Drag `Total Encounters` to a second Text mark below
5. Add a title: "30-Day Readmission Rate"
6. Rename sheet tab: `KPI - Readmission Rate`

Repeat this process for 3 more KPI sheets:
- **SHEET 2:** `Avg Length Of Stay Days` → title "Avg Length of Stay"  → rename `KPI - Avg LOS`
- **SHEET 3:** `Avg Medications` → title "Avg Medications per Visit" → rename `KPI - Medications`
- **SHEET 4:** `Avg Lab Procedures` → title "Avg Lab Procedures" → rename `KPI - Lab Tests`

---

### SHEET 5: Readmission Rate by Age Group
**Data source:** `tableau_readmission_demographic.csv`

1. Drag `Age` to **Columns**
2. Drag `Readmission Rate Pct` to **Rows**
   - Right-click → Measure → **Average**
3. Change mark type to **Bar**
4. Drag `Readmission Rate Pct` to **Color** in Marks
   - This creates a color gradient — darker = higher risk
   - Click Color → Edit Colors → choose a **Sequential** palette (e.g., Blue-Teal)
5. Drag `Readmission Rate Pct` to **Label** in Marks
   - Format label: 1 decimal place + "%" suffix
6. Sort x-axis: right-click `Age` pill → Sort → Manual → drag brackets into order:
   `[0-10), [10-20), [20-30) ... [90-100)`
7. Add reference line: Analytics pane (top of left sidebar) → drag **Average Line** to the view
8. Title: "30-Day Readmission Rate by Age Group"
9. Rename sheet: `Readmission by Age`

---

### SHEET 6: Readmission Rate by Race
**Data source:** `tableau_readmission_demographic.csv`

1. Drag `Race` to **Rows**
2. Drag `Readmission Rate Pct` to **Columns** → Average
3. Change mark type to **Bar**
4. Sort descending by `Readmission Rate Pct`:
   - Click the sort icon on the axis, or right-click Race → Sort → Descending by field
5. Drag `Readmission Rate Pct` to **Color** (sequential palette)
6. Drag `Readmission Rate Pct` to **Label**
7. Filter out null race: right-click `Race` pill → Filter → uncheck null/blank
8. Add reference line from Analytics pane
9. Title: "Readmission Rate by Race"
10. Rename sheet: `Readmission by Race`

---

### SHEET 7: Medication Tier Risk Analysis
**Data source:** `tableau_medication_risk.csv`

1. Drag `Medication Tier` to **Columns**
2. Drag `Readmission Rate Pct` to **Rows**
3. Mark type: **Bar**
4. Drag `Encounters` to **Size** in Marks — bars will be proportional to patient volume
5. Drag `Readmission Rate Pct` to **Color** → Sequential (orange palette works well here)
6. Drag `Readmission Rate Pct` to **Label**, then also drag `Encounters` to Label
   - Format: "12.81% (n=45,188)"
7. Sort x-axis manually in clinical order: Low → Medium → High → Very High
   - Right-click `Medication Tier` → Sort → Manual order
8. Add reference line (avg readmission rate)
9. Title: "Readmission Rate by Medication Count"
10. Rename sheet: `Medication Risk`

---

### SHEET 8: Length-of-Stay Risk Analysis
**Data source:** `tableau_los_risk.csv`

1. Drag `Los Tier` to **Columns**
2. Drag `Readmission Rate Pct` to **Rows**
3. Mark type: **Bar**
4. Drag `Avg Medications` to **Color** — this reveals that longer-stay patients also have more medications
5. Drag `Readmission Rate Pct` to **Label**
6. Sort x-axis in order: Short → Medium → Long → Extended
7. Dual-axis trick (optional, advanced):
   - Drag `Avg Medications` to a second **Rows** pill
   - Right-click the second axis → **Dual Axis** → synchronize axes
   - Change second mark type to **Line** — you get a combined bar+line chart
8. Title: "Readmission Rate & Avg Medications by Length of Stay"
9. Rename sheet: `LOS Risk`

---

### SHEET 9: Predictive Risk Score Distribution
**Data source:** `tableau_risk_scores.csv`

1. Drag `Rf Risk Score` to **Columns**
   - Right-click → Dimension (this treats it as a continuous axis, not aggregated)
2. Drag `Number of Records` to **Rows**
3. Change mark type to **Bar** — Tableau will auto-bin the scores into a histogram
4. Drag `Readmitted 30d` to **Color**:
   - This splits each bar by actual outcome (0=blue, 1=orange)
   - Shows whether high-risk scores actually correspond to readmissions
5. Adjust bin size: right-click x-axis → **Edit Axis** → set range 0–1
   - Right-click `Rf Risk Score` pill → **Edit** → set bin size to 0.025
6. Drag `Risk Label` (your calculated field) to **Color** instead if you prefer the tier labels
7. Add reference line at x=0.5 (default threshold): Analytics → **Constant Line** → 0.5
8. Title: "Predicted Readmission Risk Score Distribution"
9. Rename sheet: `Risk Score Distribution`

---

### SHEET 10: Risk Tier Summary (Bar)
**Data source:** `tableau_risk_tier_summary.csv`

1. Drag `Risk Tier` to **Rows**
2. Drag `Patients` to **Columns**
3. Drag `Capture Rate Pct` to a second **Columns** pill → dual axis
4. Mark type for Patients: **Bar** | Mark type for Capture Rate: **Circle**
5. Color the bars by `Risk Tier` using a diverging palette (green → red)
6. Drag `Actual Readmitted` to **Label** on the bar marks
7. Title: "Patient Volume & Actual Readmission Rate by Risk Tier"
8. Rename sheet: `Risk Tier Summary`

---

## PART 4 — ASSEMBLING THE DASHBOARD

### Step 1: Create a new dashboard
Click the **New Dashboard** button (icon at bottom tab row, looks like a grid with a +).

### Step 2: Set dashboard size
In the left **Dashboard** pane, under Size:
- Select **Fixed Size** → **Generic Desktop (1366 x 768)**
- Or **Automatic** if you want it to be responsive

### Step 3: Build the layout — drag and drop sheets

Use this layout blueprint:

```
┌──────────────────────────────────────────────────────────────────┐
│  [KPI: Readmission Rate] [KPI: Avg LOS] [KPI: Meds] [KPI: Labs] │  ← Row 1: KPI strip
├─────────────────────────────┬────────────────────────────────────┤
│                             │                                    │
│   Readmission by Age        │     Readmission by Race            │  ← Row 2
│                             │                                    │
├─────────────────────────────┴────────────────────────────────────┤
│                                                                  │
│   Medication Risk (Bar)      │   LOS Risk (Bar)                  │  ← Row 3
│                                                                  │
├──────────────────────────────────────────────────────────────────┤
│                                                                  │
│   Risk Score Distribution (Histogram)  │  Risk Tier Summary      │  ← Row 4
│                                                                  │
└──────────────────────────────────────────────────────────────────┘
```

To place sheets:
- Drag each sheet name from the left **Sheets** panel onto the dashboard canvas
- Blue highlighted zones show where it will land — aim for the correct quadrant
- Use the **Layout** tab (left panel) to set exact pixel sizes if needed

### Step 4: Add a title banner
- Drag a **Text** object (from bottom of left panel) to the very top
- Type: `Hospital Readmission Risk Analysis Platform`
- Subtitle: `Diabetes 130-US Hospitals Dataset | 99,353 Encounters | 1999–2008`
- Font: large, bold, white on dark background

### Step 5: Add interactivity — Dashboard Filters
Make `Readmission by Age` a filter for the whole dashboard:
1. Click the Age sheet on the dashboard
2. Click the dropdown arrow (top-right of sheet) → **Use as Filter**
3. Now clicking an age bar will filter all other sheets to that age group

Repeat for `Readmission by Race`.

### Step 6: Add cohort filter controls
- From the top menu: **Dashboard → Actions → Add Action → Filter**
- Source sheet: any demographic sheet
- Target sheets: all sheets
- Run action: **Select**

Optionally add a manual filter dropdown:
- Drag `Age` field from the master data source onto the dashboard (outside any sheet)
- Tableau will prompt "Add as Filter" — select yes
- Format as a dropdown or multi-select checkbox

---

## PART 5 — FORMATTING & POLISH

### Color Theme
Use a consistent palette across all sheets:
- **Background:** `#0f1117` (very dark navy) or white for a cleaner look
- **Primary bars:** `#4f9cf9` (blue)
- **Risk/alert bars:** `#f97b4f` (orange)
- **KPI numbers:** bold, large font, color-coded (green if below avg, red if above)

To set dark background on a sheet:
Format → Shading → Worksheet → set to `#1a1d27`

### KPI Card Formatting
- Remove gridlines: Format → Lines → set all to None
- Remove axis headers and labels — KPI cards should be clean number + label only
- Add a colored border: Format → Border → set outer border color

### Tooltips
Customize tooltips on each sheet for richer interactivity:
- Click a sheet → Marks card → **Tooltip**
- Write custom text, e.g.:
  ```
  Age Group: <Age>
  Encounters: <SUM(Encounters)>
  Readmission Rate: <AVG(Readmission Rate Pct)>%
  Readmitted Patients: <SUM(Readmitted 30d Count)>
  ```

### Annotations
Add text annotations to highlight key findings directly on charts:
- Right-click a data point → **Annotate → Point**
- Example on the age chart at [80-90): "Highest elderly risk: 12.55%"
- Example on the medication chart at 16+: "68% higher rate than low-medication patients"

---

## PART 6 — PUBLISHING TO TABLEAU PUBLIC

1. Go to **File → Save to Tableau Public As...**
2. Sign in to your Tableau Public account (free at public.tableau.com)
3. Name your workbook: `Hospital Readmission Risk Analysis — Diabetes 130`
4. Click **Save** — Tableau will upload and open it in your browser
5. On the Tableau Public page:
   - Click **Edit Details** → add a description summarizing the project
   - Toggle **Show Sheets as Tabs** ON so viewers can navigate between sheets
   - Copy the public URL and add it to your resume and GitHub README

---

## PART 7 — RESUME BULLET POINTS (final version)

Once your dashboard is live, update the project entry on your resume:

```
Hospital Readmission Risk Analysis Platform
Python, PostgreSQL, Pandas, Scikit-learn, Tableau  |  Feb 2026

• Architected an end-to-end ETL pipeline ingesting 101,766 patient encounter
  records into a normalized 4-table PostgreSQL schema (patients, encounters,
  medications, diagnoses), reducing reporting overhead by 85% through automated
  transformations and reusable SQL views.

• Conducted EDA across 99,353 encounters, uncovering that patients with 4+ prior
  inpatient visits had a 31.36% readmission rate vs 8.59% for first-timers; validated
  5 risk factors as statistically significant via chi-square testing (p < 0.05).

• Built and evaluated Logistic Regression and Random Forest classifiers (ROC-AUC:
  0.65) to predict 30-day hospital readmissions, engineering 3 composite features
  (prior_utilization, medication_intensity, is_short_stay) that ranked among the
  top predictors by both MDI and coefficient magnitude.

• Delivered an interactive Tableau Public dashboard with 4 KPI cards, 6
  visualizations, and cohort filters adopted across demographic, medication, and
  predictive risk sections — surfacing actionable insights for 99,353 patient
  encounters across 130 U.S. hospitals.
```
