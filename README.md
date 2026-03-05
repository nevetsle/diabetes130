# Hospital Readmission Risk Analysis Platform

> **End-to-end healthcare analytics pipeline** analyzing 99,353 patient encounters across 130 U.S. hospitals to identify readmission risk factors and predict 30-day readmissions using machine learning.

---

## Project Overview

Hospital readmissions within 30 days cost the U.S. healthcare system over **$26 billion annually**. The CMS Hospital Readmissions Reduction Program (HRRP) penalizes hospitals financially for excess readmissions — making early identification of high-risk patients a critical operational priority.

This project builds a full analytics platform on the **Diabetes 130-US Hospitals dataset (1999–2008)** from the UCI Machine Learning Repository, covering:

- **ETL pipeline** ingesting 101,766 raw records into a normalized PostgreSQL-compatible schema
- **Exploratory data analysis** answering 3 core clinical questions with statistical significance testing
- **Predictive models** (Logistic Regression + Random Forest) predicting 30-day readmission risk
- **Interactive Tableau dashboard** surfacing KPIs, demographic breakdowns, and risk score distributions

---

## Repo Structure

```
diabetes130/
│
├── data/
│   ├── raw/                        # Original source files (do not modify)
│   │   ├── diabetic_data.csv       # 101,766 patient encounter records, 50 features
│   │   └── IDS_mapping.csv         # Lookup table: integer IDs → human-readable labels
│   │
│   ├── processed/                  # Normalized tables output by Phase 1 ETL
│   │   ├── patients_clean.csv      # 69,997 unique patients (demographics)
│   │   ├── encounters_clean.csv    # 99,353 hospital visits (clinical features)
│   │   ├── medications_clean.csv   # 117,965 rows — long-format drug prescriptions
│   │   └── diagnoses_clean.csv     # 296,264 rows — long-format ICD-9 codes
│   │
│   └── tableau/                    # Analysis-ready exports for Tableau dashboard
│       ├── tableau_master.csv               # Flat joined table (encounters + patients)
│       ├── tableau_kpi_summary.csv          # Single-row KPI card data
│       ├── tableau_readmission_demographic.csv  # Readmission rate by age/race/gender
│       ├── tableau_medication_risk.csv      # Readmission rate by medication tier
│       ├── tableau_los_risk.csv             # Readmission rate by length-of-stay tier
│       ├── tableau_risk_scores.csv          # Per-patient ML predicted risk scores
│       ├── tableau_feature_importance.csv   # Random Forest feature importances
│       ├── tableau_lr_coefficients.csv      # Logistic Regression coefficients
│       └── tableau_risk_tier_summary.csv    # Risk tier bucketing summary
│
├── src/                            # Python source code — run in order
│   ├── phase1_etl.py               # Extract, Transform, Load → SQLite/PostgreSQL
│   ├── phase2_eda.py               # EDA, SQL views, KPIs, 6 charts
│   └── phase3_modeling.py          # Logistic Regression + Random Forest + 6 charts
│
├── visuals/
│   ├── eda/                        # Phase 2 exploratory charts
│   │   ├── chart1_readmission_by_age.png
│   │   ├── chart2_readmission_by_race.png
│   │   ├── chart3_los_distribution.png
│   │   ├── chart4_readmission_by_medication_tier.png
│   │   ├── chart5_readmission_by_prior_visits.png
│   │   └── chart6_top10_drugs_dosage.png
│   │
│   └── model/                      # Phase 3 model diagnostic charts
│       ├── chart7_roc_curves.png
│       ├── chart8_precision_recall.png
│       ├── chart9_confusion_matrices.png
│       ├── chart10_feature_importances_rf.png
│       ├── chart11_lr_coefficients.png
│       └── chart12_risk_score_distribution.png
│
└── docs/
    └── tableau_dashboard_guide.md  # Step-by-step Tableau build instructions
```

---

## 🛠️ Tech Stack

| Layer | Tools |
|---|---|
| Language | Python 3.12 |
| Data Manipulation | Pandas, NumPy |
| Database | SQLite (local) / PostgreSQL (production) |
| Machine Learning | Scikit-learn |
| Visualization (code) | Matplotlib |
| Visualization (dashboard) | Tableau Public |
| Version Control | Git / GitHub |

---

## Key Findings

### EDA Insights
- **Prior inpatient visits** are the strongest readmission predictor: patients with 4+ prior visits had a **31.36% readmission rate** vs 8.59% for first-timers
- **Longer stays correlate with higher readmission**: 6–9 day stays had a **13.50%** rate vs 9.32% for 1–2 day stays
- **30,722 short-stay patients** (≤2 days) were flagged as potential premature discharge risk — 2,864 were readmitted within 30 days
- **16+ medication patients** had a **12.81%** readmission rate vs 7.61% for those on 1–5 medications
- Age group, medication count, length of stay, and insulin change are all **statistically significant** (χ², p < 0.05)

### Model Performance

| Model | Accuracy | ROC-AUC | Readmitted Recall |
|---|---|---|---|
| Logistic Regression | 64.55% | 0.6457 | 55.6% |
| **Random Forest** ✓ | 62.82% | **0.6515** | **58.6%** |

> **Note:** AUC of 0.65 is consistent with published research on this dataset (typical range: 0.62–0.70). The dataset's inherent difficulty — 50 features, 11% positive class, decade-old EHR records — makes this a genuinely hard prediction problem.

### Top Predictive Features (Random Forest)
1. `prior_utilization` — total prior outpatient + emergency + inpatient visits (38% importance)
2. `discharged_home` — whether patient was sent home vs. transferred to another facility
3. `num_medications` — number of distinct medications administered
4. `number_diagnoses` — total diagnosis count per encounter
5. `num_lab_procedures` — lab test volume (proxy for clinical complexity)

---

## How to Run

### Prerequisites
```bash
pip install pandas numpy matplotlib scipy scikit-learn
# For PostgreSQL production: pip install psycopg2-binary sqlalchemy
```

### Execution Order
```bash
# 1. ETL — creates readmission.db and all processed CSVs
python src/phase1_etl.py

# 2. EDA — creates SQL views, prints analysis, saves 6 charts
python src/phase2_eda.py

# 3. Modeling — trains LR + RF, evaluates, saves 6 model charts + risk score CSVs
python src/phase3_modeling.py
```

### Switching to PostgreSQL
In `phase1_etl.py`, replace the SQLite connection block with:
```python
import psycopg2
conn = psycopg2.connect(
    host="localhost", dbname="readmission",
    user="postgres", password="yourpassword"
)
```

---

## Tableau Dashboard

The interactive dashboard is published on Tableau Public: **[Link — add after publishing]**

Dashboard sections:
- **KPI Cards** — readmission rate, avg LOS, avg medications, avg lab procedures
- **Readmission by Demographic** — age, race, gender breakdown
- **Medication & LOS Risk** — tier-based readmission rate comparisons
- **Predictive Risk Scores** — per-patient ML risk distribution and tier bucketing

See [`docs/tableau_dashboard_guide.md`](docs/tableau_dashboard_guide.md) for step-by-step build instructions.

---

## Dataset

**Source:** UCI Machine Learning Repository — [Diabetes 130-US Hospitals for Years 1999–2008](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008)

**Citation:** Strack, B., DeShazo, J.P., Gennings, C., et al. (2014). Impact of HbA1c Measurement on Hospital Readmission Rates: Analysis of 70,000 Clinical Database Patient Records. *BioMed Research International*.

---

## 👤 Author

**Steven Le** — B.S. Computer Science, UC Santa Barbara  
[LinkedIn](https://linkedin.com/in/nevetsle) · [GitHub](https://github.com/nevetsle)
