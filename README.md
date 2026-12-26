# CKD Risk Screener

A public clinical decision-support web app and machine learning study that flags **possible chronic kidney disease (CKD)** for follow-up kidney function testing. It compares a **Simple (7-input clinic) model** that needs no blood lab against a **Full (24-input lab) benchmark model**.

> **Safety & scope notice:** This tool is strictly for decision support and education — **it does not replace a doctor's diagnosis**. Trained on **400 anonymised patients from a single hospital in Tamil Nadu, India (2015)**, so it may not generalise directly to other populations. Use **anonymous Case IDs only** (never real patient names or personal information).

## Project Stack
- **Data & Notebooks:** CSV + Jupyter (`pandas`, `numpy`, `matplotlib`, `scipy`)
- **ML & Explainability:** `scikit-learn`, `xgboost`, `shap`, `joblib`
- **Web App & Theme:** `streamlit` (Deep Forest Green `#14533C` + Sage `#E7F2EC` + Slate-Blue `#2C5E8A`)
- **Backend Storage:** SQLite (`data/app_db.sqlite`) with salted PBKDF2-SHA256 password hashing & parameterized SQL (swap-ready for PostgreSQL/Supabase in cloud hosting)
- **Hosting:** Streamlit Community Cloud
- **Dataset:** UCI Machine Learning Repository — **Chronic Kidney Disease (ID 336)**
  - URL: https://archive.ics.uci.edu/dataset/336/chronic+kidney+disease
  - DOI: https://doi.org/10.24432/C5G020
  - Citation: Rubini, L., Soundarapandian, P., & Eswaran, P. (2015). *Chronic Kidney Disease* [Dataset]. UCI Machine Learning Repository.

## Key Results (Untouched Hold-Out Test Set: n = 80 — 50 CKD, 30 Not-CKD)

| Model | Algorithm | Recall (95% CI) | Specificity | ROC-AUC (95% CI) | Brier |
|---|---|---|---|---|---|
| **Simple (7 clinic inputs)** | Random Forest | **0.920** (0.833–0.981) | 1.000 | 0.975 (0.934–1.000) | 0.042 |
| **Full (24 lab + clinic)** | Logistic Regression | **0.980** (0.933–1.000) | 1.000 | 1.000 (1.000–1.000) | 0.010 |

- **Why "early" was removed:** 193/238 CKD patients (81.1%) already have serum creatinine `> 1.2 mg/dL` vs 0/145 not-CKD patients.
- **No data leakage:** Stratified 80/20 split happened **before** imputation/scaling; all preprocessing sits inside `scikit-learn` `Pipeline` objects (`add_indicator=False`).

## Web App Features (`app/app.py`)
- **Sign In / Create Account** + one-click **Demo Account** (pre-loaded with anonymised sample cases)
- **Dashboard** — referral alert banner, 4 KPI cards, Recent Screenings Trend chart, Latest Case Summary
- **New Screening** — Simple (7) vs Full Lab (24) toggle, descriptive unit/range placeholders, `mmol/L → mg/dL` glucose converter, one-click unseen sample cases, hard range validation, `"Not enough information"` refusal (`<4` Simple / `<8` Full), Risk Bands (**Low / Medium / High**) with next-step referral actions, missing-value transparency notice, plain-English **SHAP** bar chart + non-causation disclaimer, Save to History, and downloadable `.txt` Case Report
- **History & Cases** — search, filter by Risk Band/Mode, Export CSV, inspect details, delete case
- **Model Info & Safety** — single-hospital India notice, honest metrics & CIs, calibration & comparison charts, UCI citation

## Run Locally
```powershell
# 1. Install app + dev dependencies (or use the project .venv directly)
pip install -r requirements-dev.txt

# 2. Run automated edge-case tests
.\.venv\Scripts\python.exe -m pytest tests/test_edge_cases.py -v

# 3. Launch the Streamlit web app
.\.venv\Scripts\python.exe -m streamlit run app/app.py
```

## Folder Structure
```text
Capstone Project/
├── .streamlit/config.toml      # Deep Forest Green Streamlit theme
├── app/
│   ├── app.py                  # Main Streamlit UI
│   ├── db.py                   # SQLite auth & case history backend
│   └── ml_service.py           # Model loading, validation, SHAP & reports
├── data/
│   ├── raw/
│   │   └── chronic_kidney_disease_raw.csv  # Raw CSV export from UCI CKD (ID 336)
│   └── processed/                          # Clean CSV (unimputed) + hold-out test set (n=80)
├── models/                     # Saved Pipelines (.joblib) + model_metadata.json
├── notebooks/                  # Simplified beginner-friendly notebooks (01 & 02)
├── reports/
│   ├── figures/                # 8 report PNG charts
│   └── ui_mockups/             # Pre-development UI mockups
├── tests/test_edge_cases.py    # 9 automated pytest checks
├── requirements.txt            # Streamlit Cloud runtime dependencies
└── requirements-dev.txt        # Local notebook & test dependencies
```
