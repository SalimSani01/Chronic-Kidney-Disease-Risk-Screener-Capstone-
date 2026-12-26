"""Shared configuration, feature sets, units, and validation rules for CKD Risk Screener."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_ARFF_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "Chronic_Kidney_Disease"
    / "chronic_kidney_disease.arff"
)
MODELS_DIR = PROJECT_ROOT / "models"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

DATASET_INFO = {
    "name": "Chronic Kidney Disease",
    "source": "UCI Machine Learning Repository",
    "uci_id": 336,
    "doi": "10.24432/C5G020",
    "url": "https://archive.ics.uci.edu/dataset/336/chronic+kidney+disease",
    "origin": (
        "Apollo Hospitals, Karaikudi, Tamil Nadu, India (single hospital, "
        "collected over ~2 months in 2015; 400 patients: 250 CKD, 150 not-CKD)."
    ),
    "citation": (
        "Rubini, L., Soundarapandian, P., & Eswaran, P. (2015). "
        "Chronic Kidney Disease [Dataset]. UCI Machine Learning Repository. "
        "https://doi.org/10.24432/C5G020"
    ),
}

# Exact attribute order in chronic_kidney_disease.arff
ARFF_COLUMNS = [
    "age", "bp", "sg", "al", "su", "rbc", "pc", "pcc", "ba",
    "bgr", "bu", "sc", "sod", "pot", "hemo", "pcv", "wbcc", "rbcc",
    "htn", "dm", "cad", "appet", "pe", "ane", "class",
]

TARGET_COL = "class"

# Point 1: Two deliberately separated feature sets.
# SIMPLE_FEATURES: inputs realistically available at a basic primary health centre
# (no lab blood counts, serum creatinine, blood urea, electrolytes, or microscopy).
SIMPLE_NUMERIC_FEATURES = ["age", "bp", "al", "su", "bgr"]
SIMPLE_CATEGORICAL_FEATURES = ["htn", "dm"]
SIMPLE_FEATURES = SIMPLE_NUMERIC_FEATURES + SIMPLE_CATEGORICAL_FEATURES

# FULL_FEATURES: all 24 features from the UCI dataset (includes lab-only tests).
FULL_NUMERIC_FEATURES = [
    "age", "bp", "sg", "al", "su", "bgr", "bu", "sc",
    "sod", "pot", "hemo", "pcv", "wbcc", "rbcc",
]
FULL_CATEGORICAL_FEATURES = [
    "rbc", "pc", "pcc", "ba", "htn", "dm", "cad", "appet", "pe", "ane",
]
FULL_FEATURES = FULL_NUMERIC_FEATURES + FULL_CATEGORICAL_FEATURES

# Human-readable metadata (label, unit, typical normal range, hard plausible bounds)
# Hard bounds reject impossible entries in the app (e.g., negative BP).
FEATURE_META = {
    "age": {
        "label": "Age",
        "unit": "years",
        "normal_hint": "Adult screening: 18+ years",
        "min": 1, "max": 120,
    },
    "bp": {
        "label": "Blood pressure (diastolic)",
        "unit": "mmHg",
        "normal_hint": "Typical normal: 60–80 mmHg",
        "min": 30, "max": 220,
    },
    "sg": {
        "label": "Urine specific gravity",
        "unit": "ratio",
        "normal_hint": "Typical normal: 1.005–1.025",
        "options": [1.005, 1.010, 1.015, 1.020, 1.025],
    },
    "al": {
        "label": "Urine dipstick albumin (protein)",
        "unit": "grade (0–5)",
        "normal_hint": "Normal: 0 (negative)",
        "options": [0, 1, 2, 3, 4, 5],
    },
    "su": {
        "label": "Urine dipstick sugar (glucose)",
        "unit": "grade (0–5)",
        "normal_hint": "Normal: 0 (negative)",
        "options": [0, 1, 2, 3, 4, 5],
    },
    "bgr": {
        "label": "Random blood glucose",
        "unit": "mg/dL",
        "normal_hint": "Typical normal: 70–140 mg/dL (if mmol/L, multiply by 18)",
        "min": 20, "max": 700,
    },
    "bu": {
        "label": "Blood urea",
        "unit": "mg/dL",
        "normal_hint": "Typical normal: 15–45 mg/dL",
        "min": 1, "max": 500,
    },
    "sc": {
        "label": "Serum creatinine",
        "unit": "mg/dL",
        "normal_hint": "Typical normal: 0.6–1.2 mg/dL",
        "min": 0.1, "max": 40.0,
    },
    "sod": {
        "label": "Sodium",
        "unit": "mEq/L",
        "normal_hint": "Typical normal: 135–145 mEq/L",
        "min": 90, "max": 180,
    },
    "pot": {
        "label": "Potassium",
        "unit": "mEq/L",
        "normal_hint": "Typical normal: 3.5–5.0 mEq/L",
        "min": 1.5, "max": 12.0,
    },
    "hemo": {
        "label": "Haemoglobin",
        "unit": "g/dL",
        "normal_hint": "Typical normal: 12.0–17.5 g/dL",
        "min": 2.0, "max": 22.0,
    },
    "pcv": {
        "label": "Packed cell volume",
        "unit": "%",
        "normal_hint": "Typical normal: 36–50%",
        "min": 5, "max": 70,
    },
    "wbcc": {
        "label": "White blood cell count",
        "unit": "cells/cumm",
        "normal_hint": "Typical normal: 4,000–11,000 cells/cumm",
        "min": 1000, "max": 50000,
    },
    "rbcc": {
        "label": "Red blood cell count",
        "unit": "millions/cmm",
        "normal_hint": "Typical normal: 4.2–5.9 millions/cmm",
        "min": 1.0, "max": 9.0,
    },
    "rbc": {"label": "Red blood cells (urine microscopy)", "options": ["normal", "abnormal"]},
    "pc": {"label": "Pus cells (urine microscopy)", "options": ["normal", "abnormal"]},
    "pcc": {"label": "Pus cell clumps", "options": ["notpresent", "present"]},
    "ba": {"label": "Bacteria", "options": ["notpresent", "present"]},
    "htn": {"label": "History of hypertension (high BP)", "options": ["no", "yes"]},
    "dm": {"label": "History of diabetes mellitus", "options": ["no", "yes"]},
    "cad": {"label": "History of coronary artery disease", "options": ["no", "yes"]},
    "appet": {"label": "Appetite", "options": ["good", "poor"]},
    "pe": {"label": "Pedal oedema (swollen feet/ankles)", "options": ["no", "yes"]},
    "ane": {"label": "Anaemia", "options": ["no", "yes"]},
}

# Minimum number of answered inputs required before the app will show a risk estimate
MIN_SIMPLE_INPUTS_REQUIRED = 4
MIN_FULL_INPUTS_REQUIRED = 8

# Known typos discovered during raw data audit (for documented sensitivity checks)
IMPOSSIBLE_RAW_BOUNDS = {
    "sod": (90.0, 180.0),   # Audit caught sod=4.5 mEq/L (likely swapped with sc=76)
    "pot": (1.5, 12.0),     # Audit caught pot=39.0 and 47.0 mEq/L (likely 3.9, 4.7)
    "sc": (0.1, 40.0),      # Audit caught sc=48.1 and 76.0 mg/dL (extreme/typo)
}
