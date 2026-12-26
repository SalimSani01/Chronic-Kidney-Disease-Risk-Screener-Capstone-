"""ML inference, input validation, risk banding, SHAP explanations, and sample loaders."""

import json
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.linear_model import LogisticRegression

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
HOLDOUT_CSV = PROJECT_ROOT / "data" / "processed" / "holdout_test_set.csv"

SIMPLE_NUM = ["age", "bp", "al", "su", "bgr"]
SIMPLE_CAT = ["htn", "dm"]
SIMPLE_FEATURES = SIMPLE_NUM + SIMPLE_CAT

FULL_NUM = [
    "age", "bp", "sg", "al", "su", "bgr", "bu", "sc",
    "sod", "pot", "hemo", "pcv", "wbcc", "rbcc",
]
FULL_CAT = ["rbc", "pc", "pcc", "ba", "htn", "dm", "cad", "appet", "pe", "ane"]
FULL_FEATURES = FULL_NUM + FULL_CAT

MIN_SIMPLE_INPUTS = 4
MIN_FULL_INPUTS = 8

# Well-defined labels, units, descriptive placeholders, normal ranges, and hard validation limits
FEATURE_INFO = {
    "age": {
        "label": "Age", "unit": "years", "type": "number", "step": 1.0,
        "placeholder": "e.g. 54  (adults: 18+)", "normal": "Typical adult: 18–90 yrs",
        "min": 1.0, "max": 120.0,
    },
    "bp": {
        "label": "Blood Pressure (diastolic)", "unit": "mmHg", "type": "number", "step": 1.0,
        "placeholder": "e.g. 80  (normal: 60–80)", "normal": "Normal: 60–80 mmHg",
        "min": 30.0, "max": 220.0,
    },
    "al": {
        "label": "Urine Dipstick Albumin (protein)", "unit": "grade 0–5", "type": "select",
        "options": [0, 1, 2, 3, 4, 5], "normal": "Normal: 0 (negative)",
        "placeholder": "Select grade 0 (none) to 5",
    },
    "su": {
        "label": "Urine Dipstick Sugar (glucose)", "unit": "grade 0–5", "type": "select",
        "options": [0, 1, 2, 3, 4, 5], "normal": "Normal: 0 (negative)",
        "placeholder": "Select grade 0 (none) to 5",
    },
    "bgr": {
        "label": "Random Blood Glucose", "unit": "mg/dL", "type": "number", "step": 1.0,
        "placeholder": "e.g. 110  (normal: 70–140)", "normal": "Normal: 70–140 mg/dL (mmol/L × 18)",
        "min": 20.0, "max": 700.0,
    },
    "sg": {
        "label": "Urine Specific Gravity", "unit": "ratio", "type": "select",
        "options": [1.005, 1.010, 1.015, 1.020, 1.025], "normal": "Normal: 1.005–1.025",
        "placeholder": "Select urine concentration",
    },
    "bu": {
        "label": "Blood Urea", "unit": "mg/dL", "type": "number", "step": 1.0,
        "placeholder": "e.g. 32  (normal: 15–45)", "normal": "Normal: 15–45 mg/dL",
        "min": 1.0, "max": 500.0,
    },
    "sc": {
        "label": "Serum Creatinine", "unit": "mg/dL", "type": "number", "step": 0.1,
        "placeholder": "e.g. 0.9  (normal: 0.6–1.2)", "normal": "Normal: 0.6–1.2 mg/dL",
        "min": 0.1, "max": 40.0,
    },
    "sod": {
        "label": "Sodium", "unit": "mEq/L", "type": "number", "step": 1.0,
        "placeholder": "e.g. 138  (normal: 135–145)", "normal": "Normal: 135–145 mEq/L",
        "min": 90.0, "max": 180.0,
    },
    "pot": {
        "label": "Potassium", "unit": "mEq/L", "type": "number", "step": 0.1,
        "placeholder": "e.g. 4.3  (normal: 3.5–5.0)", "normal": "Normal: 3.5–5.0 mEq/L",
        "min": 1.5, "max": 12.0,
    },
    "hemo": {
        "label": "Haemoglobin", "unit": "g/dL", "type": "number", "step": 0.1,
        "placeholder": "e.g. 13.8  (normal: 12.0–17.5)", "normal": "Normal: 12.0–17.5 g/dL",
        "min": 2.0, "max": 22.0,
    },
    "pcv": {
        "label": "Packed Cell Volume", "unit": "%", "type": "number", "step": 1.0,
        "placeholder": "e.g. 42  (normal: 36–50)", "normal": "Normal: 36–50%",
        "min": 5.0, "max": 70.0,
    },
    "wbcc": {
        "label": "White Blood Cell Count", "unit": "cells/cumm", "type": "number", "step": 100.0,
        "placeholder": "e.g. 7500  (normal: 4000–11000)", "normal": "Normal: 4,000–11,000 cells/cumm",
        "min": 1000.0, "max": 50000.0,
    },
    "rbcc": {
        "label": "Red Blood Cell Count", "unit": "millions/cmm", "type": "number", "step": 0.1,
        "placeholder": "e.g. 4.9  (normal: 4.2–5.9)", "normal": "Normal: 4.2–5.9 millions/cmm",
        "min": 1.0, "max": 9.0,
    },
    "rbc": {"label": "Red Blood Cells (urine)", "type": "cat", "options": ["normal", "abnormal"], "normal": "Normal: normal"},
    "pc": {"label": "Pus Cells (urine)", "type": "cat", "options": ["normal", "abnormal"], "normal": "Normal: normal"},
    "pcc": {"label": "Pus Cell Clumps", "type": "cat", "options": ["notpresent", "present"], "normal": "Normal: notpresent"},
    "ba": {"label": "Bacteria (urine)", "type": "cat", "options": ["notpresent", "present"], "normal": "Normal: notpresent"},
    "htn": {"label": "History of Hypertension (High BP)", "type": "cat", "options": ["no", "yes"], "normal": "Asked during visit"},
    "dm": {"label": "History of Diabetes Mellitus", "type": "cat", "options": ["no", "yes"], "normal": "Asked during visit"},
    "cad": {"label": "Coronary Artery Disease", "type": "cat", "options": ["no", "yes"], "normal": "Asked during visit"},
    "appet": {"label": "Appetite", "type": "cat", "options": ["good", "poor"], "normal": "Asked during visit"},
    "pe": {"label": "Pedal Oedema (Swollen Feet)", "type": "cat", "options": ["no", "yes"], "normal": "Asked during visit"},
    "ane": {"label": "Anaemia", "type": "cat", "options": ["no", "yes"], "normal": "Asked during visit"},
}


def load_metadata() -> Dict:
    meta_path = MODELS_DIR / "model_metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing model metadata file: {meta_path}")
    return json.loads(meta_path.read_text(encoding="utf-8"))


def load_pipelines() -> Tuple[object, object]:
    simple_path = MODELS_DIR / "ckd_simple_pipeline.joblib"
    full_path = MODELS_DIR / "ckd_full_pipeline.joblib"
    if not simple_path.exists() or not full_path.exists():
        raise FileNotFoundError(
            "Saved model pipelines not found in models/. Run Notebook 02 first."
        )
    return joblib.load(simple_path), joblib.load(full_path)


def mmol_to_mgdl(mmol_value: float) -> float:
    """Convert blood glucose from mmol/L to mg/dL."""
    return round(float(mmol_value) * 18.0182, 1)


def parse_and_validate_inputs(
    raw_values: Dict,
    feature_list: List[str],
    min_required: int,
) -> Tuple[Dict, List[str], List[str]]:
    """Validate raw UI entries.

    Returns:
        cleaned_dict : feature -> float/str/np.nan
        errors       : blocking validation errors (e.g., negative BP, non-numeric text)
        missing_cols : features left blank (to be disclosed transparently if imputed)
    """
    cleaned = {}
    errors = []
    missing_cols = []

    for feat in feature_list:
        info = FEATURE_INFO[feat]
        val = raw_values.get(feat, None)

        # Treat blanks / "Unknown" as missing
        if val is None or (isinstance(val, str) and val.strip() in ("", "Unknown", "Not measured")):
            cleaned[feat] = np.nan
            missing_cols.append(feat)
            continue

        if info["type"] == "number":
            try:
                num = float(val)
            except (TypeError, ValueError):
                errors.append(f"{info['label']}: please enter a valid number ({info['unit']}).")
                cleaned[feat] = np.nan
                continue
            lo, hi = info["min"], info["max"]
            if num < lo or num > hi:
                errors.append(
                    f"{info['label']}: value {num:g} {info['unit']} is outside the "
                    f"plausible range ({lo:g}–{hi:g} {info['unit']}). Please double-check."
                )
            cleaned[feat] = num
        elif info["type"] == "select":
            try:
                num = float(val)
            except (TypeError, ValueError):
                errors.append(f"{info['label']}: invalid selection.")
                cleaned[feat] = np.nan
                continue
            if num not in [float(o) for o in info["options"]]:
                errors.append(f"{info['label']}: please select one of {info['options']}.")
            cleaned[feat] = num
        else:
            s = str(val).strip().lower()
            if s not in info["options"]:
                errors.append(f"{info['label']}: please choose one of {info['options']}.")
            cleaned[feat] = s

    answered_count = len(feature_list) - len(missing_cols)
    if answered_count < min_required:
        errors.append(
            f"Not enough information to produce a reliable screening result: "
            f"only {answered_count} of {len(feature_list)} inputs were entered "
            f"(minimum required: {min_required}). Please add more measurements."
        )

    return cleaned, errors, missing_cols


def classify_risk_band(score: float, low_max: float = 0.35, high_min: float = 0.65) -> Dict:
    """Map an approximate model probability into a plain-language Risk Band and next action."""
    if score >= high_min:
        return {
            "band": "High",
            "title": "HIGH RISK BAND",
            "color": "#C53030",
            "bg": "#FDECEC",
            "action": (
                "See a doctor / refer promptly for formal kidney function blood tests "
                "(serum creatinine, eGFR) and repeat urinalysis."
            ),
            "urgency": "Urgent Follow-Up Recommended",
        }
    if score >= low_max:
        return {
            "band": "Medium",
            "title": "MEDIUM RISK BAND",
            "color": "#B7791F",
            "bg": "#FEF6E4",
            "action": (
                "Repeat urine dipstick and blood pressure check within 2–4 weeks, and "
                "consult a doctor/clinician if readings remain elevated."
            ),
            "urgency": "Monitor & Retest Soon",
        }
    return {
        "band": "Low",
        "title": "LOW RISK BAND",
        "color": "#1F7A4F",
        "bg": "#E6F4EC",
        "action": (
            "No urgent flag from the entered measurements. Continue routine care and "
            "re-screen if symptoms or risk factors (high BP, diabetes) appear."
        ),
        "urgency": "Routine Follow-Up",
    }


def _aggregate_shap_row(shap_row: np.ndarray, transformed_names: List[str], original_features: List[str]) -> Dict[str, float]:
    grouped = {f: 0.0 for f in original_features}
    for val, raw_name in zip(shap_row, transformed_names):
        clean_name = raw_name.split("__", 1)[-1]
        for feat in sorted(original_features, key=len, reverse=True):
            if clean_name == feat or clean_name.startswith(feat + "_"):
                grouped[feat] += float(val)
                break
    return grouped


def run_screening(
    pipe,
    cleaned_inputs: Dict,
    feature_list: List[str],
    missing_cols: List[str],
    low_max: float = 0.35,
    high_min: float = 0.65,
) -> Dict:
    """Run prediction + plain-English SHAP explanation for a single validated patient."""
    row_df = pd.DataFrame([[cleaned_inputs[f] for f in feature_list]], columns=feature_list)
    score = float(pipe.predict_proba(row_df)[0, 1])
    band_info = classify_risk_band(score, low_max=low_max, high_min=high_min)

    # SHAP explanation for this single patient
    pre = pipe.named_steps["preprocess"]
    model = pipe.named_steps["model"]
    x_trans = pre.transform(row_df)
    feat_names = list(pre.get_feature_names_out())

    if isinstance(model, LogisticRegression):
        # Zero baseline equals training mean for standardized numeric features
        baseline = np.zeros((1, x_trans.shape[1]))
        explainer = shap.LinearExplainer(model, baseline)
        sv = explainer.shap_values(x_trans)
        row_sv = np.asarray(sv)[0]
    else:
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(x_trans)
        if isinstance(sv, list):
            row_sv = np.asarray(sv[1])[0]
        elif getattr(sv, "ndim", 0) == 3:
            row_sv = np.asarray(sv)[0, :, 1]
        else:
            row_sv = np.asarray(sv)[0]

    grouped = _aggregate_shap_row(row_sv, feat_names, feature_list)

    def _fmt(f: str) -> str:
        lbl = FEATURE_INFO[f]["label"]
        if f in missing_cols:
            return f"{lbl} (blank — filled with typical value)"
        v = cleaned_inputs[f]
        unit = FEATURE_INFO[f].get("unit", "")
        if isinstance(v, float) and v.is_integer():
            v_str = str(int(v))
        else:
            v_str = str(v)
        return f"{lbl} ({v_str} {unit})".replace(" )", ")").strip()

    pushed_up = sorted([(v, f) for f, v in grouped.items() if v > 0.02], reverse=True)
    pushed_down = sorted([(v, f) for f, v in grouped.items() if v < -0.02])

    parts = []
    if pushed_up:
        parts.append("Pushed risk UP: " + ", ".join(_fmt(f) for _, f in pushed_up[:3]) + ".")
    if pushed_down:
        parts.append("Pushed risk DOWN: " + ", ".join(_fmt(f) for _, f in pushed_down[:3]) + ".")
    if not parts:
        parts.append("No single entered measurement strongly shifted the risk band.")

    # Ranked chart entries (top 6 by absolute impact)
    drivers_chart = sorted(
        [
            {
                "feature": f,
                "label": FEATURE_INFO[f]["label"],
                "impact": round(val, 4),
                "direction": "UP" if val > 0 else "DOWN",
            }
            for f, val in grouped.items()
            if abs(val) > 0.005
        ],
        key=lambda d: abs(d["impact"]),
        reverse=True,
    )[:6]

    top_short = ", ".join(
        f"{d['label'].split(' (')[0]} ({d['direction'].lower()})"
        for d in drivers_chart[:3]
    ) or "Balanced inputs"

    return {
        "approx_score": score,
        "band_info": band_info,
        "explanation_text": " ".join(parts),
        "top_drivers": top_short,
        "drivers_chart": drivers_chart,
        "missing_filled": [FEATURE_INFO[f]["label"] for f in missing_cols],
    }


def load_sample_cases() -> Dict[str, Dict]:
    """Load real unseen hold-out test examples (plus an incomplete edge case) for demos."""
    samples = {
        "incomplete": {
            "label": "Incomplete Case (triggers warning)",
            "case_id": "SAMPLE-INCOMPLETE",
            "values": {"age": "50", "bp": "80"},
        }
    }
    if not HOLDOUT_CSV.exists():
        return samples

    df_test = pd.read_csv(HOLDOUT_CSV)
    ckd_rows = df_test[df_test["class"] == "ckd"]
    not_rows = df_test[df_test["class"] == "notckd"]

    if not ckd_rows.empty:
        # Pick a clean CKD row with all 7 simple features filled
        complete_ckd = ckd_rows.dropna(subset=SIMPLE_FEATURES)
        row = complete_ckd.iloc[0] if not complete_ckd.empty else ckd_rows.iloc[0]
        vals = {
            f: ("" if pd.isna(row[f]) else (int(row[f]) if f in ("al", "su") else (round(float(row[f]), 2) if f in FULL_NUM else str(row[f]))))
            for f in FULL_FEATURES
        }
        samples["high_risk"] = {
            "label": "Unseen High-Risk Case (hold-out)",
            "case_id": f"TEST-CKD-{int(row.iloc[0])}",
            "values": vals,
        }

    if not not_rows.empty:
        complete_not = not_rows.dropna(subset=SIMPLE_FEATURES)
        row = complete_not.iloc[0] if not complete_not.empty else not_rows.iloc[0]
        vals = {
            f: ("" if pd.isna(row[f]) else (int(row[f]) if f in ("al", "su") else (round(float(row[f]), 2) if f in FULL_NUM else str(row[f]))))
            for f in FULL_FEATURES
        }
        samples["low_risk"] = {
            "label": "Unseen Low-Risk Case (hold-out)",
            "case_id": f"TEST-OK-{int(row.iloc[0])}",
            "values": vals,
        }

    return samples


def build_text_report(case_id: str, mode: str, result: Dict, cleaned_inputs: Dict, feature_list: List[str]) -> str:
    """Create a downloadable plain-text summary report for one screening."""
    lines = [
        "============================================================",
        "  CKD RISK SCREENER — ANONYMISED CASE SUMMARY REPORT",
        "============================================================",
        f"Case ID      : {case_id}",
        f"Screening Mode: {mode}",
        f"Risk Band    : {result['band_info']['title']} ({result['band_info']['urgency']})",
        f"Approx. Score: {result['approx_score']:.2f} (context only — NOT a precise diagnosis)",
        "",
        "RECOMMENDED NEXT STEP:",
        f"  {result['band_info']['action']}",
        "",
        "PLAIN-ENGLISH EXPLANATION (What the model used):",
        f"  {result['explanation_text']}",
        "  Note: SHAP shows what the model relied on, NOT medical causation.",
        "",
        "ENTERED MEASUREMENTS:",
    ]
    for f in feature_list:
        info = FEATURE_INFO[f]
        val = cleaned_inputs[f]
        if pd.isna(val):
            lines.append(f"  - {info['label']}: (not provided — filled with typical value)")
        else:
            unit = f" {info['unit']}" if info.get("unit") else ""
            lines.append(f"  - {info['label']}: {val}{unit}")

    lines.extend([
        "",
        "SAFETY & DATA LIMITATIONS NOTICE:",
        "  This tool supports screening/triage only and does NOT replace",
        "  a qualified doctor's diagnosis. Trained on 400 anonymised patients",
        "  from a single hospital in Tamil Nadu, India (2015).",
        "  Source: UCI Machine Learning Repository (ID 336, DOI 10.24432/C5G020).",
        "============================================================",
    ])
    return "\n".join(lines)
