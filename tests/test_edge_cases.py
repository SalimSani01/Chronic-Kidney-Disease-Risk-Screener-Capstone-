"""Automated tests for CKD Risk Screener ML service, edge cases, and SQLite backend.

Covers supervisor Point 6 (real unseen hold-out test patients + tricky made-up cases:
missing values, impossible values like negative BP, and very few tests filled in)
plus password hashing, user isolation, glucose unit conversion, and speed (<5s target).
"""

import time
import numpy as np
import pandas as pd
import pytest

from app import db, ml_service


@pytest.fixture(scope="module")
def ml_bundle():
    metadata = ml_service.load_metadata()
    simple_pipe, full_pipe = ml_service.load_pipelines()
    return metadata, simple_pipe, full_pipe


def test_glucose_unit_converter():
    assert abs(ml_service.mmol_to_mgdl(5.5) - 99.1) < 0.2
    assert abs(ml_service.mmol_to_mgdl(10.0) - 180.2) < 0.2


def test_rejects_impossible_negative_bp():
    raw = {"age": "50", "bp": "-50", "al": "0", "su": "0", "bgr": "110", "htn": "no", "dm": "no"}
    _, errors, _ = ml_service.parse_and_validate_inputs(
        raw, ml_service.SIMPLE_FEATURES, ml_service.MIN_SIMPLE_INPUTS
    )
    assert any("Blood Pressure" in e for e in errors)


def test_rejects_impossible_age_and_creatinine():
    raw = {
        "age": "250", "bp": "80", "sg": "1.02", "al": "0", "su": "0", "bgr": "100",
        "bu": "30", "sc": "99", "htn": "no", "dm": "no",
    }
    _, errors, _ = ml_service.parse_and_validate_inputs(
        raw, ml_service.FULL_FEATURES, ml_service.MIN_FULL_INPUTS
    )
    assert any("Age" in e for e in errors)
    assert any("Serum Creatinine" in e for e in errors)


def test_rejects_too_few_inputs_simple():
    raw = {"age": "50", "bp": "80"}
    _, errors, missing = ml_service.parse_and_validate_inputs(
        raw, ml_service.SIMPLE_FEATURES, ml_service.MIN_SIMPLE_INPUTS
    )
    assert any("Not enough information" in e for e in errors)
    assert len(missing) == 5


def test_rejects_too_few_inputs_full():
    raw = {"age": "50", "bp": "80", "al": "0"}
    _, errors, _ = ml_service.parse_and_validate_inputs(
        raw, ml_service.FULL_FEATURES, ml_service.MIN_FULL_INPUTS
    )
    assert any("Not enough information" in e for e in errors)


def test_partial_inputs_allowed_and_disclosed(ml_bundle):
    _, simple_pipe, _ = ml_bundle
    raw = {"age": "60", "bp": "90", "al": "3", "htn": "yes"}  # 4 of 7 filled
    cleaned, errors, missing = ml_service.parse_and_validate_inputs(
        raw, ml_service.SIMPLE_FEATURES, ml_service.MIN_SIMPLE_INPUTS
    )
    assert errors == []
    assert set(missing) == {"su", "bgr", "dm"}

    res = ml_service.run_screening(simple_pipe, cleaned, ml_service.SIMPLE_FEATURES, missing)
    assert res["band_info"]["band"] in ("Low", "Medium", "High")
    assert len(res["missing_filled"]) == 3
    assert "Pushed risk" in res["explanation_text"]


def test_real_unseen_holdout_patients_and_speed(ml_bundle):
    metadata, simple_pipe, full_pipe = ml_bundle
    samples = ml_service.load_sample_cases()
    assert "high_risk" in samples and "low_risk" in samples

    # Simple High-Risk sample < 5 seconds
    t0 = time.perf_counter()
    c_hi, errs, miss = ml_service.parse_and_validate_inputs(
        samples["high_risk"]["values"], ml_service.SIMPLE_FEATURES, ml_service.MIN_SIMPLE_INPUTS
    )
    assert errs == []
    res_hi = ml_service.run_screening(simple_pipe, c_hi, ml_service.SIMPLE_FEATURES, miss)
    elapsed = time.perf_counter() - t0
    assert elapsed < 5.0
    assert res_hi["band_info"]["band"] == "High"

    # Full Low-Risk sample
    c_lo, errs_lo, miss_lo = ml_service.parse_and_validate_inputs(
        samples["low_risk"]["values"], ml_service.FULL_FEATURES, ml_service.MIN_FULL_INPUTS
    )
    assert errs_lo == []
    res_lo = ml_service.run_screening(full_pipe, c_lo, ml_service.FULL_FEATURES, miss_lo)
    assert res_lo["band_info"]["band"] == "Low"


def test_report_generation(ml_bundle):
    _, simple_pipe, _ = ml_bundle
    raw = {"age": "58", "bp": "90", "al": "3", "su": "1", "bgr": "190", "htn": "yes", "dm": "yes"}
    cleaned, errors, missing = ml_service.parse_and_validate_inputs(
        raw, ml_service.SIMPLE_FEATURES, ml_service.MIN_SIMPLE_INPUTS
    )
    assert errors == []
    res = ml_service.run_screening(simple_pipe, cleaned, ml_service.SIMPLE_FEATURES, missing)
    report = ml_service.build_text_report("CASE-TEST", "Simple Mode", res, cleaned, ml_service.SIMPLE_FEATURES)
    assert "CASE-TEST" in report
    assert "NOT medical causation" in report
    assert "Tamil Nadu, India" in report


def test_auth_hashing_and_db_isolation(tmp_path):
    test_db = tmp_path / "test_app.sqlite"
    db.init_db(test_db)

    # Create two users
    ok1, _, u1 = db.create_user("Nurse One", "one@clinic.org", "StrongPass1", db_path=test_db)
    ok2, _, u2 = db.create_user("Nurse Two", "two@clinic.org", "StrongPass2", db_path=test_db)
    assert ok1 and ok2

    # Duplicate email blocked
    dup_ok, dup_msg, _ = db.create_user("Dup", "one@clinic.org", "StrongPass3", db_path=test_db)
    assert not dup_ok and "already exists" in dup_msg

    # Auth works with right password and fails with wrong password
    assert db.authenticate_user("one@clinic.org", "StrongPass1", db_path=test_db)[0] is True
    assert db.authenticate_user("one@clinic.org", "WrongPass", db_path=test_db)[0] is False

    # Save case under user 1; confirm user 2 cannot see or delete it
    sid = db.save_screening(
        user_id=u1["id"], case_id="CASE-001", mode="Simple", risk_band="High",
        approx_score=0.92, action_text="Refer", explanation_text="High albumin",
        top_drivers="Albumin", inputs={"age": 60}, missing_filled=[], db_path=test_db,
    )
    assert len(db.list_screenings(u1["id"], db_path=test_db)) == 1
    assert len(db.list_screenings(u2["id"], db_path=test_db)) == 0
    assert db.delete_screening(sid, u2["id"], db_path=test_db) is False
    assert db.delete_screening(sid, u1["id"], db_path=test_db) is True
    assert len(db.list_screenings(u1["id"], db_path=test_db)) == 0
