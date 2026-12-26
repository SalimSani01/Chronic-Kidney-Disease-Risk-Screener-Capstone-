"""SQLite backend for user accounts and anonymised CKD screening history.

Security & privacy design:
- Passwords are NEVER stored in plain text (salted PBKDF2-HMAC-SHA256, 200k iterations).
- All SQL queries use parameterized placeholders (?) to prevent SQL injection.
- Screenings store ONLY anonymous Case IDs (e.g. CASE-0104), never real patient names.
- Note on cloud hosting: Streamlit Community Cloud resets local SQLite files on redeploy/sleep.
  This module is isolated cleanly so you can swap SQLite for PostgreSQL/Supabase later.
"""

import hashlib
import hmac
import json
import os
import secrets
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "app_db.sqlite"

DEMO_EMAIL = "demo@clinic.local"
DEMO_NAME = "Demo Health Worker"
DEMO_ROLE = "Community Clinic (Demo)"

PBKDF2_ITERATIONS = 200_000


def _connect(db_path: Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def hash_password(password: str, salt: Optional[bytes] = None) -> str:
    """Return 'salt_hex:hash_hex' using PBKDF2-HMAC-SHA256."""
    if salt is None:
        salt = os.urandom(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        PBKDF2_ITERATIONS,
    )
    return f"{salt.hex()}:{digest.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a password safely using constant-time comparison."""
    try:
        salt_hex, expected_hex = stored_hash.split(":", 1)
        salt = bytes.fromhex(salt_hex)
    except ValueError:
        return False
    candidate = hash_password(password, salt=salt)
    return hmac.compare_digest(candidate, stored_hash)


def init_db(db_path: Path = DEFAULT_DB_PATH) -> None:
    """Create database tables if they do not exist."""
    with _connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                full_name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                role TEXT NOT NULL DEFAULT 'Primary Health Worker',
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS screenings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                case_id TEXT NOT NULL,
                mode TEXT NOT NULL,
                risk_band TEXT NOT NULL,
                approx_score REAL NOT NULL,
                action_text TEXT NOT NULL,
                explanation_text TEXT NOT NULL,
                top_drivers TEXT NOT NULL,
                inputs_json TEXT NOT NULL,
                missing_filled_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
            )
            """
        )
        conn.commit()


def create_user(
    full_name: str,
    email: str,
    password: str,
    role: str = "Primary Health Worker",
    db_path: Path = DEFAULT_DB_PATH,
) -> Tuple[bool, str, Optional[Dict]]:
    """Register a new user account. Returns (ok, message, user_dict)."""
    init_db(db_path)
    name = full_name.strip()
    clean_email = email.strip().lower()
    if len(name) < 2:
        return False, "Please enter a full name (at least 2 characters).", None
    if "@" not in clean_email or "." not in clean_email.split("@")[-1]:
        return False, "Please enter a valid email address.", None
    if len(password) < 8:
        return False, "Password must be at least 8 characters long.", None

    pw_hash = hash_password(password)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    try:
        with _connect(db_path) as conn:
            cur = conn.execute(
                """
                INSERT INTO users (full_name, email, role, password_hash, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (name, clean_email, role.strip() or "Primary Health Worker", pw_hash, now),
            )
            conn.commit()
            user = {
                "id": cur.lastrowid,
                "full_name": name,
                "email": clean_email,
                "role": role.strip() or "Primary Health Worker",
                "created_at": now,
            }
            return True, "Account created successfully! You can now sign in.", user
    except sqlite3.IntegrityError:
        return False, "An account with this email already exists.", None


def authenticate_user(
    email: str,
    password: str,
    db_path: Path = DEFAULT_DB_PATH,
) -> Tuple[bool, str, Optional[Dict]]:
    """Authenticate an existing user. Returns (ok, message, user_dict)."""
    init_db(db_path)
    clean_email = email.strip().lower()
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT id, full_name, email, role, password_hash, created_at FROM users WHERE email = ?",
            (clean_email,),
        ).fetchone()
    if not row or not verify_password(password, row["password_hash"]):
        return False, "Invalid email or password.", None
    return (
        True,
        "Signed in successfully.",
        {
            "id": row["id"],
            "full_name": row["full_name"],
            "email": row["email"],
            "role": row["role"],
            "created_at": row["created_at"],
        },
    )


def ensure_demo_user(db_path: Path = DEFAULT_DB_PATH) -> Dict:
    """Guarantee the built-in Demo Account exists and has realistic anonymised sample history."""
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT id, full_name, email, role, created_at FROM users WHERE email = ?",
            (DEMO_EMAIL,),
        ).fetchone()
        if row:
            user = dict(row)
        else:
            ok, _, created = create_user(
                DEMO_NAME,
                DEMO_EMAIL,
                secrets.token_urlsafe(24),
                DEMO_ROLE,
                db_path=db_path,
            )
            if not ok or created is None:
                raise RuntimeError("Failed to initialize demo user.")
            user = created

        existing = conn.execute(
            "SELECT COUNT(*) AS cnt FROM screenings WHERE user_id = ?",
            (user["id"],),
        ).fetchone()["cnt"]

        if existing == 0:
            seed_cases = [
                {
                    "case_id": "DEMO-0104",
                    "mode": "Simple (7 Clinic Inputs)",
                    "risk_band": "High",
                    "approx_score": 0.96,
                    "action_text": "Refer promptly to a doctor for serum creatinine, eGFR, and full kidney function lab tests.",
                    "explanation_text": "Pushed risk UP: Urine albumin (3), Hypertension history (yes), Random blood glucose (210 mg/dL).",
                    "top_drivers": "Urine albumin (3), Hypertension (yes), Blood glucose (210)",
                    "inputs": {"age": 62, "bp": 90, "al": 3, "su": 2, "bgr": 210, "htn": "yes", "dm": "yes"},
                    "missing_filled": [],
                    "created_at": "2026-12-24T10:15:00+00:00",
                },
                {
                    "case_id": "DEMO-0103",
                    "mode": "Simple (7 Clinic Inputs)",
                    "risk_band": "Low",
                    "approx_score": 0.04,
                    "action_text": "Routine follow-up only. Repeat screening if symptoms or new risk factors (high BP, diabetes) develop.",
                    "explanation_text": "Pushed risk DOWN: Urine albumin (0), Hypertension history (no), Diabetes history (no).",
                    "top_drivers": "Urine albumin (0), No hypertension, No diabetes",
                    "inputs": {"age": 38, "bp": 70, "al": 0, "su": 0, "bgr": 98, "htn": "no", "dm": "no"},
                    "missing_filled": [],
                    "created_at": "2026-12-22T14:40:00+00:00",
                },
                {
                    "case_id": "DEMO-0102",
                    "mode": "Simple (7 Clinic Inputs)",
                    "risk_band": "Medium",
                    "approx_score": 0.48,
                    "action_text": "Repeat urine dipstick and blood pressure check within 2–4 weeks; consider doctor review if persistent.",
                    "explanation_text": "Pushed risk UP: Urine albumin (1), Blood pressure (90 mmHg). Pushed risk DOWN: Diabetes history (no).",
                    "top_drivers": "Urine albumin (1), Blood pressure (90)",
                    "inputs": {"age": 55, "bp": 90, "al": 1, "su": 0, "bgr": 124, "htn": "no", "dm": "no"},
                    "missing_filled": [],
                    "created_at": "2026-12-19T09:20:00+00:00",
                },
                {
                    "case_id": "DEMO-0101",
                    "mode": "Full Lab (24 Inputs)",
                    "risk_band": "High",
                    "approx_score": 0.99,
                    "action_text": "Refer promptly to a doctor or nephrologist for formal CKD staging and management.",
                    "explanation_text": "Pushed risk UP: Serum creatinine (3.2 mg/dL), Haemoglobin (9.8 g/dL), Urine albumin (3).",
                    "top_drivers": "Serum creatinine (3.2), Haemoglobin (9.8), Urine albumin (3)",
                    "inputs": {"age": 66, "bp": 90, "al": 3, "su": 1, "bgr": 168, "sc": 3.2, "hemo": 9.8, "htn": "yes", "dm": "yes"},
                    "missing_filled": ["wbcc", "rbcc", "rbc"],
                    "created_at": "2026-12-15T11:05:00+00:00",
                },
            ]
            for c in seed_cases:
                save_screening(
                    user_id=user["id"],
                    case_id=c["case_id"],
                    mode=c["mode"],
                    risk_band=c["risk_band"],
                    approx_score=c["approx_score"],
                    action_text=c["action_text"],
                    explanation_text=c["explanation_text"],
                    top_drivers=c["top_drivers"],
                    inputs=c["inputs"],
                    missing_filled=c["missing_filled"],
                    created_at=c["created_at"],
                    db_path=db_path,
                )
    return user


def save_screening(
    user_id: int,
    case_id: str,
    mode: str,
    risk_band: str,
    approx_score: float,
    action_text: str,
    explanation_text: str,
    top_drivers: str,
    inputs: Dict,
    missing_filled: List[str],
    created_at: Optional[str] = None,
    db_path: Path = DEFAULT_DB_PATH,
) -> int:
    """Save one anonymised screening record and return its row ID."""
    init_db(db_path)
    ts = created_at or datetime.now(timezone.utc).isoformat(timespec="seconds")
    clean_case = case_id.strip().upper() or f"CASE-{datetime.now().strftime('%m%d%H%M')}"
    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO screenings (
                user_id, case_id, mode, risk_band, approx_score,
                action_text, explanation_text, top_drivers,
                inputs_json, missing_filled_json, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                clean_case,
                mode,
                risk_band,
                float(approx_score),
                action_text,
                explanation_text,
                top_drivers,
                json.dumps(inputs),
                json.dumps(missing_filled),
                ts,
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def list_screenings(user_id: int, db_path: Path = DEFAULT_DB_PATH) -> List[Dict]:
    """Return all saved screenings belonging to user_id, newest first."""
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT * FROM screenings
            WHERE user_id = ?
            ORDER BY created_at DESC, id DESC
            """,
            (user_id,),
        ).fetchall()
    results = []
    for r in rows:
        item = dict(r)
        item["inputs"] = json.loads(item["inputs_json"])
        item["missing_filled"] = json.loads(item["missing_filled_json"])
        results.append(item)
    return results


def delete_screening(screening_id: int, user_id: int, db_path: Path = DEFAULT_DB_PATH) -> bool:
    """Delete a saved screening only if it belongs to user_id."""
    init_db(db_path)
    with _connect(db_path) as conn:
        cur = conn.execute(
            "DELETE FROM screenings WHERE id = ? AND user_id = ?",
            (screening_id, user_id),
        )
        conn.commit()
        return cur.rowcount > 0
