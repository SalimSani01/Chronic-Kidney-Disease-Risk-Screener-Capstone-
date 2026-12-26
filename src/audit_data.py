"""Audit raw UCI Chronic Kidney Disease (ID 336) ARFF files.

Uses only the Python standard library so it runs before installing ML packages.
Checks:
- Row counts and malformed rows (extra commas / missing columns)
- Exact raw unique values for categorical/label columns (exposes stray tabs/spaces)
- Missingness overall and split by class (CKD vs notckd)
- Numeric parsing errors, min/max/median, and suspicious extreme values
- Exact duplicate rows after stripping whitespace
"""

from collections import Counter
from pathlib import Path
import statistics

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARFF_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "Chronic_Kidney_Disease"
    / "chronic_kidney_disease.arff"
)

NUMERIC_COLS = {
    "age",
    "bp",
    "bgr",
    "bu",
    "sc",
    "sod",
    "pot",
    "hemo",
    "pcv",
    "wbcc",
    "rbcc",
}


def parse_arff_raw(path: Path):
    attrs = []
    data_lines = []
    in_data = False
    for line_no, raw in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("%"):
            continue
        if stripped.lower().startswith("@attribute"):
            parts = stripped.split(None, 2)
            name = parts[1].strip("'\"")
            attrs.append(name)
        elif stripped.lower() == "@data":
            in_data = True
        elif in_data:
            data_lines.append((line_no, raw))
    return attrs, data_lines


def main():
    print(f"Auditing: {ARFF_PATH}")
    attrs, data_lines = parse_arff_raw(ARFF_PATH)
    print(f"Attributes ({len(attrs)}): {attrs}")
    print(f"Data rows found: {len(data_lines)}")

    bad_len = []
    raw_rows = []
    for line_no, raw in data_lines:
        # Remove only trailing newline already stripped; preserve spaces/tabs inside cells!
        cells = raw.split(",")
        if len(cells) != len(attrs):
            bad_len.append((line_no, len(cells), raw))
            # If trailing empty cell from extra comma, note it and trim only for inspection
            if len(cells) == len(attrs) + 1 and cells[-1].strip() == "":
                cells = cells[:-1]
            else:
                continue
        raw_rows.append((line_no, cells))

    print(f"\nRows with column count != {len(attrs)}: {len(bad_len)}")
    for line_no, count, raw in bad_len[:10]:
        print(f"  line {line_no} ({count} cols): {raw!r}")

    # Track whitespace quirks across all columns
    print("\n--- STRAY WHITESPACE / NON-CLEAN VALUES ---")
    for idx, col in enumerate(attrs):
        dirty = Counter()
        for _, cells in raw_rows:
            val = cells[idx]
            if val != val.strip() or "\t" in val:
                dirty[val] += 1
        if dirty:
            print(f"  {col}: {dict(dirty)}")

    # Clean cells for summary stats
    clean_rows = [[c.strip().replace("\t", "") for c in cells] for _, cells in raw_rows]
    cls_idx = attrs.index("class")

    # Duplicate check
    row_tuples = [tuple(r) for r in clean_rows]
    dup_count = len(row_tuples) - len(set(row_tuples))
    print(f"\nExact duplicate rows (after stripping): {dup_count}")

    # Class distribution raw vs clean
    raw_cls = Counter(cells[cls_idx] for _, cells in raw_rows)
    clean_cls = Counter(r[cls_idx] for r in clean_rows)
    print(f"\nClass (raw):   {dict(raw_cls)}")
    print(f"Class (clean): {dict(clean_cls)}")

    # Missingness overall and by class
    print("\n--- MISSINGNESS BY CLASS ---")
    print(f"{'col':<8} {'total_miss':>10} {'miss_%':>7} {'ckd_miss':>10} {'ckd_%':>7} {'notckd_miss':>12} {'notckd_%':>9}")
    ckd_total = sum(1 for r in clean_rows if r[cls_idx] == "ckd")
    not_total = sum(1 for r in clean_rows if r[cls_idx] == "notckd")
    for idx, col in enumerate(attrs):
        tot_m = sum(1 for r in clean_rows if r[idx] in ("?", ""))
        ckd_m = sum(1 for r in clean_rows if r[cls_idx] == "ckd" and r[idx] in ("?", ""))
        not_m = sum(1 for r in clean_rows if r[cls_idx] == "notckd" and r[idx] in ("?", ""))
        print(
            f"{col:<8} {tot_m:>10} {100*tot_m/len(clean_rows):>6.1f}% "
            f"{ckd_m:>10} {100*ckd_m/ckd_total:>6.1f}% "
            f"{not_m:>12} {100*not_m/not_total:>8.1f}%"
        )

    # Numeric ranges and non-numeric anomalies
    print("\n--- NUMERIC COLUMNS (after strip) ---")
    print(f"{'col':<8} {'n':>5} {'min':>10} {'median':>10} {'max':>10} {'bad_vals'}")
    for idx, col in enumerate(attrs):
        if col not in NUMERIC_COLS:
            continue
        vals = []
        bad = []
        for r in clean_rows:
            v = r[idx]
            if v in ("?", ""):
                continue
            try:
                vals.append(float(v))
            except ValueError:
                bad.append(v)
        print(
            f"{col:<8} {len(vals):>5} {min(vals):>10.2f} "
            f"{statistics.median(vals):>10.2f} {max(vals):>10.2f} {bad}"
        )

    # Categorical unique values (after strip)
    print("\n--- CATEGORICAL COLUMNS (after strip) ---")
    for idx, col in enumerate(attrs):
        if col in NUMERIC_COLS:
            continue
        counts = Counter(r[idx] for r in clean_rows)
        print(f"  {col:<8}: {dict(counts)}")


if __name__ == "__main__":
    main()
