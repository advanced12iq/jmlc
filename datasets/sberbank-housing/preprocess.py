"""Vendored port of tabred/preprocessing/sberbank-housing.py.

Replicates the full TabRed preprocessing pipeline for the Sberbank Russian Housing
Market dataset (Kaggle competition: sberbank-russian-housing-market).

Usage (one-time):
    python datasets/sberbank-housing/preprocess.py

Requires:
    - ~/.kaggle/kaggle.json with Kaggle API credentials
    - pip install kaggle polars openpyxl scikit-learn pyarrow pandas

Output: datasets/sberbank-housing/{X_num,X_bin,X_cat,X_meta,Y}.parquet + splits.json
"""

from __future__ import annotations

import os
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

_HERE = Path(__file__).resolve().parent
TMP_DIR = _HERE / "tmp"
OUT_DIR = _HERE

COMPETITION = "sberbank-russian-housing-market"
BAD_ADDRESS_URL = (
    "https://storage.googleapis.com/kaggle-forum-message-attachments"
    "/190521/6630/BAD_ADDRESS_FIX.xlsx"
)

# Hardcoded categorical columns (same as TabRed)
CAT_COLS = [
    "ID_railroad_station_walk",
    "ID_railroad_station_avto",
    "ID_big_road1",
    "ID_big_road2",
    "ID_railroad_terminal",
    "ID_bus_terminal",
    "ecology",
    "material",
    "state",
    "sub_area",
]

# Macro string cols that contain commas as decimal separator
MACRO_COMMA_COLS = [
    "child_on_acc_pre_school",
    "modern_education_share",
    "old_education_build_share",
]


# ---------------------------------------------------------------------------
# Download helpers
# ---------------------------------------------------------------------------

def _download_competition_data() -> None:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = TMP_DIR / f"{COMPETITION}.zip"
    if zip_path.exists():
        print(f"[preprocess] competition zip already exists: {zip_path}")
    else:
        try:
            import kaggle
            print(f"[preprocess] downloading {COMPETITION} via Kaggle API …")
            kaggle.api.competition_download_files(COMPETITION, path=str(TMP_DIR), quiet=False)
        except Exception as exc:
            sys.exit(
                f"\n[preprocess] Kaggle download failed: {exc}\n"
                f"  Make sure ~/.kaggle/kaggle.json exists and you have accepted the\n"
                f"  competition rules at https://www.kaggle.com/c/{COMPETITION}/rules\n"
            )

    # Unzip the outer archive first
    if not (TMP_DIR / "train.csv").exists() and not (TMP_DIR / "train.csv.zip").exists():
        print("[preprocess] extracting outer zip …")
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(TMP_DIR)

    # Unzip train.csv.zip and macro.csv.zip if needed
    for part in ("train.csv", "macro.csv"):
        if not (TMP_DIR / part).exists():
            inner = TMP_DIR / f"{part}.zip"
            if inner.exists():
                print(f"[preprocess] extracting {inner.name} …")
                with zipfile.ZipFile(inner) as z:
                    z.extractall(TMP_DIR)
            else:
                sys.exit(f"[preprocess] expected {inner} but not found after extraction")


def _download_bad_address_fix() -> Path:
    fix_path = TMP_DIR / "BAD_ADDRESS_FIX.xlsx"
    if fix_path.exists():
        return fix_path
    print("[preprocess] downloading BAD_ADDRESS_FIX.xlsx …")
    try:
        import urllib.request
        urllib.request.urlretrieve(BAD_ADDRESS_URL, fix_path)
    except Exception as exc:
        sys.exit(
            f"[preprocess] Failed to download BAD_ADDRESS_FIX.xlsx: {exc}\n"
            f"  Download manually from:\n  {BAD_ADDRESS_URL}\n"
            f"  and place at: {fix_path}\n"
        )
    return fix_path


# ---------------------------------------------------------------------------
# Main preprocessing pipeline (mirrors TabRed sberbank-housing.py)
# ---------------------------------------------------------------------------

def preprocess() -> None:
    _download_competition_data()
    fix_path = _download_bad_address_fix()

    # --- Load raw data ---
    print("[preprocess] loading train.csv and macro.csv …")
    train = pd.read_csv(TMP_DIR / "train.csv", parse_dates=["timestamp"])
    macro = pd.read_csv(TMP_DIR / "macro.csv", parse_dates=["timestamp"])

    # Fix macro comma-decimal columns
    for col in MACRO_COMMA_COLS:
        if col in macro.columns:
            macro[col] = (
                macro[col].astype(str).str.replace(",", ".", regex=False)
            )
            macro[col] = pd.to_numeric(macro[col], errors="coerce").astype("float32")

    # Drop near-constant macro column
    if "provision_retail_space_modern_sqm" in macro.columns:
        macro = macro.drop(columns=["provision_retail_space_modern_sqm"])

    # --- Tverskoe location fix ---
    data_fixup = pd.read_excel(fix_path)
    min_kremlin_km = train["kremlin_km"].min()
    bad_mask = (train["kremlin_km"] == min_kremlin_km) & (~train["id"].isin(data_fixup["id"]))
    train = train[~bad_mask].copy()
    # Apply coordinate fixes for known-bad ids
    if "id" in data_fixup.columns:
        fix_idx = train["id"].isin(data_fixup["id"])
        if fix_idx.any():
            fix_subset = data_fixup.set_index("id")
            for col in fix_subset.columns:
                if col in train.columns:
                    train.loc[fix_idx, col] = train.loc[fix_idx, "id"].map(fix_subset[col]).values

    # --- Outlier filtering (exact TabRed criteria) ---
    train = train[train["full_sq"] > 5.0]
    train = train[train["full_sq"] != 5326.0]
    train = train[train["price_doc"] > 1_000_000]
    train = train[~train["price_doc"].isin([2_000_000, 3_000_000])]

    # --- Inner join with macro on timestamp ---
    data = train.merge(macro, on="timestamp", how="inner")

    # --- Time features ---
    data["day_of_week"] = data["timestamp"].dt.dayofweek.astype("float32")
    data["day_of_month"] = data["timestamp"].dt.day.astype("float32")
    data["day_of_year"] = data["timestamp"].dt.dayofyear.astype("float32")
    data["month"] = data["timestamp"].dt.month.astype("float32")
    data["year"] = data["timestamp"].dt.year.astype("float32")

    # --- Target: log(price_doc / full_sq) ---
    data["_target"] = np.log(data["price_doc"] / data["full_sq"]).astype("float32")

    # Drop identifier and target columns from features
    drop_cols = {"id", "price_doc"}
    feature_cols = [c for c in data.columns if c not in drop_cols and c != "_target" and c != "timestamp"]

    # --- Split into typed feature groups ---
    cat_present = [c for c in CAT_COLS if c in data.columns]

    # Auto-detect binary columns (exactly 2 unique non-null values), excluding cats
    bin_cols = []
    for col in feature_cols:
        if col in cat_present:
            continue
        nuniq = data[col].dropna().nunique()
        if nuniq == 2:
            bin_cols.append(col)

    num_cols = [c for c in feature_cols if c not in cat_present and c not in bin_cols]

    print(f"[preprocess] features: {len(num_cols)} numeric, {len(bin_cols)} binary, {len(cat_present)} categorical")

    # --- Encode categoricals ---
    enc = OrdinalEncoder(
        handle_unknown="use_encoded_value",
        unknown_value=-1,
        min_frequency=max(1, int(len(data) / 100)),
        encoded_missing_value=-1,
    )
    cat_data = data[cat_present].astype(str)
    cat_encoded = enc.fit_transform(cat_data)
    # Remap NaN-derived -1 to (max_category + 1) per column for missing indicator
    for j in range(cat_encoded.shape[1]):
        max_val = cat_encoded[:, j][cat_encoded[:, j] != -1].max() if (cat_encoded[:, j] != -1).any() else 0
        cat_encoded[cat_encoded[:, j] == -1, j] = max_val + 1

    X_cat = pd.DataFrame(cat_encoded.astype("int64"), columns=cat_present)

    # --- Binary features: dense rank (0/1 after fillna) ---
    X_bin = data[bin_cols].copy()
    for col in bin_cols:
        vals = X_bin[col].dropna().unique()
        if len(vals) == 2:
            mapping = {v: float(i) for i, v in enumerate(sorted(vals))}
            X_bin[col] = X_bin[col].map(mapping)
        X_bin[col] = X_bin[col].astype("float32")

    # --- Numeric features ---
    X_num = data[num_cols].astype("float32")

    # --- Meta (timestamp) ---
    X_meta = pd.DataFrame(
        {"timestamp": data["timestamp"].astype("int64") // 10**9},
        dtype="int64",
    )

    # --- Target ---
    Y = pd.DataFrame({"target": data["_target"]})

    # --- Default temporal split (TabRed convention) ---
    ts = data["timestamp"]
    train_mask = ts < pd.Timestamp("2014-06-30")
    val_mask = (ts >= pd.Timestamp("2014-06-30")) & (ts < pd.Timestamp("2014-12-01"))
    test_mask = ts >= pd.Timestamp("2014-12-01")

    # Reset index to get positional indices
    data = data.reset_index(drop=True)
    train_mask = train_mask.reset_index(drop=True)
    val_mask = val_mask.reset_index(drop=True)
    test_mask = test_mask.reset_index(drop=True)

    for df in (X_num, X_bin, X_cat, X_meta, Y):
        df.reset_index(drop=True, inplace=True)

    train_idx = train_mask[train_mask].index.tolist()
    val_idx = val_mask[val_mask].index.tolist()
    test_idx = test_mask[test_mask].index.tolist()

    print(
        f"[preprocess] split sizes — train: {len(train_idx)}, "
        f"val: {len(val_idx)}, test: {len(test_idx)}"
    )

    # --- Save ---
    sys.path.insert(0, str(_HERE))
    from _lib import save_dataset

    save_dataset(
        name="sberbank-housing",
        task_type="regression",
        data={
            "X_num": X_num,
            "X_bin": X_bin,
            "X_cat": X_cat,
            "X_meta": X_meta,
            "Y": Y,
        },
        splits={"default": {"train_idx": train_idx, "val_idx": val_idx, "test_idx": test_idx}},
        out_dir=OUT_DIR,
    )

    print(f"[preprocess] done — files written to {OUT_DIR}")


if __name__ == "__main__":
    preprocess()
