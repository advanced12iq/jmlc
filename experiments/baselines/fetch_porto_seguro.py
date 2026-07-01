"""Download Porto Seguro Safe Driver Prediction dataset from Kaggle.

Requirements:
  pip install kaggle
  Set KAGGLE_USERNAME and KAGGLE_KEY env vars (or configure ~/.kaggle/kaggle.json).
  Accept competition rules at:
    https://www.kaggle.com/competitions/porto-seguro-safe-driver-prediction/rules

Run once:
  python experiments/baselines/fetch_porto_seguro.py
"""

from __future__ import annotations

import subprocess
import sys
import zipfile
from pathlib import Path

COMPETITION = "porto-seguro-safe-driver-prediction"
OUT_DIR = Path(__file__).resolve().parents[2] / "datasets" / "porto_seguro"
EXPECTED = OUT_DIR / "train.csv"
SAMPLE_PATH = OUT_DIR / "train_sample.parquet"
SAMPLE_FRAC = 0.10  # ~60k rows; parquet ≈ 3 MB, reads in < 0.5s


def _build_sample() -> None:
    """Stratified 10% subsample → parquet for fast repeated reads."""
    import pandas as pd
    from sklearn.model_selection import train_test_split

    print(f"[sample] reading {EXPECTED} …")
    df = pd.read_csv(EXPECTED)
    sample, _ = train_test_split(
        df, train_size=SAMPLE_FRAC, stratify=df["target"], random_state=0
    )
    sample.reset_index(drop=True).to_parquet(SAMPLE_PATH, index=False)
    mb = SAMPLE_PATH.stat().st_size // 1_000_000
    print(f"[ok] {SAMPLE_PATH} ({len(sample):,} rows, {mb} MB)")


def main() -> None:
    if SAMPLE_PATH.exists():
        mb = SAMPLE_PATH.stat().st_size // 1_000_000
        print(f"[skip] {SAMPLE_PATH} already exists ({mb} MB)")
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[download] {COMPETITION} → {OUT_DIR}")

    try:
        subprocess.run(
            ["kaggle", "competitions", "download", "-c", COMPETITION, "-p", str(OUT_DIR)],
            check=True,
        )
    except FileNotFoundError:
        print("ERROR: 'kaggle' CLI not found.", file=sys.stderr)
        print("  pip install kaggle", file=sys.stderr)
        sys.exit(1)
    except subprocess.CalledProcessError as e:
        print(f"ERROR: kaggle download failed (exit {e.returncode}).", file=sys.stderr)
        print("  1. Accept rules at:", file=sys.stderr)
        print(f"     https://www.kaggle.com/competitions/{COMPETITION}/rules", file=sys.stderr)
        print("  2. Check credentials: KAGGLE_USERNAME + KAGGLE_KEY env vars", file=sys.stderr)
        print("     or ~/.kaggle/kaggle.json", file=sys.stderr)
        sys.exit(1)

    zip_path = OUT_DIR / f"{COMPETITION}.zip"
    if zip_path.exists():
        print(f"[unzip] {zip_path}")
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(OUT_DIR)
        zip_path.unlink()

    if not EXPECTED.exists():
        print(f"ERROR: expected {EXPECTED} not found after extraction.", file=sys.stderr)
        print(f"  Contents of {OUT_DIR}: {list(OUT_DIR.iterdir())}", file=sys.stderr)
        sys.exit(1)

    mb = EXPECTED.stat().st_size // 1_000_000
    print(f"[ok] {EXPECTED} ({mb} MB)")

    _build_sample()


if __name__ == "__main__":
    main()
