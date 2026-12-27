"""Data loading, cleaning and feature engineering for the UCI credit default dataset."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "credit_default.xls"
DATA_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00350/"
    "default%20of%20credit%20card%20clients.xls"
)

TARGET = "DEFAULT"
PAY_COLS = [f"PAY_{i}" for i in range(1, 7)]
BILL_COLS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAY_AMT_COLS = [f"PAY_AMT{i}" for i in range(1, 7)]


def download_data(path: Path = RAW_DATA_PATH) -> Path:
    """Download the raw dataset if it is not present locally.

    Falls back to the ``ucimlrepo`` package (dataset id=350) when the direct
    UCI link is unavailable, saving the result as CSV next to the XLS path.
    """
    path = Path(path)
    if path.exists() or path.with_suffix(".csv").exists():
        return path if path.exists() else path.with_suffix(".csv")

    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import urllib.request

        urllib.request.urlretrieve(DATA_URL, path)
        return path
    except Exception as exc:  # network / URL failure -> fallback
        print(f"Direct download failed ({exc}); falling back to ucimlrepo.")
        from ucimlrepo import fetch_ucirepo

        ds = fetch_ucirepo(id=350)
        df = pd.concat([ds.data.features, ds.data.targets], axis=1)
        csv_path = path.with_suffix(".csv")
        df.to_csv(csv_path, index=False)
        return csv_path


def load_data(path: Path | str = RAW_DATA_PATH) -> pd.DataFrame:
    """Load and clean the raw dataset.

    - The UCI XLS has a spurious first row (X1..X23); the real header is row 1.
    - ``PAY_0`` is renamed to ``PAY_1`` so the repayment columns are consistent.
    - The long target name is renamed to ``DEFAULT``.
    - Undocumented category codes are merged into "other" buckets.
    """
    path = download_data(Path(path))
    if path.suffix == ".xls":
        df = pd.read_excel(path, header=1)
    else:
        df = pd.read_csv(path)

    df = df.rename(
        columns={
            "PAY_0": "PAY_1",
            "default payment next month": TARGET,
            "Y": TARGET,
        }
    )
    df = df.drop(columns=[c for c in ["ID"] if c in df.columns])

    # EDUCATION: 1=graduate school, 2=university, 3=high school, 4=others.
    # Codes 0, 5, 6 are undocumented -> grouped into "others".
    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    # MARRIAGE: 1=married, 2=single, 3=others. Code 0 is undocumented.
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})

    df = df.drop_duplicates().reset_index(drop=True)
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create row-level engineered features.

    Every feature is computed from a single client's own history, so no
    statistic is learned from the dataset and no train/test leakage occurs.
    """
    out = df.copy()
    limit = out["LIMIT_BAL"].replace(0, np.nan)

    out["UTIL_RATE"] = (out[BILL_COLS].mean(axis=1) / limit).clip(lower=0, upper=1).fillna(0)
    out["PAY_TREND"] = out[PAY_COLS].sum(axis=1)
    out["AVG_BILL_AMT"] = out[BILL_COLS].mean(axis=1)
    out["AVG_PAY_AMT"] = out[PAY_AMT_COLS].mean(axis=1)
    out["HIGH_EDUCATION"] = out["EDUCATION"].isin([1, 2]).astype(int)
    return out


def split_data(
    df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified train/test split. Returns X_train, X_test, y_train, y_test."""
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )


def get_processed_splits():
    """Convenience wrapper: load -> engineer -> split."""
    return split_data(engineer_features(load_data()))


if __name__ == "__main__":
    data = engineer_features(load_data())
    print(data.shape)
    print(data[TARGET].value_counts(normalize=True).round(4))
