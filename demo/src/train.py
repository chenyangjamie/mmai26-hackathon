"""Self-contained training pipeline.

Loads icu_patients.csv + notes.csv + vitals_series.csv directly from data/raw/,
performs a stratified 80/20 split, trains Model A (PyKale multimodal),
Model B (LightGBM tabular), and Model C (Logistic Regression), then saves
everything needed by the app.

Usage:
    python src/train.py                # train all three models
    python src/train.py --model b      # train Model B only (fast, ~5 s)
    python src/train.py --model c      # train Model C only (fast, ~2 s)
    python src/train.py --model bc     # train B and C (skip Model A)
    python src/train.py --epochs 30    # override Model A epoch count
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]   # demo/
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# data paths
RAW_DIR   = ROOT / "data" / "raw"
PROC_DIR  = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "saved_models"

PROJECT_ROOT = ROOT.parent                   # UKOMAIN26_Hackathon_Clinical/
ICU_CSV  = PROJECT_ROOT / "data" / "raw" / "icu_patients.csv"

TARGET = "deteriorated_24h"
SEED   = 42


# ── helpers ───────────────────────────────────────────────────────────────────

def _prepare_df(df: pd.DataFrame) -> pd.DataFrame:
    """Apply MNAR-safe imputation once, before splitting."""
    df = df.copy()
    # NLP risk score: fill NaN → 0 (has_notes=0 is the companion indicator)
    df["note_risk_score_filled"] = df["note_risk_score"].fillna(0.0)
    return df


def load_raw() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load all three raw files. Falls back gracefully if notes/vitals absent."""
    if not ICU_CSV.exists():
        raise FileNotFoundError(
            f"icu_patients.csv not found at {ICU_CSV}.\n"
            "Expected at: UKOMAIN26_Hackathon_Clinical/data/raw/icu_patients.csv"
        )
    df = pd.read_csv(ICU_CSV)
    df = _prepare_df(df)

    notes_path  = PROJECT_ROOT / "data" / "raw" / "notes.csv"
    vitals_path = PROJECT_ROOT / "data" / "raw" / "vitals_series.csv"

    # Also check demo/data/raw as fallback
    if not notes_path.exists():
        notes_path = RAW_DIR / "notes.csv"
    if not vitals_path.exists():
        vitals_path = RAW_DIR / "vitals_series.csv"

    notes  = pd.read_csv(notes_path)  if notes_path.exists()  else pd.DataFrame()
    vitals = pd.read_csv(vitals_path) if vitals_path.exists() else pd.DataFrame()

    print(f"Loaded icu_patients: {df.shape}")
    print(f"Loaded notes       : {notes.shape  if len(notes)  else 'not found (text branch will use zero vectors)'}")
    print(f"Loaded vitals      : {vitals.shape if len(vitals) else 'not found (TS branch will use zero vectors)'}")
    return df, notes, vitals


def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    train, test = train_test_split(
        df, test_size=0.20, stratify=df[TARGET], random_state=SEED
    )
    print(f"Train: {len(train)} rows  |  target rate: {train[TARGET].mean():.1%}")
    print(f"Test : {len(test)}  rows  |  target rate: {test[TARGET].mean():.1%}")
    return train.reset_index(drop=True), test.reset_index(drop=True)


def _filter_modality(df_split: pd.DataFrame, modal_df: pd.DataFrame, id_col: str = "patient_id") -> pd.DataFrame:
    if len(modal_df) == 0:
        return pd.DataFrame()
    pids = set(df_split[id_col])
    return modal_df[modal_df[id_col].isin(pids)].reset_index(drop=True)


# ── Model A training ──────────────────────────────────────────────────────────

def train_model_a(
    train_df: pd.DataFrame,
    notes: pd.DataFrame,
    vitals: pd.DataFrame,
    epochs: int = 60,
) -> object:
    from models.model_a import ModelA, TARGET as A_TARGET

    assert A_TARGET == TARGET, f"model_a TARGET mismatch: {A_TARGET} != {TARGET}"

    train_notes  = _filter_modality(train_df, notes)
    train_vitals = _filter_modality(train_df, vitals)

    model = ModelA(epochs=epochs)
    t0 = time.time()
    model.fit(train_df, train_df[TARGET].values,
              notes_df=train_notes, vitals_df=train_vitals)
    print(f"Model A trained in {time.time()-t0:.1f}s  (epochs={epochs})")
    return model


# ── Model B training ──────────────────────────────────────────────────────────

def train_model_b(train_df: pd.DataFrame) -> object:
    from models.model_b import ModelB

    model = ModelB()
    t0 = time.time()
    model.fit(train_df, train_df[TARGET].values)
    print(f"Model B trained in {time.time()-t0:.1f}s")
    return model


# ── Model C training ──────────────────────────────────────────────────────────

def train_model_c(train_df: pd.DataFrame) -> object:
    from models.model_c import ModelC

    model = ModelC()
    t0 = time.time()
    model.fit(train_df, train_df[TARGET].values)
    print(f"Model C trained in {time.time()-t0:.1f}s")
    return model


# ── Save / load ───────────────────────────────────────────────────────────────

def save_artifacts(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    models: dict,
) -> None:
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    train_df.to_csv(PROC_DIR / "train.csv", index=False)
    test_df.to_csv(PROC_DIR  / "test.csv",  index=False)
    print(f"Saved processed CSVs to {PROC_DIR}")

    for name, model in models.items():
        path = MODEL_DIR / f"{name}.joblib"
        joblib.dump(model, path)
        print(f"Saved {path}")


def models_exist(which: list[str]) -> bool:
    return all((MODEL_DIR / f"{n}.joblib").exists() for n in which)


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Train ICU deterioration models")
    parser.add_argument(
        "--model",
        choices=["a", "b", "c", "bc", "both", "all"],
        default="all",
        help="Which model(s) to train (default: all). 'both' = a+b, 'bc' = b+c, 'all' = a+b+c",
    )
    parser.add_argument("--epochs", type=int, default=60,
                        help="Training epochs for Model A (default: 60)")
    parser.add_argument("--force",  action="store_true",
                        help="Re-train even if saved models already exist")
    args = parser.parse_args()

    if args.model in ("both", "all"):
        train_models = ["model_a", "model_b", "model_c"]
    elif args.model == "bc":
        train_models = ["model_b", "model_c"]
    else:
        train_models = [f"model_{args.model}"]

    if not args.force and models_exist(train_models) and (PROC_DIR / "train.csv").exists():
        print("Saved models already exist. Use --force to re-train.")
        return

    print("=" * 50)
    print("ICU Deterioration Model Training")
    print(f"Target : {TARGET}")
    print(f"Models : {', '.join(train_models)}")
    print("=" * 50)

    df, notes, vitals = load_raw()
    train_df, test_df = split(df)

    trained: dict = {}

    if "model_a" in train_models:
        print(f"\n--- Training Model A (PyKale multimodal, epochs={args.epochs}) ---")
        trained["model_a"] = train_model_a(train_df, notes, vitals, epochs=args.epochs)

    if "model_b" in train_models:
        print("\n--- Training Model B (LightGBM tabular) ---")
        trained["model_b"] = train_model_b(train_df)

    if "model_c" in train_models:
        print("\n--- Training Model C (Logistic Regression) ---")
        trained["model_c"] = train_model_c(train_df)

    save_artifacts(train_df, test_df, trained)
    print("\nDone. Run the app: streamlit run app.py")


if __name__ == "__main__":
    main()
