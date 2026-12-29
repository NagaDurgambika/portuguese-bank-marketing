"""Shared data loading and preprocessing (used by the notebook and the scripts)."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "bank-additional-full.csv"
MODEL_PATH = ROOT / "models" / "best_model.joblib"
RANDOM_STATE = 42

CATEGORICAL = ["job", "marital", "education", "default", "housing", "loan",
               "contact", "month", "day_of_week", "poutcome"]
NUMERIC = ["age", "campaign", "pdays_clean", "previous", "previously_contacted",
           "emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]


def load_data(path=DATA_PATH):
    return pd.read_csv(path, sep=";")


def add_features(df):
    """pdays == 999 means 'never contacted', so split it into a flag and a day count."""
    out = df.copy()
    out["previously_contacted"] = (out["pdays"] != 999).astype(int)
    out["pdays_clean"] = np.where(out["pdays"] == 999, -1, out["pdays"])
    return out


def build_pipeline(model, include_duration=False):
    """Feature engineering + encoding + model. 'duration' is excluded unless benchmarking."""
    numeric = NUMERIC + (["duration"] if include_duration else [])
    encode = ColumnTransformer([
        ("num", StandardScaler(), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ])
    return Pipeline([
        ("features", FunctionTransformer(add_features)),
        ("encode", encode),
        ("model", model),
    ])
