"""Adapter for the team's final model: model/hypothyroid_semi_supervised.ipynb (read-only, never edited).

The notebook compares graph methods (Label Propagation / Label Spreading) and self-training, and
picks on validation folds: **Self-Training Random Forest (threshold 0.9, min_samples_leaf 1), 30 % of
the training labels**. That fitted model is saved in model/best_semi_supervised_model.joblib under
the key "model". (The file also holds "model_alias_m", a leftover from the notebook's robustness
check that was trained on a different split; it is not used.)

The joblib does not contain the preprocessor, so this module rebuilds it exactly as the notebook does:

  section 1  load hypothyroid.csv, "?" -> NaN, numeric columns to numbers, drop duplicates,
             drop TBG columns, age > 100 -> NaN  (3711 rows, missing values left for the imputers)
  section 3  X / y (P -> 0, N -> 1), 80/20 stratified split (random_state=42);
             numeric: median impute + RobustScaler; TSH: median impute + log1p + RobustScaler;
             categorical: most-frequent impute + OneHotEncoder(drop="if_binary"); fitted on X_train
  section 8  the test-set report of the saved model is reproduced exactly (N: precision 0.88,
             recall 0.97, F1 0.92), which confirms the rebuilt preprocessor matches.
  section 9  nearest training patients, used here as the explanation

Class meaning: N = hypothyroid (median TSH 12), P = not hypothyroid. Requires scikit-learn 1.9.1,
the version the model was saved with.
"""
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, pairwise_distances,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, RobustScaler

MODEL_DIR = Path(__file__).resolve().parents[1] / "model"
CSV = MODEL_DIR / "hypothyroid.csv"
MODEL_FILE = MODEL_DIR / "best_semi_supervised_model.joblib"

NUMERIC = ["age", "TSH", "T3", "TT4", "T4U", "FTI"]
HORMONES = ["TSH", "T3", "TT4", "T4U", "FTI"]
FLAGS = ["on thyroxine", "query on thyroxine", "on antithyroid medication", "sick", "pregnant",
         "thyroid surgery", "I131 treatment", "query hypothyroid", "query hyperthyroid", "lithium",
         "goitre", "tumor", "hypopituitary", "psych"]
REFERRAL = ["other", "SVI", "SVHC", "STMW", "SVHD"]
HYPO = 1                                          # notebook: y = binaryClass.map({"P": 0, "N": 1})
LABEL_NAME = {0: "negative", 1: "hypothyroid"}
LABELED_PERCENTAGE = 30

# a rare category seen only at prediction time is encoded as zeros, as in the notebook
warnings.filterwarnings("ignore", message="Found unknown categories")


def _load() -> pd.DataFrame:
    df = pd.read_csv(CSV)
    with warnings.catch_warnings():                  # pandas downcasting notice, harmless here
        warnings.simplefilter("ignore", FutureWarning)
        df = df.replace("?", np.nan)
    for c in NUMERIC:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.drop_duplicates()
    df = df.drop(columns=["TBG", "TBG measured"])
    df.loc[df["age"] > 100, "age"] = np.nan
    return df.reset_index(drop=True)


def _preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    all_num = X.select_dtypes(include="number").columns.tolist()
    cat_cols = X.select_dtypes(exclude="number").columns.tolist()
    num_cols = [c for c in all_num if c != "TSH"]
    log_tf = FunctionTransformer(np.log1p, feature_names_out="one-to-one")
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", RobustScaler())]), num_cols),
        ("tsh", Pipeline([("imp", SimpleImputer(strategy="median")), ("log", log_tf), ("sc", RobustScaler())]), ["TSH"]),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("enc", OneHotEncoder(drop="if_binary", handle_unknown="ignore"))]), cat_cols),
    ], sparse_threshold=0)


class ThyroidModel:
    def __init__(self):
        df = _load()
        self.X = df.drop(columns=["binaryClass"])
        y = df["binaryClass"].map({"P": 0, "N": 1})
        self.columns = list(self.X.columns)
        self.X_train, self.X_test, y_train, y_test = train_test_split(
            self.X, y, test_size=0.20, stratify=y, random_state=42)
        self.y_train, self.y_test = y_train.to_numpy(), y_test.to_numpy()
        self.preprocessor = _preprocessor(self.X)
        self.Xp_train = self.preprocessor.fit_transform(self.X_train)
        self.Xp_test = self.preprocessor.transform(self.X_test)

        self.model = joblib.load(MODEL_FILE)["model"]
        if self.model.n_features_in_ != self.Xp_train.shape[1]:
            raise RuntimeError(f"model expects {self.model.n_features_in_} features, "
                               f"preprocessor gives {self.Xp_train.shape[1]}")
        # how many training labels the self-training loop started from (labeled_iter_ == 0)
        self.n_labeled = int((self.model.labeled_iter_ == 0).sum())
        self.n_pseudo = int((self.model.labeled_iter_ > 0).sum())

    def predict(self, patient: dict) -> dict:
        """patient: raw values keyed by the CSV column names ("t"/"f" flags, NaN when unknown)."""
        row = pd.DataFrame([patient], columns=self.columns)
        Xp = self.preprocessor.transform(row)
        proba = self.model.predict_proba(Xp)[0]
        probs = {LABEL_NAME[int(c)]: float(p) for c, p in zip(self.model.classes_, proba)}
        pred = LABEL_NAME[int(self.model.classes_[proba.argmax()])]
        return {"prediction": pred, "probabilities": probs, "neighbors": self.neighbors(Xp)}

    def neighbors(self, Xp, k: int = 10) -> list[dict]:
        """The k nearest training patients in the preprocessed space (notebook section 9)."""
        d = pairwise_distances(Xp, self.Xp_train).ravel()
        out = []
        for i in np.argsort(d)[:k]:
            r = self.X_train.iloc[i]
            out.append({"distance": float(d[i]), "label": LABEL_NAME[int(self.y_train[i])],
                        "age": None if pd.isna(r.age) else int(r.age),
                        "sex": r.sex if isinstance(r.sex, str) else None,
                        **{h: None if pd.isna(r[h]) else float(r[h]) for h in HORMONES}})
        return out

    def test_scores(self) -> dict:
        pred = self.model.predict(self.Xp_test)
        y = self.y_test
        return {"accuracy": accuracy_score(y, pred),
                "balanced_accuracy": balanced_accuracy_score(y, pred),
                "macro_f1": f1_score(y, pred, average="macro"),
                "f1_hypo": f1_score(y, pred, pos_label=HYPO),
                "recall_hypo": recall_score(y, pred, pos_label=HYPO),
                "precision_hypo": precision_score(y, pred, pos_label=HYPO),
                "pred": pred}
