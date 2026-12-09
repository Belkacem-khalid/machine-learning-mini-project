"""Adapter for the team model in model/Untitled.ipynb (read-only, never edited).

The notebook does not save a fitted model: its best model, Label Spreading with an RBF kernel,
is transductive. To classify a new patient it rebuilds the graph from the training patients plus
the new one and reads that patient's label off the propagated distribution (notebook cell 38).
This module repeats the notebook's steps one for one, so the app gives the same answers:

  cells 0-16  load hypothyroid.csv, "?" -> NaN, drop TBG columns, drop duplicates,
              numeric columns to numbers, age > 100 -> NaN, fill numeric NaN with the median
  cell 17     drop duplicates again, X / y (N -> 0, P -> 1), RobustScaler + one-hot,
              80/20 stratified split (random_state=42), preprocessor fitted on the training part
  cell 30     base gamma = 1 / median squared distance of 500 sampled rows (rng 42)
  cells 34-36 best model: Label Spreading, RBF, gamma = 10 x base, alpha 0.2,
              20 % of training labels revealed with seed 2024
  cell 38     predict_new_patient()
  cell 40     nearest training patients, used here as the explanation

HIDDEN STEP: the notebook's printed outputs (3709 rows, gamma 0.0712..., macro-F1 0.9532) only come
out if missing `sex` values are filled with the most common value before the second drop_duplicates.
No saved cell does that, so it was run in the kernel and later deleted; run top to bottom, the notebook
keeps 3711 rows and scores 0.9448. We fill `sex` here so the app matches the reported results.

Class meaning, checked against the data: N patients have median TSH 12 and TT4 76.5 (hypothyroid),
P patients have median TSH 1.2 and TT4 105 (no hypothyroidism). So N = hypothyroid, P = negative.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import issparse, vstack
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import pairwise_distances
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from sklearn.semi_supervised import LabelSpreading

CSV = Path(__file__).resolve().parents[1] / "model" / "hypothyroid.csv"

NUMERIC = ["age", "TSH", "T3", "TT4", "T4U", "FTI"]
HORMONES = ["TSH", "T3", "TT4", "T4U", "FTI"]
FLAGS = ["on thyroxine", "query on thyroxine", "on antithyroid medication", "sick", "pregnant",
         "thyroid surgery", "I131 treatment", "query hypothyroid", "query hyperthyroid", "lithium",
         "goitre", "tumor", "hypopituitary", "psych"]
REFERRAL = ["other", "SVI", "SVHC", "STMW", "SVHD"]
LABEL_NAME = {0: "hypothyroid", 1: "negative"}  # 0 = N, 1 = P in the notebook

# Cell 35 lists the best settings; the notebook found them with the experiments in cells 22-34.
LABELED_PERCENTAGE = 20
RANDOM_SEED = 2024
GAMMA_FACTOR = 10  # the best run used base_gamma * 10 (0.712...)
ALPHA, MAX_ITER, TOL = 0.2, 1000, 1e-4


def _load() -> pd.DataFrame:
    df = pd.read_csv(CSV)                                    # cell 0
    df = df.replace("?", np.nan)                             # cell 1 / 12
    df = df.drop(columns=["TBG", "TBG measured"])            # cell 10
    df = df.drop_duplicates()                                # cell 11
    for c in NUMERIC:                                        # cell 13
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df.loc[df["age"] > 100, "age"] = np.nan                  # cell 15
    for c in NUMERIC:                                        # cell 16
        df[c] = df[c].fillna(df[c].median())
    df["sex"] = df["sex"].fillna(df["sex"].mode()[0])        # see HIDDEN STEP note above
    df = df.drop_duplicates()                                # cell 17
    df.loc[df["age"] > 120, "age"] = np.nan
    return df


class ThyroidModel:
    def __init__(self):
        df = _load()
        self.X = df.drop(columns=["binaryClass"])
        y = df["binaryClass"].map({"N": 0, "P": 1})
        self.columns = list(self.X.columns)
        cats = [c for c in self.columns if c not in NUMERIC]
        self.preprocessor = ColumnTransformer([
            ("numerical", Pipeline([("imputer", SimpleImputer(strategy="median")),
                                    ("scaler", RobustScaler())]), NUMERIC),
            ("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                      ("encoder", OneHotEncoder(handle_unknown="ignore"))]), cats),
        ])
        self.X_train, self.X_test, y_train, y_test = train_test_split(
            self.X, y, test_size=0.2, stratify=y, random_state=42)
        self.Xp_train = self.preprocessor.fit_transform(self.X_train)
        self.Xp_test = self.preprocessor.transform(self.X_test)
        self.y_train = np.asarray(y_train)
        self.y_test = np.asarray(y_test)
        self.gamma = self._base_gamma() * GAMMA_FACTOR
        self.y_semi = self._reveal_labels()

    # cell 30
    def _base_gamma(self) -> float:
        X_all = (vstack if issparse(self.Xp_train) else np.vstack)([self.Xp_train, self.Xp_test])
        rng = np.random.default_rng(42)
        idx = rng.choice(X_all.shape[0], size=min(500, X_all.shape[0]), replace=False)
        d = pairwise_distances(X_all[idx], metric="sqeuclidean")
        upper = d[np.triu_indices_from(d, k=1)]
        return float(1 / np.median(upper[upper > 0]))

    # cell 38, first half: which training labels the model is allowed to see
    def _reveal_labels(self) -> np.ndarray:
        rng = np.random.default_rng(RANDOM_SEED)
        y_semi = np.full(len(self.y_train), -1)
        for label in np.unique(self.y_train):
            idx = np.where(self.y_train == label)[0]
            n = max(1, int(round(LABELED_PERCENTAGE / 100 * len(idx))))
            y_semi[rng.choice(idx, size=n, replace=False)] = label
        return y_semi

    @property
    def n_labeled(self) -> int:
        return int((self.y_semi != -1).sum())

    def _spread(self, Xp_new):
        X_graph = (vstack if issparse(self.Xp_train) else np.vstack)([self.Xp_train, Xp_new])
        y_graph = np.concatenate([self.y_semi, np.full(Xp_new.shape[0], -1)])
        model = LabelSpreading(kernel="rbf", gamma=self.gamma, alpha=ALPHA, max_iter=MAX_ITER, tol=TOL)
        model.fit(X_graph, y_graph)
        return model

    # cell 38, second half
    def predict(self, patient: dict) -> dict:
        """patient: raw values keyed by the CSV column names ("t"/"f" flags, NaN when unknown)."""
        row = pd.DataFrame([patient], columns=self.columns)
        Xp = self.preprocessor.transform(row)
        model = self._spread(Xp)
        dist = model.label_distributions_[-1]
        probs = {LABEL_NAME[int(c)]: float(p) for c, p in zip(model.classes_, dist)}
        pred = LABEL_NAME[int(model.transduction_[-1])]
        return {"prediction": pred, "probabilities": probs, "neighbors": self.neighbors(Xp)}

    # cell 40
    def neighbors(self, Xp, k: int = 10) -> list[dict]:
        d = pairwise_distances(Xp, self.Xp_train, metric="euclidean").ravel()
        out = []
        for i in np.argsort(d)[:k]:
            r = self.X_train.iloc[i]
            out.append({"distance": float(d[i]), "label": LABEL_NAME[int(self.y_train[i])],
                        "age": None if pd.isna(r.age) else int(r.age), "sex": r.sex if isinstance(r.sex, str) else None,
                        **{h: float(r[h]) for h in HORMONES}})
        return out

    def test_scores(self) -> dict:
        """Transductive test score exactly as in cells 31-34 (test rows unlabeled in the graph)."""
        from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
        m = self._spread(self.Xp_test)
        pred = m.transduction_[-len(self.y_test):]
        return {"accuracy": accuracy_score(self.y_test, pred),
                "balanced_accuracy": balanced_accuracy_score(self.y_test, pred),
                "macro_f1": f1_score(self.y_test, pred, average="macro"),
                "pred": pred}
