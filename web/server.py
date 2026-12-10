"""ThyroScan web API: serves the team's final model to the Three.js front end.

Model: Self-Training Random Forest (semi-supervised, 30 % of training labels), selected and saved by
model/hypothyroid_semi_supervised.ipynb into model/best_semi_supervised_model.joblib.
web/thyroid_model.py loads it and rebuilds the notebook's preprocessor. The notebook is not modified.

Run from the project root:
    python -m uvicorn web.server:app --port 8000
then open http://localhost:8000
"""
import math
from typing import Literal, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from pathlib import Path

from web.thyroid_model import FLAGS, HORMONES, HYPO, LABELED_PERCENTAGE, REFERRAL, ThyroidModel

STATIC = Path(__file__).resolve().parent / "static"
CLASSES = ["negative", "hypothyroid"]

MODEL = ThyroidModel()
SCORES = MODEL.test_scores()
MODEL_INFO = {
    "id": "self_training_rf", "name": "Self-Training RF",
    "detail": f"Self-training random forest (200 trees, confidence threshold 0.9): started from "
              f"{MODEL.n_labeled} of {len(MODEL.y_train):,} labeled training patients ({LABELED_PERCENTAGE}%), "
              f"then labeled {MODEL.n_pseudo:,} more itself",
    "macro_f1": float(SCORES["macro_f1"]), "balanced_accuracy": float(SCORES["balanced_accuracy"]),
    "accuracy": float(SCORES["accuracy"]), "gold_labels": MODEL.n_labeled,
    "f1_hypo": float(SCORES["f1_hypo"]), "recall_hypo": float(SCORES["recall_hypo"]),
    "precision_hypo": float(SCORES["precision_hypo"]),
}

# clinical reference ranges in the dataset's units
REF_RANGES = {"TSH": (0.4, 4.5), "T3": (1.0, 3.0), "TT4": (60, 150), "T4U": (0.7, 1.2), "FTI": (64, 155)}
HORMONE_UI = {
    "TSH": {"label": "TSH", "full": "Thyroid-stimulating hormone", "unit": "mIU/L", "min": 0.005, "max": 530, "default": 1.4},
    "T3": {"label": "T3", "full": "Triiodothyronine", "unit": "nmol/L", "min": 0.05, "max": 11, "default": 1.9},
    "TT4": {"label": "TT4", "full": "Total thyroxine", "unit": "nmol/L", "min": 2, "max": 430, "default": 104},
    "T4U": {"label": "T4U", "full": "Thyroxine uptake", "unit": "ratio", "min": 0.25, "max": 2.32, "default": 0.96},
    "FTI": {"label": "FTI", "full": "Free thyroxine index", "unit": "index", "min": 2, "max": 395, "default": 109},
}
FLAG_LABELS = {
    "on thyroxine": "On thyroxine", "query on thyroxine": "Query on thyroxine",
    "on antithyroid medication": "Antithyroid medication", "sick": "Sick", "pregnant": "Pregnant",
    "thyroid surgery": "Thyroid surgery", "I131 treatment": "I-131 treatment",
    "query hypothyroid": "Suspected hypo", "query hyperthyroid": "Suspected hyper",
    "lithium": "Lithium", "goitre": "Goitre", "tumor": "Tumor", "hypopituitary": "Hypopituitary", "psych": "Psych",
}
FLAG_KEY = {f: f.replace(" ", "_") for f in FLAGS}  # JSON-friendly keys


def _to_api(r: pd.Series) -> dict:
    return {
        "age": int(r.age) if not pd.isna(r.age) else 45,
        "sex": r.sex if r.sex in ("F", "M") else None,
        "referral_source": r["referral source"],
        **{h: (float(r[h]) if r[f"{h} measured"] == "t" else None) for h in HORMONES},
        "flags": {FLAG_KEY[f]: r[f] == "t" for f in FLAGS},
    }


def _examples() -> list[dict]:
    """Real test-set patients, fully measured, that the model classifies correctly."""
    X, y, pred = MODEL.X_test.reset_index(drop=True), MODEL.y_test, SCORES["pred"]
    measured = np.all([X[f"{h} measured"] == "t" for h in HORMONES], axis=0)
    ok = measured & (pred == y)
    normal = X.TSH.between(*REF_RANGES["TSH"]) & X.FTI.between(*REF_RANGES["FTI"])
    picks = [
        ("Routine check", ok & (y != HYPO) & normal & (X["on thyroxine"] == "f"), "first"),
        ("Severe hypothyroid", ok & (y == HYPO), "max_tsh"),
        ("Mild hypothyroid", ok & (y == HYPO) & X.TSH.between(8, 20), "first"),
        ("On thyroxine, controlled", ok & (y != HYPO) & (X["on thyroxine"] == "t") & normal, "first"),
        ("Raised TSH, still negative", ok & (y != HYPO) & X.TSH.between(5, 12), "first"),
    ]
    out = []
    for story, mask, how in picks:
        rows = X[mask]
        if rows.empty:
            continue
        r = rows.loc[rows.TSH.idxmax()] if how == "max_tsh" else rows.iloc[0]
        truth = "hypothyroid" if y[r.name] == HYPO else "negative"
        out.append({"id": f"case-{len(out) + 1}", "label": f"Case {len(out) + 1:02d}", "story": story,
                    "truth": truth, "patient": _to_api(r)})
    return out


EXAMPLES = _examples()


class Patient(BaseModel):
    age: int = Field(45, ge=1, le=100)
    sex: Optional[Literal["F", "M"]] = None
    referral_source: str = "other"
    TSH: Optional[float] = Field(None, ge=0)
    T3: Optional[float] = Field(None, ge=0)
    TT4: Optional[float] = Field(None, ge=0)
    T4U: Optional[float] = Field(None, ge=0)
    FTI: Optional[float] = Field(None, ge=0)
    flags: dict[str, bool] = {}


class PredictRequest(BaseModel):
    model: Optional[str] = None  # one model now; kept so older clients still work
    patient: Patient


def _row(p: Patient) -> dict:
    """API patient -> one row in the notebook's raw CSV format."""
    d = {"age": float(p.age), "sex": p.sex if p.sex else np.nan,
         "referral source": p.referral_source if p.referral_source in REFERRAL else "other"}
    for f in FLAGS:
        d[f] = "t" if p.flags.get(FLAG_KEY[f], False) else "f"
    for h in HORMONES:
        v = getattr(p, h)
        d[h] = np.nan if v is None else float(v)
        d[f"{h} measured"] = "f" if v is None else "t"
    return d


def _level(h: str, v) -> dict:
    if v is None:
        return {"value": None, "status": "missing", "deviation": 0.0}
    lo, hi = REF_RANGES[h]
    v = max(float(v), 1e-6)
    if v < lo:
        return {"value": v, "status": "low", "deviation": -min(1.5, math.log10(lo / v))}
    if v > hi:
        return {"value": v, "status": "high", "deviation": min(1.5, math.log10(v / hi))}
    return {"value": v, "status": "normal", "deviation": 0.0}


app = FastAPI(title="ThyroScan API", version="2.0")


@app.middleware("http")
async def no_stale_assets(request, call_next):
    """Make browsers revalidate the front-end files, so edits show up on a normal reload."""
    response = await call_next(request)
    if not request.url.path.startswith("/api"):
        response.headers["Cache-Control"] = "no-cache"
    return response


@app.get("/api/meta")
def meta():
    return {
        "classes": CLASSES,
        "models": [MODEL_INFO],
        "hormones": [{"key": h, **HORMONE_UI[h], "low": REF_RANGES[h][0], "high": REF_RANGES[h][1]} for h in HORMONES],
        "flags": [{"key": FLAG_KEY[f], "label": FLAG_LABELS[f]} for f in FLAGS],
        "referral_sources": REFERRAL,
        "examples": EXAMPLES,
    }


@app.post("/api/predict")
def predict(req: PredictRequest):
    try:
        out = MODEL.predict(_row(req.patient))
    except Exception as e:  # pragma: no cover - surfaced to the UI
        raise HTTPException(400, f"Prediction failed: {e}") from e
    pred = out["prediction"]
    return {
        "model": MODEL_INFO["id"],
        "prediction": pred,
        "confidence": out["probabilities"][pred],
        "probabilities": {c: out["probabilities"].get(c, 0.0) for c in CLASSES},
        "levels": {h: _level(h, getattr(req.patient, h)) for h in HORMONES},
        "neighbors": out["neighbors"],
        "neighbors_agree": sum(n["label"] == pred for n in out["neighbors"]),
    }


@app.get("/api/health")
def health():
    return {"status": "ok", "model": MODEL_INFO["name"]}


app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")
