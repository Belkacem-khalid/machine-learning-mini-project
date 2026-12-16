# ThyroScan — Thyroid Disease Prediction (ML Mini-Project)

Predict **hypothyroid vs. not hypothyroid** from blood tests and clinical history using **semi-supervised learning** — no classic supervised learning on the labels.

Data: `hypothyroid.csv` (Garvan Institute thyroid records, 3,772 patients, `binaryClass` N/P).
In this data **N = hypothyroid** (median TSH 12, TT4 76.5) and **P = not hypothyroid** (median TSH 1.2, TT4 105).

---

## 🩺 What the app does

Open http://localhost:8000 and you get a small clinical dashboard:

1. **Pick a sample patient** — real test-set records the model classifies correctly (routine check, severe/mild hypothyroid, controlled on thyroxine, raised-TSH-but-negative, etc.).
2. **Or enter your own values** — age, sex, referral source, the five thyroid labs (TSH, T3, TT4, T4U, FTI) and history flags (on thyroxine, pregnant, goitre, etc.). Leave a lab blank if it wasn't measured.
3. **Press Analyze** — the model returns a prediction, confidence, per-hormone status (low / normal / high vs. clinical reference range), and the 10 nearest training patients as an explanation.
4. **3D anatomy view** — editing a lab value flies the camera to the organ that makes it (pituitary for TSH, thyroid for T4/T3, blood vessels for T4U/FTI). Zoom in to see blood cells and the hormones each gland releases, at rates that follow the patient's lab values.

> Educational project — **not a medical device**.

---

## 📸 Screenshots

| Landing page | Sample-patient result |
|--------------|-----------------------|
| ![landing](docs/screenshots/landing.png) | ![result](docs/screenshots/result.png) |

| 3D anatomy view |
|-----------------|
| ![anatomy](docs/screenshots/anatomy.png) |

---

## 🗂 Project structure

```
machine-learning-mini-project/
├── README.md
├── requirements.txt            # full dev + serving stack
├── requirements-web.txt        # serving-only stack
├── .gitignore
│
├── model/                      # modeling (notebook + exported bundle)
│   ├── hypothyroid_semi_supervised.ipynb   # final team notebook: experiments, selection, test, export
│   ├── best_semi_supervised_model.joblib   # the selected model bundle (used by the app)
│   ├── hypothyroid.csv                     # the data
│   └── Untitled.ipynb                      # earlier version (Label Spreading), kept for reference
│
├── web/                        # serving + front end
│   ├── server.py               # FastAPI model server (+ static file serving)
│   ├── thyroid_model.py        # loads the saved model + preprocessor bundle (read-only vs. notebook)
│   └── static/
│       ├── index.html          # ThyroScan front end
│       ├── css/style.css
│       ├── js/app.js           # UI glue: samples, labs, flags, Analyze, result
│       ├── js/scene.js         # Three.js 3D neck scene
│       ├── js/blood.js         # blood-cell / hormone flow animation
│       ├── vendor/three/       # Three.js (vendored, works offline)
│       └── models/
│           ├── neck.glb        # real head/neck anatomy (BodyParts3D)
│           └── ATTRIBUTION.md  # DBCLS CC BY-SA 2.1 JP license text
│
├── scripts/
│   └── build_neck_glb.py       # rebuilds neck.glb from BodyParts3D OBJ meshes
│       bp3d_ids.txt            # BodyParts3D mesh IDs used in the build
│
├── data/                       # data layout (contents gitignored / to be filled)
│   ├── raw/
│   ├── processed/
│   └── splits/
│
├── notebooks/                  # reserved for additional notebooks
├── app/                        # reserved
├── src/                        # reserved
├── experiments/                # reserved
├── artifacts/                  # reserved
└── models/                     # reserved
```

---

## 🤖 The model (from `model/hypothyroid_semi_supervised.ipynb`)

The notebook compares **Label Propagation**, **Label Spreading** (kNN and RBF kernels, with and without class-mass normalisation) and **self-training** (logistic regression and random forest), at 10/20/30 % labeled data, 5 label-draw seeds and 3 validation folds. A labeled-only random forest is kept as a control but can never be selected.

**Winner on validation (F1 of the hypothyroid class):**

> **Self-Training Random Forest** (confidence threshold 0.9, `min_samples_leaf` 1), **30 % of training labels**

It starts from **890 labeled training patients** and labels **1,875 more itself**.

| Test set (743 patients, 58 hypothyroid) | Score |
|---|---:|
| F1, hypothyroid | 0.966 |
| Recall, hypothyroid | 0.983 (57 of 58 found) |
| Precision, hypothyroid | 0.950 |
| Balanced accuracy | 0.989 |
| Macro-F1 | 0.982 |

Over 5 other train/test splits the notebook reports hypothyroid F1 **0.950 ± 0.018**.

The saved `.joblib` is the bundle written by the notebook's export cell: the fitted preprocessor (median imputation, `log1p` on TSH, `RobustScaler`, one-hot encoding), the model and the column list. For each patient the app also shows the **10 nearest training patients** as the explanation (notebook section 9).

**Class meaning:** `N = hypothyroid`, `P = not hypothyroid`. Requires **scikit-learn 1.9.1**, the version the model was saved with.

---

## ▶️ Run it

From the project root:

```powershell
# install (use requirements-web.txt if you only need to serve)
pip install -r requirements.txt

# start the FastAPI server
python -m uvicorn web.server:app --port 8000
```

Then open **http://localhost:8000** (start-up takes about 10 s).

Alternative, minimal serving install:

```powershell
pip install -r requirements-web.txt
python -m uvicorn web.server:app --port 8000
```

---

## 🔌 API

The server exposes a small JSON API alongside the web UI.

| Endpoint | Method | Description |
|---|---|---|
| `GET /` | — | Serves the front end (`index.html`) |
| `GET /api/health` | — | `{"status": "ok", "model": "..."}` |
| `GET /api/meta` | — | Classes, model info, hormone UI config, reference ranges, flags, referral sources, example patients |
| `POST /api/predict` | — | Submit a patient; returns prediction, confidence, probabilities, hormone levels, nearest neighbors |

Example request body:

```json
{
  "patient": {
    "age": 45,
    "sex": "F",
    "referral_source": "other",
    "TSH": 12.4,
    "T3": null,
    "TT4": 70,
    "T4U": null,
    "FTI": null,
    "flags": {
      "on_thyroxine": false,
      "pregnant": false,
      "goitre": false
    }
  }
}
```

Example response:

```json
{
  "model": "self_training_rf",
  "prediction": "hypothyroid",
  "confidence": 0.94,
  "probabilities": { "negative": 0.06, "hypothyroid": 0.94 },
  "levels": {
    "TSH":   { "value": 12.4, "status": "high",   "deviation": -1.44 },
    "TT4":   { "value": 70.0, "status": "normal", "deviation": 0.0  }
  },
  "neighbors": [ { "distance": 0.12, "label": "hypothyroid", "age": 52, ... }, ... ],
  "neighbors_agree": 9
}
```

Hormones accepted: `TSH`, `T3`, `TT4`, `T4U`, `FTI` (omit or set `null` when not measured).

Clinical reference ranges used by the app:

| Hormone | Unit | Normal range |
|---|---|---|
| TSH | mIU/L | 0.4 – 4.5 |
| T3 | nmol/L | 1.0 – 3.0 |
| TT4 | nmol/L | 60 – 150 |
| T4U | ratio | 0.7 – 1.2 |
| FTI | index | 64 – 155 |

History flags: on thyroxine, query on thyroxine, on antithyroid medication, sick, pregnant, thyroid surgery, I-131 treatment, suspected hypo, suspected hyper, lithium, goitre, tumor, hypopituitary, psych.

Referral sources: other, SVI, SVHC, STMW, SVHD.

---

## 🧪 Rebuilding the 3D neck model

`web/static/models/neck.glb` is built from BodyParts3D OBJ meshes:

```powershell
python scripts/build_neck_glb.py
```

Mesh IDs are listed in `scripts/bp3d_ids.txt`. The model is credited to BodyParts3D / Anatomography 4.3, © DBCLS, [CC BY-SA 2.1 Japan](https://creativecommons.org/licenses/by-sa/2.1/jp/deed.en).

---

## 🛠 Tech stack

- **Model / training:** scikit-learn 1.9.1, pandas, numpy, joblib, matplotlib, seaborn
- **Serving:** FastAPI, uvicorn
- **Front end:** vanilla JS, Three.js (vendored, offline), HTML/CSS

---

## 📄 Credits & license

- 3D anatomy: BodyParts3D / Anatomography 4.3, © The Database Center for Life Science (DBCLS), [CC BY-SA 2.1 Japan](https://creativecommons.org/licenses/by-sa/2.1/jp/deed.en). See `web/static/models/ATTRIBUTION.md`.
- Three.js © three.js authors, MIT.
- Thyroid data: Garvan Institute thyroid records (`hypothyroid.csv`).

---

*Educational project — not a medical device. Predictions are not a substitute for professional medical advice, diagnosis, or treatment.*
