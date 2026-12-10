# Thyroid Disease Prediction — ML Mini-Project (ESI-SBA)

Predict **hypothyroid / not hypothyroid** from blood tests and clinical history with
**semi-supervised learning** (no classic supervised learning).

Data: `hypothyroid.csv` (Garvan Institute thyroid records, 3,772 patients, `binaryClass` N/P).
In this data **N = hypothyroid** (median TSH 12, TT4 76.5) and **P = not hypothyroid** (median TSH 1.2, TT4 105).

## Project structure

```
model/hypothyroid_semi_supervised.ipynb   final team notebook: experiments, selection, test, export
model/best_semi_supervised_model.joblib   the selected model saved by that notebook (used by the app)
model/hypothyroid.csv                     the data
model/Untitled.ipynb                      earlier version of the notebook (Label Spreading), kept for reference
web/thyroid_model.py      loads the saved model and rebuilds the notebook's preprocessor (no edits to the notebook)
web/server.py             FastAPI model server
web/static/               3D X-ray front end (Three.js, vendored, works offline)
web/static/models/neck.glb real head/neck anatomy (BodyParts3D, CC BY-SA 2.1 JP)
scripts/build_neck_glb.py  rebuilds neck.glb from BodyParts3D OBJ meshes
```

## The model (from `model/hypothyroid_semi_supervised.ipynb`)

The notebook compares Label Propagation, Label Spreading (kNN and RBF kernels, with and without
class-mass normalisation) and self-training (logistic regression and random forest), at 10/20/30 %
labeled data, 5 label-draw seeds and 3 validation folds. A labeled-only random forest is kept as a
control but can never be selected. The winner on validation (F1 of the hypothyroid class):
**Self-Training Random Forest (threshold 0.9, min_samples_leaf 1), 30 % of training labels**.
It starts from 890 labeled training patients and labels 1,880 more itself.

| Test set (743 patients, 58 hypothyroid) | Score |
|---|---|
| F1, hypothyroid | 0.918 |
| Recall, hypothyroid | 0.966 (56 of 58 found) |
| Precision, hypothyroid | 0.875 |
| Balanced accuracy | 0.977 |
| Macro-F1 | 0.955 |

Over 5 other train/test splits the notebook reports hypothyroid F1 0.950 ± 0.018.

The saved `.joblib` holds the fitted model but not its preprocessor, so `web/thyroid_model.py`
rebuilds the preprocessor from the notebook's own steps (same cleaning, same 80/20 split with
`random_state=42`, TSH log-transformed). It reproduces the notebook's test report exactly, which
confirms the match. The file also contains `model_alias_m`, a model left over from the robustness
check (trained on another split); the app does not use it. For each patient the app also shows the
10 nearest training patients as the explanation, as in section 9 of the notebook.

## Run it

```powershell
pip install -r requirements.txt   # scikit-learn 1.9.1, the version the model was saved with
python -m uvicorn web.server:app --port 8000
```

Open http://localhost:8000 (start-up takes about 10 s). Pick a sample patient
or enter lab values, then press **Analyze**. Editing a lab value flies the camera to the organ that
makes it (pituitary for TSH, thyroid for T4/T3, blood vessels for T4U/FTI). Zoom in to see blood cells and
the hormones each gland releases, at rates that follow the patient's lab values.

## Credits

3D anatomy: BodyParts3D / Anatomography 4.3, © The Database Center for Life Science (DBCLS),
[CC BY-SA 2.1 Japan](https://creativecommons.org/licenses/by-sa/2.1/jp/deed.en). See `web/static/models/ATTRIBUTION.md`.
Three.js © three.js authors, MIT.

*Educational project — not a medical device.*
