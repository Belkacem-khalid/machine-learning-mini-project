# Thyroid Disease Prediction — ML Mini-Project (ESI-SBA)

Predict **hypothyroid / not hypothyroid** from blood tests and clinical history with
**semi-supervised learning** (no classic supervised learning).

Data: `hypothyroid.csv` (Garvan Institute thyroid records, 3,772 patients, `binaryClass` N/P).
In this data **N = hypothyroid** (median TSH 12, TT4 76.5) and **P = not hypothyroid** (median TSH 1.2, TT4 105).

## Project structure

```
model/                    the team model: Untitled.ipynb + hypothyroid.csv (kept unchanged)
web/thyroid_model.py      rebuilds that notebook's best model for the app (no edits to the notebook)
web/server.py             FastAPI model server
web/static/               3D X-ray front end (Three.js, vendored, works offline)
web/static/models/neck.glb real head/neck anatomy (BodyParts3D, CC BY-SA 2.1 JP)
scripts/build_neck_glb.py  rebuilds neck.glb from BodyParts3D OBJ meshes
```

## The model (from `model/Untitled.ipynb`)

Label Propagation and Label Spreading with KNN and RBF kernels, compared at 10/20/30 % labeled
data over 5 seeds. Best: **Label Spreading, RBF kernel (gamma 0.712), 20 % of labels (seed 2024)**.

| Test set (742 patients) | Score |
|---|---|
| Macro-F1 | 0.953 |
| Balanced accuracy | 0.953 |
| Accuracy | 0.987 |

Label Spreading is transductive, so there is no saved model file: for each new patient the app
rebuilds the graph (2,967 training patients + the new one), exactly as cell 38 of the notebook does,
and shows the 10 nearest training patients (cell 40) as the explanation. `web/thyroid_model.py`
reproduces every number the notebook prints.

Note for the notebook: its printed results need one step that is not in the saved cells: missing
`sex` values filled with the most common value before the second `drop_duplicates()` (3,709 rows).
Run top to bottom as saved, it keeps 3,711 rows and gets macro-F1 0.945. The app includes that step.

## Run it

```powershell
pip install -r requirements.txt
python -m uvicorn web.server:app --port 8000
```

Open http://localhost:8000 (the model takes about 10 s to build at start-up). Pick a sample patient
or enter lab values, then press **Analyze**. Editing a lab value flies the camera to the organ that
makes it (pituitary for TSH, thyroid for T4/T3, blood vessels for T4U/FTI).

## Credits

3D anatomy: BodyParts3D / Anatomography 4.3, © The Database Center for Life Science (DBCLS),
[CC BY-SA 2.1 Japan](https://creativecommons.org/licenses/by-sa/2.1/jp/deed.en). See `web/static/models/ATTRIBUTION.md`.
Three.js © three.js authors, MIT.

*Educational project — not a medical device.*
