# EduPro Instructor Performance — ML Model + Streamlit App

This package extends the original *Instructor Performance and Course Quality
Evaluation on EduPro* notebook with:

- **Section 12 (in the notebook):** a predictive model that estimates an
  instructor's expected `TeacherRating` from `Age`, `Gender`,
  `YearsOfExperience`, and `Expertise` — compares Linear Regression, Ridge,
  Random Forest, and Gradient Boosting, and saves the best pipeline.
- **Section 13 (in the notebook):** deployment notes for the Streamlit app
  below.
- **`app.py`** — a Streamlit app that loads the saved model and lets anyone
  enter an instructor's attributes to get a predicted rating and a
  performance tier (Needs Support / Developing / High Performer) with a
  short recommendation.

## ⚠️ About the data

The original `Teachers.csv` / `Courses.csv` / `Transactions.csv` files were
not included with the uploaded notebook, so `data/` here contains **synthetic
data generated to match the schema and statistical patterns described in the
notebook** (60 teachers, 60 courses, 10,000 transactions; experience
positively correlated with rating; gender and course level showing no
significant effect — the same null/positive results the original analysis
reports). `data_gen.py` is the generator, included for transparency.

**To use this with your real EduPro export:** replace the three CSVs in
`data/` with your actual files (same column names), then re-run Section 12
of the notebook (or `train_model.py`) to retrain the model on real data
before using it for actual staffing decisions.

## Files

```
EduPro_Instructor_Performance_Analysis.ipynb   # full notebook, sections 1-13, fully executed
train_model.py                                  # standalone script version of Section 12
data_gen.py                                     # synthetic data generator (see note above)
app.py                                           # Streamlit app
requirements.txt                                 # dependencies
data/                                            # Teachers.csv, Courses.csv, Transactions.csv
artifacts/
  model.joblib               # trained sklearn Pipeline (preprocessing + model)
  metadata.json               # feature ranges/options + rating-tier thresholds
  metrics.json                 # test-set R²/MAE/RMSE for every model tried
  feature_importance.json      # importances of the winning model
```

## Run the app locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Opens at `http://localhost:8501`.

## Deploy for free — Streamlit Community Cloud

1. Push this whole folder to a public GitHub repo (must include `app.py`,
   `requirements.txt`, and the `artifacts/` folder).
2. Go to https://share.streamlit.io → **New app** → pick the repo/branch →
   set **Main file path** to `app.py` → **Deploy**.
3. Streamlit Cloud installs `requirements.txt` and gives you a public URL —
   no server to manage.

## Retraining

```bash
python train_model.py
```
Reads `data/*.csv`, retrains all four candidate models, and overwrites the
`artifacts/` folder. Re-run this any time the underlying CSVs change.

## Model summary (on the included synthetic data)

| Model | Test R² | Test MAE |
|---|---|---|
| Ridge (selected) | 0.173 | 0.316 |
| Linear Regression | 0.048 | 0.337 |
| Random Forest | -0.081 | 0.368 |
| Gradient Boosting | -0.913 | 0.491 |

With only 60 instructors, the tree ensembles overfit; the regularized linear
model (Ridge) generalizes best — and its top feature is `YearsOfExperience`,
consistent with the original notebook's hypothesis-testing conclusion that
experience is the one factor that reliably predicts teacher rating.
