import json
import os
 
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
 
RANDOM_STATE = 42
 
# --------------------------------------------------------------- Load data --
teachers = pd.read_csv("data/Teachers.csv")
courses = pd.read_csv("data/Courses.csv")
transactions = pd.read_csv("data/Transactions.csv")
 
# ------------------------------------------------------ Feature engineering --
# Deliberately restricted to attributes known about an instructor independent of
# their track record on the platform (Age, Experience, Gender, Expertise). We do
# NOT use enrollment volume or the rating of courses they teach as predictors:
# those are *outcomes* of an instructor's tenure, not inputs available at
# hiring/evaluation time, and including them would leak the target back in as a
# feature (enrollment volume is itself driven by rating - see Section 7 of the
# notebook's Enrollment Influence Ratio finding).
df = teachers.copy()
 
FEATURES_NUM = ["Age", "YearsOfExperience"]
FEATURES_CAT = ["Gender", "Expertise"]
TARGET = "TeacherRating"
 
 
X = df[FEATURES_NUM + FEATURES_CAT]
y = df[TARGET]
 
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=RANDOM_STATE
)
 
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), FEATURES_NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore"), FEATURES_CAT),
    ]
)
 
candidates = {
    "LinearRegression": LinearRegression(),
    "Ridge": Ridge(alpha=1.0, random_state=RANDOM_STATE),
    "RandomForest": RandomForestRegressor(
        n_estimators=300, max_depth=5, min_samples_leaf=2, random_state=RANDOM_STATE
    ),
    "GradientBoosting": GradientBoostingRegressor(
        n_estimators=200, max_depth=3, learning_rate=0.05, random_state=RANDOM_STATE
    ),
}
 
results = {}
fitted_pipelines = {}
 
for name, model in candidates.items():
    pipe = Pipeline([("preprocessor", preprocessor), ("model", model)])
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    r2 = r2_score(y_test, preds)
    mae = mean_absolute_error(y_test, preds)
    rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
    results[name] = {"r2": round(r2, 4), "mae": round(mae, 4), "rmse": round(rmse, 4)}
    fitted_pipelines[name] = pipe
    print(f"{name:<18} R2={r2:.4f}  MAE={mae:.4f}  RMSE={rmse:.4f}")
 
best_name = max(results, key=lambda k: results[k]["r2"])
best_pipeline = fitted_pipelines[best_name]
print(f"\nBest model: {best_name}")
 
# ------------------------------------------------- Feature importance ------
feature_importance = {}
try:
    ohe = best_pipeline.named_steps["preprocessor"].named_transformers_["cat"]
    cat_names = list(ohe.get_feature_names_out(FEATURES_CAT))
    all_feature_names = FEATURES_NUM + cat_names
    model_step = best_pipeline.named_steps["model"]
    if hasattr(model_step, "feature_importances_"):
        importances = model_step.feature_importances_
    elif hasattr(model_step, "coef_"):
        importances = np.abs(model_step.coef_)
    else:
        importances = None
    if importances is not None:
        feature_importance = {
            n: round(float(v), 4) for n, v in sorted(
                zip(all_feature_names, importances), key=lambda t: -t[1]
            )
        }
except Exception as e:  # pragma: no cover
    print("Could not extract feature importance:", e)
 
# ------------------------------------------------------------- Save output --
os.makedirs("artifacts", exist_ok=True)
joblib.dump(best_pipeline, "artifacts/model.joblib")
 
with open("artifacts/metrics.json", "w") as f:
    json.dump({"results": results, "best_model": best_name}, f, indent=2)
 
with open("artifacts/feature_importance.json", "w") as f:
    json.dump(feature_importance, f, indent=2)
 
# Rating tiers derived from the observed teacher rating distribution
q1, q2 = df[TARGET].quantile([0.33, 0.66])
metadata = {
    "features_numeric": FEATURES_NUM,
    "features_categorical": FEATURES_CAT,
    "target": TARGET,
    "expertise_options": sorted(df["Expertise"].unique().tolist()),
    "gender_options": sorted(df["Gender"].unique().tolist()),
    "feature_defaults": {
        "Age": float(df["Age"].median()),
        "YearsOfExperience": float(df["YearsOfExperience"].median()),
    },
    "feature_ranges": {
        "Age": [int(df["Age"].min()), int(df["Age"].max())],
        "YearsOfExperience": [int(df["YearsOfExperience"].min()), int(df["YearsOfExperience"].max()) + 5],
    },
    "rating_tiers": {"low_max": round(q1, 2), "medium_max": round(q2, 2)},
    "best_model": best_name,
}
with open("artifacts/metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)
 
print("\nSaved artifacts/model.joblib, metrics.json, feature_importance.json, metadata.json")