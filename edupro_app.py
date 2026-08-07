"""
EduPro — Instructor Performance and Course Quality Evaluation
================================================================
Single-file Streamlit app. Combines:
  - Synthetic data generation (matches data_gen.py's schema/statistical patterns)
  - Model training (Linear Regression / Ridge / Random Forest / Gradient Boosting)
  - Analytics dashboard (leaderboard, experience-vs-rating, course quality heatmap,
    expertise comparison)
  - Rating Predictor (interactive "what-if" tool)
 
Run:
    pip install -r requirements.txt
    streamlit run edupro_app.py
 
To use your REAL EduPro export instead of synthetic data: upload Teachers.csv,
Courses.csv and Transactions.csv from the sidebar uploader — the app will use
those instead, and retrain the model on them automatically.
"""
 
import json
 
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
 
RANDOM_STATE = 42
 
# ============================================================================
# 1. DATA — synthetic generator (used unless the user uploads real CSVs)
# ============================================================================
 
@st.cache_data
def generate_synthetic_data():
    rng = np.random.default_rng(42)
 
    N_TEACHERS = 60
    N_COURSES = 60
    N_TRANSACTIONS = 10000
 
    EXPERTISE_AREAS = [
        "Digital Marketing", "Cybersecurity", "Data Science", "Web Development",
        "Programming", "UI/UX Design", "Cloud Computing", "Business Analytics",
        "Artificial Intelligence", "Mobile Development",
    ]
    EXPERTISE_WEIGHTS = np.array([14, 12, 9, 7, 6, 5, 3, 2, 1, 1], dtype=float)
    EXPERTISE_WEIGHTS /= EXPERTISE_WEIGHTS.sum()
 
    CATEGORIES = ["Digital Marketing", "Data Science", "Programming", "Design",
                  "Cybersecurity", "Marketing", "Cloud Computing", "Business"]
    LEVELS = ["Beginner", "Intermediate", "Advanced"]
    COURSE_TYPES = ["Free", "Paid"]
 
    # ---- Teachers ----
    teacher_ids = [f"TC{100+i}" for i in range(N_TEACHERS)]
    ages = rng.integers(24, 60, N_TEACHERS)
    genders = rng.choice(["Male", "Female"], N_TEACHERS, p=[0.55, 0.45])
    experience = np.clip(rng.normal(ages - 24, 3).astype(int), 1, 35)
    experience = np.clip((experience * 0.4).astype(int) + rng.integers(1, 6, N_TEACHERS), 1, 30)
    expertise = rng.choice(EXPERTISE_AREAS, N_TEACHERS, p=EXPERTISE_WEIGHTS)
 
    noise = rng.normal(0, 0.45, N_TEACHERS)
    gender_effect = rng.normal(0, 0.05, N_TEACHERS)  # deliberately ~0 effect
    teacher_rating = 2.6 + 0.07 * experience + gender_effect + noise
    teacher_rating = np.clip(teacher_rating, 1.0, 5.0)
 
    teachers = pd.DataFrame({
        "TeacherID": teacher_ids,
        "TeacherName": [f"Teacher_{i}" for i in range(N_TEACHERS)],
        "Age": ages,
        "Gender": genders,
        "YearsOfExperience": experience,
        "Expertise": expertise,
        "TeacherRating": teacher_rating.round(2),
    })
 
    # ---- Courses ----
    course_ids = [f"CR{200+i}" for i in range(N_COURSES)]
    categories = rng.choice(CATEGORIES, N_COURSES)
    levels = rng.choice(LEVELS, N_COURSES, p=[0.4, 0.4, 0.2])
    course_types = rng.choice(COURSE_TYPES, N_COURSES, p=[0.3, 0.7])
    prices = np.where(course_types == "Free", 0, rng.integers(499, 4999, N_COURSES))
    duration = rng.integers(2, 60, N_COURSES)
    course_rating = np.clip(rng.normal(3.6, 0.55, N_COURSES), 1.0, 5.0)
 
    courses = pd.DataFrame({
        "CourseID": course_ids,
        "CourseName": [f"Course_{i}" for i in range(N_COURSES)],
        "CourseCategory": categories,
        "CourseLevel": levels,
        "CourseRating": course_rating.round(2),
        "CoursePrice": prices,
        "CourseDuration": duration,
        "CourseType": course_types,
    })
 
    # ---- Transactions ----
    teacher_weight = (teacher_rating - teacher_rating.min() + 0.5)
    teacher_weight = teacher_weight / teacher_weight.sum()
    user_ids = [f"U{1000+i}" for i in range(3000)]
 
    tx_course_idx = rng.integers(0, N_COURSES, N_TRANSACTIONS)
    tx_teacher_idx = rng.choice(N_TEACHERS, N_TRANSACTIONS, p=teacher_weight)
    tx_user_idx = rng.integers(0, len(user_ids), N_TRANSACTIONS)
 
    transactions = pd.DataFrame({
        "TransactionID": [f"TXN{10000+i}" for i in range(N_TRANSACTIONS)],
        "UserID": [user_ids[i] for i in tx_user_idx],
        "CourseID": [course_ids[i] for i in tx_course_idx],
        "TeacherID": [teacher_ids[i] for i in tx_teacher_idx],
    })
 
    return teachers, courses, transactions
 
 
# ============================================================================
# 2. MODEL TRAINING (in-memory, cached — no artifacts/ folder needed)
# ============================================================================
 
@st.cache_resource(show_spinner=False)
def train_model(teachers_df: pd.DataFrame):
    df = teachers_df.copy()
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
 
    results, fitted_pipelines = {}, {}
    for name, model in candidates.items():
        pipe = Pipeline([("preprocessor", preprocessor), ("model", model)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        results[name] = {
            "r2": round(r2_score(y_test, preds), 4),
            "mae": round(mean_absolute_error(y_test, preds), 4),
            "rmse": round(float(np.sqrt(mean_squared_error(y_test, preds))), 4),
        }
        fitted_pipelines[name] = pipe
 
    best_name = max(results, key=lambda k: results[k]["r2"])
    best_pipeline = fitted_pipelines[best_name]
 
    # Feature importance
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
                n: round(float(v), 4)
                for n, v in sorted(zip(all_feature_names, importances), key=lambda t: -t[1])
            }
    except Exception:
        pass
 
    q1, q2 = df[TARGET].quantile([0.33, 0.66])
    metadata = {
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
        "rating_tiers": {"low_max": round(float(q1), 2), "medium_max": round(float(q2), 2)},
        "best_model": best_name,
    }
 
    return {
        "pipeline": best_pipeline,
        "metrics": {"results": results, "best_model": best_name},
        "feature_importance": feature_importance,
        "metadata": metadata,
    }
 
 
# ============================================================================
# 3. PAGE CONFIG + DATA LOAD (synthetic by default, or user-uploaded CSVs)
# ============================================================================
 
st.set_page_config(
    page_title="EduPro Instructor & Course Analytics",
    page_icon="🎓",
    layout="wide",
)
 
st.title("🎓 EduPro — Instructor Performance & Course Quality Evaluation")
st.caption(
    "A data-driven framework to evaluate instructor effectiveness, course quality "
    "consistency, and the relationship between teaching expertise and learner "
    "satisfaction on the EduPro platform."
)
 
with st.sidebar:
    st.header("📁 Data source")
    up_t = st.file_uploader("Teachers.csv", type="csv", key="up_t")
    up_c = st.file_uploader("Courses.csv", type="csv", key="up_c")
    up_x = st.file_uploader("Transactions.csv", type="csv", key="up_x")
    use_real = up_t is not None and up_c is not None and up_x is not None
    if use_real:
        teachers = pd.read_csv(up_t)
        courses = pd.read_csv(up_c)
        transactions = pd.read_csv(up_x)
        st.success("Using your uploaded EduPro export.")
    else:
        teachers, courses, transactions = generate_synthetic_data()
        st.info(
            "Using **synthetic data** (matches the notebook's schema & statistical "
            "patterns). Upload your real Teachers/Courses/Transactions CSVs above "
            "to analyze actual EduPro data."
        )
    st.divider()
 
enrollments = (
    transactions.groupby("TeacherID").size().rename("Enrollments").reset_index()
)
teachers = teachers.merge(enrollments, on="TeacherID", how="left")
teachers["Enrollments"] = teachers["Enrollments"].fillna(0).astype(int)
 
model_bundle = train_model(teachers)
 
# ============================================================================
# 4. SIDEBAR FILTERS
# ============================================================================
 
with st.sidebar:
    st.header("🔎 Filters")
    expertise_options = sorted(teachers["Expertise"].unique().tolist())
    selected_expertise = st.multiselect("Expertise area", expertise_options, default=expertise_options)
 
    exp_min, exp_max = int(teachers["YearsOfExperience"].min()), int(teachers["YearsOfExperience"].max())
    selected_exp_range = st.slider("Years of experience", exp_min, exp_max, (exp_min, exp_max))
 
    rating_min, rating_max = float(teachers["TeacherRating"].min()), float(teachers["TeacherRating"].max())
    selected_rating_range = st.slider(
        "Instructor rating range", 1.0, 5.0, (round(rating_min, 1), round(rating_max, 1)), step=0.1
    )
 
    st.divider()
    category_options = sorted(courses["CourseCategory"].unique().tolist())
    selected_categories = st.multiselect("Course category", category_options, default=category_options)
    level_options = sorted(courses["CourseLevel"].unique().tolist())
    selected_levels = st.multiselect("Course level", level_options, default=level_options)
 
f_teachers = teachers[
    teachers["Expertise"].isin(selected_expertise)
    & teachers["YearsOfExperience"].between(*selected_exp_range)
    & teachers["TeacherRating"].between(*selected_rating_range)
]
f_courses = courses[
    courses["CourseCategory"].isin(selected_categories)
    & courses["CourseLevel"].isin(selected_levels)
]
 
if f_teachers.empty:
    st.warning("No instructors match the current filters. Try widening them in the sidebar.")
    st.stop()
 
# ============================================================================
# 5. TABS — one page, organized sections
# ============================================================================
 
tab_overview, tab_dashboard, tab_predictor = st.tabs(
    ["📋 Overview & KPIs", "📊 Analytics Dashboard", "🔮 Rating Predictor"]
)
 
# ---------------------------------------------------------------- OVERVIEW --
with tab_overview:
    st.subheader("Project Overview")
    st.markdown(
        """
**Problem statement:** EduPro lacks clarity on which instructors consistently
deliver high-quality courses, whether experience translates into better ratings,
which course categories depend most on instructor quality, and how evenly
teaching performance is distributed across the platform.
 
**Key analytical questions this app answers:**
- What is the distribution of instructor ratings?
- Do more experienced instructors get rated higher?
- Is there a link between `TeacherRating` and `CourseRating` patterns by category/level?
- Which expertise areas consistently deliver high-quality teaching?
- Are highly-rated instructors associated with higher enrollments?
        """
    )
 
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Instructors shown", len(f_teachers))
    c2.metric("Avg. rating", f"{f_teachers['TeacherRating'].mean():.2f}")
    c3.metric("Avg. experience", f"{f_teachers['YearsOfExperience'].mean():.1f} yrs")
    c4.metric("Total enrollments", f"{int(f_teachers['Enrollments'].sum()):,}")
 
    st.markdown("#### Key Performance Indicators (KPIs)")
    rating_consistency = 1 / (f_teachers["TeacherRating"].std() + 1e-6)  # higher = more consistent
    fit = np.polyfit(f_teachers["YearsOfExperience"], f_teachers["TeacherRating"], 1)
    corr = f_teachers[["YearsOfExperience", "Enrollments"]].corr().iloc[0, 1]
 
    k1, k2, k3 = st.columns(3)
    k1.metric("Rating Consistency Index", f"{rating_consistency:.2f}", help="Inverse of the std-dev of instructor ratings; higher = more consistent quality.")
    k2.metric("Experience Impact Score", f"{fit[0]:.3f} pts/yr", help="Slope of a linear fit of TeacherRating on YearsOfExperience.")
    k3.metric("Enrollment–Experience Corr.", f"{corr:.2f}")
 
    st.caption(
        "Explore the full breakdown in the **Analytics Dashboard** tab, or try the "
        "**Rating Predictor** to estimate a hypothetical instructor's rating."
    )
 
# --------------------------------------------------------------- DASHBOARD --
with tab_dashboard:
    st.subheader("🏆 Instructor Performance Leaderboard")
    leaderboard = (
        f_teachers[["TeacherName", "Expertise", "Gender", "Age", "YearsOfExperience",
                    "TeacherRating", "Enrollments"]]
        .sort_values("TeacherRating", ascending=False)
        .reset_index(drop=True)
    )
    leaderboard.index += 1
    leaderboard.index.name = "Rank"
 
    n_show = st.slider("Show top N instructors", 5, len(leaderboard), min(15, len(leaderboard)))
    st.dataframe(
        leaderboard.head(n_show).style.background_gradient(subset=["TeacherRating"], cmap="RdYlGn", vmin=1, vmax=5),
        width="stretch",
    )
 
    st.divider()
    st.subheader("📈 Experience vs. Performance")
    fit = np.polyfit(f_teachers["YearsOfExperience"], f_teachers["TeacherRating"], 1)
    trend_x = np.linspace(f_teachers["YearsOfExperience"].min(), f_teachers["YearsOfExperience"].max(), 50)
    trend_y = fit[0] * trend_x + fit[1]
 
    scatter = px.scatter(
        f_teachers, x="YearsOfExperience", y="TeacherRating", color="Expertise",
        hover_data=["TeacherName", "Age", "Gender", "Enrollments"],
        labels={"YearsOfExperience": "Years of Experience", "TeacherRating": "Teacher Rating"},
    )
    scatter.add_scatter(x=trend_x, y=trend_y, mode="lines", name="Trend (linear fit)",
                         line=dict(color="black", dash="dash"))
    scatter.update_layout(height=460, legend=dict(orientation="h", yanchor="bottom", y=-0.35))
    st.plotly_chart(scatter, width="stretch")
    st.caption(f"Linear fit slope ≈ {fit[0]:.3f} rating points per year of experience.")
 
    st.divider()
    st.subheader("🔥 Course Quality Heatmap")
    if f_courses.empty:
        st.info("No courses match the selected category/level filters.")
    else:
        pivot = (
            f_courses.pivot_table(index="CourseCategory", columns="CourseLevel",
                                   values="CourseRating", aggfunc="mean")
            .reindex(columns=level_options)
        )
        heatmap = px.imshow(
            pivot, text_auto=".2f", color_continuous_scale="RdYlGn", zmin=1, zmax=5,
            aspect="auto", labels=dict(x="Course Level", y="Course Category", color="Avg. Rating"),
        )
        heatmap.update_layout(height=400)
        st.plotly_chart(heatmap, width="stretch")
 
    st.divider()
    st.subheader("🧠 Expertise-Wise Performance Comparison")
    expertise_summary = (
        f_teachers.groupby("Expertise")
        .agg(AvgRating=("TeacherRating", "mean"), Instructors=("TeacherRating", "count"),
             AvgExperience=("YearsOfExperience", "mean"), TotalEnrollments=("Enrollments", "sum"))
        .reset_index().sort_values("AvgRating", ascending=False)
    )
    bar = px.bar(
        expertise_summary, x="Expertise", y="AvgRating", color="AvgRating",
        color_continuous_scale="RdYlGn", range_color=[1, 5],
        hover_data=["Instructors", "AvgExperience", "TotalEnrollments"],
        labels={"AvgRating": "Avg. Instructor Rating"},
    )
    bar.update_layout(height=420, xaxis_tickangle=-30)
    st.plotly_chart(bar, width="stretch")
 
    thin_pools = expertise_summary[expertise_summary["Instructors"] <= 2]
    if not thin_pools.empty:
        st.caption(
            "⚠️ Thin instructor pools (≤2 instructors): " + ", ".join(thin_pools["Expertise"].tolist())
            + " — treat averages as low-confidence / key-person risk."
        )
    with st.expander("View underlying table"):
        st.dataframe(expertise_summary.reset_index(drop=True), width="stretch")
 
# --------------------------------------------------------------- PREDICTOR --
with tab_predictor:
    meta = model_bundle["metadata"]
    metrics = model_bundle["metrics"]
    importances = model_bundle["feature_importance"]
    pipeline = model_bundle["pipeline"]
 
    st.subheader("🔮 Instructor Rating Predictor")
    st.caption(
        "Predicts an instructor's expected learner rating (1–5) from demographic "
        "and experience attributes."
    )
 
    with st.expander("About this model", expanded=False):
        st.write(f"**Algorithm:** {meta['best_model']}")
        st.write(f"**Test R²:** {metrics['results'][meta['best_model']]['r2']}")
        st.write(f"**Test MAE:** {metrics['results'][meta['best_model']]['mae']} rating points")
        st.write(
            "Trained only on attributes known independent of an instructor's platform "
            "track record (age, experience, gender, expertise). Enrollment volume was "
            "deliberately excluded — it's driven by rating, so using it would leak the target."
        )
        if importances:
            st.markdown("**What drives the prediction**")
            imp_df = pd.Series(importances, name="importance").sort_values(ascending=True).tail(8)
            st.bar_chart(imp_df)
        st.markdown("**All models tried:**")
        st.dataframe(pd.DataFrame(metrics["results"]).T, width="stretch")
 
    col1, col2 = st.columns(2)
    with col1:
        age = st.slider("Age", min_value=meta["feature_ranges"]["Age"][0],
                         max_value=meta["feature_ranges"]["Age"][1],
                         value=int(meta["feature_defaults"]["Age"]))
        gender = st.selectbox("Gender", meta["gender_options"])
    with col2:
        experience = st.slider("Years of Experience",
                                min_value=meta["feature_ranges"]["YearsOfExperience"][0],
                                max_value=meta["feature_ranges"]["YearsOfExperience"][1],
                                value=int(meta["feature_defaults"]["YearsOfExperience"]))
        expertise = st.selectbox("Expertise Area", meta["expertise_options"])
 
    if st.button("Predict Rating", type="primary", width="stretch"):
        input_df = pd.DataFrame([{"Age": age, "YearsOfExperience": experience,
                                   "Gender": gender, "Expertise": expertise}])
        pred = float(pipeline.predict(input_df)[0])
        pred = max(1.0, min(5.0, pred))
 
        tiers = meta["rating_tiers"]
        if pred <= tiers["low_max"]:
            tier, color, advice = ("Needs Support", "🔴",
                "Recommend pairing with a mentor and targeted coaching before assigning high-visibility courses.")
        elif pred <= tiers["medium_max"]:
            tier, color, advice = ("Developing", "🟡",
                "Solid baseline — consider growth-track coaching and gradual increases in course load.")
        else:
            tier, color, advice = ("High Performer", "🟢",
                "Strong candidate for high-visibility or high-enrollment courses and for mentoring newer instructors.")
 
        st.metric("Predicted Teacher Rating", f"{pred:.2f} / 5.0")
        st.markdown(f"### {color} Performance Tier: **{tier}**")
        st.info(advice)
        st.progress(min(pred / 5.0, 1.0))
 
st.divider()
st.caption(
    "⚠️ Default view uses synthetic data generated to match the statistical patterns "
    "described in the *Instructor Performance and Course Quality Evaluation on EduPro* "
    "notebook. Upload your real Teachers/Courses/Transactions CSVs in the sidebar to "
    "analyze and retrain on actual EduPro data before using this for staffing decisions."
)