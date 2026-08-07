from pathlib import Path
 
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
 
DATA_DIR = Path(__file__).parent.parent / "data"
 
st.set_page_config(
    page_title="EduPro Analytics Dashboard",
    page_icon="📊",
    layout="wide",
)
 
 
@st.cache_data
def load_data():
    teachers = pd.read_csv(DATA_DIR / "Teachers.csv")
    courses = pd.read_csv(DATA_DIR / "Courses.csv")
    transactions = pd.read_csv(DATA_DIR / "Transactions.csv")
 
    enrollments = (
        transactions.groupby("TeacherID")
        .size()
        .rename("Enrollments")
        .reset_index()
    )
    teachers = teachers.merge(enrollments, on="TeacherID", how="left")
    teachers["Enrollments"] = teachers["Enrollments"].fillna(0).astype(int)
    return teachers, courses, transactions
 
 
teachers, courses, transactions = load_data()
 
st.title("📊 EduPro Analytics Dashboard")
st.caption(
    "Instructor performance, experience effects, and course quality — "
    "explore the data behind the *Instructor Performance and Course Quality "
    "Evaluation on EduPro* case study."
)
 
# ---------------------------------------------------------------- Filters --
st.sidebar.header("Filters")
 
expertise_options = sorted(teachers["Expertise"].unique().tolist())
selected_expertise = st.sidebar.multiselect(
    "Expertise area", expertise_options, default=expertise_options
)
 
exp_min, exp_max = int(teachers["YearsOfExperience"].min()), int(teachers["YearsOfExperience"].max())
selected_exp_range = st.sidebar.slider(
    "Years of experience", exp_min, exp_max, (exp_min, exp_max)
)
 
rating_min, rating_max = float(teachers["TeacherRating"].min()), float(teachers["TeacherRating"].max())
selected_rating_range = st.sidebar.slider(
    "Instructor rating range", 1.0, 5.0, (round(rating_min, 1), round(rating_max, 1)), step=0.1
)
