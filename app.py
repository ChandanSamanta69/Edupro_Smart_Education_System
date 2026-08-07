import streamlit as st
 
st.set_page_config(
    page_title="EduPro Instructor & Course Analytics",
    page_icon="🎓",
    layout="centered",
)
 
st.title("🎓 EduPro Instructor & Course Analytics")
st.write(
    "Two tools built from the *Instructor Performance and Course Quality "
    "Evaluation on EduPro* case study. Use the sidebar to navigate."
)
 
col1, col2 = st.columns(2)
with col1:
    st.subheader("📊 Analytics Dashboard")
    st.write(
        "Explore the instructor and course data: a performance leaderboard, "
        "experience-vs-rating trends, a course quality heatmap by category/"
        "level, and expertise-wise comparisons — all filterable by expertise, "
        "category, level, and rating range."
    )
    st.page_link("pages/1_📊_Analytics_Dashboard.py", label="Open the Dashboard", icon="📊")
 
with col2:
    st.subheader("🔮 Rating Predictor")
    st.write(
        "Enter a hypothetical instructor's age, experience, gender, and "
        "expertise to get a predicted rating and performance tier from the "
        "trained regression model."
    )
    st.page_link("pages/2_🔮_Rating_Predictor.py", label="Open the Predictor", icon="🔮")
 
st.divider()
st.caption(
    "⚠️ Built on synthetic data generated to match the statistical patterns "
    "described in the source notebook (the original Teachers/Courses/"
    "Transactions CSVs were not distributed with it). Retrain on your real "
    "EduPro export before using this for real staffing decisions — see "
    "data_gen.py and train_model.py."
)