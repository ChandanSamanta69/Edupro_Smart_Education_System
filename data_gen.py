 
import numpy as np
import pandas as pd
 
rng = np.random.default_rng(42)
 
N_TEACHERS = 60
N_COURSES = 60
N_TRANSACTIONS = 10000
 
EXPERTISE_AREAS = [
    "Digital Marketing", "Cybersecurity", "Data Science", "Web Development",
    "Programming", "UI/UX Design", "Cloud Computing", "Business Analytics",
    "Artificial Intelligence", "Mobile Development",
]
# Skewed pool sizes so some expertise areas are thin (key-person risk), matching notebook narrative
EXPERTISE_WEIGHTS = np.array([14, 12, 9, 7, 6, 5, 3, 2, 1, 1], dtype=float)
EXPERTISE_WEIGHTS /= EXPERTISE_WEIGHTS.sum()
 
CATEGORIES = ["Digital Marketing", "Data Science", "Programming", "Design",
              "Cybersecurity", "Marketing", "Cloud Computing", "Business"]
LEVELS = ["Beginner", "Intermediate", "Advanced"]
COURSE_TYPES = ["Free", "Paid"]
 
# ---------------------------------------------------------------- Teachers --
teacher_ids = [f"TC{100+i}" for i in range(N_TEACHERS)]
ages = rng.integers(24, 60, N_TEACHERS)
genders = rng.choice(["Male", "Female"], N_TEACHERS, p=[0.55, 0.45])
experience = np.clip(rng.normal(ages - 24, 3).astype(int), 1, 35)
experience = np.clip((experience * 0.4).astype(int) + rng.integers(1, 6, N_TEACHERS), 1, 30)
expertise = rng.choice(EXPERTISE_AREAS, N_TEACHERS, p=EXPERTISE_WEIGHTS)
 
# TeacherRating: base + strong positive experience effect + small noise, clipped to [1,5]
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
 
# ----------------------------------------------------------------- Courses --
course_ids = [f"CR{200+i}" for i in range(N_COURSES)]
categories = rng.choice(CATEGORIES, N_COURSES)
levels = rng.choice(LEVELS, N_COURSES, p=[0.4, 0.4, 0.2])
course_types = rng.choice(COURSE_TYPES, N_COURSES, p=[0.3, 0.7])
# Level/Type independence: price/type assigned independent of level (chi-square: not significant)
prices = np.where(course_types == "Free", 0, rng.integers(499, 4999, N_COURSES))
duration = rng.integers(2, 60, N_COURSES)  # hours
# CourseRating: independent of level (small noise, no level effect) - matches ANOVA null result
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
 
# ------------------------------------------------------------ Transactions --
# Many-to-many: each transaction picks a random course, then a random teacher
# who "teaches" that course (weighted so higher-rated teachers get more enrollments,
# matching the notebook's Enrollment Influence Ratio finding of partial market reward).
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
 
import os
os.makedirs("data", exist_ok=True)
teachers.to_csv("data/Teachers.csv", index=False)
courses.to_csv("data/Courses.csv", index=False)
transactions.to_csv("data/Transactions.csv", index=False)
 
print("Generated:")
print(f"  Teachers.csv     : {teachers.shape}")
print(f"  Courses.csv      : {courses.shape}")
print(f"  Transactions.csv : {transactions.shape}")
 