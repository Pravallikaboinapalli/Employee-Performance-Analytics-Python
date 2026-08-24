# ============================================================
# EMPLOYEE PERFORMANCE & SALARY ANALYTICS USING PYTHON
# ============================================================

# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# ============================================================
# 2. LOAD DATASET
# ============================================================

df = pd.read_csv("data/python_data_analytics_employee_project.csv")

print("\n========== DATA LOADED SUCCESSFULLY ==========")
print(df.head())


# ============================================================
# 3. UNDERSTAND THE DATA
# ============================================================

print("\n========== DATASET SHAPE ==========")
print(df.shape)

print("\n========== COLUMN NAMES ==========")
print(df.columns.tolist())

print("\n========== DATA TYPES & INFORMATION ==========")
df.info()

print("\n========== STATISTICAL SUMMARY ==========")
print(df.describe())


# ============================================================
# 4. CHECK DATA QUALITY
# ============================================================

print("\n========== MISSING VALUES BEFORE CLEANING ==========")
print(df.isnull().sum())

print("\n========== DUPLICATES BEFORE CLEANING ==========")
print(df.duplicated().sum())


# ============================================================
# 5. DATA CLEANING
# ============================================================

# Fill missing Age using median
df["Age"] = df["Age"].fillna(
    df["Age"].median()
)

# Fill missing Education
df["Education"] = df["Education"].fillna(
    "Unknown"
)

# Fill missing Job Satisfaction using median
df["Job_Satisfaction"] = df["Job_Satisfaction"].fillna(
    df["Job_Satisfaction"].median()
)

# Fill missing Training Hours using median
df["Training_Hours"] = df["Training_Hours"].fillna(
    df["Training_Hours"].median()
)

# Remove duplicate rows
df = df.drop_duplicates()

# Convert Age to integer
df["Age"] = df["Age"].astype(int)

# Clean Department text
df["Department"] = (
    df["Department"]
    .str.strip()
    .str.upper()
)


# ============================================================
# 6. CHECK DATA AFTER CLEANING
# ============================================================

print("\n========== MISSING VALUES AFTER CLEANING ==========")
print(df.isnull().sum())

print("\n========== DUPLICATES AFTER CLEANING ==========")
print(df.duplicated().sum())

print("\n========== FINAL DATASET SHAPE ==========")
print(df.shape)


# ============================================================
# 7. SAVE CLEANED DATA
# ============================================================

df.to_csv(
    "cleaned_employee_data.csv",
    index=False
)

print("\nCleaned dataset saved successfully!")


# ============================================================
# 8. BASIC EMPLOYEE ANALYSIS
# ============================================================

print("\n========== TOTAL EMPLOYEES ==========")
print(df.shape[0])

print("\n========== DEPARTMENTS ==========")
print(df["Department"].unique())

print("\n========== EMPLOYEES BY DEPARTMENT ==========")
print(df["Department"].value_counts())


# ============================================================
# 9. SALARY ANALYSIS
# ============================================================

average_salary = df["Salary_INR"].mean()
minimum_salary = df["Salary_INR"].min()
maximum_salary = df["Salary_INR"].max()

salary_range = maximum_salary - minimum_salary

print("\n========== SALARY ANALYSIS ==========")

print("Average Salary:", round(average_salary, 2))
print("Minimum Salary:", minimum_salary)
print("Maximum Salary:", maximum_salary)
print("Salary Range:", salary_range)


# ============================================================
# 10. SALARY BY DEPARTMENT
# ============================================================

avg_salary_department = (
    df.groupby("Department")["Salary_INR"]
    .mean()
    .sort_values(ascending=False)
)

print("\n========== AVERAGE SALARY BY DEPARTMENT ==========")
print(avg_salary_department)


# Highest salary department
highest_salary_department = (
    avg_salary_department.idxmax()
)

# Lowest salary department
lowest_salary_department = (
    avg_salary_department.idxmin()
)

print(
    "\nHighest Average Salary Department:",
    highest_salary_department
)

print(
    "Lowest Average Salary Department:",
    lowest_salary_department
)


# ============================================================
# 11. SALARY STATISTICS BY DEPARTMENT
# ============================================================

salary_summary = (
    df.groupby("Department")["Salary_INR"]
    .agg([
        "min",
        "max",
        "mean",
        "median"
    ])
)

print("\n========== SALARY STATISTICS BY DEPARTMENT ==========")
print(salary_summary)


# ============================================================
# 12. TOP 5 HIGHEST-PAID EMPLOYEES
# ============================================================

top_5_salary = (
    df.sort_values(
        "Salary_INR",
        ascending=False
    )
    .head(5)
)

print("\n========== TOP 5 HIGHEST-PAID EMPLOYEES ==========")
print(
    top_5_salary[
        [
            "Employee_ID",
            "Name",
            "Department",
            "Job_Role",
            "Salary_INR"
        ]
    ]
)


# ============================================================
# 13. TOP 5 PERFORMERS
# ============================================================

top_5_performers = (
    df.sort_values(
        "Performance_Score",
        ascending=False
    )
    .head(5)
)

print("\n========== TOP 5 PERFORMERS ==========")
print(
    top_5_performers[
        [
            "Employee_ID",
            "Name",
            "Department",
            "Performance_Score"
        ]
    ]
)


# ============================================================
# 14. LOWEST 5 SALARIES
# ============================================================

lowest_5_salary = (
    df.sort_values(
        "Salary_INR",
        ascending=True
    )
    .head(5)
)

print("\n========== LOWEST 5 SALARIES ==========")
print(
    lowest_5_salary[
        [
            "Employee_ID",
            "Name",
            "Department",
            "Salary_INR"
        ]
    ]
)


# ============================================================
# 15. JOB ROLE ANALYSIS
# ============================================================

print("\n========== EMPLOYEES BY JOB ROLE ==========")
print(df["Job_Role"].value_counts())

most_common_role = (
    df["Job_Role"]
    .value_counts()
    .idxmax()
)

print(
    "\nMost Common Job Role:",
    most_common_role
)


# Average salary by job role
role_salary = (
    df.groupby("Job_Role")["Salary_INR"]
    .mean()
    .sort_values(ascending=False)
)

print("\n========== AVERAGE SALARY BY JOB ROLE ==========")
print(role_salary)


# ============================================================
# 16. PERFORMANCE ANALYSIS
# ============================================================

average_performance = (
    df["Performance_Score"].mean()
)

print("\n========== PERFORMANCE ANALYSIS ==========")

print(
    "Average Performance Score:",
    round(average_performance, 2)
)


# Performance by department
performance_department = (
    df.groupby("Department")["Performance_Score"]
    .mean()
    .sort_values(ascending=False)
)

print("\n========== PERFORMANCE BY DEPARTMENT ==========")
print(performance_department)


highest_performance_department = (
    performance_department.idxmax()
)

print(
    "\nHighest Performance Department:",
    highest_performance_department
)


# ============================================================
# 17. EXPERIENCE ANALYSIS
# ============================================================

average_experience = (
    df["Experience_Years"].mean()
)

print("\n========== EXPERIENCE ANALYSIS ==========")

print(
    "Average Experience:",
    round(average_experience, 2),
    "years"
)


# ============================================================
# 18. EXPERIENCE VS SALARY
# ============================================================

salary_experience_corr = (
    df["Experience_Years"]
    .corr(df["Salary_INR"])
)

print("\n========== EXPERIENCE VS SALARY ==========")

print(
    "Correlation:",
    round(salary_experience_corr, 2)
)


# ============================================================
# 19. TRAINING VS PERFORMANCE
# ============================================================

training_performance_corr = (
    df["Training_Hours"]
    .corr(df["Performance_Score"])
)

print("\n========== TRAINING VS PERFORMANCE ==========")

print(
    "Correlation:",
    round(training_performance_corr, 2)
)


# ============================================================
# 20. SATISFACTION ANALYSIS
# ============================================================

average_satisfaction = (
    df["Job_Satisfaction"].mean()
)

print("\n========== JOB SATISFACTION ==========")

print(
    "Average Job Satisfaction:",
    round(average_satisfaction, 2)
)


# Satisfaction by department
satisfaction_department = (
    df.groupby("Department")["Job_Satisfaction"]
    .mean()
    .sort_values(ascending=False)
)

print("\n========== SATISFACTION BY DEPARTMENT ==========")
print(satisfaction_department)


# ============================================================
# 21. OVERTIME ANALYSIS
# ============================================================

print("\n========== OVERTIME EMPLOYEES ==========")
print(df["Overtime"].value_counts())


overtime_satisfaction = (
    df.groupby("Overtime")["Job_Satisfaction"]
    .mean()
)

print("\n========== SATISFACTION BY OVERTIME ==========")
print(overtime_satisfaction)


# ============================================================
# 22. REMOTE WORK ANALYSIS
# ============================================================

print("\n========== REMOTE WORK ==========")
print(df["Remote_Work"].value_counts())


remote_satisfaction = (
    df.groupby("Remote_Work")["Job_Satisfaction"]
    .mean()
)

print("\n========== SATISFACTION BY REMOTE WORK ==========")
print(remote_satisfaction)


# ============================================================
# 23. EMPLOYEES ABOVE AVERAGE SALARY
# ============================================================

above_average_salary = df[
    df["Salary_INR"] > average_salary
]

print("\n========== EMPLOYEES ABOVE AVERAGE SALARY ==========")

print(
    above_average_salary[
        [
            "Employee_ID",
            "Name",
            "Department",
            "Salary_INR"
        ]
    ]
)

print(
    "\nNumber of Employees Above Average Salary:",
    len(above_average_salary)
)


# ============================================================
# 24. HIGH PERFORMERS
# ============================================================

high_performers = df[
    df["Performance_Score"] >= 90
]

print("\n========== HIGH PERFORMERS ==========")

print(high_performers[
    [
        "Employee_ID",
        "Name",
        "Department",
        "Performance_Score"
    ]
])

print(
    "\nNumber of High Performers:",
    len(high_performers)
)


# ============================================================
# 25. IT EMPLOYEES WITH HIGH SALARY
# ============================================================

it_high_salary = df[
    (df["Department"] == "IT") &
    (df["Salary_INR"] > 70000)
]

print("\n========== IT EMPLOYEES WITH SALARY > 70000 ==========")

print(
    it_high_salary[
        [
            "Employee_ID",
            "Name",
            "Salary_INR",
            "Performance_Score"
        ]
    ]
)


# ============================================================
# 26. PIVOT TABLE
# ============================================================

pivot_salary = pd.pivot_table(
    df,
    index="Department",
    values="Salary_INR",
    aggfunc="mean"
)

print("\n========== PIVOT TABLE - AVERAGE SALARY ==========")
print(pivot_salary)


# ============================================================
# 27. VISUALIZATION 1
# EMPLOYEES BY DEPARTMENT
# ============================================================

plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="Department"
)

plt.title("Employees by Department")
plt.xlabel("Department")
plt.ylabel("Employee Count")

plt.tight_layout()
plt.show()


# ============================================================
# 28. VISUALIZATION 2
# AVERAGE SALARY BY DEPARTMENT
# ============================================================

plt.figure(figsize=(8, 5))

sns.barplot(
    data=df,
    x="Department",
    y="Salary_INR"
)

plt.title("Average Salary by Department")
plt.xlabel("Department")
plt.ylabel("Average Salary")

plt.tight_layout()
plt.show()


# ============================================================
# 29. VISUALIZATION 3
# SALARY DISTRIBUTION
# ============================================================

plt.figure(figsize=(8, 5))

sns.histplot(
    data=df,
    x="Salary_INR",
    bins=10,
    kde=True
)

plt.title("Salary Distribution")
plt.xlabel("Salary")
plt.ylabel("Employee Count")

plt.tight_layout()
plt.show()


# ============================================================
# 30. VISUALIZATION 4
# EXPERIENCE VS SALARY
# ============================================================

plt.figure(figsize=(8, 5))

sns.scatterplot(
    data=df,
    x="Experience_Years",
    y="Salary_INR",
    hue="Department"
)

plt.title("Experience vs Salary")
plt.xlabel("Experience (Years)")
plt.ylabel("Salary")

plt.tight_layout()
plt.show()


# ============================================================
# 31. VISUALIZATION 5
# PERFORMANCE BY DEPARTMENT
# ============================================================

plt.figure(figsize=(8, 5))

sns.barplot(
    data=df,
    x="Department",
    y="Performance_Score"
)

plt.title("Average Performance by Department")
plt.xlabel("Department")
plt.ylabel("Performance Score")

plt.tight_layout()
plt.show()


# ============================================================
# 32. VISUALIZATION 6
# SALARY BOX PLOT
# ============================================================

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="Department",
    y="Salary_INR"
)

plt.title("Salary Distribution by Department")
plt.xlabel("Department")
plt.ylabel("Salary")

plt.tight_layout()
plt.show()


# ============================================================
# 33. VISUALIZATION 7
# TRAINING VS PERFORMANCE
# ============================================================

plt.figure(figsize=(8, 5))

sns.scatterplot(
    data=df,
    x="Training_Hours",
    y="Performance_Score",
    hue="Department"
)

plt.title("Training Hours vs Performance")
plt.xlabel("Training Hours")
plt.ylabel("Performance Score")

plt.tight_layout()
plt.show()


# ============================================================
# 34. VISUALIZATION 8
# CORRELATION HEATMAP
# ============================================================

correlation_matrix = df.corr(
    numeric_only=True
)

plt.figure(figsize=(10, 7))

sns.heatmap(
    correlation_matrix,
    annot=True
)

plt.title("Correlation Matrix")

plt.tight_layout()
plt.show()


# ============================================================
# 35. FINAL BUSINESS SUMMARY
# ============================================================

print("\n")
print("=" * 60)
print("              FINAL BUSINESS SUMMARY")
print("=" * 60)

print(
    "\nTotal Employees:",
    df.shape[0]
)

print(
    "Average Salary:",
    round(average_salary, 2)
)

print(
    "Highest Salary:",
    maximum_salary
)

print(
    "Lowest Salary:",
    minimum_salary
)

print(
    "Highest Salary Department:",
    highest_salary_department
)

print(
    "Lowest Salary Department:",
    lowest_salary_department
)

print(
    "Highest Performance Department:",
    highest_performance_department
)

print(
    "Most Common Job Role:",
    most_common_role
)

print(
    "High Performers:",
    len(high_performers)
)

print(
    "Employees Above Average Salary:",
    len(above_average_salary)
)

print(
    "Experience-Salary Correlation:",
    round(salary_experience_corr, 2)
)

print(
    "Training-Performance Correlation:",
    round(training_performance_corr, 2)
)

print(
    "Average Job Satisfaction:",
    round(average_satisfaction, 2)
)

print("=" * 60)


# ============================================================
# PROJECT COMPLETED
# ============================================================

print("\nEmployee Performance & Salary Analytics completed!")