import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title="Student Performance Analytics", page_icon="📊", layout="wide")
st.title("📊 Student Performance Analytics & Prediction")
st.caption("A practical Data Science project: data cleaning, EDA, machine learning and prediction.")

FEATURES = ["study_hours", "attendance", "previous_score",
            "assignments_completed", "sleep_hours", "extracurricular"]
TARGET = "final_score"

@st.cache_data
def load_sample():
    return pd.read_csv("sample_student_data.csv")

uploaded = st.sidebar.file_uploader("Upload your student CSV (optional)", type=["csv"])
try:
    data = pd.read_csv(uploaded) if uploaded is not None else load_sample()
except Exception as exc:
    st.error(f"Could not read the CSV: {exc}")
    st.stop()

st.sidebar.info("Required columns: " + ", ".join(FEATURES + [TARGET]))
st.subheader("1. Dataset overview")
st.write(f"Rows: **{data.shape[0]}** · Columns: **{data.shape[1]}**")
st.dataframe(data.head(10), use_container_width=True)

missing = data.isna().sum()
c1, c2, c3 = st.columns(3)
c1.metric("Rows", f"{len(data):,}")
c2.metric("Columns", len(data.columns))
c3.metric("Missing cells", int(missing.sum()))

required = FEATURES + [TARGET]
missing_cols = [c for c in required if c not in data.columns]
if missing_cols:
    st.error("Missing required columns: " + ", ".join(missing_cols))
    st.stop()

clean = data[required].copy()
for col in required:
    clean[col] = pd.to_numeric(clean[col], errors="coerce")
clean = clean.dropna()
clean = clean.replace([np.inf, -np.inf], np.nan).dropna()

if len(clean) < 20:
    st.error("At least 20 complete numeric rows are required to train the model.")
    st.stop()

st.subheader("2. Exploratory data analysis")
left, right = st.columns(2)
with left:
    st.markdown("**Final score distribution**")
    fig, ax = plt.subplots()
    sns.histplot(clean[TARGET], kde=True, ax=ax)
    ax.set_xlabel("Final score")
    st.pyplot(fig)
    plt.close(fig)
with right:
    st.markdown("**Correlation heatmap**")
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(clean.corr(numeric_only=True), annot=True, cmap="Blues", fmt=".2f", ax=ax)
    st.pyplot(fig)
    plt.close(fig)

st.markdown("**Average final score by study hours**")
fig, ax = plt.subplots()
sns.regplot(data=clean, x="study_hours", y=TARGET, scatter_kws={"alpha": 0.45}, ax=ax)
st.pyplot(fig)
plt.close(fig)

st.subheader("3. Machine learning model")
X = clean[FEATURES]
y = clean[TARGET]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
model = RandomForestRegressor(n_estimators=250, random_state=42, min_samples_leaf=2)
model.fit(X_train, y_train)
pred = model.predict(X_test)
mae = mean_absolute_error(y_test, pred)
rmse = np.sqrt(mean_squared_error(y_test, pred))
r2 = r2_score(y_test, pred)

m1, m2, m3 = st.columns(3)
m1.metric("Mean Absolute Error", f"{mae:.2f}")
m2.metric("Root Mean Squared Error", f"{rmse:.2f}")
m3.metric("R² score", f"{r2:.3f}")

fi = pd.Series(model.feature_importances_, index=FEATURES).sort_values()
fig, ax = plt.subplots()
fi.plot(kind="barh", ax=ax, title="Feature importance")
ax.set_xlabel("Importance")
st.pyplot(fig)
plt.close(fig)

st.subheader("4. Predict a student's final score")
with st.form("prediction_form"):
    a, b, c = st.columns(3)
    study_hours = a.number_input("Study hours per day", 0.0, 16.0, 4.0, 0.5)
    attendance = b.number_input("Attendance (%)", 0.0, 100.0, 80.0, 1.0)
    previous_score = c.number_input("Previous score (%)", 0.0, 100.0, 65.0, 1.0)
    d, e, f = st.columns(3)
    assignments = d.number_input("Assignments completed (0–10)", 0, 10, 7)
    sleep = e.number_input("Sleep hours per day", 0.0, 16.0, 7.0, 0.5)
    extracurricular = f.selectbox("Participates in extracurricular activities?", [0, 1],
                                   format_func=lambda x: "Yes" if x == 1 else "No")
    submitted = st.form_submit_button("Predict final score")
if submitted:
    new_student = pd.DataFrame([{
        "study_hours": study_hours, "attendance": attendance,
        "previous_score": previous_score, "assignments_completed": assignments,
        "sleep_hours": sleep, "extracurricular": extracurricular
    }])
    score = float(np.clip(model.predict(new_student)[0], 0, 100))
    st.success(f"Estimated final score: **{score:.1f}/100**")
    if score >= 75:
        st.info("Model estimate indicates a strong performance range.")
    elif score >= 50:
        st.info("Model estimate indicates a moderate performance range.")
    else:
        st.warning("Model estimate indicates that additional academic support may help.")

st.caption("Note: This is an educational demonstration using a sample dataset. Predictions are estimates, not decisions about real students.")
