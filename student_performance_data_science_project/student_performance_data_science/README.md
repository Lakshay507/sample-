# Student Performance Analytics & Prediction

A college-level Data Science project built with Python, Pandas, Seaborn, Scikit-learn and Streamlit.

## Features
- Upload a CSV dataset or use the included sample data.
- Basic data quality checks and cleaning.
- Exploratory data analysis (score distribution, correlations and study-hours relationship).
- Random Forest regression model with MAE, RMSE and R² metrics.
- Feature-importance chart.
- Interactive prediction form.

## Run locally
1. Install Python 3.10 or newer.
2. Open this folder in VS Code.
3. Create and activate a virtual environment (optional but recommended).
4. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

5. Run:

   ```bash
   streamlit run app.py
   ```

## Deploy on Streamlit Community Cloud
1. Create a GitHub repository and upload `app.py`, `requirements.txt`, and `sample_student_data.csv`.
2. Sign in to Streamlit Community Cloud with GitHub.
3. Choose **Create app**, select your repository and branch, and set the main file path to `app.py`.
4. Deploy. Streamlit installs packages from `requirements.txt`.

## CSV format
Your uploaded CSV must contain these numeric columns:
- `study_hours`
- `attendance`
- `previous_score`
- `assignments_completed`
- `sleep_hours`
- `extracurricular` (0 = No, 1 = Yes)
- `final_score` (target column)

The included sample dataset is synthetic and intended for learning/demo purposes. For real research, use a suitable, permissioned dataset and document its source.

## Important
The model demonstrates regression and is not validated for real-world academic decisions. Do not use predictions to grade, rank or make consequential decisions about students.
