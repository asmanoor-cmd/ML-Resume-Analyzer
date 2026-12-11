# ML-Based Resume Screening System

A beginner-friendly, traditional Machine Learning web application built with **Streamlit**, **Scikit-learn**, **XGBoost**, and **Plotly** to help companies screen candidates and predict whether an applicant is **Likely Shortlisted** or **Not Likely Shortlisted**.

---

## 1. Project Overview

- **Objective**: Reduce manual resume screening effort by predicting candidate shortlisting likelihood from six structured candidate features.
- **ML Approach**: Traditional supervised binary classification using the pre-trained **XGBoost** classifier (`models/resume_model.pkl`), **StandardScaler** (`models/scaler.pkl`), and **LabelEncoder** (`models/education_encoder.pkl`) from `ML Resume Analyzer .ipynb`.
- **Target Variable**: `shortlisted` (`No -> 0` / **Not Likely Shortlisted**, `Yes -> 1` / **Likely Shortlisted**).

---

## 2. Dataset & Model Pipeline Summary (from `ML Resume Analyzer .ipynb`)

- **Dataset**: `ai_resume_screening.csv` (`30,000` rows, `7` columns, `0` missing values, `0` duplicates). *(Note: the raw CSV is not stored in this repository; the serialized model, scaler, and encoder from the notebook are included in `models/`.)*
- **Input Features (6)**:
  1. `years_experience` (`int64`, range `0–15`)
  2. `skills_match_score` (`float64`, range `0.5–100.0`)
  3. `education_level` (`object`: `Bachelors -> 0`, `High School -> 1`, `Masters -> 2`, `PhD -> 3`)
  4. `project_count` (`int64`, range `0–25`)
  5. `resume_length` (`int64`, range `150–900` words)
  6. `github_activity` (`int64`, range `0–842`)
- **Train / Test Split**: `80%` train (`24,000` rows) / `20%` test (`6,000` rows), stratified with `random_state=42`.
- **Tuned XGBoost Test Metrics** (`learning_rate=0.1, max_depth=3, n_estimators=100, subsample=0.8`):
  - **Accuracy**: `90.67%`
  - **Precision**: `92.75%`
  - **Recall**: `93.99%`
  - **F1 Score**: `0.9337`
  - **Confusion Matrix**: `[[1499, 308], [252, 3941]]`

> **Preprocessing Note:** In the original notebook (`ML Resume Analyzer .ipynb`), `StandardScaler` was fit prior to `train_test_split`. If you retrain from the raw CSV in the future, fit `StandardScaler` and `LabelEncoder` inside a Scikit-learn `Pipeline` on `x_train` only to prevent data leakage.

---

## 3. Project Structure

```text
ML Resume Analyzer Projecct/
├── .streamlit/
│   └── config.toml               # Dark black & deep purple Streamlit theme settings
├── assets/
│   └── logo.png                  # Application logo
├── models/
│   ├── resume_model.pkl          # Trained tuned XGBClassifier
│   ├── scaler.pkl                # Fitted StandardScaler
│   └── education_encoder.pkl     # Fitted LabelEncoder for education_level
├── utils/
│   ├── __init__.py               # Package marker
│   ├── preprocessing.py          # Input validation, encoding, and StandardScaler transform
│   ├── prediction.py             # Model loading, XGBoost inference, and report generation
│   └── ui.py                     # Dark black & purple CSS styling and Plotly chart theming
├── ML Resume Analyzer .ipynb     # Original EDA, training, CV, and tuning notebook
├── app.py                        # Main Streamlit candidate screening application
├── config.py                     # Feature order, bounds, and verified notebook benchmarks
├── requirements.txt              # Python package dependencies
└── README.md                     # Project documentation
```

---

## 4. Running Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```
