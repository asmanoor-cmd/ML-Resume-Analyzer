"""Central configuration, model metadata, and notebook benchmarks for ML Resume Screening System."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
ASSETS_DIR = BASE_DIR / "assets"

MODEL_PATH = MODELS_DIR / "resume_model.pkl"
SCALER_PATH = MODELS_DIR / "scaler.pkl"
ENCODER_PATH = MODELS_DIR / "education_encoder.pkl"
LOGO_PATH = ASSETS_DIR / "logo.png"

APP_NAME = "ML Resume Screening System"
APP_SUBTITLE = "Traditional ML Candidate Shortlisting & Profile Evaluation"

# Exact feature order used when StandardScaler and XGBClassifier were fit in the notebook
FEATURE_ORDER = [
    "years_experience",
    "skills_match_score",
    "education_level",
    "project_count",
    "resume_length",
    "github_activity",
]

FEATURE_LABELS = {
    "years_experience": "Years of Experience",
    "skills_match_score": "Skills Match Score (%)",
    "education_level": "Education Level",
    "project_count": "Project Count",
    "resume_length": "Resume Length (words)",
    "github_activity": "GitHub Activity (contributions)",
}

# LabelEncoder fit alphabetically in ML Resume Analyzer .ipynb:
# Bachelors=0, High School=1, Masters=2, PhD=3
EDUCATION_CATEGORIES = ["High School", "Bachelors", "Masters", "PhD"]
EDUCATION_ENCODING = {
    "Bachelors": 0,
    "High School": 1,
    "Masters": 2,
    "PhD": 3,
}

# Input bounds for UI widgets and validation
FIELD_BOUNDS = {
    "years_experience": (0, 40),
    "skills_match_score": (0.0, 100.0),
    "project_count": (0, 60),
    "resume_length": (1, 5000),
    "github_activity": (0, 5000),
}

# Actual dataset & evaluation results observed in ML Resume Analyzer .ipynb
DATASET_INFO = {
    "filename": "ai_resume_screening.csv",
    "rows": 30000,
    "columns": 7,
    "missing_values": 0,
    "duplicate_rows": 0,
    "train_size": 24000,
    "test_size": 6000,
    "split_ratio": "80% Train / 20% Test (stratified, random_state=42)",
    "target_column": "shortlisted (No -> 0, Yes -> 1)",
    "test_support_no": 1807,
    "test_support_yes": 4193,
}

DATASET_FEATURE_SUMMARY = [
    {"Feature": "years_experience", "Mean": 7.51, "Std": 4.62, "Min": 0.0, "Median": 7.0, "Max": 15.0},
    {"Feature": "skills_match_score", "Mean": 73.68, "Std": 16.77, "Min": 0.5, "Median": 74.3, "Max": 100.0},
    {"Feature": "project_count", "Mean": 10.65, "Std": 4.63, "Min": 0.0, "Median": 10.0, "Max": 25.0},
    {"Feature": "resume_length", "Mean": 572.58, "Std": 178.71, "Min": 150.0, "Median": 574.0, "Max": 900.0},
    {"Feature": "github_activity", "Mean": 325.26, "Std": 159.95, "Min": 0.0, "Median": 321.0, "Max": 842.0},
]

MODEL_COMPARISON_RESULTS = [
    {"Model": "SVM", "Accuracy": 0.905333, "Precision": 0.925569, "Recall": 0.940138, "F1 Score": 0.932797},
    {"Model": "Logistic Regression", "Accuracy": 0.902667, "Precision": 0.927303, "Recall": 0.933938, "F1 Score": 0.930608},
    {"Model": "XGBoost (Default)", "Accuracy": 0.900167, "Precision": 0.920843, "Recall": 0.937753, "F1 Score": 0.929221},
    {"Model": "Random Forest", "Accuracy": 0.900000, "Precision": 0.922011, "Recall": 0.936084, "F1 Score": 0.928994},
    {"Model": "KNN", "Accuracy": 0.895167, "Precision": 0.921078, "Recall": 0.929645, "F1 Score": 0.925341},
    {"Model": "Decision Tree", "Accuracy": 0.861833, "Precision": 0.900095, "Recall": 0.902456, "F1 Score": 0.901274},
]

CV_COMPARISON_RESULTS = [
    {"Model": "SVM", "Mean F1 Score": 0.934548, "Std F1 Score": 0.002774},
    {"Model": "Logistic Regression", "Mean F1 Score": 0.932420, "Std F1 Score": 0.003083},
    {"Model": "Random Forest", "Mean F1 Score": 0.931123, "Std F1 Score": 0.003023},
    {"Model": "XGBoost (Default)", "Mean F1 Score": 0.929745, "Std F1 Score": 0.003087},
    {"Model": "KNN", "Mean F1 Score": 0.923759, "Std F1 Score": 0.001796},
    {"Model": "Decision Tree", "Mean F1 Score": 0.903343, "Std F1 Score": 0.003277},
]

TUNED_XGBOOST_METRICS = {
    "best_params": {
        "learning_rate": 0.1,
        "max_depth": 3,
        "n_estimators": 100,
        "subsample": 0.8,
    },
    "cv_best_f1": 0.936066,
    "test_accuracy": 0.906667,
    "test_precision": 0.927512,
    "test_recall": 0.939900,
    "test_f1": 0.933665,
    "confusion_matrix": [[1499, 308], [252, 3941]],
    "total_test_predictions": 6000,
    "total_errors": 560,
    "error_rate": 0.093333,
    "false_positives": 308,
    "false_negatives": 252,
    "classification_report": [
        {"Class": "No (0)", "Precision": 0.86, "Recall": 0.83, "F1-Score": 0.84, "Support": 1807},
        {"Class": "Yes (1)", "Precision": 0.93, "Recall": 0.94, "F1-Score": 0.93, "Support": 4193},
    ],
}
