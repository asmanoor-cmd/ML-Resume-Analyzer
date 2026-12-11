"""Model loading, prediction pipeline, and downloadable screening report generation."""

from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict
import warnings

import joblib
import pandas as pd

from config import FEATURE_LABELS, FEATURE_ORDER, MODEL_PATH
from utils.preprocessing import (
    encode_education,
    load_education_encoder,
    load_scaler,
    preprocess_features,
)


@lru_cache(maxsize=1)
def load_model(model_path: Path = MODEL_PATH):
    """Load the saved trained XGBoost classifier."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model artifact not found at '{model_path}'. Ensure models/resume_model.pkl exists."
        )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return joblib.load(model_path)


def get_feature_importances() -> pd.DataFrame:
    """Return sorted feature importances from the actual loaded XGBoost model."""
    model = load_model()
    importances = getattr(model, "feature_importances_", None)
    if importances is None:
        return pd.DataFrame(columns=["Feature", "Label", "Importance"])

    rows = [
        {
            "Feature": feat,
            "Label": FEATURE_LABELS.get(feat, feat),
            "Importance": float(imp),
        }
        for feat, imp in zip(FEATURE_ORDER, importances)
    ]
    return pd.DataFrame(rows).sort_values("Importance", ascending=False).reset_index(drop=True)


def predict_candidate(candidate_inputs: Dict[str, Any]) -> Dict[str, Any]:
    """Run preprocessing, StandardScaler transform, and XGBoost inference."""
    model = load_model()
    scaler = load_scaler()
    encoder = load_education_encoder()

    features_df, scaled_array = preprocess_features(
        candidate_inputs,
        scaler=scaler,
        encoder=encoder,
    )

    prediction_int = int(model.predict(scaled_array)[0])
    is_shortlisted = prediction_int == 1
    prediction_label = "Likely Shortlisted" if is_shortlisted else "Not Likely Shortlisted"

    prob_shortlisted = None
    prob_not_shortlisted = None
    prediction_confidence = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(scaled_array)[0]
        prob_not_shortlisted = float(proba[0])
        prob_shortlisted = float(proba[1])
        prediction_confidence = prob_shortlisted if is_shortlisted else prob_not_shortlisted

    encoded_edu = encode_education(candidate_inputs["education_level"], encoder=encoder)

    return {
        "prediction": prediction_int,
        "is_shortlisted": is_shortlisted,
        "prediction_label": prediction_label,
        "probability_shortlisted": prob_shortlisted,
        "probability_not_shortlisted": prob_not_shortlisted,
        "prediction_confidence": prediction_confidence,
        "encoded_education": encoded_edu,
        "features_df": features_df,
        "scaled_values": scaled_array[0].tolist(),
        "feature_importances": get_feature_importances(),
    }


def generate_analysis_report(
    candidate_name: str,
    candidate_inputs: Dict[str, Any],
    prediction_result: Dict[str, Any],
    analysis_date: str = "",
) -> str:
    """Create a downloadable Markdown screening summary for company review."""
    timestamp = analysis_date or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    prob_yes = prediction_result.get("probability_shortlisted")
    prob_no = prediction_result.get("probability_not_shortlisted")
    confidence = prediction_result.get("prediction_confidence")

    if prob_yes is not None and prob_no is not None and confidence is not None:
        prob_section = (
            f"- **Prediction Confidence (Model Probability):** {confidence * 100:.2f}%\n"
            f"- **Likely Shortlisted Probability:** {prob_yes * 100:.2f}%\n"
            f"- **Not Likely Shortlisted Probability:** {prob_no * 100:.2f}%\n"
        )
    else:
        prob_section = "- **Prediction Confidence:** Not available\n"

    return f"""# Candidate Resume Screening Report

**Generated:** {timestamp}  
**Candidate Name:** {candidate_name or "Not Specified"}  

---

## 1. Screening Prediction

- **Predicted Status:** **{prediction_result['prediction_label']}**
{prob_section}
---

## 2. Candidate Profile Details

| Feature | Entered Value |
| :--- | :--- |
| Years of Experience | {candidate_inputs['years_experience']} years |
| Skills Match Score | {candidate_inputs['skills_match_score']}% |
| Education Level | {candidate_inputs['education_level']} (Encoded: {prediction_result['encoded_education']}) |
| Project Count | {candidate_inputs['project_count']} |
| Resume Length | {candidate_inputs['resume_length']} words |
| GitHub Activity | {candidate_inputs['github_activity']} contributions |

---

## 3. Model Information & Notice

- **Model:** Tuned XGBoost Classifier (`learning_rate=0.1, max_depth=3, n_estimators=100, subsample=0.8`) with `StandardScaler`
- **Note:** This result is a machine-learning decision-support estimate trained on historical candidate screening data, not a final hiring decision.
"""
