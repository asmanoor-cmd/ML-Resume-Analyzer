"""Preprocessing utilities aligned with the training notebook pipeline."""

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd

from config import (
    EDUCATION_CATEGORIES,
    EDUCATION_ENCODING,
    ENCODER_PATH,
    FEATURE_ORDER,
    FIELD_BOUNDS,
    SCALER_PATH,
)


@lru_cache(maxsize=1)
def load_scaler(scaler_path: Path = SCALER_PATH):
    """Load the saved StandardScaler fitted during training."""
    if not scaler_path.exists():
        raise FileNotFoundError(
            f"Scaler artifact not found at '{scaler_path}'. Ensure models/scaler.pkl exists."
        )
    return joblib.load(scaler_path)


@lru_cache(maxsize=1)
def load_education_encoder(encoder_path: Path = ENCODER_PATH):
    """Load the saved LabelEncoder for education_level."""
    if not encoder_path.exists():
        raise FileNotFoundError(
            f"Education encoder artifact not found at '{encoder_path}'."
        )
    return joblib.load(encoder_path)


def encode_education(education_level: str, encoder=None) -> int:
    """Encode an education category using the saved LabelEncoder."""
    if education_level not in EDUCATION_CATEGORIES:
        raise ValueError(
            f"Unsupported education_level '{education_level}'. "
            f"Choose from: {', '.join(EDUCATION_CATEGORIES)}."
        )
    enc = encoder if encoder is not None else load_education_encoder()
    encoded = int(enc.transform([education_level])[0])
    expected = EDUCATION_ENCODING.get(education_level)
    if expected is not None and encoded != expected:
        raise ValueError(
            f"Education encoding mismatch for '{education_level}': "
            f"got {encoded}, expected {expected}."
        )
    return encoded


def validate_candidate_inputs(values: Dict[str, Any]) -> List[str]:
    """Validate candidate feature values before preprocessing and inference."""
    errors: List[str] = []

    for feature in FEATURE_ORDER:
        if feature not in values or values[feature] is None:
            errors.append(f"Missing required feature: '{feature}'.")

    if errors:
        return errors

    edu = values["education_level"]
    if edu not in EDUCATION_CATEGORIES:
        errors.append(
            f"Invalid education level '{edu}'. Must be one of {', '.join(EDUCATION_CATEGORIES)}."
        )

    numeric_fields = [
        "years_experience",
        "skills_match_score",
        "project_count",
        "resume_length",
        "github_activity",
    ]
    for field in numeric_fields:
        val = values[field]
        try:
            num = float(val)
        except (TypeError, ValueError):
            errors.append(f"'{field}' must be a valid number.")
            continue

        if np.isnan(num) or np.isinf(num):
            errors.append(f"'{field}' must be a finite number.")
            continue

        low, high = FIELD_BOUNDS[field]
        if not (low <= num <= high):
            errors.append(f"'{field}' must be between {low} and {high} (got {num}).")

    return errors


def prepare_feature_dataframe(values: Dict[str, Any], encoder=None) -> pd.DataFrame:
    """Assemble a single-row DataFrame in the exact training feature order."""
    encoded_education = encode_education(values["education_level"], encoder=encoder)
    row = {
        "years_experience": int(round(float(values["years_experience"]))),
        "skills_match_score": float(values["skills_match_score"]),
        "education_level": encoded_education,
        "project_count": int(round(float(values["project_count"]))),
        "resume_length": int(round(float(values["resume_length"]))),
        "github_activity": int(round(float(values["github_activity"]))),
    }
    return pd.DataFrame([row], columns=FEATURE_ORDER)


def preprocess_features(values: Dict[str, Any], scaler=None, encoder=None):
    """Validate, encode, assemble, and scale candidate features."""
    errors = validate_candidate_inputs(values)
    if errors:
        raise ValueError(" ".join(errors))

    features_df = prepare_feature_dataframe(values, encoder=encoder)
    sc = scaler if scaler is not None else load_scaler()
    scaled_array = sc.transform(features_df)
    return features_df, scaled_array
