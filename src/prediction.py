import joblib
import pandas as pd
import numpy as np

from pathlib import Path


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "gradient_boosting_pipeline.joblib"


# ==========================================
# FEATURE CONFIGURATION
# ==========================================

FEATURE_COLUMNS = [
    "year",
    "km_driven",
    "mileage",
    "engine",
    "max_power",
    "torque",
    "seats",
    "brand",
    "fuel",
    "seller_type",
    "transmission",
    "owner",
]

NUMERICAL_FEATURES = [
    "year",
    "km_driven",
    "mileage",
    "engine",
    "max_power",
    "torque",
    "seats",
]

CATEGORICAL_FEATURES = [
    "brand",
    "fuel",
    "seller_type",
    "transmission",
    "owner",
]


# ==========================================
# INPUT LIMITS
# ==========================================

# Broad application guardrails for the vehicle types represented by this
# training dataset. Values outside these limits are rejected rather than
# silently extrapolated by the model.
NUMERIC_RANGES = {
    "year": (1983, 2020),
    "km_driven": (0, 1_000_000),
    "mileage": (1, 60),
    "engine": (500, 8000),
    "max_power": (10, 1500),
    "torque": (20, 2000),
    "seats": (2, 10),
}


# ==========================================
# BRAND NORMALIZATION
# ==========================================

BRAND_MAPPING = {
    "Land": "Land Rover",
    "Ashok": "Ashok Leyland",
}


# ==========================================
# LOAD TRAINED MODEL
# ==========================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Trained model not found: {MODEL_PATH}"
    )

model = joblib.load(MODEL_PATH)


# ==========================================
# EXTRACT VALID CATEGORIES
# ==========================================

categorical_encoder = (
    model.named_steps["preprocessor"]
    .named_transformers_["categorical"]
    .named_steps["encoder"]
)

VALID_CATEGORIES = {
    feature: set(categories)
    for feature, categories in zip(
        CATEGORICAL_FEATURES,
        categorical_encoder.categories_,
    )
}


# ==========================================
# INPUT VALIDATION
# ==========================================

def validate_vehicle_data(vehicle_data):
    """Validate and normalize the 12 model input features."""

    if not isinstance(vehicle_data, dict):
        raise TypeError(
            "Vehicle data must be provided as a dictionary."
        )

    # Work on a copy so validation does not mutate the caller's dictionary.
    vehicle_data = vehicle_data.copy()

    # Check required features before accessing any individual field.
    missing_features = [
        feature
        for feature in FEATURE_COLUMNS
        if feature not in vehicle_data
    ]

    if missing_features:
        raise ValueError(
            f"Missing vehicle features: {missing_features}"
        )

    # Validate categorical features.
    for feature in CATEGORICAL_FEATURES:
        value = vehicle_data[feature]

        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"{feature} must be a non-empty string."
            )

        value = value.strip()

        if value not in VALID_CATEGORIES[feature]:
            raise ValueError(
                f"Invalid {feature}: '{value}'. "
                f"Valid options: {sorted(VALID_CATEGORIES[feature])}"
            )

        vehicle_data[feature] = value

    # Convert and validate numerical features.
    numeric_values = {}

    for feature in NUMERICAL_FEATURES:
        value = vehicle_data[feature]

        # bool is a subclass of int in Python, so reject it explicitly.
        if isinstance(value, (bool, np.bool_)):
            raise ValueError(
                f"{feature} must be a valid number."
            )

        try:
            numeric_value = float(value)
        except (TypeError, ValueError, OverflowError):
            raise ValueError(
                f"{feature} must be a valid number."
            ) from None

        if not np.isfinite(numeric_value):
            raise ValueError(
                f"{feature} must be finite."
            )

        if numeric_value < 0:
            raise ValueError(
                f"{feature} cannot be negative."
            )

        # Whole-number and positive-value checks must happen BEFORE the
        # configured range check so callers receive the most useful error.
        if feature == "year":
            if not numeric_value.is_integer():
                raise ValueError(
                    "Year must be a whole number."
                )

            if numeric_value <= 0:
                raise ValueError(
                    "Vehicle year must be greater than zero."
                )

            # Preserve the specific future-year validation message.
            if numeric_value > pd.Timestamp.now().year:
                raise ValueError(
                    "Vehicle year cannot be in the future."
                )

        if feature == "seats":
            if not numeric_value.is_integer():
                raise ValueError(
                    "Seats must be a whole number."
                )

            if numeric_value <= 0:
                raise ValueError(
                    "Seats must be greater than zero."
                )

        min_allowed, max_allowed = NUMERIC_RANGES[feature]

        if not min_allowed <= numeric_value <= max_allowed:
            raise ValueError(
                f"{feature} must be between "
                f"{min_allowed} and {max_allowed}."
            )

        numeric_values[feature] = numeric_value

    # Store normalized numeric values as floats. The model pipeline accepts
    # these numeric values and performs its own preprocessing.
    vehicle_data.update(numeric_values)

    return vehicle_data


# ==========================================
# CAR PRICE PREDICTION FUNCTION
# ==========================================

def predict_car_price(vehicle_data):
    """Return a validated used-car price estimate from the trained pipeline."""

    if not isinstance(vehicle_data, dict):
        raise TypeError(
            "Vehicle data must be provided as a dictionary."
        )

    # Work on a copy so prediction never mutates the caller's dictionary.
    vehicle_data = vehicle_data.copy()

    # Check required features before brand normalization.
    missing_features = [
        feature
        for feature in FEATURE_COLUMNS
        if feature not in vehicle_data
    ]

    if missing_features:
        raise ValueError(
            f"Missing vehicle features: {missing_features}"
        )

    # Normalize abbreviated brand names exactly as during training.
    brand = vehicle_data["brand"]

    if isinstance(brand, str):
        normalized_brand = brand.strip()
        vehicle_data["brand"] = BRAND_MAPPING.get(
            normalized_brand,
            normalized_brand,
        )

    vehicle_data = validate_vehicle_data(vehicle_data)

    input_df = pd.DataFrame(
        [vehicle_data],
        columns=FEATURE_COLUMNS,
    )

    prediction = model.predict(input_df)[0]

    if not np.isfinite(prediction):
        raise ValueError(
            "The model returned a non-finite price."
        )

    return round(float(prediction), 2)
