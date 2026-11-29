
import pandas as pd
import numpy as np
import pytest

from pathlib import Path
from src.prediction import predict_car_price


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR / "data" / "processed" / "used_cars_cleaned.csv"
)


# ==========================================
# FIXTURE: PREPARE A REAL VEHICLE
# ==========================================

@pytest.fixture(scope="module")
def vehicle_data():

    df = pd.read_csv(DATA_PATH)

    sample = df.iloc[0].copy()

    brand = sample["name"].split()[0]

    brand_mapping = {
        "Land": "Land Rover",
        "Ashok": "Ashok Leyland"
    }

    brand = brand_mapping.get(brand, brand)

    vehicle = sample.drop(
        labels=["name", "selling_price"]
    ).to_dict()

    vehicle["brand"] = brand

    return vehicle


# ==========================================
# TEST 1: VALID PREDICTION
# ==========================================

def test_predict_car_price_returns_valid_prediction(vehicle_data):

    predicted_price = predict_car_price(vehicle_data)

    assert isinstance(predicted_price, (int, float, np.number))

    assert np.isfinite(predicted_price)

    assert predicted_price > 0


# ==========================================
# TEST 2: MISSING VEHICLE FEATURE
# ==========================================

def test_missing_brand_raises_error(vehicle_data):

    invalid_vehicle = vehicle_data.copy()

    del invalid_vehicle["brand"]

    with pytest.raises(ValueError, match="Missing vehicle features"):
        predict_car_price(invalid_vehicle)


# ==========================================
# TEST 3: NEGATIVE KILOMETRES
# ==========================================

def test_negative_kilometres_raises_error(vehicle_data):

    invalid_vehicle = vehicle_data.copy()

    invalid_vehicle["km_driven"] = -500

    with pytest.raises(ValueError, match="km_driven cannot be negative"):
        predict_car_price(invalid_vehicle)


# ==========================================
# TEST 4: INVALID NUMERICAL INPUT
# ==========================================

def test_invalid_engine_raises_error(vehicle_data):

    invalid_vehicle = vehicle_data.copy()

    invalid_vehicle["engine"] = "invalid"

    with pytest.raises(ValueError, match="engine must be a valid number"):
        predict_car_price(invalid_vehicle)


# ==========================================
# TEST 5: FUTURE VEHICLE YEAR
# ==========================================

def test_future_year_raises_error(vehicle_data):

    invalid_vehicle = vehicle_data.copy()

    invalid_vehicle["year"] = pd.Timestamp.now().year + 5

    with pytest.raises(ValueError, match="Vehicle year cannot be in the future"):
        predict_car_price(invalid_vehicle)


# ==========================================
# TEST 6: INVALID FUEL TYPE
# ==========================================

def test_invalid_fuel_raises_error(vehicle_data):

    invalid_vehicle = vehicle_data.copy()

    invalid_vehicle["fuel"] = "Nuclear"

    with pytest.raises(ValueError, match="Invalid fuel"):
        predict_car_price(invalid_vehicle)


# ==========================================
# TEST 7: INVALID TRANSMISSION
# ==========================================

def test_invalid_transmission_raises_error(vehicle_data):

    invalid_vehicle = vehicle_data.copy()

    invalid_vehicle["transmission"] = "Telepathic"

    with pytest.raises(ValueError, match="Invalid transmission"):
        predict_car_price(invalid_vehicle)


# ==========================================
# TEST 8: INVALID SELLER TYPE
# ==========================================

def test_invalid_seller_type_raises_error(vehicle_data):

    invalid_vehicle = vehicle_data.copy()

    invalid_vehicle["seller_type"] = "Unknown Seller"

    with pytest.raises(ValueError, match="Invalid seller_type"):
        predict_car_price(invalid_vehicle)


def test_non_dictionary_input_raises_error():
    with pytest.raises(TypeError, match="Vehicle data must be provided as a dictionary"):
        predict_car_price([])


def test_empty_brand_raises_error(vehicle_data):
    invalid_vehicle = vehicle_data.copy()
    invalid_vehicle["brand"] = ""

    with pytest.raises(ValueError, match="brand must be a non-empty string"):
        predict_car_price(invalid_vehicle)


def test_non_string_brand_raises_error(vehicle_data):
    invalid_vehicle = vehicle_data.copy()
    invalid_vehicle["brand"] = 123

    with pytest.raises(ValueError, match="brand must be a non-empty string"):
        predict_car_price(invalid_vehicle)


def test_infinite_engine_raises_error(vehicle_data):
    invalid_vehicle = vehicle_data.copy()
    invalid_vehicle["engine"] = float("inf")

    with pytest.raises(ValueError, match="engine must be finite"):
        predict_car_price(invalid_vehicle)


def test_fractional_year_raises_error(vehicle_data):
    invalid_vehicle = vehicle_data.copy()
    invalid_vehicle["year"] = 2020.5

    with pytest.raises(ValueError, match="Year must be a whole number"):
        predict_car_price(invalid_vehicle)


def test_zero_year_raises_error(vehicle_data):
    invalid_vehicle = vehicle_data.copy()
    invalid_vehicle["year"] = 0

    with pytest.raises(ValueError, match="Vehicle year must be greater than zero"):
        predict_car_price(invalid_vehicle)


def test_fractional_seats_raises_error(vehicle_data):
    invalid_vehicle = vehicle_data.copy()
    invalid_vehicle["seats"] = 5.5

    with pytest.raises(ValueError, match="Seats must be a whole number"):
        predict_car_price(invalid_vehicle)


def test_zero_seats_raises_error(vehicle_data):
    invalid_vehicle = vehicle_data.copy()
    invalid_vehicle["seats"] = 0

    with pytest.raises(ValueError, match="Seats must be greater than zero"):
        predict_car_price(invalid_vehicle)


def test_non_dictionary_input_raises_error():
    with pytest.raises(TypeError, match="Vehicle data must be provided as a dictionary"):
        predict_car_price([])


def test_empty_brand_raises_error(vehicle_data):
    invalid_vehicle = vehicle_data.copy()
    invalid_vehicle["brand"] = ""

    with pytest.raises(ValueError, match="brand must be a non-empty string"):
        predict_car_price(invalid_vehicle)


def test_non_string_brand_raises_error(vehicle_data):
    invalid_vehicle = vehicle_data.copy()
    invalid_vehicle["brand"] = 123

    with pytest.raises(ValueError, match="brand must be a non-empty string"):
        predict_car_price(invalid_vehicle)


def test_infinite_engine_raises_error(vehicle_data):
    invalid_vehicle = vehicle_data.copy()
    invalid_vehicle["engine"] = float("inf")

    with pytest.raises(ValueError, match="engine must be finite"):
        predict_car_price(invalid_vehicle)


def test_fractional_year_raises_error(vehicle_data):
    invalid_vehicle = vehicle_data.copy()
    invalid_vehicle["year"] = 2020.5

    with pytest.raises(ValueError, match="Year must be a whole number"):
        predict_car_price(invalid_vehicle)


def test_zero_year_raises_error(vehicle_data):
    invalid_vehicle = vehicle_data.copy()
    invalid_vehicle["year"] = 0

    with pytest.raises(ValueError, match="Vehicle year must be greater than zero"):
        predict_car_price(invalid_vehicle)


def test_fractional_seats_raises_error(vehicle_data):
    invalid_vehicle = vehicle_data.copy()
    invalid_vehicle["seats"] = 5.5

    with pytest.raises(ValueError, match="Seats must be a whole number"):
        predict_car_price(invalid_vehicle)


def test_zero_seats_raises_error(vehicle_data):
    invalid_vehicle = vehicle_data.copy()
    invalid_vehicle["seats"] = 0

    with pytest.raises(ValueError, match="Seats must be greater than zero"):
        predict_car_price(invalid_vehicle)

from src.prediction import validate_vehicle_data


def test_validate_vehicle_data_missing_features():
    with pytest.raises(ValueError, match="Missing vehicle features"):
        validate_vehicle_data({})


def test_invalid_numeric_string_raises_error(vehicle_data):
    invalid_vehicle = vehicle_data.copy()
    invalid_vehicle["engine"] = "not-a-number"

    with pytest.raises(ValueError, match="engine must be a valid number"):
        predict_car_price(invalid_vehicle)
