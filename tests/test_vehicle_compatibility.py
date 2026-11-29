import pandas as pd
import pytest

from src.vehicle_compatibility import (
    add_vehicle_identity_columns,
    get_available_brands,
    get_available_models,
    get_available_years,
    get_available_fuels,
    get_available_transmissions,
    get_compatible_rows,
    get_fixed_specs,
    validate_vehicle_selection,
)


@pytest.fixture
def sample_data():
    return pd.DataFrame(
        [
            {
                "name": "BMW 3 Series 320d Luxury Line",
                "year": 2017,
                "fuel": "Diesel",
                "transmission": "Automatic",
                "seats": 5,
                "mileage": 22.69,
                "engine": 1995,
                "max_power": 190.0,
                "torque": 400.0,
            },
            {
                "name": "BMW 3 Series 320d Luxury Line",
                "year": 2017,
                "fuel": "Diesel",
                "transmission": "Automatic",
                "seats": 5,
                "mileage": 22.69,
                "engine": 1995,
                "max_power": 190.0,
                "torque": 400.0,
            },
            {
                "name": "BMW X1 sDrive20i xLine",
                "year": 2016,
                "fuel": "Petrol",
                "transmission": "Automatic",
                "seats": 5,
                "mileage": 15.71,
                "engine": 1998,
                "max_power": 189.0,
                "torque": 280.0,
            },
            {
                "name": "Maruti Swift VXI",
                "year": 2018,
                "fuel": "Petrol",
                "transmission": "Manual",
                "seats": 5,
                "mileage": 22.0,
                "engine": 1197,
                "max_power": 81.0,
                "torque": 113.0,
            },
        ]
    )


def test_brand_and_model_options_are_dataset_driven(sample_data):
    data = add_vehicle_identity_columns(sample_data)
    assert get_available_brands(data) == ["BMW", "Maruti"]
    assert get_available_models(data, "BMW") == [
        "3 Series 320d Luxury Line",
        "X1 sDrive20i xLine",
    ]


def test_year_options_are_limited_to_selected_variant(sample_data):
    data = add_vehicle_identity_columns(sample_data)
    assert get_available_years(data, "BMW", "3 Series 320d Luxury Line") == [2017]


def test_fuel_and_transmission_options_are_compatible(sample_data):
    data = add_vehicle_identity_columns(sample_data)
    variant = "3 Series 320d Luxury Line"
    assert get_available_fuels(data, "BMW", variant, 2017) == ["Diesel"]
    assert get_available_transmissions(data, "BMW", variant, 2017, "Diesel") == ["Automatic"]


def test_unsupported_combination_is_rejected(sample_data):
    data = add_vehicle_identity_columns(sample_data)
    assert not validate_vehicle_selection(
        data, "BMW", "3 Series 320d Luxury Line", 2017, "Petrol", "Manual"
    )


def test_supported_combination_is_accepted(sample_data):
    data = add_vehicle_identity_columns(sample_data)
    assert validate_vehicle_selection(
        data, "BMW", "3 Series 320d Luxury Line", 2017, "Diesel", "Automatic"
    )


def test_factory_specs_are_derived_from_matching_rows(sample_data):
    data = add_vehicle_identity_columns(sample_data)
    rows = get_compatible_rows(
        data, "BMW", "3 Series 320d Luxury Line", 2017, "Diesel", "Automatic"
    )
    specs, fallbacks = get_fixed_specs(data, rows)
    assert specs == {
        "seats": 5.0,
        "engine": 1995.0,
        "max_power": 190.0,
        "mileage": 22.69,
        "torque": 400.0,
    }
    assert fallbacks == []


def test_multi_token_brand_is_normalized(sample_data):
    extra = pd.DataFrame(
        [{
            "name": "Land Rover Range Rover Sport HSE",
            "year": 2018,
            "fuel": "Diesel",
            "transmission": "Automatic",
            "seats": 5,
            "mileage": 12.0,
            "engine": 2993,
            "max_power": 240.0,
            "torque": 600.0,
        }]
    )
    data = add_vehicle_identity_columns(extra)
    assert get_available_brands(data) == ["Land Rover"]
    assert get_available_models(data, "Land Rover") == ["Range Rover Sport HSE"]
