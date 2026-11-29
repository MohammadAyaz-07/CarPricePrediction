"""Dataset-driven vehicle compatibility and factory-specification lookup."""

from __future__ import annotations

import re
from typing import Iterable

import pandas as pd


REQUIRED_COLUMNS = {"name", "year", "fuel", "transmission", "seats", "mileage", "engine", "max_power", "torque"}
FIXED_SPEC_COLUMNS = ("seats", "engine", "max_power", "mileage", "torque")
BRAND_MAPPING = {"Land": "Land Rover", "Ashok": "Ashok Leyland"}


def add_vehicle_identity_columns(data: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with normalized brand and exact dataset model/variant labels."""
    missing = REQUIRED_COLUMNS.difference(data.columns)
    if missing:
        raise ValueError("Dataset is missing required columns: " + ", ".join(sorted(missing)))

    result = data.copy()
    result["name"] = result["name"].astype(str).str.strip()
    first_token = result["name"].str.split().str[0]
    result["brand_display"] = first_token.replace(BRAND_MAPPING)

    def remove_brand(row: pd.Series) -> str:
        name = row["name"]
        brand = row["brand_display"]
        prefix = brand + " "
        if name.casefold().startswith(prefix.casefold()):
            return name[len(prefix):].strip()
        # Handle the two multi-token brands whose display name is normalized
        # from the first token in the source dataset.
        for source_prefix in ("Land Rover ", "Ashok Leyland "):
            if name.casefold().startswith(source_prefix.casefold()):
                return name[len(source_prefix):].strip()
        return name

    result["model_variant"] = result.apply(remove_brand, axis=1)
    result["year"] = pd.to_numeric(result["year"], errors="coerce")
    return result


def _ensure_identity(data: pd.DataFrame) -> pd.DataFrame:
    if "brand_display" in data.columns and "model_variant" in data.columns:
        return data
    return add_vehicle_identity_columns(data)


def get_available_brands(data: pd.DataFrame) -> list[str]:
    frame = _ensure_identity(data)
    return sorted(frame["brand_display"].dropna().astype(str).unique().tolist())


def get_available_models(data: pd.DataFrame, brand: str) -> list[str]:
    frame = _ensure_identity(data)
    rows = frame.loc[frame["brand_display"] == brand, "model_variant"]
    return sorted(rows.dropna().astype(str).unique().tolist())


def _base_rows(data: pd.DataFrame, brand: str, model_variant: str) -> pd.DataFrame:
    frame = _ensure_identity(data)
    return frame.loc[
        (frame["brand_display"] == brand)
        & (frame["model_variant"] == model_variant)
    ].copy()


def get_available_years(data: pd.DataFrame, brand: str, model_variant: str) -> list[int]:
    rows = _base_rows(data, brand, model_variant)
    years = pd.to_numeric(rows["year"], errors="coerce").dropna().astype(int).unique().tolist()
    return sorted(years, reverse=True)


def _year_rows(data: pd.DataFrame, brand: str, model_variant: str, year: int) -> pd.DataFrame:
    rows = _base_rows(data, brand, model_variant)
    return rows.loc[pd.to_numeric(rows["year"], errors="coerce") == int(year)].copy()


def get_available_fuels(data: pd.DataFrame, brand: str, model_variant: str, year: int) -> list[str]:
    rows = _year_rows(data, brand, model_variant, year)
    return sorted(rows["fuel"].dropna().astype(str).unique().tolist())


def get_available_transmissions(
    data: pd.DataFrame, brand: str, model_variant: str, year: int, fuel: str
) -> list[str]:
    rows = _year_rows(data, brand, model_variant, year)
    rows = rows.loc[rows["fuel"] == fuel]
    return sorted(rows["transmission"].dropna().astype(str).unique().tolist())


def get_compatible_rows(
    data: pd.DataFrame,
    brand: str,
    model_variant: str,
    year: int,
    fuel: str,
    transmission: str,
) -> pd.DataFrame:
    rows = _year_rows(data, brand, model_variant, year)
    return rows.loc[
        (rows["fuel"] == fuel) & (rows["transmission"] == transmission)
    ].copy()


def get_fixed_specs(
    data: pd.DataFrame, compatible_rows: pd.DataFrame
) -> tuple[dict[str, float], list[str]]:
    """Get fixed specs from the exact compatible rows, with transparent fallbacks.

    Missing values are filled from the exact-variant/year rows, then the exact
    variant across years, then the overall dataset median. Fallback field names
    are returned so the UI can disclose them.
    """
    frame = _ensure_identity(data)
    if compatible_rows.empty:
        raise ValueError("No dataset records match the selected vehicle configuration.")

    first = compatible_rows.iloc[0]
    brand = first["brand_display"]
    variant = first["model_variant"]
    year = int(first["year"])

    same_variant_year = _year_rows(frame, brand, variant, year)
    same_variant = _base_rows(frame, brand, variant)
    specs: dict[str, float] = {}
    fallbacks: list[str] = []

    for column in FIXED_SPEC_COLUMNS:
        exact_value = pd.to_numeric(compatible_rows[column], errors="coerce").median()
        value = exact_value
        if pd.isna(value):
            value = pd.to_numeric(same_variant_year[column], errors="coerce").median()
            if pd.notna(value):
                fallbacks.append(column)
        if pd.isna(value):
            value = pd.to_numeric(same_variant[column], errors="coerce").median()
            if pd.notna(value):
                fallbacks.append(column)
        if pd.isna(value):
            value = pd.to_numeric(frame[column], errors="coerce").median()
            if pd.notna(value):
                fallbacks.append(column)
        if pd.isna(value):
            raise ValueError(f"No usable dataset value is available for required specification: {column}")
        specs[column] = float(round(value)) if column == "seats" else float(value)

    # Keep fallback labels unique while preserving order.
    return specs, list(dict.fromkeys(fallbacks))


def validate_vehicle_selection(
    data: pd.DataFrame,
    brand: str,
    model_variant: str,
    year: int,
    fuel: str,
    transmission: str,
) -> bool:
    """Return True only when the complete combination exists in the dataset."""
    return not get_compatible_rows(
        data, brand, model_variant, year, fuel, transmission
    ).empty
