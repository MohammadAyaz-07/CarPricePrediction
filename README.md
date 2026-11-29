# AUTOVAL AI --- Used Car Price Prediction

AUTOVAL AI is a machine-learning-based web application for estimating
the selling price of used cars in India. Users can select a vehicle from
the dataset's available brands and variants, enter vehicle-specific
details, and receive an estimated resale price.

The project combines data preparation, feature engineering, model
training, prediction, vehicle-variant compatibility checks, and an
interactive Streamlit interface.

> **Important:** AUTOVAL AI provides an estimate based on patterns in
> its training dataset. It is not a professional vehicle valuation, a
> guaranteed resale price, or a substitute for an in-person inspection.

## Project objectives

-   Explore and prepare a used-car dataset for machine learning.
-   Build a repeatable preprocessing and prediction pipeline.
-   Train and compare regression models for used-car price estimation.
-   Provide a simple interface for entering vehicle details and viewing
    an estimated price.
-   Restrict brand, model/variant, year, fuel, and transmission
    selections to combinations represented in the dataset.
-   Test the prediction and vehicle-compatibility functionality.

## Features

-   **Used-car price estimation:** predicts a selling-price estimate
    from the supported vehicle attributes.
-   **Dataset-backed vehicle selection:** offers brands and exact
    model/variant names found in the dataset.
-   **Compatibility-aware inputs:** filters available years and
    supported fuel/transmission combinations for the selected variant.
-   **Specification autofill:** fills factory specifications from
    matching dataset records. Where multiple records differ, the
    compatibility layer uses its defined aggregation behaviour.
-   **Interactive web interface:** built with Streamlit.
-   **Reusable ML pipeline:** preprocessing and the trained estimator
    are saved together for inference.
-   **Automated tests:** verifies prediction and vehicle-compatibility
    behaviour.

## Technology stack

-   Python
-   Pandas and NumPy
-   Matplotlib and Seaborn
-   Scikit-learn
-   Joblib
-   Jupyter Notebook
-   Streamlit
-   Pytest and pytest-cov

## Project structure

``` text
CarPricePrediction/
├── data/
│   ├── raw/
│   │   └── used_cars.csv
│   └── processed/
│       └── used_cars_cleaned.csv
├── notebooks/
│   └── exploratory_data_analysis.ipynb
├── src/
│   ├── __init__.py
│   ├── data_inspection.py
│   ├── data_cleaning.py
│   ├── feature_engineering.py
│   ├── model_training.py
│   ├── model_testing.py
│   ├── prediction.py
│   └── vehicle_compatibility.py
├── tests/
│   ├── test_prediction.py
│   └── test_vehicle_compatibility.py
├── models/
│   └── gradient_boosting_pipeline.joblib
├── app.py
├── requirements.txt
└── README.md
```

The trained model artifact and datasets may be excluded from version
control depending on the repository's `.gitignore` configuration. The
application needs the required local data/model files at the paths
expected by the code.

## Dataset

The project dataset contains used-car listings with vehicle and listing
attributes.

-   **Raw dataset:** 8,128 records and 13 columns.
-   **Cleaned dataset:** 6,926 records and 13 columns.
-   **Target:** `selling_price`.
-   **Duplicate handling:** 1,202 exact duplicate rows were removed
    during cleaning.

The source attributes include vehicle name, year, kilometres driven,
fuel, seller type, transmission, owner category, mileage, engine,
maximum power, torque, and number of seats.

The feature-engineering workflow derives a brand from the vehicle name.
The prediction pipeline uses these 12 model features:

`year`, `km_driven`, `mileage`, `engine`, `max_power`, `torque`,
`seats`, `brand`, `fuel`, `seller_type`, `transmission`, and `owner`.

Missing numerical and categorical values are handled by the
preprocessing pipeline.

**Dataset note:** Keep the dataset's original source and licence
information with the dataset. Add that attribution here if required by
the dataset provider.

**Dataset attribution**

The dataset used in this project was obtained from Nehal Birla's *Vehicle Dataset from CarDekho* on Kaggle.

Source: https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho

The Kaggle listing identifies the database licence as Open Database and the contents licence as Database Contents. The original source is credited here. Redistribution and derivative database use remain subject to the applicable licence terms.


## Model development and evaluation

Several regression approaches were evaluated, including a baseline,
Linear Regression, Decision Tree, Random Forest, and Gradient Boosting.
The final saved inference pipeline uses the tuned Gradient Boosting
model.

### Recorded evaluation results

  -----------------------------------------------------------------------
  Model                         MAE               RMSE                 R²
  -------------- ------------------ ------------------ ------------------
  Baseline              ₹275,313.48        ₹468,791.45            -0.0020

  Linear                ₹132,413.67        ₹259,248.64             0.6936
  Regression

  Decision Tree          ₹94,890.84        ₹185,039.62             0.8439

  Random Forest          ₹72,250.71        ₹124,843.33             0.9289

  Tuned Random           ₹71,540.89        ₹126,131.29             0.9275
  Forest

  Tuned Gradient     **₹70,883.40**    **₹117,596.53**         **0.9369**
  Boosting
  -----------------------------------------------------------------------

The recorded train/test split used an 80/20 split with `random_state=42`
(5,540 training rows and 1,386 test rows).

-   **MAE** is the average absolute prediction error, in the target
    currency.
-   **RMSE** penalizes larger errors more heavily.
-   **R²** describes the proportion of target variance explained by the
    model on the evaluated split.

**Evaluation limitation:** The holdout results were consulted during
model comparison and tuning. They should therefore be treated as
recorded project evaluation results, not as a fully independent final
estimate of real-world performance. A fresh untouched test set or nested
validation would provide a stronger final assessment.

## Vehicle compatibility behaviour

The app's vehicle selector is dataset-backed:

1.  The user selects a brand.
2.  The app offers only model/variant names recorded for that brand.
3.  Available years are restricted to records for the selected variant.
4.  Fuel and transmission options are restricted to supported
    combinations for the selected variant and year.
5.  Factory specifications are populated from matching records where
    available.

Some user-entered listing details, such as kilometres driven, owner
category, and seller type, remain editable.

**Model limitation:** The selected model/variant is used by the
compatibility layer to retrieve supported vehicle details. It is not
itself a direct feature in the trained regression model. The estimator
predicts using the 12 features listed above.

## Setup and installation

### 1. Clone the repository

``` bash
git clone https://github.com/MohammadAyaz-07/CarPricePrediction.git
cd CarPricePrediction
```

### 2. Create a virtual environment

Python 3.14 was used in the recorded development environment.

**Windows PowerShell:**

``` powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, use the appropriate execution-policy
setting for your machine or activate the environment through your IDE.

### 3. Install dependencies

``` powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

The current `requirements.txt` lists the project's direct dependencies
without fixed version pins.

### 4. Make required local files available

Ensure the dataset and trained pipeline are present at the file paths
expected by the project:

-   `data/raw/used_cars.csv`
-   `data/processed/used_cars_cleaned.csv`
-   `models/gradient_boosting_pipeline.joblib`

These files may not be included in the Git repository. Obtain them from
the project's authorized source or generate them by running the relevant
data-preparation and model-training workflow.

## Run the application

From the project root, with the virtual environment activated:

``` powershell
streamlit run app.py
```

Streamlit will print a local URL in the terminal. Open that URL in your
browser.

## Run the tests

Run the test suite from the project root:

``` powershell
python -m pytest -v
```

Run tests with source-code coverage:

``` powershell
python -m pytest --cov=src --cov-report=term-missing
```

### Recorded test status

-   **25 tests passed.**
-   `src/prediction.py`: 94% coverage.
-   `src/vehicle_compatibility.py`: 82% coverage.
-   Overall `src` coverage: 16%.

The overall percentage is low because the current test suite
concentrates on prediction and vehicle compatibility. The data
inspection, cleaning, feature engineering, and model-training modules
were not exercised by these tests at the time of the recorded run.
Passing tests do not mean every part of the project is covered.

## Limitations and future improvements

-   Prediction quality depends on the coverage, quality, and age of the
    training dataset.
-   The estimate may not reflect local market changes, vehicle
    condition, accident history, service history, ownership
    documentation, or negotiation.
-   Model/variant is used for compatibility and specification lookup,
    but is not a direct estimator feature.
-   The recorded holdout evaluation was used during model selection; a
    separate untouched evaluation set is recommended.
-   Automated tests should be expanded to cover data cleaning, feature
    engineering, and model-training workflows.
-   Future work could include refreshing the dataset, monitoring
    prediction error, and evaluating the model on newer listings.

## Repository

GitHub:
[MohammadAyaz-07/CarPricePrediction](https://github.com/MohammadAyaz-07/CarPricePrediction)

------------------------------------------------------------------------

**AUTOVAL AI** --- Machine learning for used-car price estimation.
