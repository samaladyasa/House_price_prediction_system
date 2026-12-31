# House Price Prediction System

## 1. Project Title
**House Price Prediction System** — Week 4 Project  
**Codomax Solutions | AI/ML Internship**

---

## 2. Project Overview
The **House Price Prediction System** is an end-to-end supervised machine learning web application designed to estimate residential property sale prices using verified real estate data from King County, Washington. The system covers the full machine learning lifecycle: raw dataset acquisition, data quality validation, outlier analysis, exploratory data analysis (EDA), feature engineering, leakage-free preprocessing via Scikit-learn `ColumnTransformer` and `Pipeline`, Linear Regression modeling, diagnostic evaluation, Joblib serialization, automated unit testing with Pytest, and interactive deployment through a custom-styled Streamlit web dashboard.

---

## 3. Internship Information
| Attribute | Details |
| :--- | :--- |
| **Organization** | Codomax Solutions |
| **Program** | AI/ML Internship |
| **Project Designation** | Week 4 |
| **Project Title** | House Price Prediction System |

---

## 4. Developer Information
| Attribute | Details |
| :--- | :--- |
| **Developer** | Adyasa Anusaya Samal |
| **Primary Language** | Python 3.11 |
| **Version Control** | Git and GitHub |

---

## 5. Project Objective
The objective of this project is to build a reliable, interpretable, deployment-ready residential property valuation platform that:

1. Loads and audits a publicly available residential housing dataset.
2. Cleans invalid entries, handles potential missing values, removes duplicates, and mitigates extreme luxury outliers.
3. Engineers meaningful property attributes such as `property_age`, `is_renovated`, and `has_basement`.
4. Performs comprehensive exploratory data analysis with publication-quality visualizations.
5. Trains a multicollinearity-free **Linear Regression** pipeline without data leakage.
6. Evaluates model accuracy using MAE, MSE, RMSE, R², and MAPE.
7. Persists the full preprocessing and regression pipeline using Joblib.
8. Loads the saved model directly during web application startup without retraining.
9. Provides a responsive, modern Streamlit dashboard for predictions, analytics, and diagnostics.
10. Verifies functionality through automated Pytest suites.

---

## 6. Problem Statement
Residential property pricing depends on an intricate combination of structural characteristics (living area, bedrooms, bathrooms, floors), physical quality indicators (construction grade, condition, view, waterfront frontage), neighborhood attributes (average surrounding living area and lot size), and geographic location (ZIP code, latitude, longitude). Manual appraisal estimates can be subjective, slow, and inconsistent across markets. Prospective buyers, sellers, and analysts need a transparent, data-driven baseline tool that quantifies how each property characteristic influences estimated market value.

---

## 7. Proposed Solution
This project implements a modular **Linear Regression** valuation pipeline trained on **21,380 cleaned King County home sales**. A Scikit-learn `Pipeline` wraps a `ColumnTransformer` that imputes and standardizes 17 numeric features alongside one-hot encoding (`drop="first"`) of 70 unique ZIP codes. The serialized model (`models/trained_model.joblib`) powers a five-section Streamlit web application that validates user inputs, auto-populates neighborhood defaults from the selected ZIP code, computes estimated prices and price-per-square-foot values, and compares each estimate against local ZIP and county-wide benchmarks.

---

## 8. Project Scope
- **In Scope:** King County, WA single-family and residential sales (May 2014 – May 2015), Linear Regression modeling, preprocessing pipeline, EDA visualizations, interactive Streamlit dashboard, automated tests, and Streamlit Community Cloud deployment readiness.
- **Out of Scope:** Commercial real estate, multi-market price forecasting beyond King County, live MLS API integration, and time-series macroeconomic inflation adjustment.

---

## 9. Key Features
- **Leakage-Free ML Pipeline:** `SimpleImputer`, `StandardScaler`, and `OneHotEncoder` are fitted strictly on the 80% training split inside a single `Pipeline`.
- **Multicollinearity Resolution:** Excludes `sqft_above` (since `sqft_living = sqft_above + sqft_basement`) from the regression matrix while keeping it in the processed dataset for EDA, and uses `drop="first"` on one-hot ZIP codes to prevent dummy-variable traps.
- **Saved Model Inference:** Loads `models/trained_model.joblib` once via Streamlit `@st.cache_resource` without retraining on startup.
- **ZIP-Code Assisted Input Form:** Selecting a King County ZIP code automatically populates median neighborhood living area, lot size, latitude, and longitude defaults.
- **Strict Input Validation:** Validates numeric ranges, finite values, 5-digit ZIP formatting, and living area vs. basement area consistency.
- **Interactive Analytics & Diagnostics:** Displays descriptive statistics, correlations, feature dictionary, 9 high-resolution Matplotlib/Seaborn charts, and sample actual-vs-predicted tables.

---

## 10. System Architecture

```mermaid
flowchart TD
    A["Raw Dataset (data/raw/kc_house_data.csv)"] --> B["Data Preprocessing (src/data_preprocessing.py)"]
    B --> C["Cleaned Dataset (data/processed/cleaned_kc_house_data.csv)"]
    B --> D["Cleaning Report (models/cleaning_report.json)"]
    C --> E["Exploratory Analysis (src/exploratory_analysis.py)"]
    E --> F["EDA Summary (models/eda_summary.json)"]
    E --> G["EDA Visualizations (assets/visualizations/*.png)"]
    C --> H["Model Training (src/model_training.py)"]
    H --> I["Saved Pipeline (models/trained_model.joblib)"]
    H --> J["Model Metrics (models/model_metrics.json)"]
    H --> K["Diagnostic Plots (assets/visualizations/*.png)"]
    I --> L["Prediction Service (src/prediction.py)"]
    C --> M["Streamlit Web App (app.py)"]
    F --> M
    J --> M
    G --> M
    K --> M
    L --> M
```

---

## 11. Project Workflow
1. Acquire `kc_house_data.csv` and place it under `data/raw/`.
2. Execute `python -m src.data_preprocessing` to audit anomalies, remove invalid records and extreme top-1% price outliers, engineer features, and save `data/processed/cleaned_kc_house_data.csv`.
3. Execute `python -m src.exploratory_analysis` to compute `models/eda_summary.json` and generate 6 exploratory charts.
4. Execute `python -m src.model_training` to split the data (80/20), fit the Scikit-learn `Pipeline`, evaluate metrics, save `models/trained_model.joblib` and `models/model_metrics.json`, and generate 3 model diagnostic charts.
5. Execute `python -m pytest -v` to verify data preprocessing, model training, serialization, input validation, and inference.
6. Launch the application with `streamlit run app.py`.

---

## 12. Machine Learning Workflow

```mermaid
flowchart LR
    A["Load Cleaned CSV (21,380 rows)"] --> B["Select 18 Model Features & Target (price)"]
    B --> C["Train / Test Split (80% / 20%, seed=42)"]
    C --> D["ColumnTransformer (Fit on Train Only)"]
    D --> E["LinearRegression Fit"]
    E --> F["Generate Test Predictions"]
    F --> G["Compute MAE, MSE, RMSE, R2, MAPE"]
    G --> H["Persist Pipeline via Joblib"]
```

---

## 13. Dataset Description
| Metric | Raw Dataset | Cleaned Dataset |
| :--- | :---: | :---: |
| **Total Records** | 21,613 | 21,380 |
| **Total Columns** | 21 | 20 |
| **Missing Values** | 0 | 0 |
| **Duplicate Rows** | 0 | 0 |
| **Unique ZIP Codes** | 70 | 70 |
| **Sale Date Window** | May 2, 2014 – May 27, 2015 | Reference year: 2015 |
| **Target Range (`price`)** | \$75,000 – \$7,700,000 | \$78,000 – \$1,965,000 |

---

## 14. Dataset Source and Attribution
- **Dataset Name:** King County House Sales Data (`kc_house_data.csv`)
- **Geographic Region:** King County, Washington (including Seattle, Bellevue, Medina, Mercer Island, and surrounding municipalities)
- **Public Source URL:** `https://raw.githubusercontent.com/Shreyas3108/house-price-prediction/master/kc_house_data.csv`
- **Original Source:** Public real estate sales records for King County, WA (May 2014 – May 2015).

---

## 15. Feature Description
| Feature | Type | Used in Model | Description |
| :--- | :--- | :---: | :--- |
| `bedrooms` | Numeric (`int`) | Yes | Number of bedrooms |
| `bathrooms` | Numeric (`float`) | Yes | Number of bathrooms (0.25 increments) |
| `sqft_living` | Numeric (`int`) | Yes | Total interior living area in square feet |
| `sqft_lot` | Numeric (`int`) | Yes | Total land lot area in square feet |
| `floors` | Numeric (`float`) | Yes | Number of floor levels |
| `waterfront` | Binary (`0/1`) | Yes | Waterfront frontage indicator |
| `view` | Ordinal (`0–4`) | Yes | Quality index of property view |
| `condition` | Ordinal (`1–5`) | Yes | Overall physical condition rating |
| `grade` | Ordinal (`1–13`) | Yes | Construction and design quality grade |
| `sqft_above` | Numeric (`int`) | EDA only | Above-ground living area (excluded from model to avoid exact collinearity with `sqft_living` and `sqft_basement`) |
| `sqft_basement` | Numeric (`int`) | Yes | Basement area in square feet |
| `property_age` | Numeric (`int`) | Yes | Engineered feature: `2015 - yr_built` (clipped at 0) |
| `is_renovated` | Binary (`0/1`) | Yes | Engineered feature: `1` if `yr_renovated > 0` |
| `has_basement` | Binary (`0/1`) | Yes | Engineered feature: `1` if `sqft_basement > 0` |
| `sqft_living15` | Numeric (`int`) | Yes | Mean living area of 15 nearest neighbors (sq ft) |
| `sqft_lot15` | Numeric (`int`) | Yes | Mean lot area of 15 nearest neighbors (sq ft) |
| `lat` | Numeric (`float`) | Yes | Property latitude coordinate |
| `long` | Numeric (`float`) | Yes | Property longitude coordinate |
| `zipcode` | Categorical (`str`) | Yes | 5-digit King County ZIP code (70 unique values) |

---

## 16. Target Variable
- **Column:** `price`
- **Data Type:** Continuous float (USD)
- **Cleaned Distribution Statistics:**
  - **Mean:** \$518,276.81
  - **Median:** \$450,000.00
  - **Standard Deviation:** \$284,704.34
  - **25th Percentile (Q1):** \$320,000.00
  - **75th Percentile (Q3):** \$635,000.00
  - **Minimum:** \$78,000.00
  - **Maximum:** \$1,965,000.00

---

## 17. Data Preprocessing
All preprocessing logic resides in `src/data_preprocessing.py`:

1. **Missing Value Audit & Imputation:** Verified `0` missing values in raw data; pipeline also includes median imputation for numeric columns and most-frequent imputation for categorical columns inside `ColumnTransformer` to safeguard inference.
2. **Duplicate Removal:** Checked full-row duplicates (`0` found).
3. **Invalid Record Filtering (17 rows removed):**
   - `bedrooms <= 0`: 13 records removed.
   - `bathrooms <= 0`: 10 records removed.
   - `bedrooms > 15`: 1 record removed (`bedrooms = 33`, `sqft_living = 1620`, `price = $640,000`, a clear data-entry anomaly).
   *(Note: Several invalid rows overlapped across criteria, totaling 17 unique records removed.)*
4. **Extreme Outlier Handling (216 rows removed):** Removed properties above the 99th percentile sale price threshold (**\$1,965,011.00**) so extreme luxury estates do not distort ordinary least squares coefficients for typical residential homes.
5. **Feature Engineering:** Created `property_age`, `is_renovated`, and `has_basement`; cast `zipcode` to string.
6. **Dropped Non-Predictive Columns:** Removed `id`, `date`, `yr_built`, and `yr_renovated` after deriving engineered attributes.
7. **Leakage-Free Encoding & Scaling:** Inside `ColumnTransformer`, numeric features are scaled with `StandardScaler()` and `zipcode` is transformed with `OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)`.

---

## 18. Exploratory Data Analysis
Exploratory findings computed in `src/exploratory_analysis.py` and stored in `models/eda_summary.json`:

- **Strongest Positive Correlations with `price`:**
  | Feature | Pearson Correlation |
  | :--- | :---: |
  | `grade` | `0.6805` |
  | `sqft_living` | `0.6787` |
  | `sqft_living15` | `0.6022` |
  | `sqft_above` | `0.5839` |
  | `bathrooms` | `0.5078` |
  | `lat` | `0.3647` |
  | `view` | `0.3442` |
  | `bedrooms` | `0.3228` |
- **Average Price by Bedroom Count (Selected):**
  - 1 bedroom: \$318,224.15 (196 homes)
  - 2 bedrooms: \$399,750.76 (2,758 homes)
  - 3 bedrooms: \$458,971.54 (9,789 homes)
  - 4 bedrooms: \$608,260.08 (6,785 homes)
  - 5 bedrooms: \$700,397.33 (1,540 homes)
- **Age Correlation:** `property_age` shows a slight negative linear correlation (`-0.0633`) globally, reflecting the mixed effect of historic homes in desirable central Seattle neighborhoods.

---

## 19. Visualizations
All charts are saved under `assets/visualizations/` at 150 DPI:

| Visualization File | Purpose |
| :--- | :--- |
| `price_distribution.png` | Histogram and KDE of residential sale prices with mean and median markers |
| `correlation_heatmap.png` | Lower-triangle Pearson correlation heatmap across numeric features |
| `sqft_living_vs_price.png` | Scatter plot with linear regression trend line for living area vs. price |
| `bedrooms_vs_avg_price.png` | Bar chart of average sale price grouped by bedroom count |
| `feature_boxplots.png` | Box plots showing spread and outlier characteristics for key numeric variables |
| `price_by_grade.png` | Box plot showing price distribution across construction grades (1–13) |
| `feature_coefficients.png` | Standardized Linear Regression coefficient magnitudes for numeric features |
| `actual_vs_predicted.png` | Test-set scatter plot comparing actual vs. predicted prices against the ideal diagonal |
| `residual_analysis.png` | Two-panel diagnostic showing residuals vs. predicted price and residual distribution |

---

## 20. Model Selection
The primary prediction algorithm is **Ordinary Least Squares Linear Regression** (`sklearn.linear_model.LinearRegression`).

---

## 21. Why Linear Regression Was Selected
- **Interpretability:** Standardized coefficients directly quantify the dollar impact of a one-standard-deviation shift in each feature.
- **Transparency & Baseline Rigor:** Provides a clean, mathematically tractable benchmark for residential valuation without black-box opacity.
- **Speed & Efficiency:** Trains in milliseconds on 17,104 records and produces instant real-time predictions with minimal memory overhead.
- **Strong Empirical Fit:** Combined with location-level one-hot ZIP encoding and multicollinearity pruning, Linear Regression explains **83.17%** of test-set price variance.

---

## 22. Model Training Process
1. Load `data/processed/cleaned_kc_house_data.csv` (21,380 rows).
2. Separate `X` (18 input features: 17 numeric + `zipcode`) and `y` (`price`).
3. Split into training and testing subsets with `test_size=0.2` and `random_state=42`.
4. Fit the `Pipeline([("preprocessor", ColumnTransformer), ("regressor", LinearRegression)])` solely on `X_train`, `y_train`.
5. Transform `X_train` and `X_test` to produce **86 encoded features** (`17` numeric + `69` ZIP dummy columns).
6. Extract regression coefficients and intercept (`$361,140.11`).
7. Evaluate predictions on both training and held-out testing sets.
8. Save artifacts (`trained_model.joblib`, `model_metrics.json`, and diagnostic plots).

---

## 23. Train-Test Split
| Subset | Percentage | Record Count | Random State |
| :--- | :---: | :---: | :---: |
| **Training Set** | 80% | 17,104 | `42` |
| **Testing Set** | 20% | 4,276 | `42` |
| **Total** | 100% | 21,380 | — |

---

## 24. Model Evaluation Metrics
- **Mean Absolute Error (MAE):** Average absolute dollar difference between predicted and actual prices; lower is better.
- **Mean Squared Error (MSE):** Average squared prediction error, penalizing large misses heavily; lower is better.
- **Root Mean Squared Error (RMSE):** Square root of MSE expressed in USD; lower is better.
- **R² Score (Coefficient of Determination):** Proportion of variance in `price` explained by the model; closer to `1.0` is better.
- **Mean Absolute Percentage Error (MAPE):** Average absolute percentage error relative to actual sale price; lower is better.

---

## 25. Actual Model Performance Results
All figures below are read directly from `models/model_metrics.json` after execution:

| Metric | Training Set (17,104 rows) | Testing Set (4,276 rows) |
| :--- | :---: | :---: |
| **MAE (USD)** | \$78,653.92 | \$79,021.93 |
| **MSE (USD²)** | 13,094,523,907.02 | 13,026,661,220.07 |
| **RMSE (USD)** | \$114,431.31 | \$114,134.40 |
| **R² Score** | **0.8402** | **0.8317** |
| **MAPE (%)** | 16.82% | 16.74% |

The small gap between training R² (`0.8402`) and testing R² (`0.8317`) confirms strong generalization with minimal overfitting.

### Top Standardized Numeric Coefficients
| Feature | Coefficient (USD per 1 SD) |
| :--- | :---: |
| `sqft_living` | +\$125,977.12 |
| `grade` | +\$62,036.31 |
| `view` | +\$34,266.48 |
| `sqft_basement` | -\$26,296.80 |
| `waterfront` | +\$25,228.14 |
| `sqft_living15` | +\$23,852.67 |
| `lat` | +\$17,649.98 |
| `condition` | +\$17,611.65 |
| `property_age` | +\$15,531.84 |
| `floors` | -\$15,364.81 |

### Top Location Premiums (ZIP Code Coefficients vs. Reference ZIP)
| ZIP Code | Coefficient (USD) |
| :--- | :---: |
| `98039` | +\$860,226.68 |
| `98004` | +\$636,277.68 |
| `98112` | +\$504,262.10 |
| `98040` | +\$467,266.03 |
| `98109` | +\$451,053.10 |

### Sample Actual vs. Predicted Records (Test Set)
| Actual Price (USD) | Predicted Price (USD) | Error (USD) |
| :---: | :---: | :---: |
| \$565,000.00 | \$530,364.23 | +\$34,635.77 |
| \$315,000.00 | \$314,972.63 | +\$27.37 |
| \$317,000.00 | \$306,779.64 | +\$10,220.36 |
| \$575,000.00 | \$566,790.96 | +\$8,209.04 |
| \$829,950.00 | \$830,924.10 | -\$974.10 |
| \$449,400.00 | \$449,500.72 | -\$100.72 |

---

## 26. Model Saving and Loading
- **Saving:** `joblib.dump(pipeline, MODEL_PATH)` stores both the fitted `ColumnTransformer` and `LinearRegression` estimator in `models/trained_model.joblib`.
- **Loading:** `src/prediction.py` exposes `load_trained_model()`, which verifies file existence and loads the pipeline safely.
- **Caching:** `src/ui_components.py` decorates model loading with `@st.cache_resource` so the Streamlit app loads the model once per server lifecycle without retraining.

---

## 27. Application Architecture
The application separates data, modeling, inference, styling, and presentation across dedicated modules:

- `src/config.py`: Path constants, feature lists, descriptions, and reproducible seed values.
- `src/data_preprocessing.py`: Raw loading, cleaning, feature engineering, outlier handling, and `ColumnTransformer` builder.
- `src/exploratory_analysis.py`: Summary statistics and 6 EDA visualization generators.
- `src/model_evaluation.py`: Regression metric computation and 3 diagnostic plot generators.
- `src/model_training.py`: Train-test splitting, pipeline fitting, coefficient extraction, and artifact persistence.
- `src/prediction.py`: Input validation, feature ordering, inference execution, and valuation explanations.
- `src/ui_components.py`: Custom CSS theme, reusable cards, hero banners, and cached artifact loaders.
- `app.py`: Five-page Streamlit dashboard integrating all modules.

---

## 28. Streamlit Interface Description
The dashboard uses a clean navy-and-slate real estate analytics theme (`.streamlit/config.toml` + custom CSS) with five sidebar-driven views:

1. **Home / Overview:** Hero banner, four key KPI cards, objective panel, workflow overview, capability cards, and preview table of cleaned records.
2. **House Price Prediction:** Interactive form grouped into Structural Attributes, Area Specifications, Quality & Amenities, and auto-filled Neighborhood/Coordinate defaults by ZIP code, plus a prominent valuation banner and contextual benchmark comparison.
3. **Data Analysis:** Cleaning KPIs, tabbed Descriptive Statistics, Correlation Table, and Feature Dictionary, followed by all 6 EDA visualizations.
4. **Model Performance:** Test and train metrics comparison table, pipeline configuration details, Actual vs. Predicted plot, Residual Analysis, standardized feature coefficients chart, and sample predictions table.
5. **About Project:** Internship metadata, developer information, technology stack badges, and project scope.

---

## 29. Project Directory Structure
```text
House prediction system/
├── app.py
├── requirements.txt
├── LICENSE
├── README.md
├── .gitignore
├── .streamlit/
│   └── config.toml
├── data/
│   ├── raw/
│   │   └── kc_house_data.csv
│   └── processed/
│       └── cleaned_kc_house_data.csv
├── models/
│   ├── cleaning_report.json
│   ├── eda_summary.json
│   ├── model_metrics.json
│   └── trained_model.joblib
├── notebooks/
│   └── exploratory_data_analysis.ipynb
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_preprocessing.py
│   ├── exploratory_analysis.py
│   ├── model_evaluation.py
│   ├── model_training.py
│   ├── prediction.py
│   └── ui_components.py
├── assets/
│   └── visualizations/
│       ├── actual_vs_predicted.png
│       ├── bedrooms_vs_avg_price.png
│       ├── correlation_heatmap.png
│       ├── feature_boxplots.png
│       ├── feature_coefficients.png
│       ├── price_by_grade.png
│       ├── price_distribution.png
│       ├── residual_analysis.png
│       └── sqft_living_vs_price.png
└── tests/
    ├── __init__.py
    ├── test_model.py
    ├── test_prediction.py
    └── test_preprocessing.py
```

---

## 30. Technologies Used
- **Language:** Python 3.11
- **Machine Learning:** Scikit-learn
- **Data Manipulation:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Web Application:** Streamlit
- **Model Persistence:** Joblib
- **Testing:** Pytest
- **Version Control:** Git and GitHub

---

## 31. Libraries and Dependencies
| Package | Version | Purpose |
| :--- | :---: | :--- |
| `streamlit` | `1.69.0` | Interactive web dashboard |
| `pandas` | `3.0.2` | Data loading, cleaning, and tabular analysis |
| `numpy` | `1.26.4` | Numerical operations |
| `scikit-learn` | `1.3.0` | Preprocessing pipeline, Linear Regression, metrics |
| `matplotlib` | `3.10.8` | Plot rendering and formatting |
| `seaborn` | `0.13.2` | Statistical visualizations |
| `joblib` | `1.5.3` | Pipeline serialization and loading |
| `pytest` | `9.1.1` | Automated unit and integration testing |

---

## 32. Installation Requirements
- Python 3.10 or 3.11 (verified on Python 3.11.9)
- `pip` package manager
- Git (optional, for cloning the repository)
- Minimum 512 MB free disk space and 2 GB RAM

---

## 33. Step-by-Step Installation

### Windows PowerShell
```powershell
git clone <your-repository-url>
cd "House prediction system"
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Linux / macOS
```bash
git clone <your-repository-url>
cd "House prediction system"
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

---

## 34. Environment Setup
No secret keys or external API credentials are required. All file paths are resolved dynamically relative to `PROJECT_ROOT` inside `src/config.py`, ensuring full cross-platform compatibility across Windows, Linux, and macOS.

---

## 35. Dataset Setup
The repository includes `data/raw/kc_house_data.csv` and `data/processed/cleaned_kc_house_data.csv`. To re-download the raw dataset directly:

### Windows PowerShell
```powershell
Invoke-WebRequest -Uri "https://raw.githubusercontent.com/Shreyas3108/house-price-prediction/master/kc_house_data.csv" -OutFile "data/raw/kc_house_data.csv"
```

### Linux / macOS
```bash
curl -L "https://raw.githubusercontent.com/Shreyas3108/house-price-prediction/master/kc_house_data.csv" -o data/raw/kc_house_data.csv
```

---

## 36. Model Training Instructions
Run the preprocessing, EDA, and model training modules sequentially from the project root:

```powershell
python -m src.data_preprocessing
python -m src.exploratory_analysis
python -m src.model_training
```

These commands regenerate `data/processed/cleaned_kc_house_data.csv`, `models/cleaning_report.json`, `models/eda_summary.json`, `models/model_metrics.json`, `models/trained_model.joblib`, and all PNG charts in `assets/visualizations/`.

---

## 37. How to Run the Application
```powershell
streamlit run app.py
```

By default, Streamlit opens the dashboard at `http://localhost:8501`.

---

## 38. How to Use the Prediction System
1. Open the **House Price Prediction** page from the sidebar.
2. Select a **King County ZIP Code** to auto-fill neighborhood living area, lot size, latitude, and longitude defaults.
3. Adjust **Structural Attributes** (`bedrooms`, `bathrooms`, `floors`, `property_age`).
4. Enter **Area Specifications** (`sqft_living`, `sqft_basement`, `sqft_lot`).
5. Configure **Quality & Amenities** (`grade`, `condition`, `view`, `waterfront`, `is_renovated`).
6. Optionally expand **Neighborhood & Coordinate Details** to fine-tune surrounding area averages or coordinates.
7. Click **Predict Property Price** to display the estimated price, price per square foot, contextual explanation, and comparison against local ZIP and county medians.

---

## 39. Example Prediction Workflow

```mermaid
flowchart LR
    A["User Enters Property Inputs"] --> B["Select ZIP Code Defaults"]
    B --> C["validate_property_inputs()"]
    C -->|Valid| D["build_input_dataframe()"]
    C -->|Invalid| E["Display Clear Error Message"]
    D --> F["Loaded Joblib Pipeline Predicts"]
    F --> G["Format USD Price & Explanation"]
    G --> H["Compare vs. ZIP & County Medians"]
```

---

## 40. Testing Instructions
Run the full automated test suite with Pytest:

```powershell
python -m pytest -v
```

### Test Coverage Summary
- `tests/test_preprocessing.py`: Raw dataset loading, column verification, missing-value and invalid-record handling, and preprocessor transformation without NaNs.
- `tests/test_model.py`: Pipeline training metrics validity, Joblib serialization and reload round-trip, and production model file verification.
- `tests/test_prediction.py`: Valid input acceptance, invalid bedroom and ZIP rejection, positive numeric prediction output, and missing-feature error handling.

---

## 41. Deployment Instructions
The repository is structured for **Streamlit Community Cloud** deployment:

1. Push the repository to a public or authorized GitHub repository.
2. Ensure `app.py`, `requirements.txt`, `.streamlit/config.toml`, `data/processed/cleaned_kc_house_data.csv`, `models/`, and `assets/visualizations/` are committed.
3. Sign in to Streamlit Community Cloud and select **New app**.
4. Choose the GitHub repository, branch (`main`), and entry point file (`app.py`).
5. Click **Deploy**. Streamlit automatically installs packages from `requirements.txt` and launches the dashboard using relative paths.

*(Note: This project is prepared and verified for deployment; live cloud deployment is performed by the repository owner.)*

---

## 42. Limitations
- Historical dataset reflects 2014–2015 King County market conditions and does not adjust for subsequent inflation or interest-rate changes.
- Linear Regression assumes additive linear relationships and cannot natively capture complex non-linear interactions between features without explicit interaction terms.
- Properties priced above the 99th percentile (**\$1,965,011**) were excluded during training, so ultra-luxury mansion valuations will be less reliable.
- Model geographic scope is limited strictly to King County, Washington ZIP codes.

---

## 43. Future Improvements
- Incorporate ensemble regression algorithms (Ridge, Lasso, Random Forest, Gradient Boosting) for comparative benchmarking against the Linear Regression baseline.
- Add log-target (`log1p(price)`) modeling experiments to assess heteroscedasticity reduction in residuals.
- Integrate interactive Plotly maps showing King County price distributions by latitude and longitude.
- Include prediction confidence intervals alongside point estimates.
- Add GitHub Actions continuous integration to execute `pytest` automatically on every push.

---

## 44. Challenges and Solutions
| Challenge | Solution |
| :--- | :--- |
| Exact multicollinearity between `sqft_living`, `sqft_above`, and `sqft_basement` produced extreme coefficient swings (`±10^16`) | Removed `sqft_above` from `MODEL_FEATURES` while preserving it in the cleaned dataset for EDA |
| Dummy-variable trap from full one-hot ZIP code encoding inflated the intercept | Configured `OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)` |
| Erroneous residential records (e.g., 33 bedrooms in a 1,620 sq ft home, zero bedrooms/bathrooms) | Added explicit validation rules removing 17 invalid records prior to modeling |
| Extreme luxury estates (\$2M–\$7.7M) skewed ordinary least squares slopes | Trimmed top 1% price outliers (`> $1,965,011`) and documented the threshold transparently |

---

## 45. Learning Outcomes
- Implementing modular, production-structured Python ML repositories with strict separation of concerns.
- Diagnosing and resolving multicollinearity and dummy-variable traps in Linear Regression.
- Building leakage-free Scikit-learn `ColumnTransformer` and `Pipeline` workflows.
- Designing responsive, theme-consistent analytics dashboards using Streamlit.
- Writing meaningful automated tests with Pytest for preprocessing, modeling, and inference.
- Documenting technical architecture, real empirical metrics, and reproducible workflows clearly.

---

## 46. Project Deliverables
- Cleaned King County housing dataset (`data/processed/cleaned_kc_house_data.csv`)
- Modular preprocessing, EDA, evaluation, training, and inference modules (`src/`)
- Exploratory Jupyter notebook (`notebooks/exploratory_data_analysis.ipynb`)
- Trained Linear Regression pipeline (`models/trained_model.joblib`)
- Genuine metrics and data quality reports (`models/*.json`)
- Nine saved analytical and diagnostic visualizations (`assets/visualizations/*.png`)
- Interactive five-page Streamlit web application (`app.py`)
- Automated Pytest verification suite (`tests/`)
- Complete dependency manifest (`requirements.txt`) and deployment theme (`.streamlit/config.toml`)
- Comprehensive technical documentation (`README.md`)

---

## 47. Author Information
- **Name:** Adyasa Anusaya Samal
- **Role:** AI/ML Intern
- **Project:** Week 4 — House Price Prediction System

---

## 48. Organization Information
- **Organization:** Codomax Solutions
- **Program:** AI/ML Internship

---

## 49. License
This project is licensed under the **MIT License**. See [LICENSE](LICENSE) for full details.

---

## 50. Acknowledgements
- **Codomax Solutions** for providing the Week 4 AI/ML Internship project framework.
- Open-source maintainers of Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, Joblib, Streamlit, and Pytest.
- Public contributors maintaining the King County residential housing dataset (`kc_house_data.csv`).
