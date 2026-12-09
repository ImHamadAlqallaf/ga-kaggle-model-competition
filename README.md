# Bahrain Real Estate | Rental Price Prediction Challenge

An end-to-end machine learning project predicting monthly residential rental prices (in Bahraini Dinars, **BHD**) across the Kingdom of Bahrain—ranging from urban studios in Manama and Juffair to waterfront villas in Amwaj Islands, Reef Island, and Saar.

---

## Project Overview

As Bahrain's real estate market continues to expand under the **Bahrain Economic Vision 2030**, accurate data-driven rent estimation helps tenants, landlords, and real estate agencies benchmark property values fairly.

- **Objective:** Build regression models to predict monthly `rent` (in BHD) using property attributes, geographic coordinates, utilities inclusion, amenities, and listing text.
- **Dataset:** Historical Bahrain residential rental listings (`train.csv` with 37 columns including target `rent`; `test.csv` with 36 feature columns).

---

## Repository Structure

```text
bahrain-rental-price-prediction/
├── data/
│   ├── raw/                      # Original competition files (train.csv, test.csv, sample_submission.csv)
│   └── processed/                # Cleaned and feature-engineered datasets between pipeline stages
├── notebooks/
│   ├── 01_data_cleaning.ipynb    # Schema validation, missing value handling, outlier treatment, text standardization
│   ├── 02_eda_and_features.ipynb # Exploratory analysis, geospatial & amenity feature engineering
│   └── 03_modeling.ipynb         # Cross-validation, baseline & gradient boosted models, error analysis
├── submissions/                  # Final competition prediction files
├── TEAM_README.md                # Internal workflow & modeling conventions
└── README.md                     # Project documentation
```

---

## Pipeline Breakdown

### 1. Data Cleaning (`notebooks/01_data_cleaning.ipynb`)
- **Schema & Quality Audit:** Handled structural differences between legacy and newly scraped listings (missing geospatial coordinates, amenities, and descriptions).
- **Categorical Standardization:** Cleaned inconsistent locality/city labels, furnishing statuses (`YES`, `PARTLY`, `NO`), and EWA (electricity & water) inclusion flags (`inclusive`, `exclusive`).
- **Outlier & Anomaly Detection:** Audited living area (`area_sqm`), bedroom/bathroom counts, and rental payment periods to resolve unit entry anomalies while preserving valid luxury outliers.

### 2. Exploratory Data Analysis & Feature Engineering (`notebooks/02_eda_and_features.ipynb`)
- **Market Insights:** Analyzed rental distributions across Bahrain's governorates and high-demand neighborhoods (*Seef, Al Juffair, Amwaj Islands, Diyar Al Muharraq, Reef Island, Saar, Hamala*).
- **Domain Feature Engineering:**
  - Created spatial density metrics (`area_per_bedroom`, `bath_to_bed_ratio`, studio indicators).
  - Parsed comma-separated `amenities` into structured indicator features (private/shared pool, gym, sea view, maid's room, security) and total amenity counts.
  - Extracted high-value listing cues from `title` and `description` (e.g., Navy-approved housing, penthouse units, housekeeping, utility caps).
  - Imputed missing coordinates using locality-level geographic medians.

### 3. Modeling & Evaluation (`notebooks/03_modeling.ipynb`)
- **Validation Framework:** Evaluated models using leak-free K-Fold Cross-Validation inside `scikit-learn` pipelines.
- **Model Progression:** Benchmarked regularized linear models against tree-based ensembles (**Random Forest, LightGBM, XGBoost, CatBoost**) with target log-transformation (`log1p`) to handle right-skewed luxury rental prices.

---

## Key Features in the Dataset

| Category | Features |
| :--- | :--- |
| **Property Specs** | `property_type`, `bedrooms`, `bathrooms`, `area_sqm`, `plot_size_sqm`, `furnished` |
| **Location** | `governorate`, `city`, `location`, `area`, `latitude`, `longitude` |
| **Lease & Utilities** | `include_w_e`, `period`, `payment_methods`, `down_payment`, `availability_date` |
| **Amenities & Text** | `amenities`, `title`, `description`, `floor_plans` |
| **Listing Metadata** | `listing_date`, `agency`, `is_super_agent`, `is_featured`, `is_premium`, `is_verified`, `is_exclusive` |
| **Target** | `rent` *(Monthly rent in BHD)* |

---

## Getting Started

1. **Clone the repository:**
   ```bash
   git clone https://github.com<your-username>/bahrain-rental-price-prediction.git
   cd bahrain-rental-price-prediction
   ```
2. **Install dependencies:**
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn lightgbm xgboost catboost pyarrow
   ```
3. **Run the notebooks sequentially:**
   Execute `01_data_cleaning.ipynb` $\rightarrow$ `02_eda_and_features.ipynb` $\rightarrow$ `03_modeling.ipynb`.
