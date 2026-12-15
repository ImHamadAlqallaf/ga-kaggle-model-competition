# Bahrain Real Estate | Rental Price Prediction Challenge

A machine learning project predicting monthly residential rental prices (in Bahraini Dinars, **BHD**) across the Kingdom of Bahrain—ranging from urban studios in Manama and Juffair to waterfront villas in Amwaj Islands, Diyar Al-Muharraq, Reef Island, and Saar.

---

## Project Overview

As Bahrain's real estate market continues to expand under the **Bahrain Economic Vision 2030**, accurate data-driven rent estimation helps tenants, landlords, and real estate agencies benchmark property values fairly.

- **Objective:** Predict monthly `rent` (in BHD) using property attributes, geographic coordinates, utilities inclusion, and location data.
- **Dataset:** Historical Bahrain residential rental listings (`train.csv` with 37 columns including target `rent`; `test.csv` with 36 feature columns and 6,941 rows).

---

## Repository Structure

```text
bahrain-rental-price-prediction/
├── data/
│   ├── train.csv                    # Raw training dataset
│   ├── test.csv                     # Raw Kaggle test dataset
│   ├── sample_submission.csv        # Kaggle submission template
│   ├── train_clean.csv              # Cleaned training dataset (output of Notebook 01)
│   └── submission_lr_baseline.csv   # First Kaggle submission (Score: 137.70)
├── notebooks/
│   ├── 01-data-cleansing.ipynb      # Missing value handling, duplicate removal, outlier filtering
│   ├── 02-eda.ipynb                 # Visual exploration with Matplotlib & Seaborn
│   └── 03-modeling.ipynb            # Baseline & Linear Regression pipeline + Kaggle submission
└── README.md                        # Project documentation
```

---

## Workflow & Key Findings

### 1. Data Cleansing (`notebooks/01-data-cleansing.ipynb`)
- **Missing Value Audit:** Visualized missingness using `missingno` and dropped 13 noisy/empty columns (`URL`, `offer`, `down_payment`, `payment_methods`, `completion_status`, `price_per_sqm`, `plot_size_sqm`, `agent_id`, `broker_id`, `floor_plans`, `listing_date`, `availability_date`, `location_full`).
- **Imputation & Cleaning:** Removed duplicate rows, filled missing text fields with `'Unknown'`, imputed missing numeric fields with the median, fixed invalid areas (`< 10 sqm`), and filtered extreme rent outliers (`50` to `10,000` BHD), leaving **27,633 clean training rows**.

### 2. Exploratory Data Analysis (`notebooks/02-eda.ipynb`)
- **Skewed Rent Distribution:** Raw monthly `rent` is heavily right-skewed (median **450 BHD**, mean **580 BHD**), while `log(Rent + 1)` forms a symmetric bell curve.
- **Location & Property Type Impact:** Villas and Compounds command higher rents than Apartments; premium areas such as Reef Island, Diyar Al-Muharraq, Saar, and Seef lead median rental prices.
- **Size & Utilities:** Rent increases consistently with `bedrooms` and `area_sqm`, and furnished (`YES`) / EWA-inclusive properties have higher median rents.

### 3. Baseline & Linear Regression (`notebooks/03-modeling.ipynb`)
- **Preprocessing Pipeline:** Used `SimpleImputer`, `StandardScaler`, and `OneHotEncoder(handle_unknown='ignore')` inside a `scikit-learn` `Pipeline` so `test.csv` remains untouched on disk.
- **Models Evaluated:** Benchmarked a `DummyRegressor` (median baseline) against `LinearRegression` using an 80/20 split (`X_train`, `X_test`, `y_train`, `y_test`).

---

## Kaggle Leaderboard Progress

| Submission | Notebook | Model & Features | Public Score | Notes |
| :--- | :--- | :--- | :---: | :--- |
| **v1 (Baseline LR)** | `03-modeling.ipynb` | `LinearRegression` (13 numeric & categorical features) | **137.70** | Initial end-to-end pipeline benchmark |

---

## Getting Started

1. **Clone the repository:**
   ```bash
   git clone https://github.com<your-username>/bahrain-rental-price-prediction.git
   cd bahrain-rental-price-prediction
   ```
2. **Install dependencies:**
   ```bash
   pip install pandas numpy matplotlib seaborn missingno scikit-learn
   ```
3. **Run the notebooks in order:**
   1. `notebooks/01-data-cleansing.ipynb`
   2. `notebooks/02-eda.ipynb`
   3. `notebooks/03-modeling.ipynb`
