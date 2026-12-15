# Bahrain Real Estate | Rental Price Prediction Challenge

A machine learning project predicting monthly residential rental prices (in Bahraini Dinars, **BHD**) across the Kingdom of Bahrain—ranging from urban studios in Manama and Juffair to waterfront villas in Amwaj Islands, Reef Island, and Saar.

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
│   └── processed/                # Cleaned datasets output from Notebook 01
├── notebooks/
│   └── 01_data_cleaning.ipynb    # Schema validation, missing value handling, outlier treatment, text standardization
└── README.md                     # Project documentation
```

---

## Pipeline Breakdown

### 1. Data Cleaning (`notebooks/01_data_cleaning.ipynb`)
- **Schema & Quality Audit:** Audited column data types, missing value distributions, and structural differences across listings.
- **Categorical Standardization:** Cleaned inconsistent locality/city labels, furnishing statuses (`YES`, `PARTLY`, `NO`), and EWA (electricity & water) inclusion flags (`inclusive`, `exclusive`).
- **Outlier & Anomaly Detection:** Checked living area (`area_sqm`), bedroom/bathroom counts, and rental payment periods to resolve invalid entries while preserving valid luxury listings.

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
   pip install pandas numpy
   ```
3. **Run the data cleaning notebook:**
   Open and run `notebooks/01_data_cleaning.ipynb`.
