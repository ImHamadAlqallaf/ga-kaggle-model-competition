# Bahrain Rental Price Prediction

Predicting monthly residential rent (in BHD) across Bahrain, from small studios in Juffair and Manama to villas in Amwaj Islands, Diyar Al-Muharraq, Reef Island, and Saar.

## What this project is

I am working through a Kaggle competition to estimate monthly listing prices (`rent`) using property details, neighborhood labels, coordinates, furnishing status, and whether electricity and water (EWA) are included.

Instead of jumping straight to heavy models, I split the work into three straightforward notebooks and improved one step at a time.

## Files and folders

```text
bahrain-rental-price-prediction/
├── data/
│   ├── train.csv                    # Raw training data
│   ├── test.csv                     # Raw Kaggle test set (kept untouched)
│   ├── sample_submission.csv        # Submission format template
│   ├── train_clean.csv              # Cleaned training data from notebook 1
│   ├── submission_lr_baseline.csv   # First submission (137.70)
│   └── submission_ridge_v2.csv      # Second submission (134.04)
├── notebooks/
│   ├── 01-data-cleansing.ipynb      # Missing values, duplicates, outlier cleanup
│   ├── 02-eda.ipynb                 # Distributions, category plots, correlations
│   └── 03-modeling.ipynb            # Pipelines, baseline, Linear Regression, RidgeCV
└── README.md
```

## How I built it

### 1. Data cleansing (`notebooks/01-data-cleansing.ipynb`)
- Checked missing values visually with `missingno` and dropped 13 columns that were either empty or just IDs and links (`URL`, `offer`, `down_payment`, `payment_methods`, `completion_status`, `price_per_sqm`, `plot_size_sqm`, `agent_id`, `broker_id`, `floor_plans`, `listing_date`, `availability_date`, `location_full`).
- Removed duplicate rows, filled blank text columns with `'Unknown'`, and filled blank numeric columns with the median.
- Replaced tiny broken sizes (`area_sqm < 10`) with the median and kept training rents between `50` and `10,000` BHD.

### 2. Exploratory data analysis (`notebooks/02-eda.ipynb`)
- Monthly `rent` is skewed to the right (median `450` BHD, mean `580` BHD), because a smaller group of villas pulls the average up. Using `np.median` on bar charts gave a much clearer picture of typical rents.
- Villas and compounds sit well above apartments, and areas like Reef Island, Diyar Al-Muharraq, Saar, and Seef sit near the top.
- Bigger floor area, more bedrooms, furnished listings (`YES`), and EWA-inclusive listings all tend to rent for more.

### 3. Modeling (`notebooks/03-modeling.ipynb`)
- Kept `test.csv` untouched on disk and put `SimpleImputer`, `StandardScaler`, and `OneHotEncoder(handle_unknown='ignore')` inside a `scikit-learn` `Pipeline` so missing values in `test_df` get handled cleanly at prediction time.
- Started with a median `DummyRegressor` and plain `LinearRegression` on 13 features (`80/20` split with `X_train`, `X_test`, `y_train`, `y_test`), then refit on all training rows to export my first submission.
- For my second submission, I added `area` and `period` (15 features total), switched to `RidgeCV` so rare neighborhoods do not swing predictions too hard, and checked 5-fold `KFold` cross-validation on `X_train`.

## Kaggle leaderboard progress

| File | Model | What changed | Public Score |
| :--- | :--- | :--- | :---: |
| `submission_lr_baseline.csv` | `LinearRegression` | 13 basic numeric and categorical features | 137.70 |
| `submission_ridge_v2.csv` | `RidgeCV` | Added `area` and `period` (15 features) with regularization | **134.04** |

## Running it locally

```bash
git clone https://github.com/ImHamadAlqallaf/bahrain-rental-price-prediction.git
cd bahrain-rental-price-prediction
pip install pandas numpy matplotlib seaborn missingno scikit-learn
```

Run the notebooks in order: `01-data-cleansing.ipynb`, then `02-eda.ipynb`, then `03-modeling.ipynb`.
