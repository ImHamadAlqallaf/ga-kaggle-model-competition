# Bahrain Rental Price Prediction

Predicting monthly residential rent (in BHD) across Bahrain, from small studios in Juffair and Manama to villas in Amwaj Islands, Diyar Al-Muharraq, Reef Island, and Saar.

## What this project is

I am working through a Kaggle competition to estimate monthly listing prices (`rent`) using property details, neighborhood labels, coordinates, furnishing status, and whether electricity and water (EWA) are included.

Instead of jumping straight to heavy models, I split the work into three straightforward notebooks and improved one step at a time.

## Files and folders

```text
bahrain-rental-price-prediction/
├── data/
│   ├── original-datasets/
│   │   ├── train.csv                        # Raw training data
│   │   ├── test.csv                         # Raw Kaggle test set
│   │   └── sample_submission.csv            # Submission format template
│   ├── cleaned-datasets/
│   │   ├── train_clean.csv                  # Cleaned training data from notebook 1
│   │   └── test_clean.csv                   # Cleaned test data using training medians
│   └── submission/
│       ├── submission_dummy_clean_test.csv  # Median baseline (266.98)
│       ├── submission_lr_v1.csv             # Linear Regression on raw test (137.70)
│       ├── submission_ridge_v2.csv          # RidgeCV on raw test (134.04)
│       ├── submission_lr_v3.csv             # Linear Regression on clean test (139.59)
│       ├── submission_ridge_v4.csv          # RidgeCV on clean test (136.93)
│       ├── submission_knn_v5.csv            # Tuned KNN Regressor (117.55)
│       ├── submission_dt_v6.csv             # Tuned Decision Tree Regressor (120.73)
│       ├── submission_bagging_v7.csv        # Tuned Bagging Regressor (109.46)
│       └── submission_hgb_v8.csv            # Tuned HistGradientBoostingRegressor (109.64)
├── notebooks/
│   ├── 01-data-cleansing.ipynb              # Missing values, duplicates, outlier cleanup
│   ├── 02-eda.ipynb                         # Distributions, category plots, correlations
│   └── 03-modeling.ipynb                    # Pipelines, baselines, linear models, KNN, trees, ensembles
└── README.md
```

## How I built it

### 1. Data cleansing (`notebooks/01-data-cleansing.ipynb`)
- Checked missing values visually with `missingno` and dropped 13 columns that were either empty or just IDs and links (`URL`, `offer`, `down_payment`, `payment_methods`, `completion_status`, `price_per_sqm`, `plot_size_sqm`, `agent_id`, `broker_id`, `floor_plans`, `listing_date`, `availability_date`, `location_full`).
- Removed duplicate rows, filled blank text columns with `'Unknown'`, and filled blank numeric columns with the median.
- Replaced tiny broken sizes (`area_sqm < 10`) with the median and kept training rents between `50` and `10,000` BHD.
- Applied the exact same cleaning rules to `test.csv` using medians computed strictly from `house_training_clean` (preserving all `6,941` rows and avoiding data leakage) to export `test_clean.csv`.

### 2. Exploratory data analysis (`notebooks/02-eda.ipynb`)
- Monthly `rent` is skewed to the right (median `450` BHD, mean `580` BHD), because a smaller group of villas pulls the average up. Using `np.median` on bar charts gave a much clearer picture of typical rents.
- Villas and compounds sit well above apartments, and areas like Reef Island, Diyar Al-Muharraq, Saar, and Seef sit near the top.
- Bigger floor area, more bedrooms, furnished listings (`YES`), and EWA-inclusive listings all tend to rent for more.

### 3. Modeling (`notebooks/03-modeling.ipynb`)
- Put `SimpleImputer`, `StandardScaler`, and `OneHotEncoder(handle_unknown='ignore')` inside a `scikit-learn` `Pipeline` so preprocessing stays leak-free across validation splits and test predictions.
- Started with a median `DummyRegressor` and plain `LinearRegression` on 13 features (`80/20` split with `X_train`, `X_test`, `y_train`, `y_test`), then added `area` and `period` (15 features total) with `RidgeCV` and 5-fold `KFold` cross-validation.
- Compared raw test vs. cleaned test submissions (`v1`/`v2` vs. `v3`/`v4`) to see how test-set cleaning affected public Kaggle scores.
- Moved into non-linear and ensemble models tuned with `GridSearchCV`: `KNeighborsRegressor` (`v5`), `DecisionTreeRegressor` (`v6`), `BaggingRegressor` (`v7`), and `HistGradientBoostingRegressor` (`v8`) with `loss='absolute_error'`.

## Kaggle leaderboard progress

| File | Model | What changed | Public Score |
| :--- | :--- | :--- | :---: |
| `submission_dummy_clean_test.csv` | `DummyRegressor` | Median rent baseline on cleaned test set | 266.98 |
| `submission_lr_v1.csv` | `LinearRegression` | 13 basic numeric and categorical features (raw test) | 137.70 |
| `submission_ridge_v2.csv` | `RidgeCV` | Added `area` and `period` (15 features) with regularization (raw test) | 134.04 |
| `submission_lr_v3.csv` | `LinearRegression` | 13 basic features evaluated on cleaned test set | 139.59 |
| `submission_ridge_v4.csv` | `RidgeCV` | 15 features with regularization evaluated on cleaned test set | 136.93 |
| `submission_knn_v5.csv` | `KNeighborsRegressor` | Tuned neighbor count, weights, and distance metric via `GridSearchCV` | 117.55 |
| `submission_dt_v6.csv` | `DecisionTreeRegressor` | Tuned tree depth and leaf/split sizes on 15 features | 120.73 |
| `submission_bagging_v7.csv` | `BaggingRegressor` | Bootstrap ensemble of tuned decision trees | **109.46** |
| `submission_hgb_v8.csv` | `HistGradientBoostingRegressor` | Histogram-based gradient boosting optimizing `absolute_error` | 109.64 |

## Running it locally

```bash
git clone https://github.com/ImHamadAlqallaf/ga-kaggle-model-competition.git
cd ga-kaggle-model-competition
pip install pandas numpy matplotlib seaborn missingno scikit-learn
```

Run the notebooks in order: `01-data-cleansing.ipynb`, then `02-eda.ipynb`, then `03-modeling.ipynb`.
