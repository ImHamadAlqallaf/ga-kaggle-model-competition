# Bahrain Rental Price Prediction

Predicting monthly residential rent (in BHD) across Bahrain, from small studios in Juffair and Manama to villas in Amwaj Islands, Diyar Al-Muharraq, Reef Island, and Saar.

## What this project is

I worked through a Kaggle competition to estimate monthly listing prices (`rent`) using property details, neighborhood labels, coordinates, furnishing status, and whether electricity and water (EWA) are included.

Instead of jumping straight to heavy models, I split the work into three straightforward notebooks and improved one step at a time.

## Files and folders

```text
bahrain-rental-price-prediction/
├── data/
│   ├── original-datasets/
│   │   ├── train.csv                          # Raw training data
│   │   ├── test.csv                           # Raw Kaggle test set
│   │   └── sample_submission.csv              # Submission format template
│   ├── cleaned-datasets/
│   │   ├── train_clean.csv                    # Cleaned training data from notebook 1
│   │   └── test_clean.csv                     # Cleaned test data using training medians
│   └── submission/
│       ├── submission_dummy_clean_test.csv    # Median baseline (266.98)
│       ├── submission_lr_v1.csv               # Linear Regression on raw test (137.70)
│       ├── submission_ridge_v2.csv            # RidgeCV on raw test (134.04)
│       ├── submission_lr_v3.csv               # Linear Regression on clean test (139.59)
│       ├── submission_ridge_v4.csv            # RidgeCV on clean test (136.93)
│       ├── submission_knn_v5.csv              # Tuned KNN Regressor (117.55)
│       ├── submission_dt_v6.csv               # Tuned Decision Tree Regressor (120.73)
│       ├── submission_bagging_v7.csv          # Tuned Bagging Regressor (109.46)
│       ├── submission_hgb_v8.csv              # Tuned HistGradientBoostingRegressor (109.64)
│       ├── submission_xgb_v9.csv              # Tuned XGBRegressor (104.46)
│       ├── submission_stack_svr_xgb_v10.csv   # SVR + XGBoost stack (108.05)
│       ├── submission_stack_et_xgb_v11.csv    # ExtraTrees + XGBoost stack (104.06)
│       ├── submission_quantile_v12_clean.csv  # Added Bahrain features + QuantileRegressor (132.12)
│       ├── submission_lgbm_v13_clean.csv      # Tuned LGBMRegressor on v12 features (105.96)
│       └── submission_stack_xgb_lgbm_et_v14.csv # XGBoost + LightGBM + ExtraTrees stack (104.19)
├── notebooks/
│   ├── 01-data-cleansing.ipynb                # Missing values, duplicates, outlier cleanup
│   ├── 02-eda.ipynb                           # Distributions, category plots, correlations
│   └── 03-modeling.ipynb                      # Presentation walkthrough, summary chart, and experiments
└── README.md
```

## How I built it

### 1. Data cleansing (`notebooks/01-data-cleansing.ipynb`)
- Looked at missing values with `missingno` and dropped 13 columns that were mostly empty or just links and IDs (`URL`, `offer`, `down_payment`, `payment_methods`, `completion_status`, `price_per_sqm`, `plot_size_sqm`, `agent_id`, `broker_id`, `floor_plans`, `listing_date`, `availability_date`, `location_full`).
- Removed duplicate listings, filled blank text spots with `'Unknown'`, and filled blank number spots with the median.
- Replaced tiny broken sizes (`area_sqm < 10`) with the median and kept training rents between `50` and `10,000` BHD.
- Cleaned `test.csv` with medians taken only from the cleaned training data so every single test row stayed in order without peeking at test answers.

### 2. Exploratory data analysis (`notebooks/02-eda.ipynb`)
- Monthly `rent` leans right (median `450` BHD, mean `580` BHD) because a smaller group of expensive villas pulls the average up. Using medians on bar charts showed what a normal renter actually pays.
- Villas and compounds sit way above apartments, and places like Reef Island, Diyar Al-Muharraq, Saar, and Seef sit near the top.
- More space, more bedrooms, furnished homes (`YES`), and EWA-included listings all tend to cost more.

### 3. Modeling (`notebooks/03-modeling.ipynb`)
- Put missing-value filling, scaling, and category encoding inside one `scikit-learn` pipeline so nothing from the validation or test split leaked into training.
- Started simple with a median guess and linear models (`v1` to `v4`), checking both raw and cleaned test files to see how that changed the score.
- Moved to neighbors and tree models (`v5` to `v9`), where matching the model goal directly to average BHD error made a clear difference.
- Tried combining different models together (`v10`, `v11`, and `v14`) plus extra layout ratios and distances to Seef, Juffair, Amwaj, and Saar (`v12` to `v14`). My best public score landed at `104.06` with the ExtraTrees and XGBoost stack (`v11`), with the three-model stack right behind at `104.19` (`v14`).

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
| `submission_bagging_v7.csv` | `BaggingRegressor` | Bootstrap ensemble of tuned decision trees | 109.46 |
| `submission_hgb_v8.csv` | `HistGradientBoostingRegressor` | Histogram-based gradient boosting optimizing `absolute_error` | 109.64 |
| `submission_xgb_v9.csv` | `XGBRegressor` | Tuned XGBoost optimizing `reg:absoluteerror` | 104.46 |
| `submission_stack_svr_xgb_v10.csv` | `StackingRegressor` (`SVR` + `XGBRegressor`) | Stacked smooth curve predictions with XGBoost | 108.05 |
| `submission_stack_et_xgb_v11.csv` | `StackingRegressor` (`ExtraTrees` + `XGBRegressor`) | Compact 3-fold `GridSearchCV` stack with `RidgeCV` meta-model | **104.06** |
| `submission_quantile_v12_clean.csv` | `QuantileRegressor` | Added layout ratios and Bahrain hub distances via `make_v12_features()` | 132.12 |
| `submission_lgbm_v13_clean.csv` | `LGBMRegressor` | Tuned LightGBM optimizing `regression_l1` on `v12` features | 105.96 |
| `submission_stack_xgb_lgbm_et_v14.csv` | `StackingRegressor` (`XGB` + `LGBM` + `ExtraTrees`) | Final 5-fold stack on `v12` features | 104.19 |

## Limitations

- I skipped the free-text descriptions, titles, and amenity lists, so things like a sea view, private pool, gym, or Navy-approved housing never reached the models.
- High-end villas vary a lot more in price than everyday flats, so even a few luxury listings can cause big misses.
- Asking prices on listing sites are not always the final signed rent, and EWA caps or flexible lease terms differ from landlord to landlord.
- Cleaning tiny broken floor sizes in the test file helped keep things consistent, though a few very small rooms in the raw test set were actually priced low to match their size.

## Running it locally

```bash
git clone https://github.com/ImHamadAlqallaf/ga-kaggle-model-competition.git
cd ga-kaggle-model-competition
pip install pandas numpy matplotlib seaborn missingno scikit-learn xgboost lightgbm
```

Run the notebooks in order: `01-data-cleansing.ipynb`, then `02-eda.ipynb`, then `03-modeling.ipynb`.
