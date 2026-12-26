# Model card | Bengaluru historical prices

## Data lineage

The starting point is Tanmoy Dhar's [original project](https://github.com/tanmoyd6855/House-Price-Prediction-Using-Linear-Regression). The notebook in this archive matches Git blob `4a8bbfcce839fc72ec7e84dac2985a8d272b2d4e`. It is an archival reference and can contain older notebook outputs. You can run the app independently of it.

The original extended project folder and its processed CSV were unavailable. The replacement preprocessing pipeline uses [Amitabha Chakraborty’s Bengaluru House price data](https://www.kaggle.com/datasets/amitabhajoy/bengaluru-house-price-data), version 2. [Kaggle metadata](https://www.kaggle.com/api/v1/datasets/view/amitabhajoy/bengaluru-house-price-data) lists CC0 public domain and a 2018 update. The 13,320 by 9 shape, opening records and observed missing counts agree with the original notebook. This is a public source copy. The original local CSV was unavailable for byte comparison.

- Source file [Bengaluru_House_Data.csv](../data/raw/Bengaluru_House_Data.csv)
- Raw SHA-256 `7b3e1361fcb64348d49eeb83d1e976738dc64bc978536df3438cf7b36f601b28`
- [Cleaning report](../data/processed/cleaning_report.json) and [clean CSV](../data/processed/cleaned_house_data.csv)
- The notebook multiplies price by 100,000 to convert it to rupees. All model training, metrics, interval calculations and SHAP contributions use INR lakhs. MSE uses squared lakhs.

## Input contract

| Column | Rule |
|---|---|
| `location` | Required locality name, whitespace normalized and title-cased. Spelling variants can remain distinct. |
| `total_sqft` | Required area in sq ft from 300 to 10,000. A numeric range in raw training data becomes its midpoint. The API accepts one number. |
| `bhk` | Required bedroom count from 1 to 10. Raw `size` can supply the leading integer. Minimum area per bedroom is 150 sq ft. |
| `bath` | Optional whole number from 1 to 12. |
| `balcony` | Optional whole number from 0 to 3. |
| `area_type` | Super built-up Area, Built-up Area, Plot Area or Carpet Area. The first is used if this field is omitted. |
| `price` | Positive finite target in lakhs. Training only. |

A compatible Part 2 CSV needs the required training fields above and at least 300 rows across at least 100 distinct profiles. Optional columns should be retained where possible. Missing bath or balcony values receive a training-fold median and a missingness indicator. An entirely absent numeric column is retained with the imputer's empty-column fill. For a new dataset, check the actual area types, units, legitimate ranges and representativeness before relying on the defaults.

## Cleaning and leakage controls

Of 13,320 raw rows, 246 failed validity or scope rules and 693 repeated the retained fields and target. That left 12,381 records with 1,243 distinct location strings. Ambiguous area units are excluded. The rules define the scope and do not prove every excluded row was erroneous.

1. Keep only inputs a user can provide before valuation. Neither price nor price per square foot enters the model as a feature. No filtering uses a neighbourhood's full-sample prices. The separate market summary computes median unit prices **after evaluation**.
2. Shuffle distinct profiles with seed 42. A profile is the six model inputs, including missingness. Keep all identical profiles in a single partition, even if quoted prices differ. This protects against repeating the same inputs across sets. It cannot identify different records for one property if its details changed.
3. Allocate approximately 70% for training, 15% for validation and 15% for testing. Divide validation into selection and calibration to avoid using calibration errors to choose the winning model.

| Partition | Rows | Use |
|---|---:|---|
| Training | 8,667 | Search settings with three grouped cross-validation folds |
| Model selection | 928 | Rank model families on RMSE |
| Calibration | 929 | Estimate the interval radius after the final fit |
| Test | 1,857 | Evaluate point predictions, coverage and segments |

4. In each pipeline, derive area per bedroom, include missingness flags, impute numeric values and one-hot encode area type. A scikit-learn TargetEncoder uses five internal cross-fitting folds, continuous labels and smoothing of 8. A row's own price is excluded when encoding that training row. These internal folds operate on rows within the fitting subset. The outer search folds and holdout partitions are grouped. Unknown locations receive the fitting-set global mean and a warning.
5. Compare two linear settings and six settings for each ensemble. Fit the winner again on 9,595 training-plus-selection rows. The selected Extra Trees model uses 240 trees, 75% of features per split, at least four samples per leaf, and unrestricted depth.
6. In-sample errors use the fitted encoder and can look optimistic. The [comparison](../reports/metrics/validation_model_comparison.csv) shows an Extra Trees train-to-validation RMSE rise from 59.75 to 94.17 lakh. This gap motivates caution about overfitting and the impact of expensive outliers. The small edge over Random Forest does not establish statistical superiority.

## Intervals and interpretation

For each calibration example use the absolute residual divided by the greater of the point estimate and 20 lakh. The finite-sample rank is the ceiling of 0.90 times 930, or 837. The resulting factor is 0.47294. Multiply this factor by the same price scale on a new home, add or subtract it from the prediction, and clip the lower bound at zero.

The interval targets marginal 90% coverage under exchangeable calibration and future scores. Repeated profiles, unusual homes, shifts over time and geographic differences weaken that assumption. The observed coverage is empirical. It cannot guarantee a particular home's sale price. Mean width was ₹108.58 lakh. [Coverage by price](../reports/metrics/error_by_price_band.csv) shows substantial undercoverage in the upper tail.

SHAP uses the tree explainer for the winner. One-hot area-type contributions are added back together. The [global ranking](../reports/metrics/importance.csv) averages absolute values across 160 randomly sampled held-out homes. Floor area, area type and neighbourhood contributed the most in that sample. Dependence between area and area per bedroom can distribute attribution across both features. These are model explanations, not causal effects. The test suite checks whether the base value plus the individual effects reproduces the model output before any zero floor.

## Error review

- The 911 homes between 1,001 and 1,500 sq ft had MAE of ₹16.07 lakh. The 173 above 2,500 sq ft had MAE of ₹117.05 lakh. See [area bands](../reports/metrics/error_by_size_band.csv).
- Whitefield had 96 test records and ₹33.90 lakh MAE. Sarjapur Road had 65 records and ₹25.12 lakh MAE. Compare sample counts before drawing conclusions from [locality errors](../reports/metrics/error_by_location.csv).
- The residual is actual price minus prediction. Positive bias indicates underestimation. For properties above ₹5 crore, signed mean residual was about ₹192.56 lakh.

![Test residuals and predictions](../reports/figures/test_diagnostics.png)

## Intended use

Use this as an educational portfolio and an example of a reproducible prediction service. Prices are historical. The model lacks exact coordinates, property condition, reliable transaction dates and current supply. Do not use it as a formal valuation, a lending decision or the sole basis for buying or selling a home. For a fresh deployment, collect dated outcomes and evaluate on a later, independent period. Repeatedly changing the model in response to these test scores would invalidate that holdout.
