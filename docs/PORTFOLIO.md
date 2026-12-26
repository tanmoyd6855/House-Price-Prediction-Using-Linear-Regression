# Presenting Nivasa | Tanmoy Dhar

## Three résumé bullets

- Built a Bengaluru home-price estimator using 12,381 cleaned records, grouped cross-validation and randomized tuning across five regression families. Extra Trees reduced validation RMSE by 5.2% relative to linear regression.
- Evaluated 1,857 held-out properties, achieving R² of 0.691 and median absolute error of ₹13.01 lakh. Added SHAP explanations and calibrated intervals with 90.15% observed coverage.
- Integrated FastAPI, Streamlit, Plotly and SQLite/PostgreSQL for single and batch predictions, comparison and drift monitoring. Added versioned artifacts, Docker Compose configuration and 34 automated tests.

## GitHub description

Bengaluru home-price estimator with grouped model selection, SHAP explanations, calibrated prediction intervals, a FastAPI backend, a Streamlit dashboard and tested PostgreSQL and SQLite storage.

## LinkedIn draft

How reliable is a house-price estimate when two homes have the same floor area and very different prices?

I extended my original Bengaluru linear regression notebook into Nivasa, a Python application that lets users compare homes, inspect model explanations and download batch results. I compared five model families using identical validation data. Extra Trees achieved the lowest validation RMSE.

The most useful finding came from looking beyond the average. The 90% prediction intervals covered 90.15% of held-out prices overall, but only 61.54% of the 39 homes above ₹5 crore. This is why I included segment errors alongside individual predictions.

The application uses FastAPI, Streamlit, Plotly, scikit-learn and SHAP. I tested storage with SQLite and PostgreSQL and added Docker and CI configuration. My next improvement would be to collect dated transactions and measure how predictions hold up over time.

#MachineLearning #Python #DataScience #FastAPI #MLOps

## Two-minute interview walkthrough

“My original project was a linear regression notebook for Bengaluru home prices. I wanted to make it possible for someone to enter a property, compare two neighbourhoods and understand how uncertain each estimate was.

I started with 13,320 historical records. I normalized the locations, converted floor-area ranges to their midpoints, applied explicit scope rules and removed duplicate records. That left 12,381 rows. One important decision was to exclude price per square foot from training because calculating it requires the price we are trying to predict.

I kept identical property profiles together across splits. I tuned five regression families using grouped three-fold cross-validation and ranked them on a separate validation subset. Extra Trees won with validation RMSE of 94.17 lakh, compared with 99.28 for linear regression. I refitted it on the training and selection rows and used a separate calibration subset for prediction intervals.

On 1,857 test properties, median absolute error was 13.01 lakh. The intervals covered about 90% of prices overall. But the most expensive properties were much harder to predict. The dashboard shows this limitation, and SHAP helps explain why a particular estimate moved up or down.

I saved preprocessing and the model together, exposed them through FastAPI and built a Streamlit interface. I tested single and batch predictions, invalid inputs, database storage and model consistency. For a real deployment, I would first collect newer transactions and evaluate on a future time period.”

## Twenty interview questions and answers

1. **Why use regression?** The output is a continuous amount in INR lakhs. Regression lets us measure the size of the error directly in the same unit.
2. **What was your baseline?** Linear regression used the same engineered inputs and validation set as the ensembles. The comparison isolates the change in model family more fairly than comparing against an older, differently cleaned notebook.
3. **Why exclude price per square foot?** Multiplying it by area nearly reconstructs the target. It is only useful here for descriptive summaries after evaluation or as an output derived from an estimate.
4. **How did you handle floor-area ranges?** I used the midpoint of a two-number range. I skipped ambiguous units. A production version should convert verified units explicitly and retain a range indicator.
5. **Why group identical inputs?** Two otherwise identical profiles can list slightly different prices. Putting one in training and one in evaluation can make performance look optimistic. All matching profiles stay together in the outer splits.
6. **What does the pipeline learn?** Median imputations, area-type categories, smoothed location encodings and regression parameters. Because preprocessing is inside the search pipeline, held-out fold rows do not influence the fitted transformations.
7. **How is target encoding safe here?** The encoder cross-fits within training, excluding each row’s own label when creating its training feature. The outer validation, calibration and test labels never fit the encoding used to score them.
8. **What about a new neighbourhood?** Its location signal falls back to a training-wide average. The response includes a warning. A location with fewer than ten fitting records also receives a caution.
9. **Why RandomizedSearchCV?** It evaluates a fixed budget of parameter combinations. Six settings per ensemble and two for the linear model give 78 cross-validation fits across three folds, before refitting.
10. **How do Extra Trees differ from Random Forest?** Extra Trees randomize candidate thresholds and normally use the full sample per tree. Random Forest typically optimizes thresholds on bootstrap samples. The observed winner came from validation.
11. **Why choose RMSE?** Squaring errors gives large misses more weight. Since expensive homes can dominate this measure, I also report MAE, median absolute error and performance by price band.
12. **Is R² of 0.691 equivalent to 69.1% accuracy?** No. It describes the reduction in squared error relative to predicting the test-set mean. It does not give the fraction of homes estimated correctly.
13. **Did the model overfit?** The training RMSE of 59.75 lakh is below the selection RMSE of 94.17. That gap is a warning. I would inspect the price distribution across folds and compare simpler models on repeated grouped splits before drawing a firm conclusion.
14. **How did you construct intervals?** I divided the calibration errors by a price scale, ranked the resulting absolute scores and took the finite-sample 90% conformal quantile. Each new estimate receives a radius proportional to its scale.
15. **Why can a nominal 90% interval miss luxury homes?** Marginal coverage does not guarantee coverage for every segment. There were only 39 test homes above ₹5 crore, and the model often underestimated them.
16. **How do you check SHAP explanations?** I sum each feature contribution and the base value and compare the result with the unrounded prediction. For the example Whitefield home, these take the estimate from about ₹112.68 lakh to ₹75.04 lakh.
17. **How do you prevent training and serving mismatch?** The artifact contains the feature transformations and estimator together. Tests compare API predictions with direct pipeline output and recompute the reported test metrics.
18. **How does a failed batch behave?** Pydantic validates every property first. An invalid record yields a 422 response before writing any results. Valid rows are inserted in a single transaction. The tests check both order and isolation.
19. **What can monitoring tell you?** It flags shifts in floor area, bedroom count, predicted price and unseen-location frequency. Without later sale prices it cannot establish whether accuracy declined.
20. **How would you recover from a bad model release?** Stop the services, select a previously evaluated run, verify its manifest, restore the matching model and reports, run the tests and restart. Rebuild serving images for container deployments.

## Live demonstration

Start with the default estimate and switch on the local explanation. Compare the same layout in Hebbal. Then show the four example CSV rows, open the error table by price bracket and explain why the high-value segment needs better evidence. Finish with the history page and the saved model report.
