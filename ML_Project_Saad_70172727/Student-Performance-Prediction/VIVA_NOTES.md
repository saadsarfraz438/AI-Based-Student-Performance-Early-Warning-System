# Viva notes (your project)
- **Regression or classification?** Regression predicts the score; a threshold rule turns it into a risk class.
- **Why Linear Regression, not Random Forest?** Lowest CV MAE (0.514 vs 1.127 RF, 1.559 Tree). Test R² 0.825 vs 0.735 and 0.596.
- **Meaning of MAE 0.418?** Predictions are off by about 0.42 marks on average.
- **Why is RMSE (1.522) much bigger than MAE?** A few large errors; squaring penalises them more.
- **R²:** 1 − SSres/SStot. 0.825 means about 82.5% of test variance is explained. It is not "accuracy".
- **Data leakage?** Imputer, scaler and encoder sit in a Pipeline, fitted only on training folds.
- **Overfitting evidence?** Random Forest train R² 0.877 vs test 0.735.
- **GridSearchCV?** Tries each hyperparameter combination with 5-fold cross-validation.
- **Parameter vs hyperparameter?** Coefficients are learned; max_depth is chosen before training.
- **Permutation importance?** Shuffle one feature and measure how much the error grows.
- **Numerical:** actual [60,70,80], predicted [62,68,77] → MAE 7/3 = 2.33, MSE 17/3 = 5.67, RMSE 2.38.
- **Numerical:** TP 40, FP 10, FN 20 → precision 0.80, recall 0.667, F1 0.727.

The viva covers the whole course: also revise deep learning using your Assignment 3.
