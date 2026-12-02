# Experiment log (including unsuccessful trials)

Numbers come from `results/` (seed 42). "val" = 5-fold CV on the training set; "test" = untouched hold-out (used once at the end).

| # | What was tried | Result | Decision |
|---|---|---|---|
| 1 | EDA: missing values, outliers, imbalance, leakage checks | 11 hidden blanks in TotalCharges (tenure 0); no IQR outliers; 26.5% churn; max mutual information 0.098; TotalCharges ~ tenure x MonthlyCharges | impute inside pipeline; keep all columns; drop customerID |
| 2 | First run of the model comparison with the NumPy KNN | **Failed**: CV AUC = NaN for the scratch KNN. Cause: class inherited `(BaseEstimator, ClassifierMixin)` in the wrong order, so scikit-learn did not treat it as a classifier and the ROC-AUC scorer received a 2-column array | fixed the base-class order (`ClassifierMixin` first); re-ran; scratch KNN now equals sklearn KNN (CV AUC 0.838 vs 0.839) |
| 3 | KNN scratch vs sklearn on identical inputs | 100% agreement for k >= 5; one differing sample for k = 1, 3 (distance ties from duplicate customers) | documented; scratch KNN is ~10-15x slower |
| 4 | Raw vs scaled features | KNN AUC 0.783 -> 0.824; SVM F1 = 0 raw (predicts no churner) -> 0.574 scaled; LR and tree unchanged | always scale distance/kernel models |
| 5 | Feature reduction (MI top-k, PCA) | k = 10-15 equal to all features (within 1 std); k = 5 loses 0.02-0.04 AUC; PCA never better | keep all features |
| 6 | Validation curves | KNN k=1: 0.998 vs 0.647; unpruned tree 1.000 vs 0.658; stump 0.729 vs 0.729 | grids restricted to regions around the validation peak |
| 7 | Tuning of 7 models + dummy baseline, thresholds from out-of-fold scores | LR and RF best (validation cost 0.423 / 0.422) | rule: tie within 0.005 -> simpler model -> LR |
| 8 | Default threshold 0.5 vs cost-optimal threshold 0.17 | LR test cost 0.672 -> 0.428 | use validation-chosen threshold |
| 9 | Sigmoid calibration of the final LR | ECE 0.026 -> 0.026, Brier 0.1386 -> 0.1384: **no real gain** | kept (harmless) and reported honestly |
| 10 | Leakage demo (500 noise features) | selection outside CV: AUC 0.674; inside CV: 0.450 | all selection inside pipelines |
| 11 | class_weight='balanced' (LR) | val cost 0.425 vs 0.423 reference: **no gain** | rejected, threshold tuning does the same job |
| 12 | RF class_weight='balanced_subsample' | val cost 0.421 vs 0.422: no real change | rejected |
| 13 | LR without TotalCharges (collinear) | val cost 0.431 vs 0.423: **worse** | kept TotalCharges |
| 14 | LR without gender, PhoneService, MultipleLines | 0.422 vs 0.423: no change | kept (no reason to remove; gender removal is a fairness question) |
| 15 | LR without scaling | no change (as expected for LR) | - |
| 16 | Unpruned tree / depth-1 tree | val cost 0.806 / 0.465: **worse** (over/underfit) | confirms Experiment 3 |
| 17 | Robustness (missing values, noise, shifts) | LR is the least robust model (AUC 0.760 with 20% missing vs RF 0.827); prior shift to 10% churn -> precision 0.19 | reported as main limitation; RF is the alternative if data quality is poor |

Not done / ideas for future work: time-based split (no dates in the data), SMOTE/oversampling, gradient boosting, fairness analysis with real group metrics, probability calibration on a separate calibration set.
