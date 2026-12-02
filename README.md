# Machine Learning Decision Support System - Customer Churn Early Warning
An-Najah National University - Data Mining & Machine Learning semester project.

**Decision:** which telecom customers to contact with a retention offer. **Cost model:** missed churner (FN) = 5, needless offer (FP) = 1.
**Data:** IBM Telco Customer Churn (7,043 rows, 19 features) - https://github.com/IBM/telco-customer-churn-on-icp4d (copy in `data/`).

## Quick start
```bash
pip install -r requirements.txt
python run_all.py            # EDA + all experiments + final model + tables/figures (~10-15 min, 1 CPU)
python build_report.py       # regenerates report/Technical_Report.docx from results/
streamlit run app.py         # decision-support app
pytest -q                    # unit tests (scratch KNN == sklearn KNN)
python -m src.trace_prediction 3 5   # manual trace of a KNN prediction (row 3 of test set, k=5)
```
Seed 42 everywhere; fixed stratified 80/20 hold-out (test set used once for final evaluation).

## Layout
| Path | Content |
|---|---|
| `src/common.py` | data loading, fixed split, preprocessing pipeline, cost model, threshold selection |
| `src/knn_scratch.py` | **KNN from scratch (NumPy)**, verified against sklearn |
| `src/eda.py` | data understanding (missing, outliers, imbalance, leakage) |
| `src/stage1_compare.py` | baseline + 7 models, CV tuning, validation thresholds, test metrics, ROC/confusion/cost plots |
| `src/stage2_experiments.py` | Exp. 1 scaling, Exp. 2 feature selection/PCA, Exp. 3 under/overfitting curves |
| `src/stage3_final.py` | model selection, calibration, final test, Exp. 5 robustness, error analysis, saves `models/` |
| `src/stage4_verify_extra.py` | scratch-vs-sklearn verification, leakage demo, extra/unsuccessful trials |
| `app.py` | Streamlit app (single customer, CSV batch, model card) |
| `results/` | all CSV/JSON tables and `figures/` |
| `report/Technical_Report.docx` | technical report (7 pages) |
| `EXPERIMENT_LOG.md`, `AI_DISCLOSURE.md`, `CONTRIBUTIONS.md`, `DEFENSE_GUIDE.md`, `data/DATA_DICTIONARY.md` | deliverables / defense preparation |

## Headline results (hold-out test)
Final model: Logistic Regression + sigmoid calibration, threshold 0.17 chosen on validation data:
ROC-AUC 0.841, recall 0.90, precision 0.45, expected cost 0.428 vs 0.735 for contacting everybody.
See the report for experiments, robustness failures (LR is sensitive to missing values) and limitations.
