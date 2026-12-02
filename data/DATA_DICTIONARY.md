# Data dictionary - IBM Telco Customer Churn

Source (stable link): https://github.com/IBM/telco-customer-churn-on-icp4d  (file `data/Telco-Customer-Churn.csv`, copy included in `data/`).
7,043 customers, one row per customer, 21 columns (1 ID, 19 features, 1 target).

| Column | Type | Meaning | Notes |
|---|---|---|---|
| customerID | id | unique customer id | dropped (identifier) |
| gender | categorical | Male / Female | sensitive attribute |
| SeniorCitizen | binary (0/1 -> No/Yes) | age 65+ | sensitive attribute |
| Partner | Yes/No | has a partner | |
| Dependents | Yes/No | has dependents | |
| tenure | numeric (0-72) | months with the company | strongest numeric predictor |
| PhoneService | Yes/No | has phone service | |
| MultipleLines | Yes/No/No phone service | | |
| InternetService | DSL/Fiber optic/No | | fibre churns more |
| OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies | Yes/No/No internet service | add-on services | |
| Contract | Month-to-month/One year/Two year | contract type | strongest predictor |
| PaperlessBilling | Yes/No | | |
| PaymentMethod | 4 categories | Electronic check, Mailed check, Bank transfer (auto), Credit card (auto) | |
| MonthlyCharges | numeric (18-119) | current monthly bill | |
| TotalCharges | numeric (19-8,685) | total billed so far | 11 blank values (tenure = 0) -> NaN -> imputed; ~ tenure x MonthlyCharges |
| Churn | target | Yes = customer left within the last month | 26.5 % positive |

Preprocessing (src/common.py): blank TotalCharges -> NaN; SeniorCitizen 0/1 -> No/Yes; median imputation + standardisation for numeric columns; most-frequent imputation + one-hot (binary columns collapsed to 1 column) for categorical columns -> 40 model inputs. All fitted on training folds only.
