"""Step 1 - data understanding: missing values, outliers, imbalance, leakage checks."""
import json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import OrdinalEncoder
from src.common import *

raw = load_raw()
X, y = load_data()
out = {"n_records": int(len(raw)), "n_features": len(FEATURES),
       "duplicates_without_id": int(raw.drop(columns="customerID").duplicated().sum()),
       "churn_rate": float(y.mean()), "imbalance_ratio": float((1 - y.mean()) / y.mean())}

# missing values (hidden: blank strings in TotalCharges)
blank = raw["TotalCharges"].astype(str).str.strip().eq("")
out["missing_TotalCharges"] = int(blank.sum())
out["missing_rows_tenure_values"] = raw.loc[blank, "tenure"].unique().tolist()
out["other_missing"] = int(raw.drop(columns="TotalCharges").isna().sum().sum())

# outliers (IQR rule) on numeric features
outl = {}
for c in NUM_COLS:
    s = X[c].dropna(); q1, q3 = s.quantile([.25, .75]); i = q3 - q1
    outl[c] = {"min": float(s.min()), "max": float(s.max()), "mean": float(s.mean()),
               "n_iqr_outliers": int(((s < q1 - 1.5 * i) | (s > q3 + 1.5 * i)).sum())}
out["outliers"] = outl

# leakage / redundancy checks
tc = X["TotalCharges"]; approx = X["tenure"] * X["MonthlyCharges"]
out["corr_TotalCharges_vs_tenure_x_Monthly"] = float(np.corrcoef(tc.fillna(0), approx)[0, 1])
Xo = OrdinalEncoder().fit_transform(X[CAT_COLS].astype(str))
mi = pd.Series(mutual_info_classif(np.c_[Xo, X[NUM_COLS].fillna(0)], y, random_state=SEED,
               discrete_features=[True] * len(CAT_COLS) + [False] * 3), index=CAT_COLS + NUM_COLS)
out["mutual_info_top5"] = mi.sort_values(ascending=False).head(5).round(4).to_dict()
out["max_mutual_info"] = float(mi.max())
out["churn_rate_by_contract"] = raw.groupby("Contract")["Churn"].apply(lambda s: float((s == "Yes").mean())).to_dict()
json.dump(out, open(RESULTS / "eda_summary.json", "w"), indent=2)

# plots
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
ax[0].bar(["No churn", "Churn"], np.bincount(y), color=["#4c78a8", "#e45756"]); ax[0].set_title("Class balance")
for c, a in zip(["tenure", "MonthlyCharges"], ax[1:]):
    a.hist([X.loc[y == 0, c], X.loc[y == 1, c]], bins=25, label=["No churn", "Churn"], color=["#4c78a8", "#e45756"])
    a.set_title(f"{c} by class"); a.legend()
plt.tight_layout(); plt.savefig(FIGS / "eda_overview.png", dpi=130); plt.close()
fig, ax = plt.subplots(figsize=(6, 3.4))
mi.sort_values().plot.barh(ax=ax, color="#4c78a8"); ax.set_title("Mutual information with churn (no feature near 1 -> no leakage)")
plt.tight_layout(); plt.savefig(FIGS / "eda_mutual_info.png", dpi=130); plt.close()
print(json.dumps(out, indent=2))
