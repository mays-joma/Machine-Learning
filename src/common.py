"""Shared utilities: data loading, split, preprocessing, cost-based threshold selection.

Everything that must be reproducible lives here (fixed seed, fixed split).
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "Telco-Customer-Churn.csv"
RESULTS = ROOT / "results"
FIGS = RESULTS / "figures"
MODELS = ROOT / "models"
for p in (RESULTS, FIGS, MODELS):
    p.mkdir(exist_ok=True, parents=True)

NUM_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
CAT_COLS = ["gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
            "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
            "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
            "Contract", "PaperlessBilling", "PaymentMethod"]
FEATURES = NUM_COLS + CAT_COLS

# ---- Cost model (assumption, documented in the report) -----------------------
# Missing a churner (FN) = lost customer revenue  -> cost 5 units
# Contacting a loyal customer with an offer (FP) = wasted retention offer -> 1 unit
COST_FN = 5.0
COST_FP = 1.0


def load_raw():
    return pd.read_csv(DATA_PATH)


def load_data():
    """Return X (DataFrame of the 19 features), y (0/1 churn)."""
    df = load_raw()
    # 11 blank TotalCharges (customers with tenure 0) -> NaN, handled by the imputer
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    y = (df["Churn"] == "Yes").astype(int).to_numpy()
    X = df[FEATURES].copy()          # customerID is an identifier -> dropped (leakage/ID)
    return X, y


def get_split():
    """Fixed stratified 80/20 hold-out. Test set is only used for final evaluation."""
    X, y = load_data()
    return train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)


def make_preprocessor(scale=True, drop_cols=()):
    """Imputation + (optional) scaling + one-hot. Fitted ONLY on training folds
    because it is always placed inside a Pipeline."""
    num = [c for c in NUM_COLS if c not in drop_cols]
    cat = [c for c in CAT_COLS if c not in drop_cols]
    num_steps = [("imp", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("sc", StandardScaler()))
    cat_steps = [("imp", SimpleImputer(strategy="most_frequent")),
                 ("oh", OneHotEncoder(handle_unknown="ignore", drop="if_binary",
                                      sparse_output=False))]
    return ColumnTransformer([("num", Pipeline(num_steps), num),
                              ("cat", Pipeline(cat_steps), cat)])


def make_pipeline(model, scale=True, selector=None, drop_cols=()):
    steps = [("prep", make_preprocessor(scale, drop_cols))]
    if selector is not None:
        steps.append(("sel", selector))
    steps.append(("clf", model))
    return Pipeline(steps)


# ---- Decision-theoretic helpers ---------------------------------------------
def expected_cost(y, pred, c_fn=COST_FN, c_fp=COST_FP):
    y = np.asarray(y); pred = np.asarray(pred)
    fn = np.sum((y == 1) & (pred == 0)); fp = np.sum((y == 0) & (pred == 1))
    return (c_fn * fn + c_fp * fp) / len(y)


def best_threshold(y, p, c_fn=COST_FN, c_fp=COST_FP):
    """Threshold minimising expected cost on VALIDATION (out-of-fold) scores."""
    grid = np.linspace(0.02, 0.98, 97)
    costs = np.array([expected_cost(y, (p >= t).astype(int), c_fn, c_fp) for t in grid])
    i = int(np.argmin(costs))
    return float(grid[i]), float(costs[i]), grid, costs


def scores(model, X):
    """Probability-like score in [0,1] for any classifier."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    d = model.decision_function(X)
    return 1 / (1 + np.exp(-d))
