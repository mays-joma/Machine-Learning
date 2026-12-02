"""Stage 3: model selection, calibration, final one-shot test evaluation, robustness, error analysis."""
import json
import numpy as np, pandas as pd, joblib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import (roc_auc_score, precision_score, recall_score, f1_score,
                             brier_score_loss, confusion_matrix)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from src.common import *

X_tr, X_te, y_tr, y_te = get_split()
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
st = joblib.load(RESULTS / "_stage1.joblib"); tab = st["table"].set_index("model"); fitted = st["fitted"]

# ---- model selection: lowest VALIDATION cost; near-ties (<0.005) -> simpler model -------------
cand = tab.drop(index=[i for i in tab.index if i.startswith("Baseline")])
best_cost = cand.val_cost.min()
simplicity = ["Logistic Regression", "Decision Tree", "Naive Bayes", "KNN (sklearn)", "KNN (scratch)", "Random Forest", "SVM (RBF)"]
final_name = next(n for n in simplicity if n in cand.index and cand.loc[n, "val_cost"] <= best_cost + 0.005)
print("FINAL MODEL:", final_name, cand.loc[final_name, ["cv_auc", "val_cost"]].to_dict())

def ece(y, p, bins=10):
    idx = np.minimum((p * bins).astype(int), bins - 1); e = 0
    for b in range(bins):
        m = idx == b
        if m.any(): e += m.mean() * abs(y[m].mean() - p[m].mean())
    return e

# ---- calibration (Platt/sigmoid) fitted on training data only ---------------------------------
base = clone(fitted[final_name])
cal = CalibratedClassifierCV(base, method="sigmoid", cv=5)
oof_cal = cross_val_predict(cal, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
thr, vcost, grid, costs = best_threshold(y_tr, oof_cal)
cal.fit(X_tr, y_tr)
s_cal = cal.predict_proba(X_te)[:, 1]; s_raw = st["test_scores"][final_name]
calib = pd.DataFrame([dict(version="uncalibrated", brier=brier_score_loss(y_te, s_raw), ece=ece(y_te, s_raw), auc=roc_auc_score(y_te, s_raw)),
                      dict(version="sigmoid-calibrated", brier=brier_score_loss(y_te, s_cal), ece=ece(y_te, s_cal), auc=roc_auc_score(y_te, s_cal))])
calib.to_csv(RESULTS / "calibration.csv", index=False); print(calib.round(4))
plt.figure(figsize=(4.8, 4.2))
for s, l in [(s_raw, "uncalibrated"), (s_cal, "calibrated")]:
    fy, fx = calibration_curve(y_te, s, n_bins=8, strategy="quantile"); plt.plot(fx, fy, "o-", label=l)
plt.plot([0, 1], [0, 1], "k:"); plt.xlabel("predicted score"); plt.ylabel("observed churn rate")
plt.title(f"Reliability diagram - {final_name}", fontsize=9); plt.legend(); plt.tight_layout()
plt.savefig(FIGS / "calibration.png", dpi=130); plt.close()

# ---- FINAL one-shot evaluation on the untouched test set --------------------------------------
def full_metrics(y, s, t):
    p = (s >= t).astype(int); tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    return dict(precision=precision_score(y, p, zero_division=0), recall=recall_score(y, p), f1=f1_score(y, p),
                roc_auc=roc_auc_score(y, s), brier=brier_score_loss(y, s), cost=expected_cost(y, p),
                tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp), flagged=float(p.mean()))
final = full_metrics(y_te, s_cal, thr); print("FINAL", {k: round(v, 3) for k, v in final.items()})
final_05 = full_metrics(y_te, s_cal, 0.5)

# ---- sensitivity of threshold to cost ratio ----------------------------------------------------
rows = []
for r in (1, 2, 3, 5, 10, 20):
    t, vc, _, _ = best_threshold(y_tr, oof_cal, c_fn=float(r), c_fp=1.0)
    p = (s_cal >= t).astype(int)
    rows.append(dict(cost_ratio_FN_to_FP=r, threshold=t, recall=recall_score(y_te, p), precision=precision_score(y_te, p, zero_division=0),
                     flagged=p.mean(), test_cost=expected_cost(y_te, p, float(r), 1.0)))
pd.DataFrame(rows).to_csv(RESULTS / "cost_sensitivity.csv", index=False); print(pd.DataFrame(rows).round(3))

# ---- Experiment 5: robustness on COPIES of the evaluation data ---------------------------------
rng = np.random.default_rng(SEED)
def inject_missing(X, rate, r):
    Xc = X.copy().astype(object)
    mask = r.random(Xc.shape) < rate
    Xc = Xc.mask(pd.DataFrame(mask, index=Xc.index, columns=Xc.columns))
    for c in NUM_COLS: Xc[c] = pd.to_numeric(Xc[c])
    return Xc
sd = X_tr[NUM_COLS].std()
def add_noise(X, sigma, r):
    Xc = X.copy()
    for c in NUM_COLS: Xc[c] = np.clip(Xc[c] + r.normal(0, sigma * sd[c], len(Xc)), 0, None)
    return Xc

def evaluate(model, Xe, ye, t):
    s = model.predict_proba(Xe)[:, 1]
    p = (s >= t).astype(int)
    return dict(auc=roc_auc_score(ye, s), recall=recall_score(ye, p), precision=precision_score(ye, p, zero_division=0),
                f1=f1_score(ye, p), flagged=p.mean(), cost=expected_cost(ye, p))
rob = []
rob.append(dict(scenario="Clean test set", **evaluate(cal, X_te, y_te, thr)))
for rate in (0.05, 0.10, 0.20, 0.40):
    rs = [evaluate(cal, inject_missing(X_te, rate, np.random.default_rng(SEED + i)), y_te, thr) for i in range(5)]
    rob.append(dict(scenario=f"Missing values {int(rate*100)}% (MCAR, mean of 5)", **pd.DataFrame(rs).mean().to_dict()))
for sg in (0.1, 0.25, 0.5, 1.0):
    rs = [evaluate(cal, add_noise(X_te, sg, np.random.default_rng(SEED + i)), y_te, thr) for i in range(5)]
    rob.append(dict(scenario=f"Gaussian noise on numeric features, sigma={sg} x std (mean of 5)", **pd.DataFrame(rs).mean().to_dict()))
# distribution shifts
Xp = X_te.copy(); Xp["MonthlyCharges"] *= 1.2; Xp["TotalCharges"] *= 1.2
rob.append(dict(scenario="Shift: prices +20% (MonthlyCharges, TotalCharges)", **evaluate(cal, Xp, y_te, thr)))
m = (X_te.tenure <= 12).to_numpy()
rob.append(dict(scenario="Shift: only new customers (tenure <= 12)", **evaluate(cal, X_te[m], y_te[m], thr)))
m = (X_te.tenure > 24).to_numpy()
rob.append(dict(scenario="Shift: only loyal customers (tenure > 24)", **evaluate(cal, X_te[m], y_te[m], thr)))
w = np.where(X_te.Contract.to_numpy() == "Month-to-month", 0.7, 0.3 / 2); w = w / w.sum()
ix = np.random.default_rng(SEED).choice(len(X_te), size=len(X_te), p=w)
rob.append(dict(scenario="Shift: contract mix (~70% month-to-month, resampled)", **evaluate(cal, X_te.iloc[ix], y_te[ix], thr)))
for target in (0.10, 0.40):   # prior (label) shift
    pos, neg = np.where(y_te == 1)[0], np.where(y_te == 0)[0]
    n = len(y_te); npos = int(target * n)
    ix = np.r_[np.random.default_rng(SEED).choice(pos, npos), np.random.default_rng(SEED + 1).choice(neg, n - npos)]
    rob.append(dict(scenario=f"Shift: churn prevalence {int(target*100)}% (prior shift)", **evaluate(cal, X_te.iloc[ix], y_te[ix], thr)))
rob = pd.DataFrame(rob); rob.to_csv(RESULTS / "exp5_robustness.csv", index=False); print(rob.round(3).to_string())

# robustness of every tuned model (uncalibrated, own thresholds) in two stress scenarios
cmp_rows = []
for n, mdl in fitted.items():
    if n.startswith("Baseline"): continue
    t = tab.loc[n, "threshold"]
    cmp_rows.append(dict(model=n, clean=evaluate(mdl, X_te, y_te, t)["auc"],
        missing20=np.mean([evaluate(mdl, inject_missing(X_te, .2, np.random.default_rng(SEED + i)), y_te, t)["auc"] for i in range(3)]),
        noise050=np.mean([evaluate(mdl, add_noise(X_te, .5, np.random.default_rng(SEED + i)), y_te, t)["auc"] for i in range(3)]),
        noise100=np.mean([evaluate(mdl, add_noise(X_te, 1.0, np.random.default_rng(SEED + i)), y_te, t)["auc"] for i in range(3)])))
pd.DataFrame(cmp_rows).to_csv(RESULTS / "exp5_robustness_all_models.csv", index=False); print(pd.DataFrame(cmp_rows).round(3))

fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
miss = rob[rob.scenario.str.startswith(("Clean", "Missing"))]; noi = rob[rob.scenario.str.startswith(("Clean", "Gaussian"))]
ax[0].plot([0, 5, 10, 20, 40], miss.auc, "o-", label="ROC-AUC"); ax[0].plot([0, 5, 10, 20, 40], miss.recall, "s-", label="recall")
ax[0].set_xlabel("% cells missing"); ax[0].set_title("Missing values"); ax[0].legend()
ax[1].plot([0, .1, .25, .5, 1], noi.auc, "o-", label="ROC-AUC"); ax[1].plot([0, .1, .25, .5, 1], noi.recall, "s-", label="recall")
ax[1].set_xlabel("noise sigma (x feature std)"); ax[1].set_title("Gaussian noise"); ax[1].legend()
plt.tight_layout(); plt.savefig(FIGS / "exp5_robustness.png", dpi=130); plt.close()

# ---- error analysis ------------------------------------------------------------------------------
pred = (s_cal >= thr).astype(int)
ea = X_te.copy(); ea["y"] = y_te; ea["score"] = s_cal; ea["pred"] = pred
ea["tenure_bin"] = pd.cut(ea.tenure, [-1, 12, 24, 48, 100], labels=["0-12", "13-24", "25-48", "49+"])
seg = []
for col in ["Contract", "tenure_bin", "InternetService", "PaymentMethod", "SeniorCitizen"]:
    for v, g in ea.groupby(col, observed=True):
        pos = g[g.y == 1]
        seg.append(dict(segment=f"{col}={v}", n=len(g), churn_rate=g.y.mean(), flagged=g.pred.mean(),
                        recall=(pos.pred == 1).mean() if len(pos) else np.nan,
                        fn=int(((g.y == 1) & (g.pred == 0)).sum()), fp=int(((g.y == 0) & (g.pred == 1)).sum())))
pd.DataFrame(seg).to_csv(RESULTS / "error_analysis_segments.csv", index=False); print(pd.DataFrame(seg).round(3).to_string())
fn_cases = ea[(ea.y == 1) & (ea.pred == 0)].sort_values("score").head(8)
fp_cases = ea[(ea.y == 0) & (ea.pred == 1)].sort_values("score", ascending=False).head(8)
pd.concat([fn_cases.assign(kind="False negative (missed churner)"), fp_cases.assign(kind="False positive (false alarm)")]).drop(columns="tenure_bin").to_csv(RESULTS / "failure_cases.csv")

# ---- persist final artefacts for the app -------------------------------------------------------
joblib.dump(cal, MODELS / "final_model.joblib")
meta = dict(model=final_name, calibration="sigmoid (Platt), 5-fold, fitted on training data only", threshold=thr,
            cost_fn=COST_FN, cost_fp=COST_FP, validation_cost=vcost, test=final, test_at_0_5=final_05,
            features=FEATURES, num_cols=NUM_COLS, cat_cols=CAT_COLS,
            num_range={c: [float(X_tr[c].min()), float(X_tr[c].max())] for c in NUM_COLS},
            cat_values={c: sorted(X_tr[c].dropna().unique().tolist()) for c in CAT_COLS},
            defaults={**{c: float(X_tr[c].median()) for c in NUM_COLS}, **{c: X_tr[c].mode()[0] for c in CAT_COLS}},
            train_churn_rate=float(y_tr.mean()), seed=SEED)
json.dump(meta, open(MODELS / "metadata.json", "w"), indent=2)
json.dump(dict(final_model=final_name, threshold=thr, validation_cost=vcost, test=final, test_at_0_5=final_05),
          open(RESULTS / "final_summary.json", "w"), indent=2)
