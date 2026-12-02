"""Stage 4: (a) verify scratch KNN against sklearn, (b) leakage demonstration, (c) extra/unsuccessful trials."""
import ast, time, json
import numpy as np, pandas as pd, joblib
from sklearn.base import clone
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline as skpipe
from src.common import *
from src.knn_scratch import KNNScratch

X_tr, X_te, y_tr, y_te = get_split()
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

# (a) verification on identical (preprocessed) inputs ----------------------------------------
prep = make_preprocessor().fit(X_tr); A, B = prep.transform(X_tr), prep.transform(X_te)
rows = []
for k in (1, 3, 5, 15, 25, 51, 101):
    t0 = time.time(); mine = KNNScratch(k=k).fit(A, y_tr); pm, pr = mine.predict(B), mine.predict_proba(B); t1 = time.time() - t0
    t0 = time.time(); ref = KNeighborsClassifier(k).fit(A, y_tr); qm, qr = ref.predict(B), ref.predict_proba(B); t2 = time.time() - t0
    rows.append(dict(k=k, label_agreement=float((pm == qm).mean()), max_abs_proba_diff=float(np.abs(pr - qr).max()),
                     n_disagree=int((pm != qm).sum()), sec_scratch=t1, sec_sklearn=t2))
ver = pd.DataFrame(rows); ver.to_csv(RESULTS / "knn_verification.csv", index=False); print(ver.round(5))

# (b) leakage demonstration: pure-noise features, selection done OUTSIDE vs INSIDE CV -----------
rng = np.random.default_rng(SEED); idx = rng.choice(len(y_tr), 1000, replace=False)
yn = y_tr[idx]; Xn = rng.normal(size=(1000, 500))
cvn = StratifiedKFold(5, shuffle=True, random_state=SEED)
Xsel = SelectKBest(f_classif, k=20).fit_transform(Xn, yn)                                  # WRONG: uses all labels
leaky = cross_val_score(LogisticRegression(max_iter=2000), Xsel, yn, cv=cvn, scoring="roc_auc").mean()
honest = cross_val_score(skpipe(SelectKBest(f_classif, k=20), LogisticRegression(max_iter=2000)), Xn, yn, cv=cvn, scoring="roc_auc").mean()
json.dump(dict(leaky_auc=leaky, honest_auc=honest, note="500 pure-noise features, 1000 rows: true AUC is 0.5"),
          open(RESULTS / "leakage_demo.json", "w"), indent=2); print("leakage", leaky, honest)

# (c) extra trials (some expected to fail) -----------------------------------------------------
tab = joblib.load(RESULTS / "_stage1.joblib")["table"].set_index("model")
bp = ast.literal_eval(tab.loc["Logistic Regression", "best_params"])["clf__C"]
bprf = ast.literal_eval(tab.loc["Random Forest", "best_params"])
def run(name, pipe, ref_note=""):
    auc = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="roc_auc").mean()
    oof = cross_val_predict(pipe, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
    t, c, _, _ = best_threshold(y_tr, oof); return dict(trial=name, cv_auc=auc, val_cost=c, threshold=t)
trials = [run("REFERENCE: Logistic Regression (tuned C)", make_pipeline(LogisticRegression(C=bp, max_iter=3000))),
          run("LR + class_weight='balanced'", make_pipeline(LogisticRegression(C=bp, max_iter=3000, class_weight="balanced"))),
          run("LR without TotalCharges (collinear with tenure x MonthlyCharges)", make_pipeline(LogisticRegression(C=bp, max_iter=3000), drop_cols=("TotalCharges",))),
          run("LR without gender, PhoneService, MultipleLines (low MI)", make_pipeline(LogisticRegression(C=bp, max_iter=3000), drop_cols=("gender", "PhoneService", "MultipleLines"))),
          run("LR unscaled (raw features)", make_pipeline(LogisticRegression(C=bp, max_iter=3000), scale=False)),
          run("REFERENCE: Random Forest (tuned)", make_pipeline(RandomForestClassifier(200, max_depth=bprf["clf__max_depth"], min_samples_leaf=bprf["clf__min_samples_leaf"], random_state=SEED))),
          run("RF + class_weight='balanced_subsample'", make_pipeline(RandomForestClassifier(200, max_depth=bprf["clf__max_depth"], min_samples_leaf=bprf["clf__min_samples_leaf"], class_weight="balanced_subsample", random_state=SEED))),
          run("Decision tree, unlimited depth (overfit trial)", make_pipeline(DecisionTreeClassifier(random_state=SEED))),
          run("Decision tree, depth 1 (stump, underfit trial)", make_pipeline(DecisionTreeClassifier(max_depth=1, random_state=SEED)))]
df = pd.DataFrame(trials)
ref_lr, ref_rf = df.val_cost[0], df.val_cost[5]
def verdict(i, r):
    ref = ref_rf if "Random Forest" in df.trial[i] or df.trial[i].startswith("RF") else ref_lr
    if df.trial[i].startswith("REFERENCE"): return "reference"
    return "improved (>0.003 lower cost)" if r.val_cost < ref - 0.003 else ("no real change" if abs(r.val_cost - ref) <= 0.003 else "worse (failed trial)")
df["outcome"] = [verdict(i, r) for i, r in df.iterrows()]
df.to_csv(RESULTS / "extra_trials.csv", index=False); print(df.round(4).to_string())
