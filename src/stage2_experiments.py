"""Stage 2: controlled experiments 1-3 (scaling, feature reduction, under/over-fitting).
All numbers are 5-fold CV on the TRAINING set only (test set untouched)."""
import json
from functools import partial
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.model_selection import StratifiedKFold, cross_validate, validation_curve
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from src.common import *

X_tr, X_te, y_tr, y_te = get_split()
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)


def cvs(pipe):
    r = cross_validate(pipe, X_tr, y_tr, cv=cv, scoring=["roc_auc", "f1"], n_jobs=1)
    return r["test_roc_auc"].mean(), r["test_roc_auc"].std(), r["test_f1"].mean()


# ---------------- Experiment 1: raw vs scaled ----------------
mk = {"KNN (k=15)": lambda: KNeighborsClassifier(15),
      "SVM RBF (C=1)": lambda: SVC(C=1.0),
      "Logistic Reg. (C=1)": lambda: LogisticRegression(max_iter=3000),
      "Decision Tree (depth 5) [control]": lambda: DecisionTreeClassifier(max_depth=5, random_state=SEED)}
rows = []
for n, f in mk.items():
    a_raw = cvs(make_pipeline(f(), scale=False)); a_sc = cvs(make_pipeline(f(), scale=True))
    rows.append(dict(model=n, auc_raw=a_raw[0], auc_scaled=a_sc[0], f1_raw=a_raw[2], f1_scaled=a_sc[2]))
exp1 = pd.DataFrame(rows); exp1.to_csv(RESULTS / "exp1_scaling.csv", index=False); print(exp1.round(4))

# ---------------- Experiment 2: all features vs subset vs PCA ----------------
mi = partial(mutual_info_classif, random_state=SEED)
base_models = {"Logistic Reg.": lambda: LogisticRegression(C=0.1, max_iter=3000),
               "KNN (k=25)": lambda: KNeighborsClassifier(25),
               "Random Forest": lambda: RandomForestClassifier(100, max_depth=8, min_samples_leaf=5, random_state=SEED)}
n_all = make_preprocessor().fit(X_tr).transform(X_tr).shape[1]
rows = []
for n, f in base_models.items():
    m = cvs(make_pipeline(f())); rows.append(dict(model=n, variant="All features", n_features=n_all, auc=m[0], auc_std=m[1], f1=m[2]))
    for k in (5, 10, 15, 25):
        m = cvs(make_pipeline(f(), selector=SelectKBest(mi, k=k)))
        rows.append(dict(model=n, variant=f"SelectKBest(MI) k={k}", n_features=k, auc=m[0], auc_std=m[1], f1=m[2]))
    for c in (5, 10, 15, 25):
        m = cvs(make_pipeline(f(), selector=PCA(c, random_state=SEED)))
        rows.append(dict(model=n, variant=f"PCA {c} comps", n_features=c, auc=m[0], auc_std=m[1], f1=m[2]))
exp2 = pd.DataFrame(rows); exp2.to_csv(RESULTS / "exp2_feature_reduction.csv", index=False); print(exp2.round(4).to_string())

# which features does MI keep (fit on training data only)?
prep = make_preprocessor().fit(X_tr); names = prep.get_feature_names_out()
sel = SelectKBest(mi, k=10).fit(prep.transform(X_tr), y_tr)
kept = [str(n).split("__")[1] for n in names[sel.get_support()]]
json.dump({"n_features_after_encoding": int(n_all), "top10_selected": kept}, open(RESULTS / "exp2_selected_features.json", "w"), indent=2)

plt.figure(figsize=(7, 3.8))
for n in base_models:
    d = exp2[(exp2.model == n) & exp2.variant.str.startswith("SelectKBest")]
    plt.plot(d.n_features, d.auc, "o-", label=f"{n} - MI"); 
    d2 = exp2[(exp2.model == n) & exp2.variant.str.startswith("PCA")]
    plt.plot(d2.n_features, d2.auc, "s--", label=f"{n} - PCA")
    plt.axhline(exp2[(exp2.model == n) & (exp2.variant == "All features")].auc.iloc[0], color="gray", lw=.5, ls=":")
plt.xlabel("number of features / components"); plt.ylabel("CV ROC-AUC"); plt.legend(fontsize=6, ncol=2)
plt.title("Experiment 2: feature reduction (dotted = all features)"); plt.tight_layout()
plt.savefig(FIGS / "exp2_feature_reduction.png", dpi=130); plt.close()

# ---------------- Experiment 3: validation curves (under/over-fitting) ----------------
specs = [("KNN: number of neighbours k", "clf__n_neighbors", [1, 3, 5, 9, 15, 25, 41, 61, 101, 151, 201], KNeighborsClassifier(), True),
         ("Decision tree: max_depth", "clf__max_depth", list(range(1, 21)), DecisionTreeClassifier(random_state=SEED), False),
         ("Random forest: max_depth", "clf__max_depth", [1, 2, 3, 4, 6, 8, 12, 16, 24],
          RandomForestClassifier(100, random_state=SEED), False),
         ("SVM RBF: C (log)", "clf__C", [0.01, 0.1, 1, 10, 100, 1000], SVC(), True)]
fig, axs = plt.subplots(2, 2, figsize=(11, 7)); curve_rows = []
for ax, (title, p, rng, est, logx) in zip(axs.ravel(), specs):
    tr, va = validation_curve(make_pipeline(est), X_tr, y_tr, param_name=p, param_range=rng,
                              cv=cv, scoring="roc_auc", n_jobs=1)
    x = np.arange(len(rng))
    ax.plot(x, tr.mean(1), "o-", label="train AUC"); ax.plot(x, va.mean(1), "s-", label="validation AUC")
    ax.set_xticks(x); ax.set_xticklabels([str(r) for r in rng], rotation=45, fontsize=7); ax.set_title(title); ax.legend()
    ax.set_ylabel("ROC-AUC")
    for r, a, b in zip(rng, tr.mean(1), va.mean(1)):
        curve_rows.append(dict(model=title, value=r, train_auc=a, val_auc=b, gap=a - b))
plt.tight_layout(); plt.savefig(FIGS / "exp3_validation_curves.png", dpi=130); plt.close()
curves = pd.DataFrame(curve_rows); curves.to_csv(RESULTS / "exp3_validation_curves.csv", index=False)
print(curves.round(4).to_string())
