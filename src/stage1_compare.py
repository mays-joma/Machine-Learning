"""Stage 1: tune every model with 5-fold CV (ROC-AUC), choose threshold on out-of-fold
(validation) scores with the cost model, evaluate ONCE on the hold-out test set."""
import json, time
import numpy as np, pandas as pd, joblib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.metrics import (precision_score, recall_score, f1_score, roc_auc_score,
                             average_precision_score, confusion_matrix, roc_curve, brier_score_loss)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from src.common import *
from src.models import model_specs

X_tr, X_te, y_tr, y_te = get_split()
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)


def metric_row(y, s, thr):
    p = (s >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    return dict(precision=precision_score(y, p, zero_division=0), recall=recall_score(y, p),
                f1=f1_score(y, p), roc_auc=roc_auc_score(y, s), pr_auc=average_precision_score(y, s),
                brier=brier_score_loss(y, s), cost=expected_cost(y, p), tn=tn, fp=fp, fn=fn, tp=tp)


rows, fitted, oof_store, test_scores = [], {}, {}, {}
for name, (est, grid) in model_specs().items():
    t0 = time.time()
    pipe = make_pipeline(est)
    gs = GridSearchCV(pipe, grid, scoring="roc_auc", cv=cv, n_jobs=1, refit=False).fit(X_tr, y_tr)
    best = clone(pipe).set_params(**gs.best_params_)
    if name.startswith("SVM"):
        best.set_params(clf__probability=True, clf__random_state=SEED)   # probabilities via internal Platt scaling
    oof = cross_val_predict(best, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
    thr, vcost, _, _ = best_threshold(y_tr, oof)
    best.fit(X_tr, y_tr)
    s = best.predict_proba(X_te)[:, 1]
    m05 = metric_row(y_te, s, 0.5); mt = metric_row(y_te, s, thr)
    # for the constant baseline the 'best' threshold decides all-churn vs none
    rows.append(dict(model=name, best_params=str(gs.best_params_), cv_auc=gs.best_score_,
                     cv_auc_std=gs.cv_results_["std_test_score"][gs.best_index_],
                     val_cost=vcost, threshold=thr,
                     **{f"test_{k}": v for k, v in mt.items()},
                     **{f"test05_{k}": v for k, v in m05.items()},
                     seconds=time.time() - t0))
    fitted[name] = best; oof_store[name] = oof; test_scores[name] = s
    print(f"{name:22s} cvAUC={gs.best_score_:.4f} thr={thr:.2f} valcost={vcost:.3f} "
          f"testAUC={mt['roc_auc']:.4f} testF1={mt['f1']:.3f} testcost={mt['cost']:.3f} ({time.time()-t0:.0f}s)")

df = pd.DataFrame(rows)
df.to_csv(RESULTS / "model_comparison.csv", index=False)
joblib.dump(dict(fitted=fitted, oof=oof_store, test_scores=test_scores, table=df), RESULTS / "_stage1.joblib")

# baseline cost reference points
base = dict(predict_nobody=expected_cost(y_te, np.zeros_like(y_te)),
            predict_everybody=expected_cost(y_te, np.ones_like(y_te)))
json.dump(base, open(RESULTS / "baseline_costs.json", "w"), indent=2)

# ---- plots: ROC curves, confusion matrices (tuned threshold), cost curves ----------------
plt.figure(figsize=(5.5, 4.5))
for n, s in test_scores.items():
    fpr, tpr, _ = roc_curve(y_te, s); plt.plot(fpr, tpr, label=f"{n} ({roc_auc_score(y_te, s):.3f})")
plt.plot([0, 1], [0, 1], "k:"); plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
plt.title("ROC curves (hold-out test)"); plt.legend(fontsize=7); plt.tight_layout()
plt.savefig(FIGS / "roc_all.png", dpi=130); plt.close()

from src.plots import plot_confusions
names = [n for n in test_scores if not n.startswith("Baseline")]
plot_confusions(df.set_index("model").threshold.to_dict(), test_scores, y_te)

plt.figure(figsize=(5.5, 4))
for n in names:
    _, _, g, c = best_threshold(y_tr, oof_store[n]); plt.plot(g, c, label=n)
plt.xlabel("decision threshold"); plt.ylabel("validation cost / customer (FN=5, FP=1)")
plt.title("Cost vs threshold (out-of-fold validation scores)"); plt.legend(fontsize=7); plt.tight_layout()
plt.savefig(FIGS / "cost_vs_threshold.png", dpi=130); plt.close()
