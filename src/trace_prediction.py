"""Manual trace of ONE KNN prediction (for the practical defense).
Usage:  python -m src.trace_prediction [test_row_index] [k]"""
import sys
import numpy as np, pandas as pd
from src.common import *
from src.knn_scratch import KNNScratch

i = int(sys.argv[1]) if len(sys.argv) > 1 else 0
k = int(sys.argv[2]) if len(sys.argv) > 2 else 5
X_tr, X_te, y_tr, y_te = get_split()
prep = make_preprocessor().fit(X_tr)                    # fitted on training data only
A, B = prep.transform(X_tr), prep.transform(X_te)
m = KNNScratch(k=k).fit(A, y_tr)
r = m.explain(B[i])
print(f"Test row {i}: true label = {y_te[i]}")
print(X_te.iloc[i].to_string(), "\n")
print(f"{'rank':>4} {'train_idx':>9} {'distance':>9} {'label':>5}")
for j, (idx, d, l) in enumerate(zip(r['neighbour_index'], r['distance'], r['neighbour_label']), 1):
    print(f"{j:>4} {idx:>9} {d:>9.4f} {l:>5}")
print("votes:", r["votes"], "-> prediction:", r["prediction"], "| P(churn) =", r["votes"].get(1, 0) / k)
# hand check of the first distance
d0 = np.sqrt(((B[i] - A[r['neighbour_index'][0]]) ** 2).sum())
print("manual Euclidean distance to nearest neighbour:", round(float(d0), 4))
