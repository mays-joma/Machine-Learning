import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.datasets import make_classification
from src.knn_scratch import KNNScratch


def test_matches_sklearn():
    X, y = make_classification(600, 8, n_informative=5, random_state=0)
    Xtr, ytr, Xte = X[:450], y[:450], X[450:]
    for k in (1, 3, 5, 15):
        a = KNNScratch(k=k).fit(Xtr, ytr)
        b = KNeighborsClassifier(k).fit(Xtr, ytr)
        assert (a.predict(Xte) == b.predict(Xte)).all()
        assert np.allclose(a.predict_proba(Xte), b.predict_proba(Xte))


def test_tiny_manual_example():
    X = np.array([[0, 0], [0, 1], [5, 5], [5, 6]]); y = np.array([0, 0, 1, 1])
    m = KNNScratch(k=3).fit(X, y)
    assert m.predict([[0.2, 0.1]])[0] == 0
    assert m.predict([[5.1, 5.2]])[0] == 1
