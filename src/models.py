"""Model zoo + hyper-parameter grids (used by stage 1 and by the final training)."""
from sklearn.dummy import DummyClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from src.common import SEED
from src.knn_scratch import KNNScratch

K_GRID = [3, 5, 9, 15, 25, 41, 61, 81, 101]


def model_specs():
    """name -> (estimator, grid over pipeline step 'clf')."""
    return {
        "Baseline (prior)": (DummyClassifier(strategy="prior"), {}),
        "KNN (sklearn)": (KNeighborsClassifier(), {"clf__n_neighbors": K_GRID}),
        "KNN (scratch)": (KNNScratch(), {"clf__k": K_GRID}),
        "Naive Bayes": (GaussianNB(), {"clf__var_smoothing": [1e-9, 1e-6, 1e-3, 1e-1]}),
        "Decision Tree": (DecisionTreeClassifier(criterion="gini", random_state=SEED),
                          {"clf__max_depth": [2, 3, 4, 5, 6, 8, 10, None],
                           "clf__min_samples_leaf": [1, 10, 30]}),
        "Random Forest": (RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=1),
                          {"clf__max_depth": [4, 8, 12, None],
                           "clf__min_samples_leaf": [1, 5, 20]}),
        "Logistic Regression": (LogisticRegression(max_iter=3000),
                                {"clf__C": [0.001, 0.01, 0.1, 1, 10]}),
        "SVM (RBF)": (SVC(kernel="rbf", random_state=SEED),
                      {"clf__C": [0.1, 1, 10], "clf__gamma": ["scale", 0.01, 0.001]}),
    }
