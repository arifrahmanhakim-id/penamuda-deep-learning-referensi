"""Menyaring golongan yang langka, akurasi dibandingkan dengan ukuran yang memperhatikan golongan itu."""
import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

print("bagian positif   akurasi selalu-negatif   akurasi model      F1   ROC-AUC   PR-AUC")
for p in (0.5, 0.1, 0.01):
    X, y = make_classification(60000, 20, n_informative=5, weights=[1 - p],
                               flip_y=0, class_sep=0.8, random_state=1)
    m = LogisticRegression(max_iter=500).fit(X[:30000], y[:30000])
    s, t = m.predict_proba(X[30000:])[:, 1], y[30000:]
    print(f"{t.mean():14.3f} {1 - t.mean():24.3f} {((s > .5) == t).mean():15.3f} {f1_score(t, s > .5):7.3f} {roc_auc_score(t, s):9.3f} {average_precision_score(t, s):8.3f}")
