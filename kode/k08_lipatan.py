"""Kestabilan satu pembagian data dibandingkan dengan validasi silang lima lipatan."""
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_breast_cancer(return_X_y=True)
i = np.random.default_rng(0).permutation(len(X))[:150]
X, y = X[i], y[i]
m = make_pipeline(StandardScaler(), LogisticRegression())
satu, lima = [], []
for s in range(50):
    a, b, c, d = train_test_split(X, y, test_size=0.2, random_state=s)
    satu.append(m.fit(a, c).score(b, d))
    lipat = KFold(5, shuffle=True, random_state=s)
    lima.append(cross_val_score(m, X, y, cv=lipat).mean())
for nama, v in (("satu pembagian", satu), ("lima lipatan", lima)):
    print(f"{nama:<15} rata-rata {np.mean(v):.3f}   simpangan baku {np.std(v, ddof=1):.3f}   rentang {min(v):.3f} sampai {max(v):.3f}")
