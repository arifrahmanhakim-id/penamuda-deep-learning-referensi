"""Memilih ciri memakai seluruh data sebelum validasi silang, pada data yang labelnya acak."""
import numpy as np
from sklearn.feature_selection import SelectKBest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

salah, benar = [], []
for s in range(10):
    r = np.random.default_rng(s)
    X, y = r.normal(size=(100, 2000)), np.repeat([0, 1], 50)
    pilih = SelectKBest(k=20)
    terpilih = pilih.fit_transform(X, y)
    salah.append(cross_val_score(LogisticRegression(), terpilih, y, cv=5).mean())
    rangkaian = make_pipeline(SelectKBest(k=20), LogisticRegression())
    benar.append(cross_val_score(rangkaian, X, y, cv=5).mean())
print(f"ciri dipilih dari seluruh data      {np.mean(salah):.3f} ± {np.std(salah, ddof=1):.3f}")
print(f"ciri dipilih di dalam setiap lipatan {np.mean(benar):.3f} ± {np.std(benar, ddof=1):.3f}")
