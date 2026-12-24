"""Tiga cara menangani nilai kosong ketika kekosongan itu sendiri mengandung keterangan."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from k14_data import pinjaman

H = {"baris kosong dibuang": [], "diisi median": [], "median dan penanda": []}
for s in range(5):
    A, _, y = pinjaman(benih=s)
    r = np.random.default_rng(s)
    X = np.c_[np.log(A[:, 0]), A[:, 1], np.log1p(A[:, 2])]
    kosong = r.random(len(y)) < np.where(y == 1, 0.45, 0.15)     # yang macet lebih sering tidak mengisi penghasilan
    X[kosong, 0] = np.nan
    l, u = slice(0, 3000), slice(3000, None)
    med = np.nanmedian(X[l, 0])  # hanya dari data latih
    Z = X.copy()
    Z[kosong, 0] = med
    P = np.c_[Z, kosong]
    ada = ~kosong[l]
    for nama, D, i in (("baris kosong dibuang", Z, ada), ("diisi median", Z, slice(None)), ("median dan penanda", P, slice(None))):
        c = StandardScaler().fit(D[l][i])
        m = LogisticRegression().fit(c.transform(D[l][i]), y[l][i])
        H[nama].append(roc_auc_score(y[u], m.predict_proba(c.transform(D[u]))[:, 1]))
print(f"penghasilan kosong {kosong.mean():.3f}, di antara yang macet {kosong[y == 1].mean():.3f}, yang lancar {kosong[y == 0].mean():.3f}")
for n, v in H.items():
    print(f"{n:<21} ROC-AUC {np.mean(v):.3f} ± {np.std(v, ddof=1):.3f}")
