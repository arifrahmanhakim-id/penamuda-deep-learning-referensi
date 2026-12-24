"""Himpunan jawaban konformal yang memuat golongan benar dengan jaminan bagian tertentu."""
import numpy as np, torch
from sklearn.linear_model import LogisticRegression
from k09_data import NAMA, muat

g = np.array([0.05, 0.10, 0.12, 0.20, 0.25, 0.30, 0.45, 0.60, 0.80])
k = int(np.ceil(10 * 0.8))
print(f"contoh sembilan nilai, sasaran 0,8: ambil nilai ke-{k}, yaitu {np.sort(g)[k - 1]:.2f}")
X, y, U, u = (a.numpy() for a in muat(3000, 3000))
X, U = X.reshape(len(X), -1), U.reshape(len(U), -1)
p = LogisticRegression(max_iter=200, C=0.02).fit(X, y).predict_proba(U)
kal, uji = slice(0, 1000), slice(1000, None)
skor = 1 - p[kal][np.arange(1000), u[kal]]                       # kecil bila yakin pada jawaban benar
print(f"akurasi satu jawaban {(p[uji].argmax(1) == u[uji]).mean():.3f}")
print("sasaran   batas   memuat yang benar   rata-rata isi   berisi satu")
for c in (0.8, 0.9, 0.95):
    q = np.sort(skor)[int(np.ceil(1001 * c)) - 1]
    S = 1 - p[uji] <= q
    print(f"{c:7.2f} {q:7.3f} {S[np.arange(2000), u[uji]].mean():19.3f} {S.sum(1).mean():15.2f} {(S.sum(1) == 1).mean():13.3f}")
i = np.flatnonzero(S.sum(1) == 3)[0]
print("contoh foto", NAMA[u[uji][i]], "-> himpunan", [NAMA[j] for j in np.flatnonzero(S[i])])
