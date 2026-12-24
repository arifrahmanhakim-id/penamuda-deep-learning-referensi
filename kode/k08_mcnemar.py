"""Uji McNemar untuk membandingkan dua model pada data uji yang sama."""
import torch
from scipy.stats import binomtest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from k09_data import muat


def mcnemar(b, c):
    """b dan c = banyaknya contoh yang hanya dijawab benar oleh satu model."""
    return binomtest(b, b + c, 0.5).pvalue


print(f"contoh kecil 12 lawan 4     nilai p {mcnemar(12, 4):.4f}")
print(f"contoh kecil 120 lawan 40   nilai p {mcnemar(120, 40):.10f}")
X, y, U, u = (a.numpy() for a in muat(2000, 3000))
X, U = X.reshape(len(X), -1), U.reshape(len(U), -1)
M = {"logistik": LogisticRegression(max_iter=200, C=0.05), "hutan 30 pohon": RandomForestClassifier(30, random_state=0),
     "hutan 200 pohon": RandomForestClassifier(200, random_state=0)}
B = {n: m.fit(X, y).predict(U) == u for n, m in M.items()}
for n, b in B.items():
    print(f"{n:<16} akurasi {b.mean():.3f}")
print("A                B                hanya A  hanya B  nilai p")
for a, c in (("hutan 200 pohon", "hutan 30 pohon"), ("hutan 30 pohon", "logistik"), ("hutan 200 pohon", "logistik")):
    s, t = int((B[a] & ~B[c]).sum()), int((~B[a] & B[c]).sum())
    print(f"{a:<16} {c:<16} {s:7d} {t:8d} {mcnemar(s, t):8.4f}")
