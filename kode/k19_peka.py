"""Selang untung model pelanggan dan pengaruh dugaan biaya terhadap keputusan."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from k19_pelanggan import pelanggan, saraf

X, y = pelanggan(8000, 0)
U, u = pelanggan(4000, 1)
s = StandardScaler().fit(X)
A, B = s.transform(X), s.transform(U)
P = {"regresi logistik": LogisticRegression().fit(A, y).predict_proba(B)[:, 1], "jaringan saraf": saraf(A, y)(B)}
# untung setiap pelanggan, nol bila tidak dihubungi
hasil = lambda p, q: np.where(p > 20 / (q * 200), q * 200 * u - 20, 0)
r = np.random.default_rng(0)
I = r.integers(0, 4000, (2000, 4000))
print("untung dalam ribu rupiah dengan selang 95 persen")
for n, p in P.items():
    b = hasil(p, 0.3)[I].sum(1)
    print(f"  {n:<17} {hasil(p, 0.3).sum():6.0f}   selang {np.quantile(b, 0.025):6.0f} sampai {np.quantile(b, 0.975):6.0f}")
d = (hasil(P["jaringan saraf"], 0.3) - hasil(P["regresi logistik"], 0.3))[I].sum(1)
print(f"  selisih keduanya         selang {np.quantile(d, 0.025):6.0f} sampai {np.quantile(d, 0.975):6.0f}")
print("peluang tawaran berhasil   batas   dihubungi   untung regresi logistik")
for q in (0.15, 0.2, 0.3, 0.4):
    p = P["regresi logistik"]
    print(f"{q:24.2f} {20 / (q * 200):7.3f} {(p > 20 / (q * 200)).sum():11d} {hasil(p, q).sum():25.0f}")
