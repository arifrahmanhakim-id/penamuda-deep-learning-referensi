"""Memilih foto yang dilabeli petugas, acak dibandingkan dengan yang paling meragukan."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from k09_data import muat

X, y, U, u = (a.numpy() for a in muat(6000, 3000))
X, U = X.reshape(len(X), -1), U.reshape(len(U), -1)
m = lambda i: LogisticRegression(max_iter=100, C=0.05).fit(X[i], y[i])
B = {"acak": [], "paling ragu": [], "campuran": []}
for s in range(3):
    for cara in B:
        r = np.random.default_rng(s)
        i, a = r.permutation(6000)[:100], []
        for _ in range(5):
            net = m(i)
            a.append(net.score(U, u))
            sisa = np.setdiff1d(np.arange(6000), i)
            p = np.sort(net.predict_proba(X[sisa]), 1)
            ragu = sisa[np.argsort(p[:, -1] - p[:, -2])]  # selisih dua peluang teratas
            n = {"acak": 0, "paling ragu": 100, "campuran": 50}[cara]
            i = np.r_[i, ragu[:n], r.choice(ragu[n:], 100 - n, replace=False)]
        B[cara].append(a)
print("label           " + "".join(f"{n:8d}" for n in (100, 200, 300, 400, 500)))
for c, a in B.items():
    print(f"{c:<16}" + "".join(f"{v:8.3f}" for v in np.mean(a, 0)))
