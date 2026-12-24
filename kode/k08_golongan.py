"""Matriks kebingungan dan ukuran per golongan jaringan konvolusi pada Fashion-MNIST."""
import numpy as np
from k09_data import NAMA, muat
from k09_fashion import konvolusi, latih

X, y, U, u = muat(6000, 3000)
t = latih(konvolusi, X, y)(U).argmax(1).numpy()
u = u.numpy()
M = np.zeros((10, 10), int)
np.add.at(M, (u, t), 1)
print("golongan      banyak  presisi  recall     F1   paling sering disangka")
F = []
for i, n in enumerate(NAMA):
    p, r = M[i, i] / M[:, i].sum(), M[i, i] / M[i].sum()
    F.append(2 * p * r / (p + r))
    k = M[i].copy()
    k[i] = 0
    print(f"{n:<12} {M[i].sum():7d} {p:8.3f} {r:7.3f} {F[-1]:6.3f}   {NAMA[k.argmax()]} ({k.max()})")
print(f"akurasi {np.trace(M) / M.sum():.3f}   F1 rata-rata golongan {np.mean(F):.3f}")
