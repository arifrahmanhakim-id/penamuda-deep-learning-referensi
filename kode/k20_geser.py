"""Mendeteksi pergeseran data dengan PSI dan uji Kolmogorov-Smirnov sebelum label tersedia."""
import numpy as np
from scipy.stats import ks_2samp
from sklearn.ensemble import HistGradientBoostingClassifier
from k14_data import pinjaman


def psi(a, b, k=10):
    t = np.quantile(a, np.linspace(0, 1, k + 1)[1:-1])
    p = np.bincount(np.searchsorted(t, a), minlength=k) / len(a)
    q = np.bincount(np.searchsorted(t, b), minlength=k).clip(1) / len(b)
    return ((q - p) * np.log(q / p)).sum()


p, q = np.array([0.5, 0.3, 0.2]), np.array([0.3, 0.3, 0.4])
print(f"contoh tiga kotak   PSI {((q - p) * np.log(q / p)).sum():.4f}")
A, K, y = pinjaman()
X = np.hstack([A, K])
m = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=100, random_state=0).fit(X[:3000], y[:3000])
print("keadaan                     PSI   nilai p KS   taksiran macet   sebenarnya")
for nama, kali in (("bulan biasa", 1.0), ("cicilan naik 10 persen", 1.1), ("cicilan naik 50 persen", 1.5)):
    r = np.random.default_rng(5)
    B = X[3000:].copy()
    B[:, 1] *= kali
    beban = lambda Z: 2.5 * (Z[:, 1] / Z[:, 0] > 0.35) + 1.2 * (Z[:, 2] < 12) * (Z[:, 1] / Z[:, 0] > 0.2)
    naik = beban(B) - beban(X[3000:])
    macet = np.where(y[3000:] == 1, 1, r.random(1000) < 1 - np.exp(-0.18 * naik))
    print(f"{nama:<24} {psi(X[:3000, 1], B[:, 1]):6.3f} {ks_2samp(X[:3000, 1], B[:, 1]).pvalue:12.4f} {m.predict_proba(B)[:, 1].mean():16.3f} {macet.mean():12.3f}")
