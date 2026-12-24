"""Rancangan proyek dari awal sampai nilai rupiah, contohnya mencegah pelanggan berhenti berlangganan."""
import numpy as np, torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch import nn

torch.set_num_threads(1)


def pelanggan(n, benih):
    r = np.random.default_rng(benih)
    lama = r.exponential(20, n)                          # bulan berlangganan
    pakai = r.gamma(2, 6, n)                             # pemakaian bulan ini
    turun = r.normal(0, 1, n)                            # penurunan pemakaian
    keluhan = r.poisson(0.5, n)
    z = -2.6 + 1.0 * turun + 0.6 * keluhan - 0.02 * lama - 0.03 * pakai + 1.8 * (turun > 1) * (keluhan > 0)
    return np.stack([lama, pakai, turun, keluhan], 1), (r.random(n) < 1 / (1 + np.exp(-z))).astype(int)


def saraf(X, y):
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(4, 32), nn.ReLU(), nn.Linear(32, 1))
    opt = torch.optim.AdamW(net.parameters(), 0.003, weight_decay=0.01)
    X, y = torch.tensor(X).float(), torch.tensor(y).float()
    for _ in range(15):
        for i in torch.randperm(len(y)).split(128):
            opt.zero_grad()
            nn.functional.binary_cross_entropy_with_logits(net(X[i])[:, 0], y[i]).backward()
            opt.step()
    return lambda A: net(torch.tensor(A).float())[:, 0].sigmoid().detach().numpy()


def untung(y, hubungi):
    """Ribu rupiah: menghubungi 20, tawaran berhasil 0,3, pelanggan yang bertahan bernilai 200."""
    return hubungi.sum() * -20 + 0.3 * 200 * (y * hubungi).sum()


if __name__ == "__main__":
    X, y = pelanggan(8000, 0)
    U, u = pelanggan(4000, 1)
    s = StandardScaler().fit(X)
    A, B = s.transform(X), s.transform(U)
    print(f"bagian yang berhenti {u.mean():.3f}")
    print("cara                              ROC-AUC   dihubungi   untung")
    cara = {"tidak melakukan apa pun": np.zeros(4000), "menghubungi semua": np.ones(4000),
            "aturan: ada keluhan dan turun": ((U[:, 3] > 0) & (U[:, 2] > 0)).astype(float),
            "regresi logistik": LogisticRegression().fit(A, y).predict_proba(B)[:, 1],
            "jaringan saraf": saraf(A, y)(B)}
    for n, p in cara.items():
        h = p > 1 / 3                                    # batas dari 20 / (0,3 x 200)
        auc = f"{roc_auc_score(u, p):.3f}" if len(set(p)) > 1 else "    -"
        print(f"{n:<32} {auc:>8} {h.sum():11d} {untung(u, h):8.0f}")
