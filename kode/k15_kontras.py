"""Belajar tanpa label dengan membandingkan dua ubahan dari citra yang sama, lalu diuji dengan sedikit label."""
import numpy as np, torch
from sklearn.linear_model import LogisticRegression
from torch import nn
from k09_data import muat
from k15_transfer import badan

X, y, U, u = muat(6000, 2000)


def ubah(x):
    d = torch.randint(-3, 4, (2,)).tolist()
    x = torch.roll(x, tuple(d), (2, 3))
    a = torch.randint(0, 19, (2,)).tolist()
    x = x.clone()
    x[:, :, a[0]:a[0] + 9, a[1]:a[1] + 9] = 0                    # sebagian citra ditutup
    return x * (0.6 + 0.8 * torch.rand(len(x), 1, 1, 1)) + 0.1 * torch.randn_like(x)


def rugi(p, q, suhu=0.2):
    z = nn.functional.normalize(torch.cat([p, q]), dim=1)
    s = z @ z.T / suhu
    s.fill_diagonal_(-1e9)      # tidak dibandingkan dengan dirinya
    n = len(p)
    pasangan = torch.cat([torch.arange(n, 2 * n), torch.arange(n)])
    return nn.functional.cross_entropy(s, pasangan)


if __name__ == "__main__":
    torch.manual_seed(0)
    b, k = badan(), nn.Sequential(nn.Linear(1568, 64), nn.ReLU(), nn.Linear(64, 32))
    acak = [p.detach().clone() for p in b.parameters()]
    opt = torch.optim.Adam([*b.parameters(), *k.parameters()], 0.002)
    for i in range(401):
        x = X[torch.randint(0, len(X), (128,))]
        r = rugi(k(b(ubah(x))), k(b(ubah(x))))
        if i % 100 == 0:
            print(f"langkah {i:3d}   rugi kontras {r.item():.3f}")
        opt.zero_grad()
        r.backward()
        opt.step()
    c = badan()
    with torch.no_grad():
        for p, q in zip(c.parameters(), acak):
            p.copy_(q)
        W = {"piksel": (X.flatten(1), U.flatten(1)), "ciri acak": (c(X), c(U)), "ciri kontras": (b(X), b(U))}
    print("label per golongan" + "".join(f"{n:>15}" for n in W))
    for n in (2, 10, 50):
        baris = []
        for A, V in W.values():
            h = []
            for s in range(3):
                i = np.random.default_rng(s).permutation(len(X))
                i = np.concatenate([i[y.numpy()[i] == g][:n] for g in range(10)])
                m = LogisticRegression(max_iter=300, C=0.1).fit(A[i].numpy(), y[i].numpy())
                h.append(m.score(V.numpy(), u.numpy()))
            baris.append(np.mean(h))
        print(f"{n:18d}" + "".join(f"{v:15.3f}" for v in baris))
