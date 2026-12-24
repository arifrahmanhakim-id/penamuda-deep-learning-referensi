"""Mencari laju belajar dan peluruhan bobot dengan petak tetap dan dengan pilihan acak."""
import numpy as np, torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn

torch.set_num_threads(1)
X, y = load_digits(return_X_y=True)
X, y = torch.tensor(X / 16).float(), torch.tensor(y)
l, v = train_test_split(np.arange(len(y)), test_size=0.4, random_state=0, stratify=y)
v, u = v[::2], v[1::2]


def coba(laju, luruh, benih=0):
    torch.manual_seed(benih)
    net = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 10))
    opt = torch.optim.SGD(net.parameters(), laju, weight_decay=luruh)
    for _ in range(150):
        b = torch.randint(0, len(l), (64,))
        opt.zero_grad()
        nn.functional.cross_entropy(net(X[l][b]), y[l][b]).backward()
        opt.step()
    nilai = lambda i: (net(X[i]).argmax(1) == y[i]).float().mean().item()
    return nilai(v), nilai(u)


if __name__ == "__main__":
    petak = [(a, b, *coba(a, b)) for a in (0.001, 0.03, 1.0) for b in (0.0, 0.001, 0.1)]
    print("petak tetap 3 x 3")
    for a in (0.001, 0.03, 1.0):
        print(f"  laju {a:<6}" + "".join(f"{h[2]:8.3f}" for h in petak if h[0] == a))
    t = max(petak, key=lambda h: h[2])
    print(f"  terbaik laju {t[0]}, luruh {t[1]}, validasi {t[2]:.3f}, uji {t[3]:.3f}")
    print("sembilan pilihan acak, diulang delapan kali")
    H = []
    for s in range(8):
        r = np.random.default_rng(s)
        A = [(10 ** r.uniform(-3, 0.3), 10 ** r.uniform(-5, -1)) for _ in range(9)]
        H.append(max(((*p, *coba(*p)) for p in A), key=lambda h: h[2]))
    print("  laju terbaik  ", " ".join(f"{h[0]:.2f}" for h in H))
    print(f"  validasi {np.mean([h[2] for h in H]):.3f} ± {np.std([h[2] for h in H], ddof=1):.3f}   uji {np.mean([h[3] for h in H]):.3f}")
