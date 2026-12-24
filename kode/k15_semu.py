"""Label semu, model memberi label pada foto tanpa label lalu belajar lagi dari yang diyakininya."""
import numpy as np, torch
from torch import nn
from k09_data import muat

X, y, U, u = muat(8000, 3000)


def latih(X, y, langkah, benih):
    torch.manual_seed(benih)
    net = nn.Sequential(nn.Conv2d(1, 12, 3, stride=2, padding=1), nn.ReLU(), nn.Conv2d(12, 24, 3, stride=2, padding=1), nn.ReLU(),
                        nn.Flatten(), nn.Dropout(0.3), nn.Linear(1176, 10))
    opt = torch.optim.Adam(net.parameters(), 0.002)
    for _ in range(langkah):
        b = torch.randint(0, len(X), (64,))
        opt.zero_grad()
        nn.functional.cross_entropy(net(X[b]), y[b]).backward()
        opt.step()
    return net.eval()


print("batas   dipakai   label semu benar   akurasi awal   akurasi akhir")
for batas in (0.0, 0.8, 0.95):
    H = []
    for s in range(3):
        i = torch.randperm(len(X), generator=torch.Generator().manual_seed(s))
        L, T = i[:200], i[200:]
        a = latih(X[L], y[L], 300, s)
        with torch.no_grad():
            p, k = a(X[T]).softmax(1).max(1)
        m = p >= batas
        b = latih(torch.cat([X[L].repeat(5, 1, 1, 1), X[T][m]]), torch.cat([y[L].repeat(5), k[m]]), 600, s)
        n = lambda net: (net(U).argmax(1) == u).float().mean().item()
        H.append((m.float().mean().item(), (k[m] == y[T][m]).float().mean().item(), n(a), n(b)))
    h = np.mean(H, 0)
    print(f"{batas:5.2f} {h[0]:9.3f} {h[1]:18.3f} {h[2]:14.3f} {h[3]:15.3f}")
