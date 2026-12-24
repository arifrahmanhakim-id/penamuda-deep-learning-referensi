"""Konvolusi satu dimensi untuk mengenali getaran mesin yang tidak wajar."""
import numpy as np, torch
from torch import nn

x = torch.tensor([0., 0, 1, 3, 1, 0, 0])
k = torch.tensor([-1., 2, -1])
print("sinyal", x.int().tolist(), " kernel", k.int().tolist(), " hasil", nn.functional.conv1d(x[None, None], k[None, None])[0, 0].int().tolist())


def getar(n, benih):
    """Getaran dengan frekuensi acak; separuhnya mempunyai hentakan pendek yang berulang."""
    r = np.random.default_rng(benih)
    t = np.arange(256)
    y = r.integers(0, 2, n)
    X = np.sin(2 * np.pi * r.uniform(0.02, 0.06, (n, 1)) * t + r.uniform(0, 6.28, (n, 1))) + r.normal(0, 0.4, (n, 256))
    for i in np.flatnonzero(y):
        for p in range(r.integers(0, 60), 250, 60):
            X[i, p:p + 5] += np.array([1.2, -1.2, 1.0, -0.8, 0.5])
    return torch.tensor(X).float()[:, None], torch.tensor(y)


X, y = getar(600, 0)
U, u = getar(2000, 1)
J = {"jaringan rapat": lambda: nn.Sequential(nn.Flatten(), nn.Linear(256, 32), nn.ReLU(), nn.Linear(32, 2)),
     "konvolusi 1D": lambda: nn.Sequential(
         nn.Conv1d(1, 16, 7), nn.ReLU(), nn.MaxPool1d(2),
         nn.Conv1d(16, 16, 5), nn.ReLU(),
         nn.AdaptiveMaxPool1d(1), nn.Flatten(), nn.Linear(16, 2))}
for nama, buat in J.items():
    a = []
    for s in range(3):
        torch.manual_seed(s)
        net = buat()
        opt = torch.optim.Adam(net.parameters(), 0.003, weight_decay=1e-4)
        for _ in range(500):
            b = torch.randint(0, 600, (64,))
            opt.zero_grad()
            nn.functional.cross_entropy(net(X[b]), y[b]).backward()
            opt.step()
        with torch.no_grad():
            a.append((net(U).argmax(1) == u).float().mean().item())
    print(f"{nama:<15} {sum(p.numel() for p in net.parameters()):5d} parameter   akurasi uji {np.mean(a):.3f} ± {np.std(a, ddof=1):.3f}")
