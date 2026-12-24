"""Neuron ReLU yang mati menurut laju belajar, dibandingkan dengan Leaky ReLU."""
import torch
from torch import nn
from sklearn.datasets import load_digits

X, y = load_digits(return_X_y=True)
X, y = torch.tensor(X / 16).float(), torch.tensor(y)
i = torch.randperm(len(y), generator=torch.Generator().manual_seed(0))
l, u = i[:1300], i[1300:]
print("laju    aktivasi     neuron mati   akurasi uji")
for laju in (0.01, 0.1, 1.0):
    for nama, akt in (("ReLU", nn.ReLU), ("Leaky ReLU", lambda: nn.LeakyReLU(0.1))):
        m, a = [], []
        for s in range(3):
            torch.manual_seed(s)
            net = nn.Sequential(nn.Linear(64, 64), akt(), nn.Linear(64, 64), akt(), nn.Linear(64, 10))
            opt = torch.optim.SGD(net.parameters(), laju, momentum=0.9)
            for _ in range(400):
                b = l[torch.randint(0, 1300, (64,))]
                opt.zero_grad()
                nn.functional.cross_entropy(net(X[b]), y[b]).backward()
                opt.step()
            with torch.no_grad():
                skor = [net[:1](X[l]), net[:3](X[l])]
                mati = torch.cat([(z <= 0).all(0) for z in skor])
                m.append(mati.float().mean())
                a.append((net(X[u]).argmax(1) == y[u]).float().mean())
        print(f"{laju:<7} {nama:<12} {torch.stack(m).mean():11.3f} {torch.stack(a).mean():13.3f}")
