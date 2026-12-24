"""Membedakan dua arti kata bisa dengan LSTM searah dan dua arah."""
import random, torch
from torch import nn

RACUN = ["ular", "kobra", "kalajengking"]
KERJA = ["berlari", "berenang", "datang", "membaca"]
AWAL = ["kemarin", "katanya", "menurut", "sekarang", "tentang"]


def kalimat(r):
    if r.random() < 0.5:
        return [r.choice(AWAL), "bisa", r.choice(RACUN)] + r.choice([[], ["berbahaya"]]), 1
    return [r.choice(AWAL), "bisa", r.choice(KERJA)] + r.choice([[], ["cepat"]]), 0


r = random.Random(0)
D = [kalimat(r) for _ in range(400)]
kamus = {k: i + 1 for i, k in enumerate(sorted({k for s, _ in D for k in s}))}
X = torch.tensor([[kamus[k] for k in s] + [0] * (4 - len(s)) for s, _ in D])
y = torch.tensor([t for _, t in D])


class Penanda(nn.Module):
    """Memberi golongan pada kata kedua, yaitu kata bisa."""
    def __init__(self, dua):
        super().__init__()
        self.e = nn.Embedding(len(kamus) + 1, 12)
        self.r = nn.LSTM(12, 16, batch_first=True, bidirectional=dua)
        self.k = nn.Linear(32 if dua else 16, 2)

    def forward(self, x):
        return self.k(self.r(self.e(x))[0][:, 1])


print(D[0][0], "racun" if D[0][1] else "dapat")
print(D[1][0], "racun" if D[1][1] else "dapat")
for nama, dua in (("searah", False), ("dua arah", True)):
    torch.manual_seed(0)
    net = Penanda(dua)
    opt = torch.optim.Adam(net.parameters(), 0.01)
    for _ in range(200):
        opt.zero_grad()
        nn.functional.cross_entropy(net(X[:200]), y[:200]).backward()
        opt.step()
    print(f"LSTM {nama:<9} akurasi uji {(net(X[200:]).argmax(1) == y[200:]).float().mean():.3f}")
