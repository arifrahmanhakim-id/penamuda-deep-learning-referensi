"""Akurasi jaringan digit menurut kedalaman, dengan dan tanpa normalisasi serta jalan pintas, tiga benih."""
import numpy as np, torch
from torch import nn
from k05_pengoptimal import Xl, Xu, yl, yu


class Lapis(nn.Module):
    def __init__(self, n, jenis):
        super().__init__()
        self.norma = nn.BatchNorm1d(n) if jenis != "biasa" else nn.Identity()
        self.lin, self.sisa = nn.Linear(n, n), jenis == "norma + pintas"

    def forward(self, x):
        h = torch.relu(self.norma(self.lin(x)))
        return x + h if self.sisa else h


def latih(dalam, jenis, benih, putaran=6):
    torch.manual_seed(benih)
    net = nn.Sequential(nn.Linear(64, 32), *[Lapis(32, jenis) for _ in range(dalam)], nn.Linear(32, 10))
    opt = torch.optim.Adam(net.parameters(), 0.003)
    for _ in range(putaran):
        for i in torch.randperm(len(Xl)).split(64):
            if len(i) > 1:
                opt.zero_grad()
                nn.functional.cross_entropy(net(Xl[i]), yl[i]).backward()
                opt.step()
    net.eval()
    with torch.no_grad():
        return (net(Xu).argmax(1) == yu).float().mean().item()


print("lapisan tersembunyi      2       10       20       40")
for jenis in ("biasa", "norma", "norma + pintas"):
    print(f"{jenis:<16}" + "".join(f"{np.mean([latih(d, jenis, s) for s in range(3)]):9.3f}" for d in (2, 10, 20, 40)))
