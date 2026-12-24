"""Besar gradien pada lapisan pertama dan terakhir jaringan 30 lapisan."""
import torch
from torch import nn


class Blok(nn.Module):
    def __init__(self, n, akt, jenis):
        super().__init__()
        self.lin, self.akt, self.jenis = nn.Linear(n, n), akt, jenis
        self.norma = nn.LayerNorm(n) if jenis == "sisa" else nn.Identity()

    def forward(self, x):
        h = self.akt(self.lin(self.norma(x)))
        return x + h if self.jenis == "sisa" else h


torch.manual_seed(0)
X, y = torch.randn(256, 64), torch.randint(0, 10, (256,))
print("jaringan               lapisan 1    lapisan 30   perbandingan")
for nama, akt, jenis in (("sigmoid", nn.Sigmoid(), "biasa"), ("tanh", nn.Tanh(), "biasa"), ("ReLU", nn.ReLU(), "biasa"), ("ReLU + jalan pintas", nn.ReLU(), "sisa")):
    blok = nn.Sequential(*[Blok(64, akt, jenis) for _ in range(30)])
    for b in blok:
        (nn.init.kaiming_normal_ if isinstance(akt, nn.ReLU) else nn.init.xavier_normal_)(b.lin.weight)
        nn.init.zeros_(b.lin.bias)
    nn.functional.cross_entropy(nn.Linear(64, 10)(blok(X)), y).backward()
    a, b = (blok[i].lin.weight.grad.norm().item()
            for i in (0, 29))
    print(f"{nama:<20} {a:12.1e} {b:12.1e} {a / b:12.1e}")
