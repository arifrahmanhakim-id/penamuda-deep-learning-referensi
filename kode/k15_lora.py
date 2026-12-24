"""Penyetelan hemat dengan LoRA, hitungan kecil dan perbandingan parameter yang dilatih."""
import copy, torch
from torch import nn
from k09_data import muat
from k15_transfer import ambil, asal, baru, latih


class LoRA(nn.Module):
    def __init__(self, lama, r=4, skala=1.0):
        super().__init__()
        self.lama, self.skala = lama.requires_grad_(False), skala
        self.A = nn.Parameter(torch.randn(r, lama.in_features) / r)
        self.B = nn.Parameter(torch.zeros(lama.out_features, r))   # mulai dari nol, keluaran awal tidak berubah

    def forward(self, x):
        return self.lama(x) + self.skala * (x @ self.A.T) @ self.B.T


if __name__ == "__main__":
    X, y, U, u = muat(12000, 3000)
    torch.manual_seed(0)
    A, a = ambil(X, y, asal)
    dasar = latih(nn.Sequential(nn.Flatten(), nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 6)), A, a, 600)
    C, c = ambil(X, y, baru, 50)
    V, v = ambil(U, u, baru)
    for cara in ("kepala saja", "LoRA peringkat 4", "semua bobot"):
        torch.manual_seed(1)
        net = copy.deepcopy(dasar)
        net[5] = nn.Linear(128, 4)
        if cara != "semua bobot":
            net[1].requires_grad_(False), net[3].requires_grad_(False)
        if "LoRA" in cara:
            net[1], net[3] = LoRA(net[1]), LoRA(net[3])
        latih(net, C, c, 300, 0.001)
        n = sum(p.numel() for p in net.parameters() if p.requires_grad)
        with torch.no_grad():
            print(f"{cara:<18} dilatih {n:7d} parameter   akurasi {(net(V).argmax(1) == v).float().mean():.3f}")
