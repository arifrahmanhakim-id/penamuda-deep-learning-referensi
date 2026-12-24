"""Menebak pembelian terakhir setiap pengguna dengan empat cara, dinilai dengan HR@10 dan NDCG@10."""
import numpy as np, torch
from torch import nn
from k14_data import penilaian

torch.set_num_threads(1)
B, tema = penilaian()
U, I = 300, 120
akhir = np.array([B[B[:, 0] == u][-1, 1] for u in range(U)])      # pembelian terakhir menjadi data uji
L = np.array([b for b in B if b[1] != akhir[b[0]]])
M = np.zeros((U, I))
M[L[:, 0], L[:, 1]] = 1


def nilai(S):
    S = np.where(M > 0, -np.inf, S)                              # yang sudah dibeli tidak ditawarkan lagi
    urut = (S > S[np.arange(U), akhir][:, None]).sum(1)          # 0 berarti di urutan pertama
    return (urut < 10).mean(), np.where(urut < 10, 1 / np.log2(urut + 2), 0).mean()


class Faktor(nn.Module):
    def __init__(self, saraf, d=16):
        super().__init__()
        self.p, self.q, self.b = nn.Embedding(U, d), nn.Embedding(I, d), nn.Embedding(I, 1)
        nn.init.normal_(self.p.weight, 0, 0.1), nn.init.normal_(self.q.weight, 0, 0.1), nn.init.zeros_(self.b.weight)
        self.f = nn.Sequential(nn.Linear(2 * d, 32), nn.ReLU(), nn.Linear(32, 1)) if saraf else None

    def forward(self, u, i):
        p, q = self.p(u), self.q(i)
        s = self.f(torch.cat([p, q], -1))[..., 0] if self.f else (p * q).sum(-1)
        return s + self.b(i)[..., 0]


def latih(saraf, benih, putaran=30):
    torch.manual_seed(benih)
    net = Faktor(saraf)
    opt = torch.optim.Adam(net.parameters(), 0.005, weight_decay=1e-4)
    D = torch.tensor(L)
    for _ in range(putaran):
        for k in torch.randperm(len(D)).split(256):
            u, i = D[k, 0], D[k, 1]
            j = torch.randint(0, I, i.shape)      # produk acak sebagai pembanding
            opt.zero_grad()
            nn.functional.softplus(net(u, j) - net(u, i)).mean().backward()
            opt.step()
    with torch.no_grad():
        return net(torch.arange(U)[:, None].expand(U, I), torch.arange(I).expand(U, I)).numpy()


if __name__ == "__main__":
    laris = np.tile(M.sum(0), (U, 1))
    n = M / np.linalg.norm(M, axis=0).clip(1e-9)
    T = np.eye(6)[tema]
    cetak = lambda nama, h: print(f"{nama:<26} HR@10 {np.mean([a for a, _ in h]):.3f}   NDCG@10 {np.mean([b for _, b in h]):.3f}")
    cetak("acak", [nilai(np.random.default_rng(s).random((U, I))) for s in range(5)])
    cetak("terlaris", [nilai(laris)])
    cetak("isi produk (tema)", [nilai(M @ T @ T.T)])
    cetak("kemiripan antarproduk", [nilai(M @ (n.T @ n))])
    cetak("faktorisasi matriks", [nilai(latih(False, s)) for s in range(3)])
    cetak("jaringan saraf", [nilai(latih(True, s)) for s in range(3)])
