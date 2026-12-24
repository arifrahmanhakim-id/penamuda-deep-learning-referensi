"""Transformer kecil dengan dan tanpa penanda kedudukan pada tugas yang bergantung pada urutan."""
import numpy as np, torch
from torch import nn
from k11_sentimen import P, Xl, Xu, kamus, nomor, yl, yu


class Penilai(nn.Module):
    def __init__(self, kedudukan, d=32):
        super().__init__()
        self.e, self.pos, self.pakai = nn.Embedding(len(kamus), d, padding_idx=0), nn.Embedding(P, d), kedudukan
        self.n1, self.att = nn.LayerNorm(d), nn.MultiheadAttention(d, 4, batch_first=True)
        self.n2, self.f, self.k = nn.LayerNorm(d), nn.Sequential(nn.Linear(d, 64), nn.GELU(), nn.Linear(64, d)), nn.Linear(d, 2)

    def forward(self, x, bobot=False):
        h = self.e(x) + (self.pos(torch.arange(P)) if self.pakai else 0)
        q = self.n1(h)
        a, w = self.att(q, q, q, key_padding_mask=x == 0)
        h = h + a
        h = h + self.f(self.n2(h))
        isi = (x > 0).unsqueeze(-1)
        y = self.k((h * isi).sum(1) / isi.sum(1))
        return (y, w) if bobot else y


def latih(kedudukan, benih):
    torch.manual_seed(benih)
    net = Penilai(kedudukan)
    opt = torch.optim.AdamW(net.parameters(), 0.003)
    for _ in range(25):
        for i in torch.randperm(len(Xl)).split(32):
            opt.zero_grad()
            nn.functional.cross_entropy(net(Xl[i]), yl[i]).backward()
            opt.step()
    return net.eval()


if __name__ == "__main__":
    for nama, k in (("tanpa kedudukan", False), ("dengan kedudukan", True)):
        N = [latih(k, s) for s in range(3)]
        a = [(n(Xu).argmax(1) == yu).float().mean().item() for n in N]
        print(f"{nama:<18} {np.mean(a):.3f} ± {np.std(a, ddof=1):.3f}")
    t = "kemasan tidak rusak dan cepat"
    w = N[0](nomor([(t, 0)]), True)[1][0].detach()[-5:, -5:]
    print("perhatian kata di kiri terhadap kata di atas")
    print(" " * 9 + "".join(f"{k:>9}" for k in t.split()))
    for k, b in zip(t.split(), w.tolist()):
        print(f"{k:<9}" + "".join(f"{v:9.2f}" for v in b))
