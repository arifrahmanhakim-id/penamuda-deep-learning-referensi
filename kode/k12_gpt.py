"""Model bahasa Transformer kecil yang dilatih pada ulasan buatan, dibandingkan dengan model dua kata."""
import math, torch
from torch import nn
from k11_data import buat

torch.set_num_threads(1)
L, U = ([["<awal>", *t.split(), "jadi", ["kecewa", "puas"][y], "<akhir>"] for t, y in buat(n, s)] for n, s in ((3000, 1), (500, 2)))
kamus = {k: i for i, k in enumerate(["<isi>"] + sorted({k for t in L for k in t}))}
kata, P = list(kamus), max(map(len, L))
nomor = lambda D: torch.tensor([[kamus[k] for k in t] + [0] * (P - len(t)) for t in D])
Xl, Xu, V = nomor(L), nomor(U), len(kamus)


class Blok(nn.Module):
    def __init__(self, d, kepala):
        super().__init__()
        self.h, self.qkv, self.o = kepala, nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.f = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        B, T, d = x.shape
        q, k, v = (t.view(B, T, self.h, -1).transpose(1, 2)
                   for t in self.qkv(self.n1(x)).chunk(3, -1))
        s = q @ k.transpose(-2, -1) / (d // self.h) ** 0.5
        s = s.masked_fill(torch.ones(T, T).triu(1).bool(), float("-inf"))
        x = x + self.o((s.softmax(-1) @ v).transpose(1, 2).reshape(B, T, d))
        return x + self.f(self.n2(x))


class GPT(nn.Module):
    def __init__(self, d=48, kepala=4, blok=2):
        super().__init__()
        self.e, self.p = nn.Embedding(V, d), nn.Embedding(P, d)
        self.b, self.k = nn.Sequential(*[Blok(d, kepala) for _ in range(blok)]), nn.Linear(d, V)

    def forward(self, x):
        return self.k(self.b(self.e(x) + self.p(torch.arange(x.shape[1]))))


def rugi(skor, x):
    return nn.functional.cross_entropy(skor.flatten(0, 1), x[:, 1:].flatten(), ignore_index=0)


def tebakan(skor):                         # ketepatan memilih puas atau kecewa di akhir ulasan
    b, k = (Xu[:, :-1] == kamus["jadi"]).nonzero(as_tuple=True)
    p, n = kamus["puas"], kamus["kecewa"]
    return ((skor[b, k, p] > skor[b, k, n]) == (Xu[b, k + 1] == p)).float().mean().item()


def latih(langkah=600):
    torch.manual_seed(0)
    net = GPT()
    opt = torch.optim.AdamW(net.parameters(), 0.002)
    for i in range(langkah + 1):
        if i % 200 == 0:
            with torch.no_grad():
                z = net(Xu[:, :-1])
            r = rugi(z, Xu).item()
            print(f"langkah {i:4d}     rugi uji {r:.3f}   perpleksitas {math.exp(r):5.2f}   puas/kecewa {tebakan(z):.3f}")
        x = Xl[torch.randint(0, len(Xl), (64,))]
        opt.zero_grad()
        rugi(net(x[:, :-1]), x).backward()
        opt.step()
    return net


if __name__ == "__main__":
    C = torch.full((V, V), 0.01)
    C.index_put_((Xl[:, :-1].flatten(), Xl[:, 1:].flatten()), torch.tensor(1.0), accumulate=True)
    z = (C / C.sum(1, keepdim=True)).log()[Xu[:, :-1]]
    r = rugi(z, Xu).item()
    print(f"model dua kata   rugi uji {r:.3f}   perpleksitas {math.exp(r):5.2f}   puas/kecewa {tebakan(z):.3f}")
    net = latih()
    print("parameter", sum(p.numel() for p in net.parameters()))
    torch.manual_seed(1)
    for _ in range(5):
        x = [kamus["<awal>"]]
        while len(x) < P and kata[x[-1]] != "<akhir>":
            with torch.no_grad():
                x.append(torch.multinomial(net(torch.tensor([x]))[0, -1].softmax(0), 1).item())
        print("  " + " ".join(kata[i] for i in x[1:] if kata[i] != "<akhir>"))
