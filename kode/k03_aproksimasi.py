"""Menghampiri satu gelombang sinus dengan satu lapisan tersembunyi yang makin lebar dan dengan aktivasi berbeda."""
import numpy as np, torch
from torch import nn

torch.set_num_threads(1)
x = torch.linspace(-1, 1, 200)[:, None]
y = torch.sin(np.pi * x)
aktivasi = {"tanpa": lambda z: z, "relu": torch.relu, "tanh": torch.tanh}


def latih(n, akt, benih=5, langkah=1500):
    """Melatih beberapa jaringan 1-n-1 sekaligus; sumbu pertama setiap parameter adalah benih."""
    P = []
    for s in range(benih):
        torch.manual_seed(s)
        a, b = nn.Linear(1, n), nn.Linear(n, 1)
        P.append([a.weight.T, a.bias[None], b.weight.T, b.bias[None]])
    P = [torch.stack(p).detach().requires_grad_() for p in zip(*P)]
    opt = torch.optim.Adam(P, lr=0.01)
    for _ in range(langkah):
        t = aktivasi[akt](x @ P[0] + P[1]) @ P[2] + P[3]
        rugi = ((t - y) ** 2).mean(dim=(1, 2))
        opt.zero_grad()
        rugi.sum().backward()
        opt.step()
    return rugi.detach().sqrt().numpy(), t.detach()[..., 0].numpy()


if __name__ == "__main__":
    print("neuron   tanpa aktivasi    ReLU              tanh")
    for n in (1, 2, 4, 8, 32):
        g = [latih(n, a)[0] for a in aktivasi]
        print(f"{n:6d}   " + "     ".join(f"{v.mean():.3f} ± {v.std(ddof=1):.3f}" for v in g))
