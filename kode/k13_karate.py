"""Jaringan konvolusi graf pada graf pertemanan klub karate dengan dua simpul berlabel."""
import networkx as nx, torch
from torch import nn

g = nx.karate_club_graph()
A = torch.tensor(nx.to_numpy_array(g, weight=None)).float() + torch.eye(34)
d = A.sum(1) ** -0.5
A = d[:, None] * A * d
y = torch.tensor([int(g.nodes[i]["club"] != "Mr. Hi") for i in range(34)])
print(f"simpul {g.number_of_nodes()}, sisi {g.number_of_edges()}, anggota kelompok {y.bincount().tolist()}")
label = [0, 33]                                          # hanya pelatih dan ketua yang diberi label


class GCN(nn.Module):
    def __init__(self):
        super().__init__()
        self.a, self.b = nn.Linear(34, 8), nn.Linear(8, 2)

    def forward(self, A, x):
        return A @ self.b(torch.tanh(A @ self.a(x)))


if __name__ == "__main__":
    for nama, M in (("tanpa graf", torch.eye(34)), ("dengan graf", A)):
        h = []
        for s in range(10):
            torch.manual_seed(s)
            net = GCN()
            opt = torch.optim.Adam(net.parameters(), 0.02, weight_decay=5e-3)
            for _ in range(150):
                opt.zero_grad()
                nn.functional.cross_entropy(net(M, torch.eye(34))[label], y[label]).backward()
                opt.step()
            benar = net(M, torch.eye(34)).argmax(1) == y
            h.append((benar.sum() - 2).item())
        print(f"{nama:<12} benar pada {min(h)} sampai {max(h)} dari 32 simpul lain, rata-rata {sum(h) / 10:.1f}")
