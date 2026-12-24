"""Menebak pertemanan yang disembunyikan pada klub karate dengan tiga cara."""
import networkx as nx, numpy as np, torch
from sklearn.metrics import roc_auc_score
from torch import nn

G = nx.karate_club_graph()
E = np.array(G.edges())
H = {"tetangga bersama": [], "Adamic-Adar": [], "GCN": []}
for s in range(10):
    r = np.random.default_rng(s)
    i = r.permutation(len(E))
    uji, latih = E[i[:15]], E[i[15:]]
    A = torch.zeros(34, 34)
    A[latih[:, 0], latih[:, 1]] = A[latih[:, 1], latih[:, 0]] = 1
    bukan = [(a, b) for a in range(34) for b in range(a) if not G.has_edge(a, b)]
    lawan = np.array(bukan)[r.choice(len(bukan), 15, replace=False)]
    P = np.vstack([uji, lawan])
    t = np.r_[np.ones(15), np.zeros(15)]
    H["tetangga bersama"].append(roc_auc_score(t, (A @ A)[P[:, 0], P[:, 1]]))
    w = torch.where(A.sum(1) > 1, 1 / A.sum(1).clamp_min(2).log(), 0.0)
    H["Adamic-Adar"].append(roc_auc_score(t, (A * w @ A)[P[:, 0], P[:, 1]]))
    B = A + torch.eye(34)
    d = B.sum(1) ** -0.5
    N = d[:, None] * B * d
    torch.manual_seed(s)
    W1, W2 = nn.Linear(34, 16), nn.Linear(16, 8)
    opt = torch.optim.Adam([*W1.parameters(), *W2.parameters()], 0.01)
    for _ in range(150):
        z = N @ W2((N @ W1(torch.eye(34))).relu())
        n = torch.tensor(np.array(bukan)[r.choice(len(bukan), len(latih))])
        q = torch.cat([torch.tensor(latih), n])
        rugi = nn.functional.binary_cross_entropy_with_logits((z[q[:, 0]] * z[q[:, 1]]).sum(1), torch.cat([torch.ones(len(latih)), torch.zeros(len(n))]))
        opt.zero_grad()
        rugi.backward()
        opt.step()
    H["GCN"].append(roc_auc_score(t, (z[P[:, 0]] * z[P[:, 1]]).sum(1).detach()))
print("skor Adamic-Adar untuk dua teman bersama berderajat 2 dan 10:", round(1 / np.log(2) + 1 / np.log(10), 3))
for n, v in H.items():
    print(f"{n:<17} ROC-AUC {np.mean(v):.3f} ± {np.std(v, ddof=1):.3f}")
