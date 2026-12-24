"""Perambatan maju satu neuron dan jaringan 2-2-1, dihitung langsung lalu dibandingkan dengan PyTorch."""
import torch
from torch import nn

x = torch.tensor([0.8, 0.6])                    # kuning, lunak

X = torch.tensor([[0.8, 0.6], [0.3, 0.2], [0.9, 1.0]])   # mangga A, B, C

# satu neuron
w, b = torch.tensor([3.0, 2.0]), -2.5
z = X @ w + b
print("satu neuron    z =", [round(v, 4) for v in z.tolist()], "  a =", [round(v, 4) for v in torch.sigmoid(z).tolist()])

# jaringan 2-2-1
W1 = torch.tensor([[4.0, 2.0], [-3.0, 5.0]])
b1 = torch.tensor([-3.0, -1.0])
W2, b2 = torch.tensor([[2.0, -4.0]]), torch.tensor([-1.0])
z1 = W1 @ x + b1
h = torch.relu(z1)
z2 = W2 @ h + b2
print("lapisan 1      z =", [round(v, 4) for v in z1.tolist()], "  h =", [round(v, 4) for v in h.tolist()])
print(f"keluaran       z = {z2.item():.4f}   a = {torch.sigmoid(z2).item():.4f}")

# jaringan yang sama dengan modul PyTorch
net = nn.Sequential(nn.Linear(2, 2), nn.ReLU(), nn.Linear(2, 1), nn.Sigmoid())
with torch.no_grad():
    net[0].weight.copy_(W1), net[0].bias.copy_(b1)
    net[2].weight.copy_(W2), net[2].bias.copy_(b2)
print("nn.Sequential ", [round(v, 4) for v in net(X)[:, 0].tolist()])
print("parameter     ", sum(p.numel() for p in net.parameters()))
