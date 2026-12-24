"""Bentuk tensor, penyiaran, dan perkalian matriks"""
import torch

citra = torch.arange(24.).reshape(2, 3, 4)  # 2 citra 3 x 4
print("bentuk        ", tuple(citra.shape), "unsur", citra.numel())
print("rata per citra", citra.mean(dim=(1, 2)).tolist())
geser = torch.tensor([10., 20., 30.]).reshape(3, 1)
print("disiarkan     ", tuple((citra + geser).shape))

W = torch.tensor([[1., 0., 2.], [-1., 3., 1.]])
X = torch.tensor([[2., 1., 0.], [0., 1., 4.]])  # dua contoh sebagai baris
b = torch.tensor([0.5, -1.])
print("X W^T + b     ", (X @ W.T + b).tolist())
print("langkah       ", citra.stride(), "->", citra.transpose(1, 2).stride())
