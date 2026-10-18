import torch
from model import Intelli

m = Intelli()
print("parameters:", sum(p.numel() for p in m.parameters()))
print("output shape:", m(torch.randn(2, 3, 96, 96)).shape)