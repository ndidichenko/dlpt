import torch
import numpy as np

a = torch.rand((3, 5))
e=a+a
d=a.detach().numpy()+a.detach().numpy()
z=a.detach().numpy().tolist()
c=z+z
z=list(a.detach().numpy())
b=z+z
print(len(e)+len(d)+len(c)+len(b))