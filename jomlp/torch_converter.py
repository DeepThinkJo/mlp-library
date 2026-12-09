import numpy as np
import torch
import torch.nn as nn
from jomlp import *

def to_torch(mlp: MLP):
    activation_mapping = {
        ReLU: lambda: nn.ReLU(),
        Sigmoid: lambda: nn.Sigmoid(),
        Tanh: lambda: nn.Tanh(),
        Identity: lambda: nn.Identity(),
        Softmax: lambda: nn.Softmax(dim=1)
    }
    passing = []
    for i in range(1, mlp.l):
        passing.append(nn.Linear(mlp.layers[i-1], mlp.layers[i]))
        act = mlp.activations[i]
        act_type = type(act)
        passing.append(activation_mapping[act_type]())
    return nn.Sequential(*passing)

def copy_to_torch(mlp: MLP, torch_mlp: nn):
    with torch.no_grad():
        linear_layers = [module for module in torch_mlp.modules() if isinstance(module, nn.Linear)]
        for i, layer in enumerate(linear_layers, start=1):
            w = mlp.w[i]
            b = mlp.b[i]
            layer.weight.copy_(torch.as_tensor(w.T, dtype=layer.weight.dtype, device=layer.weight.device))
            layer.bias.copy_(torch.as_tensor(b.reshape(-1), dtype=layer.bias.dtype, device=layer.bias.device))

if __name__ == "__main__":

    jomlp_model = MLP([2,2,1], [Tanh(), Sigmoid()], BCE())
    torch_model = to_torch(jomlp_model)

    jomlp_model.weight_init("xavier", "normal")
    copy_to_torch(jomlp_model, torch_model)

    print(jomlp_model.forward_prop(np.array([[0,0],[0,0]])))
    print(torch_model(torch.as_tensor([[0.0,0.0],[0.0,0.0]])))

    linear_layers = [module for module in torch_model.modules() if isinstance(module, nn.Linear)]

    for i, layer in enumerate(linear_layers, start=1):
        print(f"Layer {i}")
        print("Weight:")
        print(np.allclose(jomlp_model.w[i].T, layer.weight.detach().numpy()))
        print("Bias")
        print(np.allclose(jomlp_model.b[i].T, layer.bias.detach().numpy()))