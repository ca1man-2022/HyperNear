"""HGNN with the symmetric incidence normalization used by ED-HNN's HGNN baseline."""
import torch
from torch import nn
from torch.nn import functional as F
from .ops import scatter


class HGNN(nn.Module):
    def __init__(self, in_features, classes, args):
        super().__init__()
        hidden = args.MLP_hidden
        self.layers = nn.ModuleList([nn.Linear(in_features, hidden)] +
                                    [nn.Linear(hidden, hidden) for _ in range(max(0, args.All_num_layers - 2))] +
                                    [nn.Linear(hidden, classes)])
        self.dropout = args.dropout
        for layer in self.layers:
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.linear(x, layer.weight) * self.dv
            x = scatter(x[self.V], self.E, dim_size=self.n_edges, reduce="mean")
            x = scatter(x[self.E], self.V, dim_size=self.dv.shape[0]) * self.dv + layer.bias
            if i < len(self.layers) - 1:
                x = F.dropout(F.elu(x), p=self.dropout, training=self.training)
        return F.log_softmax(x, dim=1)
