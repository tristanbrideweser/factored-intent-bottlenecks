import torch
import torch.nn as nn
import torch.nn.functional as F

CAT = ("source", "dest")
CONT = ("speed", "jerk")


class FactoredDemoEncoder(nn.Module):
    def __init__(self, state_dim, action_dim, n_source, n_dest, d_model=128, n_head=4, layers=3, max_len=256, dropout=0.1):
        super().__init__()

        self.n = {"source": n_source, "dest": n_dest}
        self.inp = nn.Linear(state_dim + action_dim, d_model)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos = nn.Parameter(torch.zeros(1, max_len + 1, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model, n_head, 4 * d_model, dropout, batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)

        # intent (logits) and execution heads (mu, logvar)
        self.cat_heads = nn.ModuleDict({f: nn.Linear(d_model, n) for f, n in self.n.items()})