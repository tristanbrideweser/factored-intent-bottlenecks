"""
model/encoder.py

Factored per-demo encoder

Each demo D_k is encoded independently into:

    z_k = [c_k | s_k]

    c_k := discrete intent dims -> source, destination (Gumbel-softmax)
    s_k := continuous exec dims -> speed, jerk (Gaussian)

and the encoder reports per-dim confidence

Elements:
    FactoredDemoEncoder:    (states, actions) -> per-factor outputs dict
    intent_loss:            L_intent (CE for source/dest, Gaussian NLL for speed/jerk)
    compute_trust:          w_{k,f} = agree_{k,f} * conf_{k,f} (unnormalized)
    build_context:          z_ctx = sum_k w_{k,f} z+{k,f}, plus total trust per factor
    explain                 rejection reasoning

Shapes:
    B: batch
    K: demos in context
    T: time
    S: state dim
    A: action dim
"""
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
        self.cont_heads = nn.ModuleDict({f: nn.Linear(d_model, 2) for f in CONT})

        # per factor decoders (each only sees its own latent dim)
        self.cat_dec = nn.ModuleDict({
            f: nn.Sequential(nn.Linear(n, 32), nn.ReLU(), nn.Linear(32, n))
            for f, n in self.n.items()
        })
        # gumbel temp (anneal during training)
        self.tau = 1.0

    def forward(self, states, actions, pad_mask=None, hard=True):
        B, T, _ = states.shape
        x = self.inp(torch.cat([states, actions], -1))
        x = torch.cat([self.cls.expand(B, -1, -1), x], 1) + self.pos[:, : T + 1]

        if pad_mask is not None:
            pad_mask = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=x.device), pad_mask], 1)
        h = self.norm(self.tf(x, src_key_padding_mask=pad_mask)[:, 0])

        out = {}
        for f in CAT:
            logits = self.cat_heads[f](h)
            # gumbel softmax in training, softmax in eval
            c = (F.gumbel_softmax(logits, tau=self.tau, hard=hard) if self.training else F.one_hot(logits.argmax(-1), self.n[f]).float())
            out[f] = {"logits": logits, "c": c, "dec_logits": self.cat_dec[f](c)}
        
        for f in CONT:
            mu, logvar = self.cont_heads[f](h).chunk(2, -1)
            out[f] = {"mu": mu.squeeze(-1), "logvar": logvar.squeeze(-1).clamp(-6, 4)}

        return out

# TODO
def intent_loss(out, labels, mask=None):
    ...

# TODO
def compute_trust(out, K):
    ...

# TODO
def build_context(out, trust, K):
    ...

# TODO
def explain(trust, b=0, names=None, conf_thresh=0.5):
    ...