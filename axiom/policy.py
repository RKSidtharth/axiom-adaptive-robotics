import torch
from torch import nn

torch.set_num_threads(1)


class Policy(nn.Module):
    def __init__(self, graph=True, width=32, heads=4):
        super().__init__()
        self.graph = graph
        self.token = nn.Sequential(
            nn.Linear(16, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.msg = nn.Linear(width, width)
        self.bias = nn.Embedding(8, heads)
        self.att = nn.MultiheadAttention(width, heads, batch_first=True)
        self.norm = nn.LayerNorm(width)
        self.ff = nn.Sequential(
            nn.Linear(width, width * 2), nn.GELU(), nn.Linear(width * 2, width)
        )
        self.actor = nn.Sequential(
            nn.Linear(width * 2, width), nn.SiLU(), nn.Linear(width, 1), nn.Tanh()
        )
        self.value = nn.Linear(width, 1)

    def forward(self, x, mask=None):
        b, n, _ = x.shape
        if mask is None:
            mask = torch.ones((b, n), dtype=torch.bool, device=x.device)
        ids = torch.arange(n, device=x.device)
        dist = (ids[:, None] - ids).abs()
        h = self.token(x.masked_fill(~mask[..., None], 0)) * mask[..., None]
        if self.graph:
            h = h + self.msg((dist == 1).float() @ h)
            bias = self.bias(dist).permute(2, 0, 1).expand(b, -1, -1, -1)
            bias = bias.masked_fill(~mask[:, None, None, :], -torch.inf).flatten(0, 1)
            z, att = self.att(h, h, h, attn_mask=bias)
            self.weights = att.detach()
            h = self.norm(h + z)
        h = (h + self.ff(h)) * mask[..., None]
        pool = h.sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        return self.actor(torch.cat([h, pool[:, None].expand_as(h)], -1)).squeeze(
            -1
        ) * mask, self.value(pool).flatten()


class Single(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(), nn.Linear(16 * n, 64), nn.Tanh(), nn.Linear(64, n), nn.Tanh()
        )

    def forward(self, x):
        return self.net(x), None


@torch.no_grad()
def act(model, x):
    return model(torch.as_tensor(x, dtype=torch.float32)[None])[0][0].numpy()


def load(path="checkpoints/shared.pt"):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck["version"] != 1:
        raise ValueError("schema")
    model = Single(ck["n"]) if ck["n"] else Policy(ck["graph"])
    model.load_state_dict(ck["state"])
    return model.eval()
