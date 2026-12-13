"""Context-conditioned selection of sparse whole-network paths (CPU research model)."""
import torch
from torch import nn
from torch.nn import functional as F
from sha_net.model import ExpertBlock
from sha_net.routes import make_routes


def context_keys(tokens, buckets):
    """Causal two-byte key; a sentinel denotes the start of a window."""
    prev = torch.cat((torch.full_like(tokens[:, :1], 256), tokens[:, :-1]), dim=1)
    return ((prev * 40503) ^ (tokens * 7919)) % buckets


def path_bank(mode, seed, depth, buckets, choices, zero_bits=8):
    routes, meta = make_routes(mode, seed, depth, vocab=buckets * choices, zero_bits=zero_bits)
    return torch.tensor(routes, dtype=torch.long).reshape(buckets, choices, depth), meta


class PathBlock(ExpertBlock):
    def forward(self, x, route, scale):
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).reshape(b,t,3,self.heads,d//self.heads).permute(2,0,3,1,4).unbind(0)
        x = x + self.proj(F.scaled_dot_product_attention(q,k,v,is_causal=True).transpose(1,2).reshape(b,t,d))
        flat = self.norm2(x).reshape(-1,d)
        out = torch.zeros_like(flat)
        for i, expert in enumerate(self.experts):
            idx = torch.nonzero(route.reshape(-1)==i, as_tuple=True)[0]
            if idx.numel():
                out = out.index_copy(0,idx,expert(flat.index_select(0,idx)))
        return x + out.reshape(b,t,d) * scale.unsqueeze(-1)


class ContextPathLM(nn.Module):
    """CPU learns a small choice table for context buckets; one path per token.

    At training time sample paths; at evaluation choose the maximum-probability path.
    Gradients flow through the selected softmax weight, not the discrete choice.
    This is a local surrogate for routing, not an unbiased policy-gradient estimator.
    """
    def __init__(self, bank, context=32, width=48, heads=4, hidden=64):
        super().__init__()
        buckets, choices, depth = bank.shape
        self.register_buffer('bank', bank)
        self.embedding = nn.Embedding(256,width)
        self.position = nn.Embedding(context,width)
        self.blocks = nn.ModuleList([PathBlock(width,heads,hidden,4) for _ in range(depth)])
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width,256,bias=False)
        self.head.weight = self.embedding.weight
        self.gate = nn.Embedding(buckets, choices) if choices > 1 else None
        if self.gate is not None:
            nn.init.normal_(self.gate.weight, std=.01)

    def select(self, tokens):
        keys = context_keys(tokens, self.bank.shape[0])
        choices = self.bank.shape[1]
        if self.gate is None:
            selected = torch.zeros_like(keys)
            scale = torch.ones_like(keys, dtype=self.embedding.weight.dtype)
        else:
            probs = self.gate(keys).softmax(-1)
            if self.training:
                selected = torch.multinomial(probs.reshape(-1,choices),1).reshape_as(keys)
            else:
                selected = probs.argmax(-1)
            scale = choices * probs.gather(-1,selected.unsqueeze(-1)).squeeze(-1)
        return self.bank[keys,selected], scale

    def forward(self, tokens):
        x = self.embedding(tokens) + self.position(torch.arange(tokens.shape[1],device=tokens.device))
        route, scale = self.select(tokens)
        for layer,block in enumerate(self.blocks):
            x = block(x,route[...,layer],scale)
        return self.head(self.norm(x))
