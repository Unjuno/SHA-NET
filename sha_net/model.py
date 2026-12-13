"""Tiny causal language model; expert dispatch evaluates only selected rows."""
import torch
from torch import nn
from torch.nn import functional as F


class ExpertBlock(nn.Module):
    def __init__(self, width, heads, hidden, experts):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3*width, bias=False)
        self.proj = nn.Linear(width, width, bias=False)
        self.norm2 = nn.LayerNorm(width)
        self.experts = nn.ModuleList([nn.Sequential(nn.Linear(width,hidden), nn.GELU(), nn.Linear(hidden,width)) for _ in range(experts)])

    def forward(self, x, route):
        b,t,d = x.shape
        q,k,v = self.qkv(self.norm1(x)).reshape(b,t,3,self.heads,d//self.heads).permute(2,0,3,1,4).unbind(0)
        x = x + self.proj(F.scaled_dot_product_attention(q,k,v,is_causal=True).transpose(1,2).reshape(b,t,d))
        flat = self.norm2(x).reshape(-1,d)
        if len(self.experts) == 1:
            return x + self.experts[0](flat).reshape(b,t,d)
        out = torch.zeros_like(flat)
        for i,expert in enumerate(self.experts):
            idx = torch.nonzero(route.reshape(-1)==i, as_tuple=True)[0]
            if idx.numel():
                out = out.index_copy(0,idx,expert(flat.index_select(0,idx)))
        return x + out.reshape(b,t,d)


class TinySHA(nn.Module):
    def __init__(self, routes, context=32, width=48, depth=4, heads=4, hidden=64, experts=4):
        super().__init__()
        self.embedding = nn.Embedding(256,width)
        self.position = nn.Embedding(context,width)
        self.blocks = nn.ModuleList([ExpertBlock(width,heads,hidden,experts) for _ in range(depth)])
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width,256,bias=False)
        self.head.weight = self.embedding.weight
        self.register_buffer('routes',torch.tensor(routes,dtype=torch.long))

    def forward(self, tokens):
        x = self.embedding(tokens) + self.position(torch.arange(tokens.shape[1],device=tokens.device))
        route = self.routes[tokens]
        for layer,block in enumerate(self.blocks):
            x = block(x,route[...,layer])
        return self.head(self.norm(x))
