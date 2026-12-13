"""CPU architecture screen and independent-seed confirmation; no ASIC hardware."""
import argparse, json, platform, random, statistics as st, sys, time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from sha_net.data import corpus
from sha_net.routes import make_routes
from sha_net.model import ExpertBlock
from experiments.train import batch, evaluate

# name, depth, width, FFN hidden, experts, unique blocks, routing buckets
CONFIGS = [
    ('dense4',4,32,48,1,4,1), ('dense8',8,32,48,1,8,1),
    ('sparse2',2,32,48,4,2,512), ('sparse4',4,32,48,4,4,512),
    ('sparse8',8,32,48,4,8,512), ('narrow8',8,24,32,4,8,512),
    ('shared8',8,32,48,4,2,512), ('shared16',16,32,48,4,2,512),
    ('byte4',4,32,48,4,4,256),
]

class SweepLM(nn.Module):
    def __init__(self, cfg, routes, context=32):
        super().__init__()
        _,self.depth,width,hidden,experts,unique,self.buckets=cfg
        self.embedding=nn.Embedding(256,width)
        self.position=nn.Embedding(context,width)
        self.blocks=nn.ModuleList([ExpertBlock(width,4,hidden,experts) for _ in range(unique)])
        self.norm=nn.LayerNorm(width)
        self.head=nn.Linear(width,256,bias=False)
        self.head.weight=self.embedding.weight
        self.register_buffer('routes',torch.tensor(routes,dtype=torch.long))
    def forward(self,tokens):
        x=self.embedding(tokens)+self.position(torch.arange(tokens.shape[1],device=tokens.device))
        if self.buckets==1: keys=torch.zeros_like(tokens)
        elif self.buckets==256: keys=tokens
        else:
            prev=torch.cat((torch.full_like(tokens[:,:1],256),tokens[:,:-1]),dim=1)
            keys=((prev*40503)^(tokens*7919))%self.buckets
        route=self.routes[keys]
        for i in range(self.depth): x=self.blocks[i%len(self.blocks)](x,route[...,i])
        return self.head(self.norm(x))

def run(cfg,mode,seed,steps,a,data,stage):
    name,depth,width,hidden,experts,unique,buckets=cfg
    torch.manual_seed(seed)
    routes,meta=make_routes(mode,seed,depth,vocab=buckets,zero_bits=8)
    m=SweepLM(cfg,routes,a.context); opt=torch.optim.AdamW(m.parameters(),lr=a.lr)
    gen=torch.Generator().manual_seed(seed+1000)
    x,y=batch(data['train'],a.batch,a.context,torch.Generator().manual_seed(987))
    F.cross_entropy(m(x).flatten(0,1),y.flatten()).backward();opt.zero_grad(set_to_none=True)
    t=time.perf_counter();m.train()
    for _ in range(steps):
        x,y=batch(data['train'],a.batch,a.context,gen)
        loss=F.cross_entropy(m(x).flatten(0,1),y.flatten())
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);opt.step()
    elapsed=time.perf_counter()-t
    r=dict(config=name,mode=mode,seed=seed,stage=stage,steps=steps,params=sum(p.numel() for p in m.parameters()),seconds=elapsed,**meta,val=evaluate(m,data['val'],a.context,a.batch,limit=4096))
    if stage=='confirm': r['test']=evaluate(m,data['test'],a.context,a.batch,limit=8192)
    print(json.dumps(r),flush=True);return r

def summarize(rows,split):
    out=[]
    for name,mode in sorted({(r['config'],r['mode']) for r in rows}):
        g=[r for r in rows if (r['config'],r['mode'])==(name,mode)]
        vals=[r[split]['perplexity'] for r in g]
        out.append(dict(config=name,mode=mode,n=len(g),params=g[0]['params'],ppl=st.median(vals),ppl_min=min(vals),ppl_max=max(vals),seconds=st.median(r['seconds'] for r in g),route_seconds=st.median(r['route_seconds'] for r in g)))
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--screen-steps',type=int,default=45);p.add_argument('--confirm-steps',type=int,default=100);p.add_argument('--batch',type=int,default=8);p.add_argument('--context',type=int,default=32);p.add_argument('--lr',type=float,default=.003);p.add_argument('--corpus');p.add_argument('--output',default='results/sweep.json');a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    data,meta=corpus(a.corpus)
    cpu=platform.processor();info=Path('/proc/cpuinfo')
    if info.exists():cpu=next((s.split(':',1)[1].strip() for s in info.read_text().splitlines() if s.startswith('model name')),cpu)
    result=dict(config=vars(a),architectures=CONFIGS,data=meta,environment=dict(python=sys.version,torch=torch.__version__,cpu=cpu,clock='not measured',threads=1),runs=[])
    path=Path(a.output);path.parent.mkdir(parents=True,exist_ok=True)
    def save():path.write_text(json.dumps(result,indent=2)+'\n')
    def tasks(cfgs):return [(c,m) for c in cfgs for m in (['dense'] if c[4]==1 else ['sha','prng'])]
    for seed in (0,1,2):
        jobs=tasks(CONFIGS);random.Random(seed+500).shuffle(jobs)
        for cfg,mode in jobs:result['runs'].append(run(cfg,mode,seed,a.screen_steps,a,data,'screen'));save()
    s=summarize(result['runs'],'val');result['screen_summary']=s
    best=min((x for x in s if x['mode']=='sha'),key=lambda x:x['ppl'])
    dense=min((x for x in s if x['mode']=='dense'),key=lambda x:x['ppl'])
    shared=[x for x in s if x['mode']=='sha' and x['config'].startswith('shared') and x['ppl']<=1.1*best['ppl']]
    selected={best['config'],dense['config']}
    if shared:selected.add(min(shared,key=lambda x:x['params'])['config'])
    result['selected']=sorted(selected);save()
    for seed in (10,11,12):
        jobs=tasks([c for c in CONFIGS if c[0] in selected]);random.Random(seed+500).shuffle(jobs)
        for cfg,mode in jobs:result['runs'].append(run(cfg,mode,seed,a.confirm_steps,a,data,'confirm'));save()
    result['confirm_summary']=summarize([r for r in result['runs'] if r['stage']=='confirm'],'test');save()
    print(json.dumps({'selected':result['selected'],'confirm':result['confirm_summary']}),flush=True)

if __name__=='__main__':main()
