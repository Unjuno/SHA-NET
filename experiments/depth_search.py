"""Shared-depth byte LM, real CPU SHA toy-filter routes, and conditional early exit.
No physical ASIC, mining network, or low-bit kernels are used.
"""
import argparse, ast, hashlib, importlib.util, importlib.metadata, itertools
import json, math, platform, random, struct, sys, time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

MODES=('sha4','prng4','uniform4','uniform8','unshared4','multi16')
COMBOS=list(itertools.combinations(range(16),4))

def corpus():
    parts={k:[] for k in ('train','val','test')}; counts={k:0 for k in parts}; seen=set()
    for pkg in ('scipy','pandas'):
        root=Path(importlib.util.find_spec(pkg).origin).parent
        for p in sorted(root.rglob('*.py')):
            rel=p.relative_to(root)
            if any(x in ('tests','test','benchmarks','__pycache__') for x in rel.parts) or p.name.startswith('test_'):continue
            try:tree=ast.parse(p.read_text(encoding='utf-8'))
            except (OSError,UnicodeError,SyntaxError):continue
            docs=[]
            for n in ast.walk(tree):
                if isinstance(n,(ast.Module,ast.ClassDef,ast.FunctionDef,ast.AsyncFunctionDef)):
                    d=ast.get_docstring(n)
                    if not d or len(d)<40:continue
                    h=hashlib.sha256(d.strip().encode()).digest()
                    if h not in seen:seen.add(h);docs.append(d)
            if docs:
                h=int.from_bytes(hashlib.sha256((pkg+'/'+rel.as_posix()).encode()).digest()[:4],'big')%10
                k='train' if h<8 else 'val' if h==8 else 'test';parts[k].append('\n\n'.join(docs));counts[k]+=1
    raw={k:'\n\n'.join(v).encode() for k,v in parts.items()}
    return {k:torch.frombuffer(bytearray(v),dtype=torch.uint8).long() for k,v in raw.items()},dict(source='Installed SciPy and pandas docstrings; file hash split; exact deduplication',packages={p:importlib.metadata.version(p) for p in ('scipy','pandas')},files=counts,bytes={k:len(v) for k,v in raw.items()},sha256={k:hashlib.sha256(v).hexdigest() for k,v in raw.items()})

def keys(x,prefix=4,buckets=257):
    k=torch.zeros_like(x[:,0])
    for j in range(prefix): k=(k*131+x[:,j])%buckets
    return k

def sha_hit(seed,key,start,bits=8):
    # Synthetic local 80-byte headers; toy predicate, no physical chip protocol.
    prefix=hashlib.shake_256(struct.pack('<II',seed,key)).digest(76)
    for n in range(1<<20):
        nonce=(start+n)&0xffffffff
        digest=hashlib.sha256(hashlib.sha256(prefix+struct.pack('<I',nonce)).digest()).digest()
        if int.from_bytes(digest,'little') < 1<<(256-bits): return nonce,n+1
    raise TimeoutError('toy search exhausted')

def bank(mode,seed,buckets=257):
    t=time.perf_counter();rng=random.Random(seed);trials=0;rows=[]
    if mode in ('sha4','prng4'):
        for k in range(buckets):
            n=rng.getrandbits(32)
            if mode=='sha4':n,q=sha_hit(seed,k,n);trials+=q
            rows.append(COMBOS[n%len(COMBOS)])
    else:
        schedule=tuple(range(3,16,4)) if mode in ('uniform4','unshared4') else tuple(range(1,16,2)) if mode=='uniform8' else tuple(range(16))
        rows=[schedule]*buckets
    return torch.tensor(rows,dtype=torch.long),dict(route_seconds=time.perf_counter()-t,sha_trials=trials,sha_hits=buckets if mode=='sha4' else 0)

class Block(nn.Module):
    def __init__(self,w,h):
        super().__init__();self.n1=nn.LayerNorm(w);self.qkv=nn.Linear(w,3*w,bias=False);self.o=nn.Linear(w,w,bias=False);self.n2=nn.LayerNorm(w);self.ff=nn.Sequential(nn.Linear(w,h),nn.GELU(),nn.Linear(h,w))
    def forward(self,z):
        b,t,w=z.shape;q,k,v=self.qkv(self.n1(z)).reshape(b,t,3,4,w//4).permute(2,0,3,1,4).unbind(0)
        z=z+self.o(F.scaled_dot_product_attention(q,k,v,is_causal=True).transpose(1,2).reshape(b,t,w));return z+self.ff(self.n2(z))

class LM(nn.Module):
    def __init__(self,mode,routes,w=32,h=48,context=32,prefix=4):
        super().__init__();self.mode=mode;self.prefix=prefix
        self.emb=nn.Embedding(256,w);self.pos=nn.Embedding(context,w);self.depth=nn.Embedding(16,w)
        self.blocks=nn.ModuleList(Block(w,h) for _ in range(4 if mode=='unshared4' else 1));self.norm=nn.LayerNorm(w);self.head=nn.Linear(w,256,bias=False);self.head.weight=self.emb.weight
        self.register_buffer('routes',routes)
    def init(self,x):return self.emb(x)+self.pos(torch.arange(x.shape[1]))
    def step(self,z,stage,i):return self.blocks[i%len(self.blocks)](z+self.depth(stage)[:,None,:])
    def logits(self,z):return self.head(self.norm(z))
    def forward(self,x,exits=None):
        route=self.routes[keys(x,self.prefix,len(self.routes))];z=self.init(x);out=[]
        for i in range(route.shape[1]):
            z=self.step(z,route[:,i],i)
            if exits and i+1 in exits:out.append(self.logits(z))
        return out if exits else self.logits(z)
    def sequential(self,z,start,stop):
        for i in range(start,stop):z=self.step(z,torch.full((len(z),),i,dtype=torch.long),i)
        return z
    def adaptive(self,x,threshold=None,random_mask=None):
        # All samples execute stages 0..3; only the selected subset executes 4..15.
        z=self.sequential(self.init(x),0,4);out=self.logits(z);p=out[:,self.prefix-1].softmax(-1);entropy=-(p*p.clamp_min(1e-30).log()).sum(-1)
        if random_mask is None: mask=entropy>threshold
        else:mask=random_mask
        idx=mask.nonzero(as_tuple=True)[0]
        if idx.numel():out=out.index_copy(0,idx,self.logits(self.sequential(z.index_select(0,idx),4,16)))
        return out,mask

def batch(data,a,g):
    s=torch.randint(len(data)-a.context,(a.batch,),generator=g);z=data[s[:,None]+torch.arange(a.context+1)];return z[:,:-1],z[:,1:]
def samples(data,a,n=192):
    starts=torch.arange(0,len(data)-a.context,a.context);starts=starts[torch.linspace(0,len(starts)-1,min(n,len(starts))).long()];z=data[starts[:,None]+torch.arange(a.context+1)];return z[:,:-1],z[:,1:]
def loss(m,z,y):return F.cross_entropy(z[:,m.prefix-1:].flatten(0,1),y[:,m.prefix-1:].flatten(),reduction='mean')

@torch.no_grad()
def eval_mode(m,data,a,kind='default',threshold=None,mask=None):
    m.eval();x,y=samples(data,a);n=len(x);total=correct=depth=0;start=time.perf_counter()
    for offset in range(0,n,a.batch):
        u=x[offset:offset+a.batch];v=y[offset:offset+a.batch]
        if kind=='default':o=m(u);d=m.routes.shape[1]*len(u)
        elif kind=='adaptive' or kind=='random':
            o,go=m.adaptive(u,threshold,None if mask is None else mask[offset:offset+len(u)]);d=4*len(u)+12*int(go.sum())
        else:
            k=int(kind);o=m.logits(m.sequential(m.init(u),0,k));d=k*len(u)
        target=v[:,a.prefix-1:];logits=o[:,a.prefix-1:];total+=float(F.cross_entropy(logits.flatten(0,1),target.flatten(),reduction='sum'));correct+=int((logits.argmax(-1)==target).sum());depth+=d
    count=n*(a.context-a.prefix+1)
    return dict(ppl=math.exp(total/count),accuracy=correct/count,mean_depth=depth/n,seconds=time.perf_counter()-start,scored_bytes=count)

@torch.no_grad()
def calibrate(m,data,a):
    m.eval();x,_=samples(data,a);ent=[]
    for u in x.split(a.batch):
        p=m.logits(m.sequential(m.init(u),0,4))[:,a.prefix-1].softmax(-1);ent.extend((-(p*p.clamp_min(1e-30).log()).sum(-1)).tolist())
    # Aim for one third continuing: mean 8 blocks; actual test mean may differ.
    return float(torch.quantile(torch.tensor(ent),2/3))

def run(mode,seed,a,data):
    torch.manual_seed(seed);routes,meta=bank(mode,seed);m=LM(mode,routes,a.width,a.hidden,a.context,a.prefix);opt=torch.optim.AdamW(m.parameters(),lr=a.lr);g=torch.Generator().manual_seed(seed+1000);m.train()
    t=time.perf_counter()
    for i in range(a.steps):
        x,y=batch(data['train'],a,g)
        z=m(x,exits=(4,8,16)) if mode=='multi16' else [m(x)];l=sum(loss(m,o,y) for o in z)/len(z)
        opt.zero_grad(set_to_none=True);l.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
    elapsed=time.perf_counter()-t
    r=dict(mode=mode,seed=seed,params=sum(p.numel() for p in m.parameters()),train_seconds=elapsed,**meta,val=eval_mode(m,data['val'],a),test=eval_mode(m,data['test'],a))
    if mode=='multi16':
        threshold=calibrate(m,data['val'],a);adaptive=eval_mode(m,data['test'],a,'adaptive',threshold);n=adaptive['scored_bytes']//(a.context-a.prefix+1);go=round((adaptive['mean_depth']-4)*n/12);mask=torch.zeros(n,dtype=torch.bool);mask[torch.randperm(n,generator=torch.Generator().manual_seed(seed+5000))[:go]]=True
        r['exits']={str(k):eval_mode(m,data['test'],a,str(k)) for k in (4,8,16)};r['exits'].update(adaptive=adaptive,random_matched=eval_mode(m,data['test'],a,'random',mask=mask));r['entropy_threshold']=threshold
    print(json.dumps(r),flush=True);return r

def main():
    p=argparse.ArgumentParser();p.add_argument('--seeds',nargs='+',type=int,default=list(range(5)));p.add_argument('--modes',nargs='+',choices=MODES,default=list(MODES));p.add_argument('--steps',type=int,default=100);p.add_argument('--width',type=int,default=32);p.add_argument('--hidden',type=int,default=48);p.add_argument('--context',type=int,default=32);p.add_argument('--prefix',type=int,default=4);p.add_argument('--batch',type=int,default=8);p.add_argument('--lr',type=float,default=.003);p.add_argument('--threads',type=int,default=1);p.add_argument('--output',default='results/depth_search.json');a=p.parse_args()
    if not (1<=a.prefix<=a.context and a.width%4==0 and min(a.steps,a.width,a.hidden,a.batch,a.threads)>0):p.error('invalid configuration')
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);data,meta=corpus();print(json.dumps(meta),flush=True)
    cpu=platform.processor();info=Path('/proc/cpuinfo')
    if info.exists():cpu=next((s.split(':',1)[1].strip() for s in info.read_text().splitlines() if s.startswith('model name')),cpu)
    result=dict(config=vars(a),data=meta,environment=dict(cpu=cpu,clock='not measured',python=sys.version,torch=torch.__version__,threads=a.threads),runs=[])
    path=Path(a.output);path.parent.mkdir(parents=True,exist_ok=True)
    for seed in a.seeds:
        jobs=list(a.modes);random.Random(seed+2026).shuffle(jobs)
        for mode in jobs:
            result['runs'].append(run(mode,seed,a,data));path.write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
