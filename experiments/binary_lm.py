"""Local CPU binary residual byte LM. Synthetic SHA jobs; no physical miner."""
import argparse, ast, hashlib, importlib.util, importlib.metadata, json, math, random, struct, time, sys
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
MODES=('sha_binary','prng_binary','learned_binary','dense_binary','prng_float')
def corpus():
    pkgs=('matplotlib','networkx','statsmodels');parts={k:[] for k in ('train','val','test')};seen=set()
    for pkg in pkgs:
        root=Path(importlib.util.find_spec(pkg).origin).parent
        for p in sorted(root.rglob('*.py')):
            rel=p.relative_to(root)
            if any(k in ('test','tests','__pycache__','benchmarks') for k in rel.parts) or p.name.startswith('test_'):continue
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
                parts['train' if h<8 else 'val' if h==8 else 'test'].append('\n\n'.join(docs))
    raw={k:'\n\n'.join(v).encode() for k,v in parts.items()}
    return {k:torch.frombuffer(bytearray(v),dtype=torch.uint8).long() for k,v in raw.items()},dict(packages={k:importlib.metadata.version(k) for k in pkgs},files={k:len(v) for k,v in parts.items()},bytes={k:len(v) for k,v in raw.items()},sha256={k:hashlib.sha256(v).hexdigest() for k,v in raw.items()})
def keys(x,buckets):
    k=torch.zeros_like(x[:,0])
    for b in x.T:k=(k*131+b)%buckets
    return k
def routes(mode,seed,depth,buckets=257,bits=8):
    t=time.perf_counter();rng=random.Random(seed);rows=[];trials=0
    for key in range(buckets):
        n=rng.getrandbits(32)
        if mode=='sha_binary':
            prefix=hashlib.shake_256(struct.pack('<II',seed,key)).digest(76)
            for j in range(1<<20):
                v=(n+j)&0xffffffff;trials+=1
                h=hashlib.sha256(hashlib.sha256(prefix+struct.pack('<I',v)).digest()).digest()
                if int.from_bytes(h,'little')<1<<(256-bits):n=v;break
            else:raise TimeoutError('toy search exhausted')
        rows.append([0 if mode=='dense_binary' else ((n>>(2*i))&3) for i in range(depth)])
    return torch.tensor(rows),dict(route_seconds=time.perf_counter()-t,sha_trials=trials,sha_hits=buckets if mode=='sha_binary' else 0)
def binary(x):
    hard=torch.where(x>=0,1.,-1.);soft=x.clamp(-1,1)
    return hard+(soft-soft.detach()) if torch.is_grad_enabled() else hard
class LM(nn.Module):
    def __init__(self,mode,table,width=64,context=12,depth=4):
        super().__init__();self.mode=mode;self.width=width;self.depth=depth;self.context=context
        self.embedding=nn.Embedding(256,8);self.encode=nn.Linear(context*8,width)
        self.weights=nn.Parameter(torch.empty(2,1 if mode=='dense_binary' else 4,width,width));nn.init.uniform_(self.weights,-.1,.1)
        self.norm=nn.LayerNorm(width);self.head=nn.Linear(width,256);self.register_buffer('table',table)
        self.router=nn.Embedding(len(table),depth*4) if mode=='learned_binary' else None
        if self.router is not None:nn.init.normal_(self.router.weight,std=.01)
    def routing(self,x):
        k=keys(x,len(self.table))
        if self.router is None:return self.table[k],None
        p=self.router(k).reshape(-1,self.depth,4).softmax(-1);r=p.argmax(-1);v=p.gather(-1,r.unsqueeze(-1)).squeeze(-1)
        return r,1+(v-v.detach())
    def start(self,x):return self.encode(self.embedding(x).flatten(1)).tanh()
    def forward(self,x,packed=None,cached=None):
        route,gate=self.routing(x);z=self.start(x)
        for i in range(self.depth):
            if packed is not None:z=packed.step(z,route[:,i],i%2);continue
            w=self.weights[i%2];q=z if self.mode=='prng_float' else binary(z)
            w=w*10 if self.mode=='prng_float' else (cached[i%2] if cached is not None else binary(w))
            out=torch.zeros_like(z)
            for e in range(len(w)):
                idx=(route[:,i]==e).nonzero(as_tuple=True)[0]
                if idx.numel():out=out.index_copy(0,idx,F.linear(q.index_select(0,idx),w[e]))
            if gate is not None:out=out*gate[:,i,None]
            z=z+(.25/math.sqrt(self.width))*out
        return self.head(self.norm(z))
def batch(data,a,g):
    s=torch.randint(len(data)-a.context,(a.batch,),generator=g);z=data[s[:,None]+torch.arange(a.context+1)];return z[:,:-1],z[:,-1]
def samples(data,a,n):
    s=torch.linspace(0,len(data)-a.context-1,n).long();z=data[s[:,None]+torch.arange(a.context+1)];return z[:,:-1],z[:,-1]
@torch.no_grad()
def evaluate(m,data,a,n=4096):
    m.eval();x,y=samples(data,a,n);total=correct=0
    for u,v in zip(x.split(a.batch),y.split(a.batch)):
        o=m(u);total+=float(F.cross_entropy(o,v,reduction='sum'));correct+=int((o.argmax(-1)==v).sum())
    return dict(ppl=math.exp(total/n),accuracy=correct/n,n=n)
def run(mode,seed,a,data):
    torch.manual_seed(seed);tab,meta=routes(mode,seed,a.depth);m=LM(mode,tab,a.width,a.context,a.depth);opt=torch.optim.AdamW(m.parameters(),lr=a.lr);g=torch.Generator().manual_seed(seed+1000);t=time.perf_counter()
    for i in range(a.steps):
        x,y=batch(data['train'],a,g);loss=F.cross_entropy(m(x),y);opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
    elapsed=time.perf_counter()-t
    r=dict(mode=mode,seed=seed,params=sum(p.numel() for p in m.parameters()),binary_weight_count=m.weights.numel() if mode!='prng_float' else 0,train_seconds=elapsed,**meta,val=evaluate(m,data['val'],a),test=evaluate(m,data['test'],a))
    if seed==0 and mode=='prng_binary':torch.save(dict(state=m.state_dict(),width=a.width,depth=a.depth,context=a.context),Path(a.output).with_name('binary_checkpoint.pt'))
    return r
def main():
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,nargs='+',default=list(range(5)));p.add_argument('--modes',nargs='+',choices=MODES,default=list(MODES));p.add_argument('--steps',type=int,default=200);p.add_argument('--batch',type=int,default=64);p.add_argument('--width',type=int,default=64);p.add_argument('--depth',type=int,default=4);p.add_argument('--context',type=int,default=12);p.add_argument('--lr',type=float,default=.003);p.add_argument('--output',default='results/binary_lm.json');a=p.parse_args()
    if not(1<=a.depth<=16 and min(a.steps,a.width,a.context,a.batch)>0):p.error('invalid sizes')
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);data,meta=corpus();print(json.dumps(meta),flush=True)
    cpu=next((s.split(':',1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name')),'unknown')
    result=dict(config=vars(a),data=meta,environment=dict(cpu=cpu,clock='not measured',threads=1,python=sys.version,torch=torch.__version__),runs=[])
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    for seed in a.seeds:
        jobs=list(a.modes);random.Random(seed+2600).shuffle(jobs)
        for mode in jobs:
            r=run(mode,seed,a,data);result['runs'].append(r);out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(r),flush=True)
if __name__=='__main__':main()
