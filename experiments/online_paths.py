"""CPU whole-path selection; exact SHA-256d with a reduced toy predicate."""
import argparse, ast, hashlib, importlib.util, importlib.metadata, json, math, platform, random, sys, time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from sha_net.model import ExpertBlock
from sha_net.routes import decode_route, find_hit, job_prefix
MODES=('sha_select','prng_select','sha_fixed','prng_fixed','prng_fixed_long')

def corpus():
    parts={k:[] for k in ('train','val','test')};counts={k:0 for k in parts};seen=set()
    for pkg in ('numpy','sklearn','sympy'):
        root=Path(importlib.util.find_spec(pkg).origin).parent
        for p in sorted(root.rglob('*.py')):
            rel=p.relative_to(root)
            if any(k in ('test','tests','benchmarks','__pycache__') for k in rel.parts) or p.name.startswith('test_'):continue
            try:tree=ast.parse(p.read_text(encoding='utf-8'))
            except (SyntaxError,OSError,UnicodeError):continue
            docs=[]
            for n in ast.walk(tree):
                if not isinstance(n,(ast.Module,ast.ClassDef,ast.FunctionDef,ast.AsyncFunctionDef)):continue
                d=ast.get_docstring(n)
                if not d or len(d)<40:continue
                h=hashlib.sha256(d.strip().encode()).digest()
                if h not in seen:seen.add(h);docs.append(d)
            if docs:
                h=int.from_bytes(hashlib.sha256((pkg+'/'+rel.as_posix()).encode()).digest()[:4],'big')%10
                k='train' if h<8 else ('val' if h==8 else 'test');parts[k].append('\n\n'.join(docs));counts[k]+=1
    raw={k:'\n\n'.join(v).encode() for k,v in parts.items()}
    return {k:torch.frombuffer(bytearray(v),dtype=torch.uint8).long() for k,v in raw.items()},dict(source='NumPy, scikit-learn, SymPy installed docstrings; file split and exact deduplication',packages={k:importlib.metadata.version(k) for k in ('numpy','scikit-learn','sympy')},files=counts,bytes={k:len(v) for k,v in raw.items()},sha256={k:hashlib.sha256(v).hexdigest() for k,v in raw.items()})

class Bank:
    def __init__(self,source,seed,depth,choices,buckets=128,bits=8):
        self.source,self.seed,self.depth,self.choices,self.buckets,self.bits=source,seed,depth,choices,buckets,bits
        self.cache={};self.trials=self.hits=self.lookups=self.unique=0;self.seconds=0.
    def get(self,keys,generation):
        t=time.perf_counter();rows=[]
        for key in keys.tolist():
            self.lookups+=1;tag=(generation,key)
            if tag not in self.cache:
                rng=random.Random((self.seed<<40)+(generation<<20)+key);paths=[]
                for i in range(self.choices):
                    nonce=rng.getrandbits(32)
                    if self.source=='sha':
                        hit=find_hit(job_prefix(self.seed,((generation*self.buckets+key)*self.choices+i)%2**32),self.bits,start_nonce=nonce)
                        nonce=hit.nonce;self.trials+=hit.trials;self.hits+=1
                    paths.append(decode_route(nonce,self.depth))
                self.cache[tag]=paths;self.unique+=len(set(map(tuple,paths)))
            rows.append(self.cache[tag])
        self.seconds+=time.perf_counter()-t
        return torch.tensor(rows,dtype=torch.long)
    def stats(self):return dict(sha_trials=self.trials,sha_hits=self.hits,cache_entries=len(self.cache),candidate_paths=len(self.cache)*self.choices,unique_paths=self.unique,lookups=self.lookups,route_seconds=self.seconds)

class Model(nn.Module):
    def __init__(self,width=48,depth=4,hidden=64,context=32,prefix=4):
        super().__init__();self.depth=depth;self.prefix=prefix
        self.embedding=nn.Embedding(256,width);self.position=nn.Embedding(context,width)
        self.blocks=nn.ModuleList(ExpertBlock(width,4,hidden,4) for _ in range(depth));self.norm=nn.LayerNorm(width)
        self.head=nn.Linear(width,256,bias=False);self.head.weight=self.embedding.weight
        self.router=nn.Sequential(nn.Embedding(256,16),nn.Flatten(1),nn.Linear(prefix*16,depth*4))
    def keys(self,x,buckets):
        k=torch.zeros_like(x[:,0])
        for i in range(self.prefix):k=(k*257+x[:,i])%buckets
        return k
    def scores(self,x,c):
        # The decision circuit sees only the observed prefix.
        lp=self.router(x[:,:self.prefix]).reshape(-1,self.depth,4).log_softmax(-1)
        return lp[:,None].expand(-1,c.shape[1],-1,-1).gather(-1,c.unsqueeze(-1)).squeeze(-1).sum(-1)
    def forward(self,x,paths):
        z=self.embedding(x)+self.position(torch.arange(x.shape[1]))
        for i,b in enumerate(self.blocks):z=b(z,paths[:,i,None].expand(-1,x.shape[1]))
        return self.head(self.norm(z))
    def losses(self,z,y):return F.cross_entropy(z[:,self.prefix-1:].transpose(1,2),y[:,self.prefix-1:],reduction='none')

def batch(data,a,gen):
    s=torch.randint(len(data)-a.context,(a.batch,),generator=gen);x=data[s[:,None]+torch.arange(a.context+1)]
    return x[:,:-1],x[:,1:]

@torch.no_grad()
def evaluate(m,data,bank,a,generation):
    m.eval();starts=torch.arange(0,len(data)-a.context,a.context);starts=starts[torch.linspace(0,len(starts)-1,min(256,len(starts))).long()]
    total=correct=count=0;chosen=torch.zeros(bank.choices,dtype=torch.long)
    for s in starts.split(a.batch):
        z=data[s[:,None]+torch.arange(a.context+1)];x,y=z[:,:-1],z[:,1:];c=bank.get(m.keys(x,bank.buckets),generation)
        pick=m.scores(x,c).argmax(-1);chosen+=torch.bincount(pick,minlength=bank.choices);out=m(x,c[torch.arange(len(x)),pick]);total+=float(m.losses(out,y).sum())
        correct+=int((out[:,m.prefix-1:].argmax(-1)==y[:,m.prefix-1:]).sum());count+=y[:,m.prefix-1:].numel()
    return dict(perplexity=math.exp(total/count),loss_nats=total/count,accuracy=correct/count,bytes=count,choices=chosen.tolist())

def run(mode,seed,a,data):
    torch.manual_seed(seed);select=mode.endswith('_select');steps=a.steps*(2 if mode=='prng_fixed_long' else 1)
    m=Model(a.width,a.depth,a.hidden,a.context,a.prefix);bank=Bank('sha' if mode.startswith('sha_') else 'prng',seed,a.depth,a.choices if select else 1,a.buckets,a.zero_bits)
    opt=torch.optim.AdamW(m.parameters(),lr=a.lr);gen=torch.Generator().manual_seed(seed+1000);m.train();agree=examples=0;t=time.perf_counter()
    for i in range(steps):
        x,y=batch(data['train'],a,gen);c=bank.get(m.keys(x,bank.buckets),i//a.refresh)
        if select:
            # Training suffixes evaluate candidates and teach the prefix router.
            with torch.no_grad():
                b,k,l=c.shape;z=m(x.repeat_interleave(k,0),c.reshape(-1,l));winner=m.losses(z,y.repeat_interleave(k,0)).mean(-1).reshape(b,k).argmin(-1)
            scores=m.scores(x,c);agree+=int((scores.argmax(-1)==winner).sum());examples+=len(x);aux=F.cross_entropy(scores,winner);path=c[torch.arange(len(x)),winner]
        else:aux=0.;path=c[:,0]
        loss=m.losses(m(x,path),y).mean()+a.router_weight*aux;opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
    elapsed=time.perf_counter()-t;train_stats=bank.stats()
    val=evaluate(m,data['val'],bank,a,1000000);test=evaluate(m,data['test'],bank,a,1000000)
    return dict(mode=mode,seed=seed,steps=steps,params=sum(p.numel() for p in m.parameters()),train_seconds=elapsed,train_stats=train_stats,all_stats=bank.stats(),oracle_agreement=agree/examples if examples else None,train_target_bytes=steps*a.batch*(a.context-a.prefix+1),candidate_forward_bytes=steps*a.batch*a.context*a.choices if select else 0,val=val,test=test)

def main():
    p=argparse.ArgumentParser();p.add_argument('--seeds',nargs='+',type=int,default=list(range(5)));p.add_argument('--modes',nargs='+',choices=MODES,default=list(MODES));p.add_argument('--output',default='results/online_paths.json')
    for k,v in dict(steps=160,width=48,depth=4,hidden=64,batch=8,context=32,prefix=4,buckets=128,choices=4,refresh=40,zero_bits=8,threads=1).items():p.add_argument('--'+k.replace('_','-'),type=int,default=v)
    p.add_argument('--lr',type=float,default=.003);p.add_argument('--router-weight',type=float,default=.25);a=p.parse_args()
    if not (1<=a.prefix<=a.context and 1<=a.depth<=16 and a.width%4==0 and min(a.steps,a.batch,a.refresh,a.choices,a.buckets,a.hidden,a.width,a.threads)>0):p.error('invalid model size')
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    data,meta=corpus();print(json.dumps(meta),flush=True);cpu=platform.processor();info=Path('/proc/cpuinfo')
    if info.exists():cpu=next((l.split(':',1)[1].strip() for l in info.read_text().splitlines() if l.startswith('model name')),cpu)
    result=dict(config=vars(a),data=meta,environment=dict(cpu=cpu,clock='not measured',python=sys.version,torch=torch.__version__,threads=a.threads),runs=[])
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    for seed in a.seeds:
        modes=list(a.modes);random.Random(seed+1900).shuffle(modes)
        for mode in modes:
            r=run(mode,seed,a,data);result['runs'].append(r);out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(r),flush=True)
if __name__=='__main__':main()
