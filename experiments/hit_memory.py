"""CPU sparse memory byte LM. Synthetic SHA-256d jobs, not real hardware."""
import argparse, ast, hashlib, importlib.util, importlib.metadata, json, math, struct, sys, time
from pathlib import Path
import numpy as np
from scipy import sparse
import scipy
import torch
from torch import nn
from torch.nn import functional as F

ORDERS = (1, 2, 3)
PACKAGES = ('IPython', 'pydantic', 'jinja2', 'requests', 'httpx', 'starlette')
MASK64 = (1 << 64) - 1

def corpus():
    groups = {k: [] for k in ('train', 'val', 'test')}; seen = set()
    for pkg in PACKAGES:
        root = Path(importlib.util.find_spec(pkg).origin).parent
        for p in sorted(root.rglob('*.py')):
            rel = p.relative_to(root)
            if any(k in ('test','tests','__pycache__','benchmarks') for k in rel.parts) or p.name.startswith('test_'): continue
            try: tree = ast.parse(p.read_text(encoding='utf-8'))
            except (SyntaxError, OSError, UnicodeError): continue
            docs = []
            for n in ast.walk(tree):
                if not isinstance(n,(ast.Module,ast.ClassDef,ast.FunctionDef,ast.AsyncFunctionDef)): continue
                d = ast.get_docstring(n)
                if not d or len(d)<40: continue
                h = hashlib.sha256(d.strip().encode()).digest()
                if h not in seen: seen.add(h); docs.append(d)
            if docs:
                h = int.from_bytes(hashlib.sha256((pkg+'/'+rel.as_posix()).encode()).digest()[:4], 'big') % 10
                groups['train' if h<8 else 'val' if h==8 else 'test'].append('\n\n'.join(docs))
    raw = {k:'\n\n'.join(v).encode() for k,v in groups.items()}
    meta = dict(packages={p:importlib.metadata.version(p) for p in PACKAGES}, files={k:len(v) for k,v in groups.items()}, bytes={k:len(v) for k,v in raw.items()}, sha256={k:hashlib.sha256(v).hexdigest() for k,v in raw.items()})
    return {k:np.frombuffer(v,dtype=np.uint8) for k,v in raw.items()}, meta

def sample(data,n,seed):
    if n>len(data)-3: raise ValueError('not enough contexts')
    idx=np.random.default_rng(seed).choice(len(data)-3,n,replace=False)
    x=data[idx[:,None]+np.arange(3)].astype(np.int64); y=data[idx+3].astype(np.int64)
    keys=np.stack((x[:,2],x[:,1]*256+x[:,2],x[:,0]*65536+x[:,1]*256+x[:,2]),axis=1)
    return keys,y

def mix64(x):
    x=(x+0x9E3779B97F4A7C15)&MASK64
    x=((x^(x>>30))*0xBF58476D1CE4E5B9)&MASK64
    x=((x^(x>>27))*0x94D049BB133111EB)&MASK64
    return x^(x>>31)

def nonce_start(seed,order,key):return mix64((seed<<32)^(order<<24)^key)&0xffffffff

def sha_hit(seed,order,key,start,bits):
    prefix=hashlib.shake_256(struct.pack('<IBI',seed,order,key)).digest(76)
    for i in range(1<<20):
        n=(start+i)&0xffffffff
        d=hashlib.sha256(hashlib.sha256(prefix+struct.pack('<I',n)).digest()).digest()
        if int.from_bytes(d,'little')<1<<(256-bits):return n,i+1
    raise TimeoutError('toy search exhausted')

class FeatureBank:
    """One returned nonce activates two separate banks per suffix length."""
    def __init__(self,mode,seed,slots,bits):
        if mode not in ('sha','prng') or not(1<=slots<=65536 and slots&(slots-1)==0):raise ValueError('invalid mode or slots')
        self.mode,self.seed,self.slots,self.bits=mode,seed,slots,bits;self.shift=slots.bit_length()-1
        self.cache=[{} for _ in ORDERS];self.trials=0;self.hits=0
    def features(self,keys):
        t=time.perf_counter();t0=self.trials;h0=self.hits;miss=0
        f=np.empty((len(keys),3,2),dtype=np.int64)
        for j,order in enumerate(ORDERS):
            unique,inv=np.unique(keys[:,j],return_inverse=True);values=np.empty(len(unique),dtype=np.uint32);cache=self.cache[j]
            for i,k in enumerate(unique.tolist()):
                if k not in cache:
                    miss+=1;n=nonce_start(self.seed,order,k)
                    if self.mode=='sha':n,q=sha_hit(self.seed,order,k,n,self.bits);self.trials+=q;self.hits+=1
                    cache[k]=n
                values[i]=cache[k]
            n=values[inv].astype(np.int64)
            f[:,j,0]=2*j*self.slots+(n&(self.slots-1));f[:,j,1]=(2*j+1)*self.slots+((n>>self.shift)&(self.slots-1))
        return f.reshape(len(keys),-1),dict(seconds=time.perf_counter()-t,misses=miss,sha_trials=self.trials-t0,sha_hits=self.hits-h0,cache_entries=sum(map(len,self.cache)))

def prior(y):
    c=np.bincount(y,minlength=256).astype(np.float64)+0.5;return c/c.sum()

class HashCount:
    def __init__(self,f,y,slots,alpha):
        self.alpha=alpha;self.prior=prior(y);self.counts=np.zeros((6*slots,256),dtype=np.uint32)
        for col in f.T:np.add.at(self.counts,(col,y),1)
    def predict(self,f):
        p=np.broadcast_to(self.prior,(len(f),256))
        for j in range(3):
            c=self.counts[f[:,2*j:2*j+2]].astype(np.float64);p=((c+self.alpha*p[:,None,:])/(c.sum(-1,keepdims=True)+self.alpha)).mean(1)
        return p

class ExactCount:
    def __init__(self,keys,y,alpha):
        self.alpha=alpha;self.prior=prior(y);self.tables=[]
        for j in range(3):
            k,inv=np.unique(keys[:,j],return_inverse=True);c=sparse.coo_matrix((np.ones(len(y),dtype=np.uint32),(inv,y)),shape=(len(k),256)).tocsr();self.tables.append((k,c))
    def predict(self,keys):
        p=np.broadcast_to(self.prior,(len(keys),256))
        for j,(k,c) in enumerate(self.tables):
            idx=np.searchsorted(k,keys[:,j]);safe=np.minimum(idx,len(k)-1);valid=(idx<len(k))&(k[safe]==keys[:,j]);counts=c[safe].toarray().astype(np.float64);counts[~valid]=0
            p=(counts+self.alpha*p)/(counts.sum(-1,keepdims=True)+self.alpha)
        return p
    def storage(self):return sum(k.nbytes+c.data.nbytes+c.indices.nbytes+c.indptr.nbytes for k,c in self.tables)+self.prior.nbytes

class SparseLM(nn.Module):
    """Six sparse activation IDs, learned output logits; no hidden matrix multiply."""
    def __init__(self,slots,y):
        super().__init__();self.readout=nn.Embedding(6*slots,256,sparse=True);nn.init.zeros_(self.readout.weight);self.bias=nn.Parameter(torch.tensor(np.log(prior(y)),dtype=torch.float32))
    def forward(self,ids):return self.readout(ids).sum(1)/math.sqrt(6)+self.bias

class CompactLM(nn.Module):
    """Small learned memory vectors with a shared four-stage residual readout."""
    def __init__(self,slots,y,width=32,emb=16,depth=4):
        super().__init__();self.depth=depth
        self.memory=nn.Embedding(6*slots,emb,sparse=True);nn.init.normal_(self.memory.weight,std=.1)
        self.input=nn.Linear(6*emb,width);self.shared=nn.Linear(width,width);self.norm=nn.LayerNorm(width)
        self.head=nn.Linear(width,256)
        with torch.no_grad():self.head.bias.copy_(torch.tensor(np.log(prior(y)),dtype=torch.float32))
    def forward(self,ids):
        z=self.input(self.memory(ids).flatten(1)).tanh()
        for _ in range(self.depth):z=z+.25*self.shared(self.norm(z)).tanh()
        return self.head(z)

def train_neural(f,y,slots,seed,epochs,batch,lr,compact=False):
    torch.manual_seed(seed);m=CompactLM(slots,y) if compact else SparseLM(slots,y);opt=torch.optim.Adagrad(m.parameters(),lr=lr);x=torch.from_numpy(f);target=torch.from_numpy(y);g=torch.Generator().manual_seed(seed+900);t=time.perf_counter()
    for _ in range(epochs):
        for idx in torch.randperm(len(y),generator=g).split(batch):
            loss=F.cross_entropy(m(x[idx]),target[idx]);opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    return m,time.perf_counter()-t

@torch.no_grad()
def evaluate(model,x,y,batch):
    t=time.perf_counter();nll=0.;correct=0
    for i in range(0,len(y),batch):
        u=x[i:i+batch];v=y[i:i+batch]
        if isinstance(model,(SparseLM,CompactLM)):
            p=model(torch.from_numpy(u)).log_softmax(-1).numpy();nll-=float(p[np.arange(len(v)),v].astype(np.float64).sum());correct+=int((p.argmax(-1)==v).sum())
        else:
            p=model.predict(u);nll-=float(np.log(p[np.arange(len(v)),v]).sum());correct+=int((p.argmax(-1)==v).sum())
    return dict(ppl=math.exp(nll/len(y)),nll=nll/len(y),accuracy=correct/len(y),seconds=time.perf_counter()-t,n=len(y))

def run(seed,a,data):
    examples={k:sample(v,a.train_n if k=='train' else a.eval_n,seed+1000 if k=='train' else 12345+(k=='test')) for k,v in data.items()};out=[];y=examples['train'][1]
    for mode in (('sha','prng') if seed%2==0 else ('prng','sha')):
        bank=FeatureBank(mode,seed,a.slots,a.zero_bits);f={};tim={}
        for k,(x,_) in examples.items():f[k],tim[k]=bank.features(x)
        _,warm=bank.features(examples['test'][0]);t=time.perf_counter();counts=HashCount(f['train'],y,a.slots,a.alpha);elapsed=time.perf_counter()-t
        m,neural_time=train_neural(f['train'],y,a.slots,seed,a.epochs,a.batch,a.lr)
        compact,compact_time=train_neural(f['train'],y,a.slots,seed,a.epochs,a.batch,a.compact_lr,True)
        for name,model,seconds,storage in [('count',counts,elapsed,counts.counts.nbytes+counts.prior.nbytes),('neural',m,neural_time,sum(p.numel()*p.element_size() for p in m.parameters())),('compact',compact,compact_time,sum(p.numel()*p.element_size() for p in compact.parameters()))]:
            r=dict(mode=mode+'_'+name,seed=seed,readout_seconds=seconds,table_bytes=storage,features=tim,warm_test_features=warm,cache_payload_bytes=8*tim['test']['cache_entries'],val=evaluate(model,f['val'],examples['val'][1],a.batch),test=evaluate(model,f['test'],examples['test'][1],a.batch));out.append(r);print(json.dumps(r),flush=True)
    t=time.perf_counter();exact=ExactCount(examples['train'][0],y,a.alpha);elapsed=time.perf_counter()-t
    r=dict(mode='exact_count',seed=seed,readout_seconds=elapsed,table_bytes=exact.storage(),val=evaluate(exact,*examples['val'],a.batch),test=evaluate(exact,*examples['test'],a.batch));out.append(r);print(json.dumps(r),flush=True);return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--seeds',nargs='+',type=int,default=list(range(5)));p.add_argument('--train-n',type=int,default=32768);p.add_argument('--eval-n',type=int,default=4096);p.add_argument('--slots',type=int,default=512);p.add_argument('--zero-bits',type=int,default=8);p.add_argument('--epochs',type=int,default=2);p.add_argument('--batch',type=int,default=128);p.add_argument('--lr',type=float,default=.25);p.add_argument('--compact-lr',type=float,default=.04);p.add_argument('--alpha',type=float,default=8.);p.add_argument('--output',default='results/hit_memory.json');a=p.parse_args()
    if min(a.train_n,a.eval_n,a.epochs,a.batch,a.lr,a.compact_lr,a.alpha)<=0 or not 0<=a.zero_bits<=16:p.error('invalid configuration')
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);data,meta=corpus();print(json.dumps(meta),flush=True)
    cpu=next((s.split(':',1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name')),'unknown')
    out=dict(config=vars(a),data=meta,environment=dict(cpu=cpu,clock='not measured',threads=1,python=sys.version,numpy=np.__version__,scipy=scipy.__version__,torch=torch.__version__),runs=[]);path=Path(a.output);path.parent.mkdir(parents=True,exist_ok=True)
    for seed in a.seeds:out['runs'].extend(run(seed,a,data));path.write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
