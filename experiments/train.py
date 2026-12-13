"""Run from repo root: python -m experiments.train --steps 100 --seeds 0 1 2 3 4"""
import argparse, json, math, platform, random, sys, time
from pathlib import Path
import torch
from torch.nn import functional as F
from sha_net.routes import make_routes
from sha_net.model import TinySHA
from sha_net.data import corpus


def batch(data, batch_size, context, gen):
    starts=torch.randint(len(data)-context,(batch_size,),generator=gen)
    x=data[starts[:,None]+torch.arange(context+1)]
    return x[:,:-1],x[:,1:]


@torch.no_grad()
def evaluate(model,data,context,batch_size,limit=8192):
    model.eval()
    # Deterministic equally spaced non-overlapping contexts; same for every run.
    starts=torch.arange(0,len(data)-context,context)
    max_chunks=max(1,limit//context)
    if len(starts)>max_chunks:
        starts=starts[torch.linspace(0,len(starts)-1,max_chunks).long()]
    total,correct,n=0.,0,0
    for s in starts.split(batch_size):
        a=data[s[:,None]+torch.arange(context+1)]
        logits=model(a[:,:-1]); target=a[:,1:]
        total+=float(F.cross_entropy(logits.flatten(0,1),target.flatten(),reduction='sum'))
        correct+=int((logits.argmax(-1)==target).sum()); n+=target.numel()
    return {'loss_nats':total/n,'perplexity':math.exp(total/n),'accuracy':correct/n,'bytes':n}


def run(mode,seed,args,data):
    torch.manual_seed(seed); random.seed(seed)
    routes,route_meta=make_routes(mode,seed,args.depth,zero_bits=args.zero_bits)
    model=TinySHA(routes,context=args.context,width=args.width,depth=args.depth,hidden=args.hidden,experts=1 if mode=='dense' else 4)
    nparams=sum(p.numel() for p in model.parameters()); opt=torch.optim.AdamW(model.parameters(),lr=args.lr)
    gen=torch.Generator().manual_seed(seed+1000)
    model.train(); t=time.perf_counter()
    for step in range(args.steps):
        x,y=batch(data['train'],args.batch,args.context,gen)
        logits=model(x); loss=F.cross_entropy(logits.flatten(0,1),y.flatten())
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
    elapsed=time.perf_counter()-t
    r={'mode':mode,'seed':seed,'params':nparams,'train_seconds':elapsed,'train_bytes_per_second':args.steps*args.batch*args.context/elapsed,'last_train_loss':float(loss.detach()),**route_meta,
       'val':evaluate(model,data['val'],args.context,args.batch),'test':evaluate(model,data['test'],args.context,args.batch)}
    print(json.dumps(r),flush=True);return r


def main():
    p=argparse.ArgumentParser(); p.add_argument('--steps',type=int,default=120);p.add_argument('--seeds',type=int,nargs='+',default=[0,1,2,3,4]);p.add_argument('--modes',nargs='+',default=['sha','prng','dense']);p.add_argument('--threads',type=int,default=2);p.add_argument('--depth',type=int,default=4);p.add_argument('--width',type=int,default=48);p.add_argument('--hidden',type=int,default=64);p.add_argument('--context',type=int,default=32);p.add_argument('--batch',type=int,default=16);p.add_argument('--zero-bits',type=int,default=8);p.add_argument('--lr',type=float,default=.003);p.add_argument('--corpus');p.add_argument('--output',default='results/benchmark.json');args=p.parse_args()
    torch.set_num_threads(args.threads);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    data,meta=corpus(args.corpus); print(json.dumps(meta),flush=True)
    cpu=platform.processor(); pinfo=Path('/proc/cpuinfo')
    if pinfo.exists():
        cpu=next((l.split(':',1)[1].strip() for l in pinfo.read_text().splitlines() if l.startswith('model name')),cpu)
    result={'config':vars(args),'data':meta,'environment':{'python':sys.version,'torch':torch.__version__,'platform':platform.platform(),'cpu':cpu,'threads':args.threads,'clock':'not measured','device':'cpu'},'runs':[],'limitations':['No real ASIC; 8-bit synthetic filter, not BM13xx 32-bit baseline','Routes precomputed per byte; no runtime ASIC queries','CPU training and inference; no energy measurement','Fixed routes are not learned routers; SHA sweep starts from seeded CPU-generated offsets','No large-scale or equal-quality hardware claim']}
    output=Path(args.output);output.parent.mkdir(parents=True,exist_ok=True)
    for seed in args.seeds:
        for mode in args.modes:
            result['runs'].append(run(mode,seed,args,data))
            output.write_text(json.dumps(result,indent=2),encoding='utf-8')

if __name__=='__main__':main()
