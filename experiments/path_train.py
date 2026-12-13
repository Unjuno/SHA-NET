"""Compare fixed context paths and trainable path selection with matched SHA/PRNG banks."""
import argparse, json, platform, random, sys, time
from pathlib import Path
import torch
from torch.nn import functional as F
from sha_net.data import corpus
from sha_net.path_model import ContextPathLM, path_bank
from experiments.train import batch, evaluate


def run(mode, seed, a, data):
    torch.manual_seed(seed)
    source = 'sha' if mode.startswith('sha_') else 'prng'
    choices = 1 if mode.endswith('_fixed') else a.choices
    bank, meta = path_bank(source, seed, a.depth, a.buckets, choices, a.zero_bits)
    model = ContextPathLM(bank,context=a.context,width=a.width,hidden=a.hidden)
    opt = torch.optim.AdamW(model.parameters(),lr=a.lr)
    gen = torch.Generator().manual_seed(seed+1000)
    model.train()
    t = time.perf_counter()
    for _ in range(a.steps):
        x,y = batch(data['train'],a.batch,a.context,gen)
        loss = F.cross_entropy(model(x).flatten(0,1),y.flatten())
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
    seconds = time.perf_counter()-t
    out = dict(mode=mode,seed=seed,params=sum(p.numel() for p in model.parameters()),
               bank_entries=bank.numel(),train_seconds=seconds,
               train_bytes_per_second=a.steps*a.batch*a.context/seconds,**meta,
               val=evaluate(model,data['val'],a.context,a.batch),
               test=evaluate(model,data['test'],a.context,a.batch))
    print(json.dumps(out),flush=True)
    return out


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--steps',type=int,default=120);p.add_argument('--seeds',type=int,nargs='+',default=list(range(5)))
    p.add_argument('--modes',nargs='+',default=['sha_learned','prng_learned','sha_fixed','prng_fixed'],choices=['sha_learned','prng_learned','sha_fixed','prng_fixed'])
    p.add_argument('--threads',type=int,default=2);p.add_argument('--depth',type=int,default=4)
    p.add_argument('--width',type=int,default=48);p.add_argument('--hidden',type=int,default=64)
    p.add_argument('--context',type=int,default=32);p.add_argument('--batch',type=int,default=16)
    p.add_argument('--buckets',type=int,default=512);p.add_argument('--choices',type=int,default=4)
    p.add_argument('--zero-bits',type=int,default=8);p.add_argument('--lr',type=float,default=.003)
    p.add_argument('--corpus');p.add_argument('--output',default='results/path_benchmark.json');a=p.parse_args()
    if min(a.steps,a.buckets,a.choices,a.batch,a.context)<1: p.error('positive sizes required')
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    data,meta=corpus(a.corpus)
    cpu=platform.processor();info=Path('/proc/cpuinfo')
    if info.exists(): cpu=next((l.split(':',1)[1].strip() for l in info.read_text().splitlines() if l.startswith('model name')),cpu)
    result=dict(config=vars(a),data=meta,environment=dict(python=sys.version,torch=torch.__version__,cpu=cpu,platform=platform.platform(),clock='not measured',device='cpu'),runs=[],limitations=['CPU-only; toy reporting threshold, precomputed path bank','Routing uses a two-byte context hash; collisions and start-of-window reset','Gate gradient is a local surrogate for discrete selection; not policy gradient','No wall energy, full LLM quality or equal-quality acceleration measured'])
    path=Path(a.output);path.parent.mkdir(parents=True,exist_ok=True)
    for seed in a.seeds:
        modes=list(a.modes);random.Random(seed+500).shuffle(modes)
        for mode in modes:
            result['runs'].append(run(mode,seed,a,data))
            path.write_text(json.dumps(result,indent=2),encoding='utf-8')

if __name__=='__main__': main()
