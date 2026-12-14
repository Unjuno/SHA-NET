"""Compile packed.cpp and verify the trained model's exact binary inference semantics."""
import argparse, ctypes, json, random, statistics, subprocess, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from experiments.binary_lm import LM,binary,corpus,samples

class Packed:
    def __init__(self,model,library):
        if model.width!=64 or model.mode=='prng_float':raise ValueError('binary width64 only')
        self.weights=np.packbits((model.weights.detach().numpy()>=0).astype(np.uint8),axis=-1,bitorder='little').copy().view('<u8')
        if not np.little_endian:raise ValueError('little endian host required')
        self.lib=ctypes.CDLL(str(Path(library).resolve()));self.fn=self.lib.packed_step64
        self.fn.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int];self.fn.restype=None
    def step(self,z,route,block):
        z=z.contiguous();r=route.contiguous()
        self.fn(z.data_ptr(),self.weights[block].ctypes.data,r.data_ptr(),len(z));return z

@torch.no_grad()
def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',default='results/binary_checkpoint.pt');p.add_argument('--output',default='results/packed_bench.json');a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);lib=out.with_suffix('.so');src=Path(__file__).with_name('packed.cpp')
    cmd=['g++','-O3','-std=c++17','-mpopcnt','-fPIC','-shared','-o',str(lib),str(src)];subprocess.run(cmd,check=True)
    c=torch.load(a.checkpoint,map_location='cpu',weights_only=True);m=LM('prng_binary',c['state']['table'],c['width'],c['context'],c['depth']).eval();m.load_state_dict(c['state']);pack=Packed(m,lib);cache=binary(m.weights)
    data,meta=corpus();x,y=samples(data['test'],SimpleNamespace(context=m.context),4096)
    max_error=0.;matches=0;count=0
    for u in x.split(64):
        ref=m(u,cached=cache);got=m(u,packed=pack);torch.testing.assert_close(got,ref,atol=1e-6,rtol=1e-6);max_error=max(max_error,float((got-ref).abs().max()));matches+=int((got.argmax(-1)==ref.argmax(-1)).sum());count+=len(u)
    result=dict(compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0],compile=cmd,threads=1,model='PRNG binary, seed 0, 200 steps, width64, depth4',test_data=meta['sha256']['test'],binary_weight_bytes=pack.weights.nbytes,fp32_weight_bytes=m.weights.numel()*4,max_abs_logit_error=max_error,matching_top1=matches,checked=count,timings=[])
    for batch,n in ((1,256),(64,4096),(256,4096)):
        inputs=list(x[:n].split(batch));times={'cached_fp32':[],'packed_cpu':[]}
        def invoke(mode):
            for u in inputs:
                if mode=='packed_cpu':m(u,packed=pack)
                else:m(u,cached=cache)
        for mode in times:invoke(mode)
        for i in range(7):
            order=list(times);random.Random(i).shuffle(order)
            for mode in order:
                t=time.perf_counter();invoke(mode);times[mode].append(time.perf_counter()-t)
        row=dict(batch=batch,examples=n,seconds=times,median_seconds={k:statistics.median(v) for k,v in times.items()},speedup=statistics.median(times['cached_fp32'])/statistics.median(times['packed_cpu']));result['timings'].append(row)
    out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
