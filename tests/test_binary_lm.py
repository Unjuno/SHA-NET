import subprocess,tempfile,unittest,math
from pathlib import Path
import torch
from torch.nn import functional as F
from experiments.binary_lm import LM,binary,keys,routes
from experiments.packed_bench import Packed

class BinaryTests(unittest.TestCase):
    def test_binary_gradient(self):
        x=torch.tensor([-2.,-0.5,0.,0.5,2.],requires_grad=True);y=binary(x);torch.testing.assert_close(y,torch.tensor([-1.,-1.,1.,1.,1.]));y.sum().backward();torch.testing.assert_close(x.grad,torch.tensor([0.,1.,1.,1.,0.]))
    def test_routes(self):
        for mode in ('sha_binary','prng_binary','dense_binary'):
            a,m=routes(mode,0,4,8,4);b,_=routes(mode,0,4,8,4);self.assertTrue(torch.equal(a,b));self.assertEqual(tuple(a.shape),(8,4));self.assertTrue(((a>=0)&(a<4)).all());self.assertEqual(m['sha_hits'],8 if mode=='sha_binary' else 0)
        self.assertNotEqual(*keys(torch.tensor([[1,2,3],[2,1,3]]),257).tolist())
    def test_learned_router_gradient(self):
        torch.manual_seed(1);r,_=routes('prng_binary',0,4,257);m=LM('learned_binary',r,64,3,4);x=torch.tensor([[1,2,3],[4,5,6]]);F.cross_entropy(m(x),torch.tensor([4,7])).backward();self.assertTrue(torch.isfinite(m.router.weight.grad).all());self.assertGreater(float(m.router.weight.grad.abs().sum()),0.)
    def test_packed(self):
        with tempfile.TemporaryDirectory() as d:
            lib=Path(d)/'packed.so';src=Path(__file__).resolve().parents[1]/'experiments/packed.cpp';subprocess.run(['g++','-O3','-std=c++17','-mpopcnt','-fPIC','-shared','-o',str(lib),str(src)],check=True)
            torch.manual_seed(4)
            for mode in ('sha_binary','prng_binary','dense_binary','learned_binary'):
                r,_=routes(mode,0,4,257,4);m=LM(mode,r,64,3,4).eval();pack=Packed(m,lib);x=torch.randint(256,(33,3));z=torch.randn(33,64);z[0]=0
                route=torch.arange(33)%m.weights.shape[1]
                with torch.no_grad():
                    ref=z+0.03125*torch.bmm(binary(m.weights[0,route]),binary(z).unsqueeze(-1)).squeeze(-1);torch.testing.assert_close(pack.step(z.clone(),route,0),ref,rtol=0,atol=0);torch.testing.assert_close(m(x,packed=pack),m(x),rtol=1e-6,atol=1e-6)
if __name__=='__main__':unittest.main()
