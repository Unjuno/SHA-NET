import unittest
import torch
from experiments.depth_search import LM,bank,keys

class DepthTests(unittest.TestCase):
    def test_order(self):
        a=torch.tensor([[1,2,3,4],[2,1,3,4]])
        self.assertNotEqual(*keys(a).tolist())
    def test_routes(self):
        for mode in ('sha4','prng4','uniform4','uniform8','multi16'):
            r,_=bank(mode,0,buckets=8)
            self.assertTrue((r[:,1:]>r[:,:-1]).all())
            self.assertEqual(r.shape[1],8 if mode=='uniform8' else 16 if mode=='multi16' else 4)
    def test_causality(self):
        r,_=bank('prng4',0);m=LM('prng4',r,w=16,h=16,context=8,prefix=2).eval()
        a=torch.tensor([[1,2,3,4]]);b=torch.tensor([[1,2,9,9]])
        torch.testing.assert_close(m(a)[:,:2],m(b)[:,:2])
    def test_adaptive(self):
        r,_=bank('multi16',0);m=LM('multi16',r,w=16,h=16,context=8,prefix=2).eval();x=torch.tensor([[1,2,3,4],[5,6,7,8]])
        calls=[];hook=m.blocks[0].register_forward_hook(lambda module,args,out:calls.append(len(out)))
        z,mask=m.adaptive(x,random_mask=torch.tensor([True,False]));hook.remove()
        self.assertEqual(sum(calls),20)
        torch.testing.assert_close(z[0],m(x)[0],atol=1e-5,rtol=1e-5)
        torch.testing.assert_close(z[1],m.logits(m.sequential(m.init(x),0,4))[1],atol=1e-5,rtol=1e-5)
    def test_gradient(self):
        r,_=bank('multi16',0);m=LM('multi16',r,w=16,h=16,context=8,prefix=2);m(torch.tensor([[1,2,3,4]]),exits=(4,8,16))[-1].square().mean().backward();self.assertTrue(torch.isfinite(m.blocks[0].qkv.weight.grad).all())
if __name__=='__main__':unittest.main()
