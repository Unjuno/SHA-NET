import unittest
import torch
from experiments.online_paths import Bank, Model
class OnlineTests(unittest.TestCase):
    def test_cache(self):
        for src in ('sha','prng'):
            b=Bank(src,0,4,4,16,4);keys=torch.tensor([1,1,2]);x=b.get(keys,0);torch.testing.assert_close(x,b.get(keys,0));torch.testing.assert_close(x[0],x[1]);self.assertEqual(b.stats()['cache_entries'],2);self.assertEqual(b.hits,8 if src=='sha' else 0);b.get(keys,1);self.assertEqual(b.stats()['cache_entries'],4)
    def test_causal(self):
        m=Model(width=16,depth=2,hidden=16,context=8,prefix=2).eval();a=torch.tensor([[1,2,3,4]]);b=torch.tensor([[1,2,9,9]]);bank=Bank('prng',0,2,4,16);c=bank.get(m.keys(a,16),0);torch.testing.assert_close(m.keys(a,16),m.keys(b,16));torch.testing.assert_close(m.scores(a,c),m.scores(b,c));path=c[torch.arange(1),m.scores(a,c).argmax(-1)];torch.testing.assert_close(m(a,path)[:,:2],m(b,path)[:,:2])
    def test_gradient(self):
        m=Model(width=16,depth=2,hidden=16,context=8,prefix=2);x=torch.tensor([[1,2,3,4],[2,3,4,5]]);c=Bank('prng',0,2,4,16).get(m.keys(x,16),0);loss=m.losses(m(x,c[:,0]),x).mean()+torch.nn.functional.cross_entropy(m.scores(x,c),torch.tensor([0,1]));loss.backward();self.assertTrue(torch.isfinite(m.router[-1].weight.grad).all());self.assertGreater(float(m.router[-1].weight.grad.abs().sum()),0)
if __name__=='__main__':unittest.main()
