import unittest
import torch
from sha_net.path_model import ContextPathLM, context_keys, path_bank

class PathTests(unittest.TestCase):
    def test_causal_context(self):
        a=torch.tensor([[1,2,3,4]]);b=torch.tensor([[1,2,9,9]])
        torch.testing.assert_close(context_keys(a,512)[:,:2],context_keys(b,512)[:,:2])
        self.assertNotEqual(int(context_keys(torch.tensor([[1,7]]),512)[0,1]),int(context_keys(torch.tensor([[2,7]]),512)[0,1]))
        bank,_=path_bank('prng',0,2,32,4)
        m=ContextPathLM(bank,context=8,width=16,hidden=16).eval()
        torch.testing.assert_close(m(a)[:,:2],m(b)[:,:2])
        self.assertEqual(m.select(a)[0].shape,(1,4,2))
    def test_trainable_gate(self):
        torch.manual_seed(0)
        bank,_=path_bank('sha',0,2,16,4,4)
        m=ContextPathLM(bank,context=8,width=16,hidden=16).train()
        m(torch.tensor([[1,2,3,4]])).square().mean().backward()
        self.assertTrue(torch.isfinite(m.gate.weight.grad).all())
        self.assertGreater(float(m.gate.weight.grad.abs().sum()),0)
    def test_fixed_gate(self):
        bank,_=path_bank('prng',0,2,16,1)
        m=ContextPathLM(bank,context=8,width=16,hidden=16)
        routes,scale=m.select(torch.tensor([[1,2,3]]))
        self.assertEqual(routes.shape,(1,3,2))
        torch.testing.assert_close(scale,torch.ones(1,3))

if __name__=='__main__': unittest.main()
