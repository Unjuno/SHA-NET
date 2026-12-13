import unittest, struct
import torch
from sha_net.routes import sha256d, job_prefix, find_hit, decode_route, make_routes
from sha_net.model import TinySHA

class Tests(unittest.TestCase):
    def test_known_header(self):
        header=bytes.fromhex('01000000'+'00'*32+'3ba3edfd7a7b12b27ac72c3e67768f617fc81bc3888a51323a9fb8aa4b1e5e4a'+'29ab5f49ffff001d1dac2b7c')
        self.assertEqual(sha256d(header)[::-1].hex(),'000000000019d6689c085ae165831e934ff763ae46a2a6c172b3f1b60a8ce26f')
    def test_hit(self):
        p=job_prefix(0,42); h=find_hit(p,8)
        self.assertLess(int.from_bytes(sha256d(p+struct.pack('<I',h.nonce)),'little'),2**248)
        self.assertEqual(len(p),76)
        self.assertEqual(decode_route(0b11100100,4),[0,1,2,3])
    def test_causal_and_gradient(self):
        torch.manual_seed(0)
        routes,_=make_routes('prng',0,2)
        m=TinySHA(routes,depth=2,width=16,hidden=16,context=8).eval()
        x=torch.tensor([[1,2,3,4]]);y=torch.tensor([[1,2,9,9]])
        a=m(x);b=m(y);torch.testing.assert_close(a[:,:2],b[:,:2]);a.sum().backward()
        self.assertIsNotNone(m.embedding.weight.grad)
        for block in m.blocks:
            for i,expert in enumerate(block.experts):
                if (m.routes[x][...,list(m.blocks).index(block)]==i).any():
                    self.assertIsNotNone(expert[0].weight.grad)

if __name__=='__main__': unittest.main()
